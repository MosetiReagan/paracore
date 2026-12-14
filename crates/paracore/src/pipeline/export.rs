//! Stage one bounded frame at a time, then let the isolated merge worker verify
//! the tensor layout and atomically publish an ordinary model on the leader.

use super::{
    plan::Partition,
    transport::{Peer, Worker, local_python},
};
use crate::worker::{MAX_MESSAGE_BYTES, drain_diagnostics};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{fs::Permissions, os::unix::fs::PermissionsExt, path::Path, time::Duration};
use tokio::{
    fs::OpenOptions,
    io::{AsyncReadExt, AsyncWriteExt},
    time::timeout,
};

// Match pipeline_peer._EXPORT_CHUNK and pipeline_merge._MAX_HEADER.
const CHUNK: u64 = 4 << 20;
const MAX_HEADER: u64 = 4 << 20;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Export {
    bytes: u64,
    sha256: String,
}

impl Export {
    fn header_size(&self, parameters: u64) -> Result<u64> {
        ensure!(
            self.sha256.len() == 64
                && self
                    .sha256
                    .bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)),
            "invalid pipeline shard SHA-256"
        );
        // A Safetensors file is an eight-byte length, a JSON header and the FP32 payload.
        parameters
            .checked_mul(4)
            .and_then(|n| self.bytes.checked_sub(n))
            .and_then(|n| n.checked_sub(8))
            .filter(|n| (1..=MAX_HEADER).contains(n))
            .context("pipeline shard length disagrees with partition")
    }
}

async fn download(peer: &mut Peer, path: &Path, parameters: u64) -> Result<String> {
    let (metadata, payload) = peer.call("export", json!({}), &[]).await?;
    ensure!(payload.is_empty(), "unexpected pipeline export payload");
    let export: Export = serde_json::from_value(metadata)?;
    let header = export.header_size(parameters)?;
    let mut file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .mode(0o600)
        .open(path)
        .await?;
    let mut hash = Sha256::new();
    let mut offset = 0;
    while offset < export.bytes {
        let (info, chunk) = peer.call("read", json!({"offset": offset}), &[]).await?;
        ensure!(
            info == json!({}) && chunk.len() as u64 == CHUNK.min(export.bytes - offset),
            "invalid pipeline shard chunk"
        );
        if offset == 0 {
            ensure!(
                chunk.starts_with(&header.to_le_bytes()),
                "pipeline shard header size mismatch"
            );
        }
        hash.update(&chunk);
        file.write_all(&chunk).await?;
        offset += chunk.len() as u64;
    }
    file.flush().await?;
    ensure!(
        format!("{:x}", hash.finalize()) == export.sha256,
        "pipeline shard digest mismatch"
    );
    Ok(export.sha256)
}

async fn merge(leader: &Worker, request: Value) -> Result<Vec<u8>> {
    let mut input = serde_json::to_vec(&request)?;
    ensure!(
        input.len() < MAX_MESSAGE_BYTES,
        "pipeline merge request too large"
    );
    input.push(b'\n');
    let mut child = local_python(leader, "local_ai_worker.pipeline_merge")?
        .spawn()
        .context("launch pipeline merge worker")?;
    let mut stdin = child.stdin.take().context("merge input unavailable")?;
    let stdout = child.stdout.take().context("merge output unavailable")?;
    let stderr = child
        .stderr
        .take()
        .context("merge diagnostics unavailable")?;
    let mut output = Vec::new();
    let exchange = async {
        let send = async move { stdin.write_all(&input).await.context("send merge request") };
        let receive = async {
            stdout
                .take(MAX_MESSAGE_BYTES as u64 + 1)
                .read_to_end(&mut output)
                .await?;
            ensure!(
                output.len() <= MAX_MESSAGE_BYTES,
                "pipeline merge reply too large"
            );
            Ok(())
        };
        let diagnostics = async { Ok(drain_diagnostics(stderr).await) };
        let wait = async { child.wait().await.context("wait for merge worker") };
        let (_, _, message, status) = tokio::try_join!(send, receive, diagnostics, wait)?;
        ensure!(
            status.success(),
            "pipeline merge failed ({status}): {}",
            message.trim()
        );
        Ok::<_, anyhow::Error>(())
    };
    timeout(Duration::from_secs(900), exchange)
        .await
        .context("pipeline merge timed out")??;
    Ok(output)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Publication {
    model: String,
}

fn verify_publication(workspace: &Path, output: &str, reply: &[u8]) -> Result<String> {
    ensure!(reply.ends_with(b"\n"), "incomplete pipeline merge reply");
    let Publication { model } =
        serde_json::from_slice(reply).context("decode pipeline merge reply")?;
    ensure!(
        model == format!("{output}/model"),
        "unexpected pipeline model path"
    );
    let mut path = workspace.to_path_buf();
    for part in model.split('/') {
        ensure!(
            !matches!(part, "" | "." | ".."),
            "invalid pipeline model path"
        );
        path.push(part);
        ensure!(
            path.symlink_metadata()?.is_dir(),
            "invalid pipeline model directory"
        );
    }
    for name in [
        "config.json",
        "tokenizer.json",
        "model.safetensors",
        "artifact.json",
    ] {
        let info = path.join(name).symlink_metadata()?;
        ensure!(
            info.is_file() && info.len() > 0,
            "invalid pipeline artifact {name}"
        );
    }
    Ok(model)
}

pub(super) async fn assemble(
    peers: &mut [Peer],
    leader: &Worker,
    spec: &Value,
    digest: &str,
    partitions: &[Partition],
) -> Result<String> {
    ensure!(
        peers.len() == partitions.len() && (2..=64).contains(&peers.len()),
        "pipeline export requires a peer for each partition"
    );
    let output = spec["output"].as_str().context("missing pipeline output")?;
    let workspace = leader.workspace.canonicalize()?;
    let staging = tempfile::Builder::new()
        .prefix(".pipeline-export-")
        .permissions(Permissions::from_mode(0o700))
        .tempdir_in(&workspace)?;
    let mut digests = Vec::with_capacity(peers.len());
    let mut ranges = Vec::with_capacity(peers.len());
    for (rank, (peer, partition)) in peers.iter_mut().zip(partitions).enumerate() {
        let path = staging.path().join(format!("stage-{rank}.safetensors"));
        let hash = download(peer, &path, partition.parameters)
            .await
            .with_context(|| format!("export pipeline rank {rank}"))?;
        digests.push(hash);
        ranges.push([partition.start, partition.end]);
    }
    let request = json!({
        "version": 1, "workspace": workspace, "dataset": spec["dataset"],
        "dataset_sha256": digest, "output": output, "config": spec["config"],
        "shards": staging.path().strip_prefix(&workspace)?, "ranges": ranges,
        "shard_sha256": digests,
    });
    let reply = merge(leader, request).await?;
    staging
        .close()
        .context("remove temporary pipeline shards")?;
    verify_publication(&workspace, output, &reply)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn shard_metadata_matches_fp32_parameter_count() -> Result<()> {
        let metadata = Export {
            bytes: 8 + 128 + 4 * 32,
            sha256: "a".repeat(64),
        };
        assert_eq!(metadata.header_size(32)?, 128);
        assert!(metadata.header_size(u64::MAX / 4).is_err());
        assert!(
            Export {
                sha256: "G".repeat(64),
                ..metadata
            }
            .header_size(32)
            .is_err()
        );
        assert!(
            Export {
                bytes: 8 + 32 * 4,
                sha256: "a".repeat(64)
            }
            .header_size(32)
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn publication_accepts_only_complete_regular_artifacts() -> Result<()> {
        let workspace = tempfile::tempdir()?;
        let model = workspace.path().join("runs/test/model");
        std::fs::create_dir_all(&model)?;
        for name in [
            "config.json",
            "tokenizer.json",
            "model.safetensors",
            "artifact.json",
        ] {
            std::fs::write(model.join(name), b"ok")?;
        }
        let mut reply = serde_json::to_vec(&json!({"model":"runs/test/model"}))?;
        reply.push(b'\n');
        assert_eq!(
            verify_publication(workspace.path(), "runs/test", &reply)?,
            "runs/test/model"
        );
        assert!(verify_publication(workspace.path(), "runs/other", &reply).is_err());
        let link = workspace.path().join("runs/test/model/tokenizer.json");
        std::fs::remove_file(&link)?;
        std::os::unix::fs::symlink(workspace.path().join("outside"), link)?;
        std::fs::write(workspace.path().join("outside"), b"external")?;
        assert!(verify_publication(workspace.path(), "runs/test", &reply).is_err());
        Ok(())
    }
}
