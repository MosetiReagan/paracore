//! Bounded binary worker transport over local pipes or authenticated SSH stdio.

use crate::{
    distributed::{Transport, is_loopback, ssh_profile},
    hardware,
    worker::{self, WorkerConfig},
};
use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    path::{Path, PathBuf},
    process::Stdio,
    time::Duration,
};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    process::{Child, ChildStdin, ChildStdout, Command},
    time::{Instant, timeout, timeout_at},
};
use tokio_util::task::AbortOnDropHandle;

const CLOSE_TIMEOUT: Duration = Duration::from_secs(10);
const MAX_HEADER: usize = worker::MAX_MESSAGE_BYTES;
const MAX_TENSOR: usize = 64 << 20;
const EXPORT_CHUNK: usize = 4 << 20;
const OPERATIONS: &[(&str, &[&str])] = &[
    (
        "init",
        &[
            "workspace",
            "threads",
            "spec",
            "rank",
            "world_size",
            "start",
            "end",
            "fingerprint",
            "estimated_bytes",
            "dataset_sha256",
        ],
    ),
    ("restore", &["step"]),
    ("forward", &[]),
    ("terminal", &[]),
    ("backward", &[]),
    ("normalize", &["tokens"]),
    ("step", &["clip", "step", "examples", "tokens", "loss"]),
    ("save", &[]),
    ("commit", &["step"]),
    ("export", &[]),
    ("read", &["offset"]),
    ("close", &[]),
];

#[derive(Clone, Debug, Deserialize)]
pub(super) struct Worker {
    pub workspace: PathBuf,
    pub python: PathBuf,
    pub threads: usize,
    #[serde(flatten)]
    transport: Transport,
}

impl Worker {
    pub(super) fn validate(&self) -> Result<()> {
        ensure!(
            self.workspace.is_absolute(),
            "worker workspace must be absolute"
        );
        ensure!(self.threads > 0, "worker threads must be positive");
        ensure!(
            self.python.is_absolute(),
            "worker Python executable must be absolute"
        );
        if let Transport::Ssh { executable, .. } = &self.transport {
            ensure!(
                safe_remote_path(&self.python)
                    && executable.as_deref().is_none_or(safe_remote_path),
                "remote program path contains unsupported shell characters"
            );
        }
        self.transport.validate(&self.workspace, Some(&self.python))
    }

    pub(super) fn kind(&self) -> &'static str {
        match &self.transport {
            Transport::Local {} => "local",
            Transport::Ssh { .. } => "ssh",
        }
    }

    pub(super) fn host_key(&self) -> String {
        match &self.transport {
            Transport::Local {} => "local".to_owned(),
            Transport::Ssh { host, .. } if is_loopback(host) => "local".to_owned(),
            Transport::Ssh {
                user, host, port, ..
            } => format!(
                "{user}@{}:{port}",
                host.parse::<std::net::IpAddr>()
                    .map(|ip| ip.to_string())
                    .unwrap_or_else(|_| host.trim_end_matches('.').to_ascii_lowercase())
            ),
        }
    }

    pub(super) async fn profile(&self) -> Result<Capacity> {
        self.validate()?;
        let profile: Profile = if let Some(mut command) = self.transport.ssh_command("hardware") {
            command.env_clear().env("PATH", "/usr/bin:/bin");
            ssh_profile(command, &worker::CancellationToken::new()).await?
        } else {
            let local = hardware::profile()?;
            Profile {
                effective_threads: local.effective_threads,
                memory_available_bytes: local.memory_available_bytes,
                memory_total_bytes: local.memory_total_bytes,
                cgroup_memory_limit_bytes: local.cgroup_memory_limit_bytes,
            }
        };
        let total = profile
            .memory_total_bytes
            .min(profile.cgroup_memory_limit_bytes.unwrap_or(u64::MAX));
        ensure!(
            profile.effective_threads > 0 && (1..=total).contains(&profile.memory_available_bytes),
            "invalid or unavailable pipeline host capacity"
        );
        Ok(Capacity {
            effective_threads: profile.effective_threads,
            memory_total_bytes: total,
            memory_available_bytes: profile.memory_available_bytes,
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Capacity {
    pub effective_threads: usize,
    pub memory_total_bytes: u64,
    pub memory_available_bytes: u64,
}

#[derive(Deserialize)]
struct Profile {
    effective_threads: usize,
    memory_total_bytes: u64,
    memory_available_bytes: u64,
    cgroup_memory_limit_bytes: Option<u64>,
}

/// Prepare an isolated local Python process with private artifact permissions.
pub(super) fn local_python(worker: &Worker, module: &str) -> Result<Command> {
    worker.validate()?;
    ensure!(worker.kind() == "local", "expected a local pipeline worker");
    ensure!(
        matches!(
            module,
            "local_ai_worker.pipeline_peer" | "local_ai_worker.pipeline_merge"
        ),
        "unsupported pipeline worker module"
    );
    let mut command = worker::python_command(
        &WorkerConfig {
            python: worker.python.clone(),
            memory_limit_bytes: None,
        },
        &worker.workspace,
        if module == "local_ai_worker.pipeline_merge" {
            1
        } else {
            worker.threads
        },
        module,
    )?;
    if module == "local_ai_worker.pipeline_peer" {
        command.env("PARACORE_PIPELINE_TERMINAL", "1");
    }
    // SAFETY: umask is async-signal-safe and only changes the child process.
    unsafe {
        command.pre_exec(|| {
            libc::umask(0o077);
            Ok(())
        });
    }
    Ok(command)
}

/// One request-response worker connection. A connection is used by one coordinator task.
pub(super) struct Peer {
    child: Child,
    input: ChildStdin,
    output: ChildStdout,
    diagnostics: AbortOnDropHandle<String>,
    deadline: Instant,
}

impl Peer {
    pub(super) async fn spawn(worker: &Worker) -> Result<Self> {
        worker.validate()?;
        let mut command = match &worker.transport {
            Transport::Local {} => local_python(worker, "local_ai_worker.pipeline_peer")?,
            Transport::Ssh { .. } => remote_command(worker)?,
        };
        let mut child = command.spawn().context("launch pipeline worker")?;
        let input = child
            .stdin
            .take()
            .context("pipeline worker stdin unavailable")?;
        let output = child
            .stdout
            .take()
            .context("pipeline worker stdout unavailable")?;
        let stderr = child
            .stderr
            .take()
            .context("pipeline worker stderr unavailable")?;
        let diagnostics = AbortOnDropHandle::new(tokio::spawn(worker::drain_diagnostics(stderr)));
        Ok(Self {
            child,
            input,
            output,
            diagnostics,
            deadline: Instant::now() + worker::WorkerTimeouts::default().total,
        })
    }

    pub(super) async fn call(
        &mut self,
        op: &str,
        args: Value,
        data: &[u8],
    ) -> Result<(Value, Vec<u8>)> {
        let limits = worker::WorkerTimeouts::default();
        let duration = match op {
            "init" => limits.startup,
            "close" => CLOSE_TIMEOUT,
            _ => limits.idle,
        };
        let deadline = self.deadline.min(Instant::now() + duration);
        let exchange = async {
            let header = request_header(op, args, data.len())?;
            self.input.write_u32(header.len() as u32).await?;
            self.input.write_all(&header).await?;
            self.input.write_all(data).await?;
            self.input.flush().await?;
            read_response(&mut self.output, op).await
        };
        let result = timeout_at(deadline, exchange)
            .await
            .context("pipeline command timed out")
            .and_then(|x| x);
        if result.is_err() {
            // A partial frame cannot be retried safely on this stream.
            let _ = timeout(CLOSE_TIMEOUT, self.child.kill()).await;
            return crate::distributed::add_diagnostics(result, &mut self.diagnostics).await;
        }
        result
    }

    pub(super) async fn close(mut self) -> Result<()> {
        self.call("close", json!({}), &[]).await?;
        drop(self.input);
        timeout(CLOSE_TIMEOUT, async {
            ensure!(
                self.output.read(&mut [0]).await? == 0,
                "trailing bytes after pipeline close"
            );
            ensure!(
                self.child.wait().await?.success(),
                "pipeline worker exited unsuccessfully"
            );
            Ok(())
        })
        .await
        .context("pipeline worker did not exit")?
    }
}

fn request_header(op: &str, mut args: Value, size: usize) -> Result<Vec<u8>> {
    let (_, expected) = OPERATIONS
        .iter()
        .find(|(name, _)| *name == op)
        .context("invalid pipeline operation")?;
    let fields = args
        .as_object_mut()
        .context("pipeline command requires an object")?;
    ensure!(
        fields.len() == expected.len() && expected.iter().all(|key| fields.contains_key(*key)),
        "unexpected pipeline command fields"
    );
    ensure!(
        size == 0
            || (matches!(op, "forward" | "backward" | "terminal")
                && size <= MAX_TENSOR
                && size.is_multiple_of(4)),
        "unexpected pipeline request payload"
    );
    fields.insert("version".into(), json!(1));
    fields.insert("op".into(), json!(op));
    fields.insert("size".into(), json!(size));
    let encoded = serde_json::to_vec(fields)?;
    ensure!(encoded.len() <= MAX_HEADER, "pipeline command too large");
    Ok(encoded)
}

async fn read_response(
    reader: &mut (impl tokio::io::AsyncRead + Unpin),
    op: &str,
) -> Result<(Value, Vec<u8>)> {
    let length = reader
        .read_u32()
        .await
        .context("read pipeline response length")? as usize;
    ensure!(
        (1..=MAX_HEADER).contains(&length),
        "invalid pipeline response header length"
    );
    let mut header = vec![0; length];
    reader
        .read_exact(&mut header)
        .await
        .context("read pipeline response header")?;
    let mut response: serde_json::Map<String, Value> =
        serde_json::from_slice(&header).context("decode pipeline response")?;
    ensure!(
        response.remove("version") == Some(json!(1)),
        "invalid pipeline protocol version"
    );
    let size = response
        .remove("size")
        .and_then(|n| n.as_u64())
        .and_then(|n| usize::try_from(n).ok())
        .context("invalid pipeline payload size")?;
    if let Some(error) = response.get("error") {
        let msg = error.as_str().context("invalid pipeline worker error")?;
        bail!(
            "pipeline worker: {}",
            msg.chars()
                .filter(|c| !c.is_control())
                .take(4096)
                .collect::<String>()
        );
    }
    let expected: &[&str] = match op {
        "init" if response.contains_key("terminal") => &[
            "checkpoints",
            "has_checkpoints",
            "torch_version",
            "terminal",
        ],
        "init" => &["checkpoints", "has_checkpoints", "torch_version"],
        "restore" | "forward" => &["examples", "tokens", "loss"],
        "terminal" => &["examples", "tokens", "loss", "squared_norm"],
        "normalize" => &["squared_norm"],
        "step" => &["rss_bytes", "cpu_seconds"],
        "export" => &["bytes", "sha256"],
        _ => &[],
    };
    ensure!(
        response.len() == expected.len() && expected.iter().all(|key| response.contains_key(*key)),
        "unexpected pipeline response fields"
    );
    let valid = match op {
        "forward" | "backward" | "terminal" => size <= MAX_TENSOR && size.is_multiple_of(4),
        "read" => (1..=EXPORT_CHUNK).contains(&size),
        _ => size == 0,
    };
    ensure!(valid, "unexpected pipeline response payload");
    let mut payload = vec![0; size];
    reader
        .read_exact(&mut payload)
        .await
        .context("read pipeline response payload")?;
    Ok((Value::Object(response), payload))
}

fn remote_command(worker: &Worker) -> Result<Command> {
    worker.validate()?;
    let mut command = worker
        .transport
        .ssh_session()
        .context("missing SSH session")?;
    let python = worker.python.display();
    let mut env = vec![
        "CUDA_VISIBLE_DEVICES=''".to_owned(),
        "TOKENIZERS_PARALLELISM=false".to_owned(),
        "PARACORE_PIPELINE_TERMINAL=1".to_owned(),
        "PATH=/usr/local/bin:/usr/bin:/bin".to_owned(),
    ];
    for variable in worker::THREAD_VARIABLES {
        env.push(format!("{variable}={}", worker.threads));
    }
    let shell = format!(
        "exec /usr/bin/env -i {} {python} -I -u -m local_ai_worker.pipeline_peer",
        env.join(" ")
    );
    // Only validated paths, fixed words and decimal thread counts reach the shell.
    // Workspace, dataset and training parameters travel in the binary protocol.
    command
        .env_clear()
        .env("PATH", "/usr/bin:/bin")
        .arg(shell)
        .stdin(Stdio::piped());
    Ok(command)
}

fn safe_remote_path(path: &Path) -> bool {
    path.is_absolute()
        && path.to_str().is_some_and(|value| {
            value.len() <= 4096
                && value
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || b"/._-".contains(&byte))
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use tempfile::tempdir;

    #[test]
    fn validates_local_worker_and_coalesces_host_budget() -> Result<()> {
        let worker: Worker = serde_json::from_value(json!({
            "kind": "local",
            "workspace": "/tmp/paracore-worker",
            "python": "/usr/bin/python3",
            "threads": 2
        }))?;
        worker.validate()?;
        assert_eq!(worker.kind(), "local");
        assert_eq!(worker.host_key(), "local");
        let mut invalid = worker.clone();
        invalid.threads = 0;
        assert!(invalid.validate().is_err());
        invalid = worker;
        invalid.workspace = "relative".into();
        assert!(invalid.validate().is_err());
        Ok(())
    }

    #[test]
    fn accepts_lightning_user_id_and_builds_pinned_non_forwarding_ssh() -> Result<()> {
        let directory = tempdir()?;
        let identity = directory.path().join("identity");
        let known_hosts = directory.path().join("known_hosts");
        std::fs::write(&identity, b"private test fixture")?;
        std::fs::write(&known_hosts, b"host key fixture")?;
        let worker: Worker = serde_json::from_value(json!({
            "kind": "ssh",
            "host": "ssh.lightning.ai",
            "port": 22,
            "user": "s_teststudio",
            "identity_file": identity,
            "known_hosts": known_hosts,
            "workspace": "/home/studio/workspace",
            "python": "/home/studio/.venv/bin/python",
            "threads": 2
        }))?;
        worker.validate()?;
        assert_eq!(worker.kind(), "ssh");
        assert_eq!(worker.host_key(), "s_teststudio@ssh.lightning.ai:22");
        let command = remote_command(&worker)?;
        let args = command
            .as_std()
            .get_args()
            .map(|arg| arg.to_string_lossy().into_owned())
            .collect::<Vec<_>>();
        assert!(args.contains(&"-T".to_owned()));
        assert!(args.iter().any(|arg| arg == "StrictHostKeyChecking=yes"));
        assert!(args.iter().any(|arg| arg == "ForwardAgent=no"));
        assert!(args.iter().any(|arg| arg == "IdentityAgent=none"));
        let remote = args.last().context("missing remote command")?;
        assert!(remote.contains("/usr/bin/env -i"));
        assert!(
            remote.contains("/home/studio/.venv/bin/python -I -u -m local_ai_worker.pipeline_peer")
        );
        assert!(!remote.contains("ssh-agent"));
        Ok(())
    }

    #[test]
    fn rejects_unsafe_paths_and_extra_worker_configuration() -> Result<()> {
        assert!(!safe_remote_path(Path::new(
            "/tmp/worker; touch /tmp/pwned"
        )));
        assert!(!safe_remote_path(Path::new("/tmp/$HOME/python")));
        assert!(!safe_remote_path(Path::new("relative/python")));
        assert!(serde_json::from_value::<Worker>(json!({
            "kind": "local", "workspace": "/tmp/worker", "python": "/usr/bin/python3", "threads": 1, "extra": true
        })).is_err());
        assert!(request_header("close", json!({"size":2}), 0).is_err());
        assert!(request_header("normalize", json!({"tokens":12}), 0).is_ok());
        Ok(())
    }
    fn frame(header: Value, data: &[u8]) -> Vec<u8> {
        let header = header.to_string();
        let len = (header.len() as u32).to_be_bytes();
        [len.as_slice(), header.as_bytes(), data].concat()
    }

    #[tokio::test]
    async fn reads_split_headers_and_tensor_payloads() -> Result<()> {
        let data = 1.25_f32.to_le_bytes();
        let raw = frame(json!({"version":1,"size":4}), &data);
        let (mut writer, mut reader) = tokio::io::duplex(1);
        let (sent, response) = tokio::join!(
            writer.write_all(&raw),
            read_response(&mut reader, "backward")
        );
        sent?;
        assert_eq!(response?, (json!({}), data.to_vec()));
        assert_eq!(
            serde_json::from_slice::<Value>(&request_header("forward", json!({}), 4)?)?,
            json!({"version":1,"size":4,"op":"forward"})
        );
        Ok(())
    }

    #[tokio::test]
    async fn rejects_invalid_sizes_fields_versions_and_partial_frames() {
        let excessive = (MAX_HEADER as u32 + 1).to_be_bytes();
        assert!(
            read_response(&mut excessive.as_slice(), "close")
                .await
                .is_err()
        );
        for (op, header) in [
            ("save", json!({"size":0,"version":2})),
            ("save", json!({"size":1,"version":1})),
            ("save", json!({"size":0,"version":1,"extra":true})),
            ("read", json!({"size":0,"version":1})),
            ("read", json!({"size":EXPORT_CHUNK+1,"version":1})),
            ("backward", json!({"size":MAX_TENSOR+4,"version":1})),
            ("backward", json!({"size":3,"version":1})),
            ("restore", json!({"size":0,"version":1})),
            (
                "init",
                json!({"size":0,"version":1,"error":"dataset mismatch"}),
            ),
        ] {
            let raw = frame(header, &[0; 4]);
            assert!(read_response(&mut raw.as_slice(), op).await.is_err());
        }
        let truncated = frame(json!({"version":1,"size":4}), &[0, 1]);
        assert!(
            read_response(&mut truncated.as_slice(), "backward")
                .await
                .is_err()
        );
        assert!(request_header("forward", json!({}), MAX_TENSOR + 4).is_err());
        assert!(request_header("save", json!({}), 4).is_err());
        assert!(request_header("unknown", json!({}), 0).is_err());
    }

    #[tokio::test]
    async fn close_requires_eof_and_a_successful_process_exit() -> Result<()> {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempdir()?;
        let worker = Worker {
            transport: Transport::Local {},
            workspace: dir.path().to_owned(),
            python: dir.path().join("test-worker"),
            threads: 1,
        };
        let permissions = std::fs::Permissions::from_mode(0o700);
        let command_bytes = 4 + request_header("close", json!({}), 0)?.len();
        for (ending, success) in [("exit 0", true), ("exit 4", false), ("printf x", false)] {
            // Consume the close command and emit exactly one acknowledgement.
            std::fs::write(
                &worker.python,
                format!(
                    r#"#!/bin/sh
head -c {command_bytes} >/dev/null
printf '\000\000\000\026{{"version":1,"size":0}}'
{ending}
"#
                ),
            )?;
            std::fs::set_permissions(&worker.python, permissions.clone())?;
            let peer = Peer::spawn(&worker).await?;
            assert_eq!(peer.close().await.is_ok(), success);
        }
        Ok(())
    }
}
