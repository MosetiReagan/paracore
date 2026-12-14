//! Memory-aware, checkpointed model partitioning across authenticated SSH workers.
mod export;
mod job;
mod plan;
mod schedule;
mod transport;

use anyhow::{Context, Result, bail, ensure};
use futures_util::future::try_join_all;
use serde::Deserialize;
use serde_json::{Value, json};
use std::path::Path;
use tokio::{select, time::Instant};
use tokio_util::sync::CancellationToken;
use transport::Peer;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Inventory {
    checkpoints: Vec<usize>,
    has_checkpoints: bool,
    torch_version: String,
    #[serde(default)]
    terminal: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Step {
    rss_bytes: u64,
    cpu_seconds: f64,
}

async fn call(
    peer: &mut Peer,
    op: &str,
    args: Value,
    data: &[u8],
    cancel: &CancellationToken,
) -> Result<(Value, Vec<u8>)> {
    select! {
        _ = cancel.cancelled() => bail!("pipeline training cancelled"),
        result = peer.call(op, args, data) => result,
    }
}

pub async fn run(path: &Path, training: bool, cancel: CancellationToken) -> Result<Value> {
    let mut job = select! {
        _ = cancel.cancelled() => bail!("pipeline planning cancelled"),
        result = job::Job::prepare(path, training) => result?,
    };
    job.report(if training { "running" } else { "planned" })?;
    if !training {
        return Ok(serde_json::to_value(&job.snapshot)?);
    }

    match train(&mut job, &cancel).await {
        Ok(model) => {
            job.report("completed")?;
            let mut result = serde_json::to_value(&job.snapshot)?;
            result["model"] = json!(model);
            Ok(result)
        }
        Err(error) => {
            let status = job.report("failed");
            if let Err(status_error) = status {
                return Err(error.context(format!(
                    "also failed to publish failed status: {status_error}"
                )));
            }
            Err(error)
        }
    }
}

async fn initialize(
    job: &job::Job,
    rank: usize,
    cancel: &CancellationToken,
) -> Result<(Peer, Inventory)> {
    let world = job.config.workers.len();
    let worker = &job.config.workers[rank];
    ensure!(!cancel.is_cancelled(), "pipeline training cancelled");
    let mut peer = select! {
        _ = cancel.cancelled() => bail!("pipeline training cancelled"),
        result = Peer::spawn(worker) => result.with_context(|| format!("start pipeline rank {rank}"))?,
    };
    let partition = &job.partitions[rank];
    let request = json!({
        "workspace": worker.workspace,
        "threads": worker.threads,
        "spec": job.config.spec,
        "rank": rank,
        "world_size": world,
        "start": partition.start,
        "end": partition.end,
        "fingerprint": job.fingerprint,
        "estimated_bytes": partition.estimated_bytes,
        "dataset_sha256": job.digest,
    });
    let (metadata, payload) = call(&mut peer, "init", request, &[], cancel)
        .await
        .with_context(|| format!("initialize pipeline rank {rank}"))?;
    ensure!(payload.is_empty(), "unexpected pipeline inventory payload");
    let inventory: Inventory = serde_json::from_value(metadata)
        .with_context(|| format!("invalid inventory from pipeline rank {rank}"))?;
    ensure!(
        !inventory.torch_version.is_empty(),
        "rank {rank} reported an empty PyTorch version"
    );
    ensure!(
        inventory
            .checkpoints
            .iter()
            .all(|&step| step <= job.snapshot.steps),
        "pipeline rank {rank} has a checkpoint beyond the configured training length"
    );
    Ok((peer, inventory))
}

async fn train(job: &mut job::Job, cancel: &CancellationToken) -> Result<String> {
    let world = job.config.workers.len();
    let resume = job.config.spec["resume"] == true;
    // Each worker owns a different stage. Start Python and validate inventories in
    // parallel, preserving rank order and waiting for all peers before restore.
    let mut sample_time = vec![Instant::now(); world];
    let (mut peers, inventories): (Vec<_>, Vec<_>) =
        try_join_all((0..world).map(|rank| initialize(job, rank, cancel)))
            .await?
            .into_iter()
            .unzip();
    ensure!(
        inventories
            .iter()
            .all(|item| item.torch_version == inventories[0].torch_version),
        "pipeline workers use different PyTorch versions"
    );

    if !resume {
        ensure!(
            inventories
                .iter()
                .all(|inventory| !inventory.has_checkpoints && inventory.checkpoints.is_empty()),
            "pipeline checkpoints already exist, set resume to true"
        );
    }
    let step = if resume {
        let mut common = inventories[0]
            .checkpoints
            .iter()
            .copied()
            .collect::<std::collections::BTreeSet<_>>();
        for inventory in &inventories[1..] {
            let checkpoints = inventory
                .checkpoints
                .iter()
                .copied()
                .collect::<std::collections::BTreeSet<_>>();
            common.retain(|candidate| checkpoints.contains(candidate));
        }
        let restored = common.last().copied();
        // Only a first, partially written checkpoint may safely replay from zero.
        let first = job.config.spec["checkpoint_every"]
            .as_u64()
            .unwrap_or(1)
            .min(job.snapshot.steps as u64) as usize;
        ensure!(
            restored.is_some()
                || (job.checkpoint == 0
                    && inventories.iter().any(|i| !i.has_checkpoints)
                    && inventories
                        .iter()
                        .all(|i| i.checkpoints.iter().all(|&s| s == first))),
            "no common pipeline checkpoint, preserving all remaining shards"
        );
        restored.unwrap_or(0)
    } else {
        0
    };

    let mut restored = None;
    for (rank, peer) in peers.iter_mut().enumerate() {
        let (metadata, payload) = call(peer, "restore", json!({"step":step}), &[], cancel)
            .await
            .with_context(|| format!("restore pipeline rank {rank} at step {step}"))?;
        ensure!(
            payload.is_empty(),
            "unexpected restore payload from rank {rank}"
        );
        #[derive(Deserialize, PartialEq)]
        #[serde(deny_unknown_fields)]
        struct State {
            examples: u64,
            tokens: u64,
            loss: f64,
        }
        let state: State =
            serde_json::from_value(metadata).context("invalid restored pipeline state")?;
        ensure!(
            state.loss.is_finite(),
            "pipeline rank {rank} restored a non-finite loss"
        );
        if let Some(expected) = &restored {
            let expected: &State = expected;
            ensure!(
                state.examples == expected.examples
                    && state.tokens == expected.tokens
                    && state.loss.to_bits() == expected.loss.to_bits(),
                "pipeline ranks restored different training state"
            );
        } else {
            restored = Some(state);
        }
    }
    job.snapshot.step = step;
    if step > 0 {
        job.snapshot.loss = restored.as_ref().map(|state| state.loss);
    }
    let restored = restored.context("no pipeline workers restored")?;
    let mut examples_seen = restored.examples;
    let mut tokens_seen = restored.tokens;
    let mut last_cpu = vec![0.0_f64; world];
    let output = job.config.spec["output"]
        .as_str()
        .context("missing output")?
        .to_owned();
    let checkpoint_every = job.config.spec["checkpoint_every"].as_u64().unwrap_or(1) as usize;
    let steps = job.snapshot.steps;

    for current in step + 1..=steps {
        ensure!(!cancel.is_cancelled(), "pipeline training cancelled");
        let (batch, terminal_norm) = if world == 2 && inventories[1].terminal {
            let (batch, norm) = schedule::paired_window(job, &mut peers, cancel)
                .await
                .with_context(|| format!("paired pipeline update {current}"))?;
            (batch, Some(norm))
        } else {
            let batch = schedule::window(job, &mut peers, cancel)
                .await
                .with_context(|| format!("pipeline update {current}"))?;
            (batch, None)
        };
        let mut squared = 0.0_f64;
        let remaining = world - usize::from(terminal_norm.is_some());
        for (rank, peer) in peers[..remaining].iter_mut().enumerate() {
            let (meta, payload) = call(
                peer,
                "normalize",
                json!({"tokens":batch.tokens}),
                &[],
                cancel,
            )
            .await
            .with_context(|| format!("normalize pipeline rank {rank}"))?;
            ensure!(payload.is_empty(), "unexpected normalization payload");
            #[derive(Deserialize)]
            #[serde(deny_unknown_fields)]
            struct Norm {
                squared_norm: f64,
            }
            let norm: Norm = serde_json::from_value(meta)?;
            ensure!(
                norm.squared_norm.is_finite() && norm.squared_norm >= 0.0,
                "invalid gradient norm from rank {rank}"
            );
            squared += norm.squared_norm;
        }
        squared += terminal_norm.unwrap_or_default();
        ensure!(squared.is_finite(), "non-finite global gradient norm");
        let clip = (1.0 / (squared.sqrt() + 1e-6)).min(1.0);
        examples_seen = examples_seen
            .checked_add(batch.examples)
            .context("example count overflow")?;
        tokens_seen = tokens_seen
            .checked_add(batch.tokens)
            .context("token count overflow")?;
        let mean_loss = batch.loss / batch.tokens as f64;
        ensure!(mean_loss.is_finite(), "non-finite pipeline loss");
        for (rank, peer) in peers.iter_mut().enumerate() {
            let (meta, payload) = call(
                peer,
                "step",
                json!({
                    "step":current,"examples":examples_seen,"tokens":tokens_seen,
                    "loss":mean_loss,"clip":clip,
                }),
                &[],
                cancel,
            )
            .await
            .with_context(|| format!("optimizer step pipeline rank {rank}"))?;
            ensure!(payload.is_empty(), "unexpected optimizer response payload");
            let result: Step =
                serde_json::from_value(meta).context("invalid optimizer telemetry")?;
            ensure!(
                result.rss_bytes > 0
                    && result.cpu_seconds.is_finite()
                    && result.cpu_seconds >= last_cpu[rank],
                "invalid optimizer telemetry from rank {rank}"
            );
            job.snapshot.workers[rank].rss_bytes = Some(result.rss_bytes);
            job.snapshot.workers[rank].cpu_percent = Some(
                (result.cpu_seconds - last_cpu[rank]) * 100.0
                    / sample_time[rank].elapsed().as_secs_f64().max(0.001),
            );
            sample_time[rank] = Instant::now();
            last_cpu[rank] = result.cpu_seconds;
        }
        job.snapshot.step = current;
        job.snapshot.loss = Some(mean_loss);
        let mut progress = json!({"step":current, "loss":mean_loss, "examples":examples_seen, "tokens":tokens_seen});
        if current % checkpoint_every == 0 || current == steps {
            for (rank, peer) in peers.iter_mut().enumerate() {
                let (meta, payload) = call(peer, "save", json!({}), &[], cancel)
                    .await
                    .with_context(|| format!("save pipeline checkpoint on rank {rank}"))?;
                ensure!(
                    meta == json!({}) && payload.is_empty(),
                    "unexpected checkpoint save response"
                );
            }
            job.record_save(current)?;
            for (rank, peer) in peers.iter_mut().enumerate() {
                let (meta, payload) = call(peer, "commit", json!({"step":current}), &[], cancel)
                    .await
                    .with_context(|| format!("commit pipeline checkpoint on rank {rank}"))?;
                ensure!(
                    meta == json!({}) && payload.is_empty(),
                    "unexpected checkpoint commit response"
                );
            }
            progress["checkpoint"] =
                json!(format!("{output}/stage-0/checkpoints/step-{current:08}"));
        }
        job.report("running")?;
        eprintln!(
            "{}",
            json!({"version":crate::worker::VERSION,"type":"progress","data":progress})
        );
    }

    let model_path = select! {
        _ = cancel.cancelled() => bail!("pipeline training cancelled"),
        result=export::assemble(&mut peers,&job.config.workers[0],&job.config.spec,&job.digest,&job.partitions)=>result.context("assemble pipeline model")?,
    };
    for (rank, peer) in peers.drain(..).enumerate() {
        select! {
            _ = cancel.cancelled() => bail!("pipeline training cancelled"),
            result=peer.close()=>result.with_context(||format!("close pipeline rank {rank}"))?,
        }
    }
    Ok(model_path)
}
