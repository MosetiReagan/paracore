//! Fill and drain one accumulation window in each direction. The peer queues
//! graphs FIFO so each gradient follows the same microbatch as its activation.
use super::{Peer, call, job::Job};
use anyhow::{Context, Result, ensure};
use futures_util::future::try_join_all;
use serde::Deserialize;
use serde_json::json;
use tokio_util::sync::CancellationToken;

#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub(super) struct Batch {
    pub examples: u64,
    pub tokens: u64,
    pub loss: f64,
}

pub(super) async fn window(
    job: &Job,
    peers: &mut [Peer],
    cancel: &CancellationToken,
) -> Result<Batch> {
    let spec = &job.config.spec;
    let width = spec["config"]["d_model"].as_u64().unwrap_or(128);
    let batch_size = spec["batch_size"].as_u64().unwrap_or(1);
    let batches = spec["grad_accum"].as_u64().unwrap_or(1) as usize;
    let ranks = peers.len();
    let mut counts = vec![(0, 0); batches];
    let mut total = Batch::default();
    let mut buffers = vec![Vec::new(); ranks];
    for backward in [false, true] {
        let op = if backward { "backward" } else { "forward" };
        for tick in 0..batches + ranks - 1 {
            // Different stages work on different microbatches during this tick.
            let calls = peers.iter_mut().enumerate().filter_map(|(rank, peer)| {
                let stage = if backward { ranks - 1 - rank } else { rank };
                let batch = tick.checked_sub(stage).filter(|&b| b < batches)?;
                let input = std::mem::take(&mut buffers[stage]);
                Some(async move {
                    let (meta, data) = call(peer, op, json!({}), &input, cancel)
                        .await
                        .with_context(|| format!("{op} on rank {rank} for microbatch {batch}"))?;
                    Ok::<_, anyhow::Error>((stage, batch, meta, data))
                })
            });
            for (stage, batch, meta, data) in try_join_all(calls).await? {
                if backward {
                    ensure!(meta == json!({}), "unexpected backward metadata");
                } else {
                    let result: Batch =
                        serde_json::from_value(meta).context("invalid pipeline counters")?;
                    ensure!(
                        (1..=batch_size).contains(&result.examples)
                            && result.tokens <= result.examples * job.block_size as u64
                            && result.loss.is_finite()
                            && result.loss >= 0.0,
                        "invalid microbatch counters"
                    );
                    if stage == 0 {
                        counts[batch] = (result.examples, result.tokens);
                        total.examples += result.examples;
                        total.tokens += result.tokens;
                    } else {
                        ensure!(
                            counts[batch] == (result.examples, result.tokens),
                            "pipeline ranks read different batches"
                        );
                    }
                    if stage + 1 == ranks {
                        total.loss += result.loss;
                    }
                }
                if stage + 1 == ranks {
                    ensure!(data.is_empty(), "unexpected terminal {op} payload");
                } else {
                    // The dataset stores block_size + 1 tokens per row. Shifting
                    // the labels by one gives block_size hidden vectors per row.
                    let bytes = counts[batch].0 * job.block_size as u64 * width * 4;
                    ensure!(data.len() as u64 == bytes, "invalid {op} tensor size");
                    buffers[stage + 1] = data;
                }
            }
        }
    }
    ensure!(
        total.tokens > 0 && total.loss.is_finite(),
        "pipeline update has no valid targets or non-finite loss"
    );
    Ok(total)
}

async fn consume_gradient(
    first: &mut Peer,
    gradient: &[u8],
    cancel: &CancellationToken,
) -> Result<()> {
    let (meta, payload) = call(first, "backward", json!({}), gradient, cancel).await?;
    ensure!(
        meta == json!({}) && payload.is_empty(),
        "invalid first-stage backward response"
    );
    Ok(())
}

/// Send one activation per microbatch and receive the gradient and counters
/// together. While the terminal stage works, the first stage consumes the
/// previous gradient and prepares the next activation. Only one gradient and
/// one activation need to wait at the coordinator, regardless of accumulation.
pub(super) async fn paired_window(
    job: &Job,
    peers: &mut [Peer],
    cancel: &CancellationToken,
) -> Result<(Batch, f64)> {
    let [first, last] = peers else {
        anyhow::bail!("expected exactly two pipeline peers");
    };
    let spec = &job.config.spec;
    let width = spec["config"]["d_model"].as_u64().unwrap_or(128);
    let batch_size = spec["batch_size"].as_u64().unwrap_or(1);
    let batches = spec["grad_accum"].as_u64().unwrap_or(1);
    let mut total = Batch::default();
    let mut previous = Vec::new();
    let mut current = call(first, "forward", json!({}), &[], cancel).await?;
    for index in 0..batches {
        let (meta, activation) = current;
        let counts: Batch = serde_json::from_value(meta)?;
        ensure!(
            (1..=batch_size).contains(&counts.examples)
                && counts.tokens <= counts.examples * job.block_size as u64
                && counts.loss == 0.0,
            "invalid first-stage counters"
        );
        let bytes = counts.examples * job.block_size as u64 * width * 4;
        ensure!(activation.len() as u64 == bytes, "invalid activation size");
        let local = async {
            if index != 0 {
                consume_gradient(first, &previous, cancel).await?;
            }
            if index + 1 < batches {
                return call(first, "forward", json!({}), &[], cancel)
                    .await
                    .map(Some);
            }
            Ok(None)
        };
        let remote = call(last, "terminal", json!({}), &activation, cancel);
        let (next, (mut stats, gradient)) = tokio::try_join!(local, remote)
            .with_context(|| format!("terminal exchange for microbatch {index}"))?;
        ensure!(
            gradient.len() == activation.len(),
            "invalid terminal gradient size"
        );
        let norm = stats
            .as_object_mut()
            .and_then(|s| s.remove("squared_norm"))
            .context("missing terminal norm field")?;
        let result: Batch = serde_json::from_value(stats)?;
        ensure!(
            counts.examples == result.examples
                && counts.tokens == result.tokens
                && result.loss.is_finite()
                && result.loss >= 0.0,
            "invalid or mismatched terminal counters"
        );
        total.examples += counts.examples;
        total.tokens += counts.tokens;
        total.loss += result.loss;
        if let Some(next) = next {
            ensure!(norm.is_null(), "premature terminal normalization");
            current = next;
            previous = gradient;
        } else {
            let squared = norm.as_f64().context("missing terminal gradient norm")?;
            ensure!(
                squared.is_finite() && squared >= 0.0,
                "invalid terminal gradient norm"
            );
            ensure!(
                total.tokens > 0 && total.loss.is_finite(),
                "invalid pipeline totals"
            );
            consume_gradient(first, &gradient, cancel).await?;
            return Ok((total, squared));
        }
    }
    anyhow::bail!("empty accumulation window")
}
