//! Admission and contiguous layer placement for CPU pipeline training.

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Partition {
    pub start: usize,
    pub end: usize,
    pub estimated_bytes: u64,
    pub parameters: u64,
}

fn integer(object: &Value, key: &str, low: u64, high: u64, default: Option<u64>) -> Result<u64> {
    let value = match object.get(key) {
        Some(field) => field.as_u64(),
        None => default,
    };
    value
        .filter(|v| (low..=high).contains(v))
        .with_context(|| format!("{key} must be an integer between {low} and {high}"))
}

fn number(object: &Value, key: &str, low: f64, high: f64) -> Result<()> {
    if let Some(value) = object.get(key) {
        ensure!(
            value.as_f64().is_some_and(|v| (low..=high).contains(&v)),
            "{key} must be a number between {low} and {high}"
        );
    }
    Ok(())
}

pub(super) fn validate_training(spec: &Value) -> Result<()> {
    for key in spec
        .as_object()
        .context("expected a pipeline training object")?
        .keys()
    {
        ensure!(
            matches!(
                key.as_str(),
                "dataset"
                    | "output"
                    | "config"
                    | "mode"
                    | "resume"
                    | "batch_size"
                    | "grad_accum"
                    | "steps"
                    | "seed"
                    | "learning_rate"
                    | "weight_decay"
                    | "warmup_steps"
                    | "activation_checkpointing"
                    | "checkpoint_every"
                    | "keep_checkpoints"
            ),
            "unknown pipeline training field {key}"
        );
    }
    for key in ["dataset", "output"] {
        let path = spec[key]
            .as_str()
            .with_context(|| format!("{key} must be a path"))?;
        ensure!(
            path.chars().count() <= 1024
                && !path.contains('\\')
                && !path.chars().any(char::is_control)
                && path.split('/').all(|part| !matches!(part, "" | "." | "..")),
            "{key} must be a project-relative path without traversal"
        );
    }
    ensure!(
        spec.get("mode").is_none_or(|mode| mode == "scratch"),
        "pipeline requires scratch training"
    );
    for key in ["activation_checkpointing", "resume"] {
        ensure!(
            spec.get(key).is_none_or(Value::is_boolean),
            "{key} must be a boolean"
        );
    }
    let steps = integer(spec, "steps", 1, 99_999_999, None)?;
    integer(spec, "warmup_steps", 0, steps, Some(0))?;
    integer(spec, "seed", 0, i64::MAX as u64, Some(0))?;
    integer(spec, "checkpoint_every", 1, 99_999_999, Some(1))?;
    integer(spec, "keep_checkpoints", 1, 1000, Some(2))?;
    number(spec, "learning_rate", 1e-10, 1.0)?;
    number(spec, "weight_decay", 0.0, 1.0)
}

// After checking ModelConfig and TrainingConfig bounds, even the largest combined
// activation product fits in u128. Narrow to u64 only after checking the budget.
struct Estimate {
    layers: usize,
    block_parameters: u128,
    input_parameters: u128,
    output_parameters: u128,
    runtime: u128,
    block_activations: u128,
    output_activations: u128,
}

impl Estimate {
    fn new(spec: &Value, capacities: &[(usize, u64)]) -> Result<Self> {
        ensure!(
            (2..=64).contains(&capacities.len()),
            "pipeline requires 2 through 64 workers"
        );
        ensure!(
            capacities.iter().all(|&(threads, _)| threads > 0),
            "pipeline worker needs at least one CPU thread"
        );
        validate_training(spec)?;
        let model = &spec["config"];
        for key in model
            .as_object()
            .context("missing pipeline model config")?
            .keys()
        {
            ensure!(
                matches!(
                    key.as_str(),
                    "vocab_size"
                        | "block_size"
                        | "d_model"
                        | "d_ff"
                        | "n_layers"
                        | "n_heads"
                        | "dropout"
                ),
                "unknown pipeline model field {key}"
            );
        }
        let vocab = u128::from(integer(model, "vocab_size", 4, 1_048_576, None)?);
        let context = u128::from(integer(model, "block_size", 1, 32768, None)?);
        let width = u128::from(integer(model, "d_model", 4, 32768, Some(128))?);
        let ff = u128::from(integer(model, "d_ff", 4, 131072, Some(512))?);
        let heads = u128::from(integer(model, "n_heads", 1, 1024, Some(4))?);
        let layers = integer(model, "n_layers", 1, 1024, Some(2))? as usize;
        number(model, "dropout", 0.0, 0.95)?;
        ensure!(
            width.is_multiple_of(heads),
            "d_model must be divisible by n_heads"
        );
        ensure!(
            layers >= capacities.len(),
            "pipeline needs at least one transformer layer per worker"
        );
        let batch = u128::from(integer(spec, "batch_size", 1, 4096, Some(1))?);
        let pending = u128::from(integer(spec, "grad_accum", 1, 4096, Some(1))?);
        let tokens = batch * context;
        let hidden = 4 * tokens * width;
        ensure!(
            hidden <= 64 << 20,
            "pipeline activation exceeds 64 MiB, reduce the batch or context"
        );

        // A complete accumulation window can be in flight. Checkpointing retains
        // each block's input and recomputes one block at a time in backward.
        let scratch = 4 * tokens * (10 * width + 3 * ff + 3 * context * heads);
        let checkpoint = spec["activation_checkpointing"].as_bool().unwrap_or(true);
        let retained = if checkpoint { hidden } else { scratch };
        // Reserve the interpreter, peer-side transfer buffers, input/output tensors
        // and graph metadata. The coordinator budgets its own relay separately.
        let runtime = (512 << 20) + 4 * hidden + pending * (2 * hidden + 16 * tokens) + scratch;
        Ok(Self {
            layers,
            block_parameters: 4 * width * width + 2 * width * ff + 9 * width + ff,
            input_parameters: (vocab + context) * width,
            output_parameters: (vocab + 2) * width,
            runtime,
            block_activations: (128 << 10) + pending * (retained + (64 << 10)),
            output_activations: 16 * tokens * vocab * pending,
        })
    }

    fn cost(&self, rank: usize, ranks: usize, count: usize) -> (u128, u128) {
        let mut parameters = self.block_parameters * count as u128;
        let mut bytes = self.runtime + self.block_activations * count as u128;
        if rank == 0 {
            parameters += self.input_parameters;
        }
        if rank + 1 == ranks {
            parameters += self.output_parameters;
            bytes += self.output_activations;
        }
        // Four FP32 tensors (weights, gradients, two Adam moments) plus
        // temporary space for updates and checkpoint loading/serialization.
        (parameters, bytes + 24 * parameters)
    }

    fn partition(
        &self,
        rank: usize,
        ranks: usize,
        start: usize,
        end: usize,
        budget: u64,
    ) -> Result<Partition> {
        ensure!(
            start < end && end <= self.layers,
            "invalid layer interval for rank {rank}"
        );
        let (parameters, bytes) = self.cost(rank, ranks, end - start);
        ensure!(
            bytes <= u128::from(budget),
            "rank {rank} needs an estimated {bytes} bytes but has a memory budget of {budget} bytes"
        );
        Ok(Partition {
            start,
            end,
            parameters: parameters.try_into()?,
            estimated_bytes: bytes.try_into()?,
        })
    }
}

/// Give every rank a layer, then minimize the next layer count per thread
/// among ranks with enough RAM. Cost is monotone and independent of the global
/// block index, so this finds a fit whenever the fixed endpoint order permits it.
pub(super) fn plan(spec: &Value, capacities: &[(usize, u64)]) -> Result<Vec<Partition>> {
    let estimate = Estimate::new(spec, capacities)?;
    let ranks = capacities.len();
    let mut counts = vec![1; ranks];
    for (rank, &(_, budget)) in capacities.iter().enumerate() {
        estimate.partition(rank, ranks, rank, rank + 1, budget)?;
    }
    for _ in ranks..estimate.layers {
        let next = (0..ranks)
            .filter(|&r| estimate.cost(r, ranks, counts[r] + 1).1 <= u128::from(capacities[r].1))
            .min_by(|&a, &b| {
                let left = (counts[a] + 1) as u128 * capacities[b].0 as u128;
                let right = (counts[b] + 1) as u128 * capacities[a].0 as u128;
                left.cmp(&right)
                    .then_with(|| capacities[b].1.cmp(&capacities[a].1))
            })
            .context("insufficient memory across pipeline workers for all transformer layers")?;
        counts[next] += 1;
    }
    let mut start = 0;
    let mut partitions = Vec::with_capacity(ranks);
    for (rank, count) in counts.into_iter().enumerate() {
        partitions.push(estimate.partition(
            rank,
            ranks,
            start,
            start + count,
            capacities[rank].1,
        )?);
        start += count;
    }
    Ok(partitions)
}

/// A resumed job keeps its original boundaries even if more RAM is now free.
pub(super) fn revalidate(
    spec: &Value,
    capacities: &[(usize, u64)],
    saved: &[Partition],
) -> Result<()> {
    let estimate = Estimate::new(spec, capacities)?;
    let ranks = capacities.len();
    ensure!(saved.len() == ranks, "saved pipeline worker count differs");
    let mut start = 0;
    for (rank, partition) in saved.iter().enumerate() {
        let expected = estimate.partition(rank, ranks, start, partition.end, capacities[rank].1)?;
        ensure!(
            *partition == expected,
            "inconsistent saved partition for rank {rank}"
        );
        start = partition.end;
    }
    ensure!(start == estimate.layers, "incomplete saved layer coverage");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const GIB: u64 = 1 << 30;

    fn workload(layers: usize) -> Value {
        json!({
            "dataset":"datasets/sample", "output":"runs/run1", "steps":10, "batch_size":2,
            "config":{"vocab_size":300,"block_size":64,"n_layers":layers,"d_model":128,"d_ff":512}
        })
    }

    #[test]
    fn balanced_by_cpu_and_each_parameter_is_counted_once() {
        let split = plan(&workload(24), &[(2, 6 * GIB), (4, 11 * GIB)]).unwrap();
        assert_eq!(split[0].start, 0);
        assert_eq!(split[0].end, 8);
        assert_eq!(split[1].start, 8);
        assert_eq!(split[1].end, 24);
        // Decoder has 198272 parameters per transformer block, token and position
        // embeddings on the first rank, and projection plus norm on the last.
        assert_eq!(split[0].parameters, 8 * 198272 + 364 * 128);
        assert_eq!(split[1].parameters, 16 * 198272 + 302 * 128);
        let many = plan(&workload(1024), &[(1, 2 * GIB); 64]).unwrap();
        assert!(many.iter().all(|p| p.end - p.start == 16));
        assert_eq!(many[7].parameters, 16 * 198272);
        revalidate(&workload(1024), &[(1, 2 * GIB); 64], &many).unwrap();
    }

    #[test]
    fn memory_overrides_cpu_weight_and_refuses_unplaceable_layers() {
        let minimum = plan(&workload(2), &[(1, GIB); 2]).unwrap();
        let one = minimum[0].estimated_bytes;
        let last = minimum[1].estimated_bytes;
        assert!(plan(&workload(2), &[(4, one - 1), (1, GIB)]).is_err());
        assert!(plan(&workload(3), &[(4, one), (1, last)]).is_err());
        let split = plan(&workload(8), &[(4, one), (1, GIB)]).unwrap();
        assert_eq!(split[0].end, 1);
        assert_eq!(split[1].end, 8);
        assert!(split[1].estimated_bytes < GIB);
        revalidate(&workload(8), &[(4, GIB), (1, GIB)], &split).unwrap();
        assert!(revalidate(&workload(8), &[(4, GIB), (1, last)], &split).is_err());
    }

    #[test]
    fn accumulation_retains_multiple_graphs_and_checkpointing_reduces_the_budget() {
        let mut spec = workload(8);
        let capacities = [(1, GIB); 2];
        spec["activation_checkpointing"] = json!(true);
        let single = plan(&spec, &capacities).unwrap();
        spec["grad_accum"] = json!(8);
        let checkpointed = plan(&spec, &capacities).unwrap();
        spec["activation_checkpointing"] = json!(false);
        let full = plan(&spec, &capacities).unwrap();
        for i in 0..2 {
            assert!(single[i].estimated_bytes < checkpointed[i].estimated_bytes);
            assert!(checkpointed[i].estimated_bytes < full[i].estimated_bytes);
        }
        assert!(revalidate(&spec, &capacities, &checkpointed).is_err());
    }

    #[test]
    fn rejects_forged_resume_metadata() {
        let spec = workload(6);
        let capacities = [(1, GIB); 3];
        let split = plan(&spec, &capacities).unwrap();
        for key in ["start", "end", "parameters", "estimated_bytes"] {
            let mut encoded = json!(split);
            encoded[1][key] = json!(u64::MAX);
            let bad: Vec<Partition> = serde_json::from_value(encoded).unwrap();
            assert!(revalidate(&spec, &capacities, &bad).is_err());
        }
        assert!(revalidate(&spec, &capacities, &split[..2]).is_err());
        assert!(revalidate(&workload(7), &capacities, &split).is_err());
    }

    #[test]
    fn rejects_unsupported_spec_and_invalid_capacities() {
        let spec = workload(4);
        for caps in [
            vec![(1, GIB)],
            vec![(1, GIB); 65],
            vec![(1, GIB); 5],
            vec![(1, GIB), (0, GIB)],
        ] {
            assert!(plan(&spec, &caps).is_err());
        }
        for (key, value) in [
            ("config", json!({"vocab_size":4,"block_size":1,"n_heads":3})),
            (
                "config",
                json!({"vocab_size":4,"block_size":1,"dropout":1.0}),
            ),
            ("dataset", json!("../escape")),
            ("output", json!("/tmp/demo")),
            ("steps", json!(1.0)),
            ("batch_size", Value::Null),
            ("grad_accum", json!(4097)),
            ("resume", json!(0)),
            ("activation_checkpointing", json!("true")),
            ("model", json!("other")),
            ("mode", json!("lora")),
            ("warmup_steps", json!(11)),
            ("seed", json!(u64::MAX)),
            ("learning_rate", json!(false)),
            ("weight_decay", json!(-1)),
            ("checkpoint_every", json!(0)),
            ("keep_checkpoints", json!(1001)),
        ] {
            let mut bad = spec.clone();
            bad[key] = value;
            assert!(plan(&bad, &[(1, GIB); 2]).is_err(), "{key}");
        }
    }

    #[test]
    fn validates_frame_limit_and_large_estimates_without_wrapping() {
        let mut spec = workload(1024);
        spec["config"] = json!({"n_layers":1024,"block_size":32768,"d_model":128,"n_heads":128,"d_ff":131072,"vocab_size":1048576});
        spec["batch_size"] = json!(5);
        assert!(
            plan(&spec, &[(1, u64::MAX); 2])
                .unwrap_err()
                .to_string()
                .contains("64 MiB")
        );
        spec["batch_size"] = json!(4);
        spec["activation_checkpointing"] = json!(false);
        spec["grad_accum"] = json!(4096);
        assert!(plan(&spec, &[(1, u64::MAX); 2]).is_ok());
        assert!(plan(&spec, &[(1, 16 * GIB); 2]).is_err());
    }
}
