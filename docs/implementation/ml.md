# CPU worker model and training

## Model factory

The v1 worker operation `create_model` takes an `output` project-relative directory, a
`config` object and an optional integer `seed` (default 0). The configuration requires
`vocab_size` and `block_size`. Its defaults are `d_model: 128`, `n_heads: 4`,
`n_layers: 2`, `d_ff: 512` and `dropout: 0.0`.

The decoder uses learned token and position embeddings, pre-normalized causal self-attention,
a GELU feed-forward network, and an untied output projection. It stores configuration in
`config.json` and parameters in `model.safetensors`. `artifact.json` lists SHA-256 checksums.
The result includes `model`, `config` and the parameter count.

## CPU training

The `train` worker operation consumes a verified prepared `dataset` and writes its
trained model under `output/model`. Paths are project-relative. An optional initialized
`model` can supply weights and configuration. Otherwise the worker initializes weights
from `seed` and optional `config`, which inherits vocabulary size and context from the
dataset.

`steps` specifies the number of optimizer updates. The defaults are `batch_size: 1`,
`grad_accum: 1`, `learning_rate: 0.0003`, `warmup_steps: 0`, `weight_decay: 0.01`,
`seed: 0` and `activation_checkpointing: false`. The worker trains with CPU AdamW,
linear warmup/decay, and gradient clipping. It masks padding and normalizes gradients
by the number of targets in the entire accumulation window. Batches stream in
deterministic stored order, with smaller batches at epoch boundaries as needed.
Admission estimates model and batched tensor memory before allocating the model.

Progress events report optimizer updates, examples, non-padding target tokens, loss,
wall and CPU times, throughput, sampled average RSS and process peak RSS. Throughput
uses optimizer-step wall time inclusive of batch reads during training. The final model
includes the exact dataset tokenizer for inference.

## Checkpoints and recovery

The training run directory owns immutable `run.json` and a `checkpoints` directory.
An exclusive process lock guards train and resume. `checkpoint_every` and
`keep_checkpoints` default to 1 and 2. Workers always checkpoint the final update.
The committed checkpoint path and duration appear in the corresponding progress event.

A checkpoint contains Safetensors for model, optimizer tensors and CPU RNG, plus JSON
for the learning-rate scheduler, optimizer groups and training counters. Each checkpoint
is bound to the run metadata and verified against SHA-256 before loading. The worker
fsyncs a staging directory and publishes it without overwriting prior checkpoints.
The recorded cursor counts packed examples, so restart seeks to the exact point in the
stream instead of replaying completed updates.

Submit the original training request with `resume: true` to recover. Dataset, model,
hyperparameters, total steps, CPU thread count and PyTorch version must match.
The worker selects the latest verified checkpoint. If a newer checkpoint is corrupt,
it reports the rejected path, quarantines it and resumes from the latest valid one.
If a run has no committed checkpoint, resume starts from the original initialization
and emits `recovery: original_initialization`, `resumed: false`, and step 0 before
replaying updates. This can happen after interruption before the first publication
or if an operator removes every checkpoint. If checkpoint files exist but all are
corrupt, recovery fails explicitly and preserves those files; it never silently
restarts from initialization.
Checkpoint recovery is deterministic for the tested CPU and software configuration.

## Fine-tuning and LoRA

Set train `mode` to `continued` to extend pretraining on new text, or `full`
to adapt the full set of model weights on a target text corpus. Both start from
the required `model` and apply the causal language-model objective to packed
targets. Use `prepare_dataset` with the base artifact's `tokenizer.json` for
new data. The worker enforces identical tokenizer file checksums when the base
model includes its tokenizer.

Set `mode: "lora"` to freeze the base parameters and train low-rank deltas on
each attention block's QKV and output projections. `lora_rank` and
`lora_alpha` default to 4 and 8. The result includes the adapter path
`output/adapter`, its original base model path and the number of trainable
parameters. The adapter stores Safetensors, its tokenizer, tensor scaling and
verified base-model file hashes.

The `merge_adapter` operation takes `model`, `adapter` and `output` and
publishes a regular model artifact using the adapter's tokenizer. The worker
verifies the base identity and adapter tensors before merging each delta as
`B @ A * alpha / rank`.

## Optional CPU tuning

For local training, pass `--optimize-cpu` to `paracore run train` or set `"optimize_cpu": true` in the training specification. The admitted thread count is an upper bound. The worker counts physical cores within its affinity mask when Linux exposes the topology. It tries larger batches made of whole microbatches, keeping examples per update and preserving the cursor at short epoch boundaries. It favors eliminating activation recomputation when the memory estimate fits within 75% of available RAM. A missing estimate of available RAM keeps the requested batch and checkpoint settings. Normal memory admission and durable checkpoint intervals still apply.

Progress and results include `cpu_plan`. The chosen settings and original request are recorded in `run.json`. Resume with the same opt-in, original request and thread limit. Recovery reuses the saved settings and checks memory again. Regrouping examples can change dropout and floating-point rounding. Use the original settings for comparisons that require the original training trajectory.

## Pretrained Qwen models

The CPU worker accepts local floating-point Hugging Face Safetensors for dense Qwen2, Qwen2.5, Qwen3 and the text decoder of Qwen3.5. Place the original `config.json` and `tokenizer.json` beside `model.safetensors` or the original `model.safetensors.index.json` and every indexed shard. Use regular files within the workspace. The loader never downloads model code or runs checkpoint scripts. The worker checks tensor names, dtypes and dimensions and binds the adapter to SHA-256 digests of the tokenizer, config, index and all weights. Obtain the files from a trusted revision and verify them independently before first use.

For Qwen3.5 the loader accepts an original `qwen3_5` checkpoint containing `text_config` and a `model.language_model.` prefix, or a standalone `qwen3_5_text` causal LM with `model.` keys. Text-only positions share all three rotary coordinates. Full attention uses partial rotary embeddings, per-head output gates and query/key normalization. Linear attention uses a causal convolution and Gated DeltaNet with 64-token chunks. Only the text decoder participates. Original vision and multi-token prediction weights remain covered by file hashes. Inputs are plain text. Chat templates, image/video processing, mixture-of-experts models and prequantized weights are outside this workflow.

### Run from a source checkout

Start with a fresh `workspace` containing the model at `models/qwen`. The following smoke test prepares 24 short synthetic documents, trains on 64 target tokens and evaluates the saved adapter against the frozen base on the same held-out examples.

```bash
uv sync --locked --python 3.12
cargo build --locked --workspace
export PARACORE_PYTHON="$PWD/.venv/bin/python"
for n in $(seq 1 24); do
  printf 'Example %s. Paracore trains language models on CPUs. A checkpoint lets the worker resume training after an interruption.\n' "$n"
done > workspace/corpus.txt

target/debug/paracore run prepare_dataset --workspace workspace --threads 2 --spec - <<'JSON'
{"sources":["corpus.txt"],"output":"datasets/trial","pretrained":"models/qwen","block_size":32,"validation_fraction":0.2}
JSON

target/debug/paracore run train --workspace workspace --threads 2 --spec - <<'JSON'
{"model":"models/qwen","dataset":"datasets/trial","output":"runs/trial","mode":"qlora","steps":2,"batch_size":1,"lora_rank":4,"lora_alpha":8,"seed":42,"learning_rate":0.0001,"checkpoint_every":1,"activation_checkpointing":false}
JSON

target/debug/paracore run infer --workspace workspace --threads 2 --spec - <<'JSON'
{"model":"models/qwen","adapter":"runs/trial/adapter","prompt":"The capital of France is","max_new_tokens":3}
JSON

target/debug/paracore run evaluate --workspace workspace --threads 2 --spec - <<'JSON'
{"model":"models/qwen","adapter":"runs/trial/adapter","dataset":"datasets/trial","baseline":"models/qwen"}
JSON
```

Matrices use symmetric INT4 groups of up to 64 values per row with FP32 scales and tiled FP32 computation. Vectors and depthwise convolution filters remain FP32. Full attention trains low-rank factors for `q_proj` and `v_proj`. Qwen3.5 linear layers train `in_proj_qkv` and `out_proj`. Only the adapter and training state are checkpointed. Keep the complete base directory for inference or resume. For recovery use the same request with `"resume":true`. To evaluate an unadapted model omit `adapter`. Native adapter merging, GGUF export and registered deployments do not accept these adapters.

Each worker loads its own frozen base. Short contexts and a batch of one help limit RAM. Enable activation checkpointing for larger contexts if needed. The optional CLI `--memory-limit-bytes` and service `--worker-memory-limit-bytes` apply to virtual address space. Allow for Python, PyTorch, packed weights and a whole mapped shard (5,329,398,688 bytes for the largest tested Qwen3.5-4B shard). A limit equal to peak resident RAM can prevent loading. The [4B trial](../../TASKS.md#qwen35-text-only-qlora-2026-12-14) used a single worker with no explicit virtual address limit.
