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
