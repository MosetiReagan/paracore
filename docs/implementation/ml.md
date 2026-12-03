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
