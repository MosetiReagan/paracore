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
