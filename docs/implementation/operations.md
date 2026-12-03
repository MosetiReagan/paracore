# Evaluation, export and inference

`evaluate` accepts a managed `model`, prepared `dataset`, optional `batch_size`, and optional `max_batches`. It measures token-weighted validation cross-entropy with padding masked and reports perplexity, elapsed time, tokens per second, and peak process RSS. Models saved with tokenizers require an identical tokenizer in the evaluation dataset.

`export_model` accepts `model`, a new `output` directory, `format` and an optional `dataset` for its tokenizer. Use `safetensors` for a complete reloadable model, `int8` for symmetric per-row int8 weight storage with float32 row scales, or `gguf` for [llama.cpp](gguf.md). The int8 reader dequantizes weights to float32 on load. It reduces weight artifact size and has no native int8 kernel speed guarantee.

`infer` accepts `model`, `prompt`, and optional `dataset`, `max_new_tokens`, `temperature`, and `seed`. It returns the generated continuation, token IDs, timing and memory telemetry. The default is greedy generation. For sampling, set a positive temperature and a seed. The native worker uses a rolling model context and recomputes the forward pass each generation step. Use a registered API deployment or a compatible llama.cpp server to serve local inference.
