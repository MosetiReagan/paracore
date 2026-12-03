# Evaluation, export and inference

`evaluate` accepts a managed `model`, prepared `dataset`, optional `batch_size` (default one), and optional `max_batches` (default the entire validation split). It measures token-weighted validation cross-entropy with padding masked and reports perplexity, elapsed time, tokens per second, and peak process RSS. Models saved with tokenizers require a byte-identical tokenizer in the evaluation dataset. Equal vocabulary size alone does not establish compatible token IDs or preprocessing.

A comparative regression gate uses the same fixed validation targets and configuration for candidate and baseline:

```json
{
  "model":"runs/continued/model",
  "baseline":"models/base",
  "dataset":"datasets/evaluation-v1",
  "batch_size":4,
  "max_loss_increase":0.01
}
```

The baseline must be a managed model path, with compatible vocabulary, context and tokenizer. `max_loss_increase` is a finite, nonnegative absolute increase in mean validation cross-entropy and defaults to zero. A threshold without a baseline is rejected. The evaluator loads models sequentially to avoid reserving both simultaneously. Evaluation of base, full fine-tuned, continued-pretrained, Safetensors re-exported/reloaded and row-wise INT8-reloaded artifacts uses the same interface.

Current candidate metrics remain at the top level. The `comparison` object contains the baseline metrics and provenance, `loss_delta` (candidate minus baseline), `max_loss_increase` and `passed`. A measured regression has `comparison.passed: false`. The evaluation operation has completed successfully in that case; callers must inspect the gate decision separately from job execution status. An invalid model, tokenizer mismatch, corrupt artifact or empty validation split fails execution with an error. Both passing and failing decisions are preserved in API job results; direct CLI callers should retain the returned JSON with their release evidence.

Every evaluation returns provenance with a content identity for model configuration and validated artifact files, dataset fingerprint and manifest/file digests, tokenizer SHA-256, metric version, split, batch/window configuration, dtype, PyTorch/Python versions, architecture and numerical thread counts. A model copied to a new path retains its content identity. Model weights, dataset contents, tokenizer, batch configuration, CPU backend and software versions must remain pinned for repeatable comparisons. The evaluator uses deterministic evaluation mode without dropout or sampling. Floating-point results can vary across hardware, thread counts or backend versions; set an explicit tolerance based on measured variation. A lower training loss alone does not establish held-out model quality. This gate evaluates validation cross-entropy; domain-specific behavioral evaluation remains a separate requirement.

`export_model` accepts `model`, a new `output` directory, `format` and an optional `dataset` for its tokenizer. Use `safetensors` for a complete reloadable model, `int8` for symmetric per-row int8 weight storage with float32 row scales, or `gguf` for [llama.cpp](gguf.md). The int8 reader dequantizes weights to float32 on load. It reduces weight artifact size and has no native int8 kernel speed guarantee. GGUF export includes `model.runtime.json`, the integrity-bound policy used by the supported CPU launcher, and returns `runtime_manifest` and `cpu_runtime` fields.

`infer` accepts `model`, `prompt`, and optional `dataset`, `max_new_tokens`, `temperature`, and `seed`. It returns the generated continuation, token IDs, timing and memory telemetry. Literal reserved-token strings in prompts are treated as text, matching dataset preparation; the native worker inserts its BOS separately. Embedded tokenizer truncation or padding is rejected. The default is greedy generation. For sampling, set a positive temperature and a seed. The native worker uses a rolling model context and recomputes the forward pass each generation step. Use a registered API deployment or the GGUF CPU launcher to serve local inference.
