# GGUF export and local serving

The worker maps the platform's learned-position decoder to the GPT-2 graph in llama.cpp. GGUF v3 contains the original model dimensions and F32 tensors, with the tokenizer vocabulary, merge order and reserved-token IDs. Export does not pad attention heads or change model architecture.

Prepare data with a vocabulary size of at least 260 to retain all 256 byte symbols and the four reserved tokens. Use the achieved vocabulary size from the dataset manifest when creating the model. Export accepts the platform's GPT-2 ByteLevel BPE settings. Merge a LoRA adapter into the base model first. A dataset can supply the tokenizer when the model artifact does not carry it.

```json
{"model":"models/trained","output":"exports/trained","format":"gguf"}
```

The supported default CPU workflow uses the installed preflight launcher:

```bash
local-ai run --workspace "$project" --spec export.json export_model
python -m local_ai_worker.gguf_runtime \
  --model "$project/exports/trained/model.gguf" \
  --server /path/to/llama-server --port 8081 --threads 1
```

Run the Python command with the installed worker's interpreter or `uv run --locked python` from the source tree. `llama-server` can be on `PATH`, in which case omit `--server`. The launcher verifies the GGUF digest against `model.runtime.json` and checks that its metadata matches the recorded architecture, dimensions and learned context. Copy both files when transferring an export. Legacy exports require re-export to obtain the integrity-bound runtime manifest. The launcher binds to loopback and uses one CPU slot, F32 K/V caches and the learned context size. It explicitly selects the pinned server's same-origin HTTP policy (`--cors-origins localhost`), which rejects untrusted request origins, cross-site fetch metadata and hostile Host headers. This also blocks simple cross-origin POST requests that do not require browser preflight. The separately launched llama-server endpoint does not inherit the Rust API bearer authentication; Origin-less local clients must be trusted. Place remote serving behind an authenticated TLS proxy.

The compatibility target is CPU llama.cpp commit `f727eab9afb29fbf6a8a0f1aed30c369a1949bbc`. Its automatic flash-attention graph construction asserts on GPT-2 FP32 Q row strides that are not divisible by 16, before backend fallback can occur. This is a graph-stride requirement: changing GGUF tensor file alignment does not fix it. A head dimension of six has a 24-byte Q row stride.

The launcher's default `--flash-attention auto` selects unfused attention (`off`) for an unaligned head dimension and reports the decision before launching. An explicit unsupported `--flash-attention on` is rejected before starting llama.cpp, with the dimensions and required alignment. Aligned shapes pass through `auto`, `on` or `off` as requested. The exported artifact result and sidecar record the CPU policy. Directly launching the pinned external binary with its raw default remains unsafe for unaligned shapes; use the launcher or explicitly supply `--flash-attn off`, F32 caches, the learned `--ctx-size`, loopback binding and `--cors-origins localhost`.

| Verified model shape | Head dimension | Launcher default | Explicit on | Explicit off |
| --- | ---: | --- | --- | --- |
| width 24, four heads, one or two layers | 6 | Generates; selects off | Rejected before process start | Generates |
| width 48, four heads, two layers | 12 | Generates with auto | Generates | Generates |

Real-server tests compare token IDs, greedy output and every next-token log probability against the original PyTorch model on ASCII, Unicode and literal reserved-token text. The absolute probability-log tolerance is `2e-4`, with F32 K/V caches. These measurements certify the listed shapes and pinned CPU runtime; they do not establish parity for arbitrary external runtime revisions or quantized kernels.

Use the native `/completion` endpoint for text generation. For parity with raw training-tokenizer text, request tokenization with `parse_special: false` and pass the resulting IDs to `/completion`. Keep the prompt plus requested generation within the learned context window; llama.cpp may round its internal cache allocation above that window. The launcher selects a safe attention implementation, and does not extend learned positional embeddings.

```bash
LOCAL_AI_LLAMA_SERVER=/path/to/llama-server uv run --locked pytest -q tests/test_gguf_export.py
```
