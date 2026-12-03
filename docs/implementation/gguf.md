# GGUF export and local serving

The worker maps the platform's learned-position decoder to the GPT-2 graph in llama.cpp. The exported GGUF v3 contains F32 tensors and embeds the tokenizer, including its vocabulary, merge order, and special-token IDs.

Prepare data with a vocabulary size of at least 260 to retain all 256 byte symbols and the four reserved tokens. Use the achieved vocabulary size from the dataset manifest when creating the model. Export accepts the platform's GPT-2 ByteLevel BPE settings. Merge any LoRA adapter into the base model first. A dataset can supply the tokenizer when the model artifact does not carry it.

```json
{"model":"models/trained","output":"exports/trained","format":"gguf"}
```

```bash
local-ai run --workspace "$project" --spec export.json export_model
llama-server --model "$project/exports/trained/model.gguf" --host 127.0.0.1 \
  --port 8081 --n-gpu-layers 0 --parallel 1
```

Use the native `/completion` endpoint for text generation. For parity with raw training-tokenizer text, request tokenization with `parse_special: false` and pass the resulting IDs to `/completion`. Keep the prompt and generation within the model's learned context window.

The test suite verifies serialized metadata and tensors locally. To run the llama.cpp parity tests, supply a built `llama-server` binary.

```bash
LOCAL_AI_LLAMA_SERVER=/path/to/llama-server uv run --locked pytest -q tests/test_gguf_export.py
```
