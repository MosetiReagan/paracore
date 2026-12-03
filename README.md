# Local AI

Local AI builds, trains, fine-tunes, evaluates and serves language models on Linux CPUs. The Rust CLI and authenticated API supervise isolated PyTorch CPU workers. PostgreSQL stores the management registry. Datasets, checkpoints and model weights stay in the project workspace.

## Install

Follow the [Linux installation guide](docs/deployment/README.md) to install from a source package or Git checkout. It covers diagnostics, rollback, uninstallation and the dashboard. These commands build the repository for development.

```bash
uv sync --locked
cargo build --locked
(cd dashboard && npm ci && npm run build)
target/debug/local-ai hardware
```

## Train a local model

Run these commands from a checkout with the development dependencies installed.

```bash
export LOCAL_AI_PYTHON="$PWD/.venv/bin/python"
export PATH="$PWD/target/debug:$PATH"
mkdir -p workspace
for n in $(seq 1 30); do
    printf 'Document %s. Train a domain language model with repeatable CPU workloads.\n' "$n"
done > workspace/corpus.txt

local-ai run prepare_dataset --workspace workspace --spec - <<'JSON'
{"sources":["corpus.txt"],"output":"datasets/demo","vocab_size":300,"block_size":16,"validation_fraction":0.2}
JSON

local-ai run train --workspace workspace --spec - <<'JSON'
{"dataset":"datasets/demo","output":"runs/demo","steps":10,"batch_size":2,"checkpoint_every":2}
JSON

local-ai run evaluate --workspace workspace --spec - <<'JSON'
{"dataset":"datasets/demo","model":"runs/demo/model"}
JSON

local-ai run infer --workspace workspace --spec - <<'JSON'
{"model":"runs/demo/model","prompt":"Document","max_new_tokens":8}
JSON
```

For checkpoint recovery, resubmit the training specification with `"resume": true` and the original run output path. The example uses a synthetic corpus to exercise the workflow. It provides no evidence of language quality.

See the [architecture](ARCHITECTURE.md), [HTTP API](docs/architecture/http-api.md), [verification guide](docs/testing/README.md), and [roadmap](ROADMAP.md) for demonstrated capabilities and remaining release gates.

Local AI is available under the [Apache License 2.0](LICENSE).
