# Verification

The independent CLI suite creates a temporary workspace and calls the compiled Rust binary with the installed Python worker. The suite examines Parquet, manifests and Safetensors directly. It checks reproducibility, path rejection, parameter updates, retention, SIGTERM recovery, fine-tuning, evaluation, inference and export. Recovery compares the final model tensor by tensor with an uninterrupted run using the same configuration and seed. The test uses dropout, gradient accumulation, activation checkpointing and Parquet row groups that are misaligned with training batches.

```bash
uv sync --locked
cargo build --locked
uv run --locked python tests/e2e/verify_cli.py --binary target/debug/local-ai
```

Use `--through` to end the suite at a prerequisite stage. The tests generate their own corpus and discard generated artifacts after the run. Pass `--llama-completion /path/to/llama-completion` to also load the exported GGUF in llama.cpp and perform CPU text generation.

## Measurements

Build the release binary, then run the benchmark on each target host. Each command varies the number of numerical worker threads and records its own hardware profile and source revision.

```bash
cargo build --locked --release
uv run --locked python tests/e2e/benchmark_cli.py \
  --binary target/release/local-ai --revision "$(git rev-parse HEAD)" \
  --threads 1 4 --repeats 3 --with-evaluation
```

The benchmark uses the same seeded, generated corpus and workload across configurations. Operation wall times include worker startup and artifact I/O. CPU percent is relative to one logical CPU and may exceed 100 for multithreaded runs. Peak and average RSS are based on process-tree samples at 25 ms intervals. RSS can count shared pages in more than one process, and short peaks can fall between samples. Run the same workload on idle hosts for hardware comparisons and record repeated measurements with their parameters.

## Management API

Point the test at an empty, disposable PostgreSQL database. It exercises the real HTTP service and worker, including service crash recovery.

```bash
DATABASE_URL="postgresql:///local_ai_test?host=/var/run/postgresql&user=$USER" \
  uv run --locked python tests/e2e/verify_api.py --binary target/debug/local-ai --verify-tls
```

## Hosted dashboard checks

The CI browser matrix is configured to run the real dashboard workflows and all
eight native PostgreSQL timestamp cases on x86-64 and ARM64. Each suite creates
its own local PostgreSQL cluster, authenticated Rust service, CPU worker, Chromium
profile and agent-browser session. The runner removes temporary credentials and generated
datasets/models and retains assertions, screenshots, logs and source hashes.

Build the Rust binary and dashboard, install the locked worker, PostgreSQL tools,
agent-browser `0.34.0` and Playwright `1.57.0` Chromium with its system dependencies.
Run as an unprivileged user, supplying the native Chromium executable:

```bash
uv run --locked python tests/e2e/verify_hosted_dashboard.py \
  --source "$PWD" --binary target/debug/local-ai --python .venv/bin/python \
  --postgres-bin "$(pg_config --bindir)" --browser /path/to/chromium \
  --output /tmp/local-ai-browser-evidence
```

Use an empty output directory for each execution. Chromium runs headless by
default; pass `--headed` on a configured desktop to watch the same checks.
Sandboxing remains enabled unless `--browser-no-sandbox` is explicitly supplied.
Local execution and valid CI definitions do not establish native ARM or hosted
success; the release report records the actual executed scope.
