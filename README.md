# Paracore

Paracore is a CPU-first language-model development platform for Linux. It brings dataset preparation, model training and fine-tuning, evaluation, export, and local inference together behind a Rust command-line tool and an optional authenticated API with a web dashboard.

Paracore is designed for a **single trusted operator**. It runs numerical work on CPUs through supervised Python workers, stores management state in PostgreSQL when the API is used, and keeps datasets, models, and checkpoints in project workspaces on disk. It does not require a hosted control plane.

## What you can do

| Workflow | What it includes |
| --- | --- |
| Prepare data | Ingest UTF-8 TXT, CSV, JSONL, or Parquet; train or reuse a tokenizer; make deterministic train/validation splits; write integrity-checked Parquet datasets with provenance; verify a prepared dataset. |
| Train and recover | Train a small decoder from scratch, continue training, fine-tune all weights, or train LoRA adapters. Save durable checkpoints and resume a compatible interrupted run. |
| Fine-tune supported Qwen models | Use local floating-point Safetensors checkpoints for dense Qwen2, Qwen2.5, Qwen3, and the text decoder in Qwen3.5. CPU QLoRA loads the base weights in INT4 and trains adapters. See [pretrained model details](docs/implementation/ml.md#pretrained-qwen-models) for supported checkpoint layouts and limits. |
| Evaluate and compare | Measure held-out token-weighted cross-entropy and perplexity. Optionally compare a candidate against a baseline on the same validation targets and record a threshold decision. |
| Export and infer | Export Safetensors, row-wise INT8 storage, or GGUF; run native CPU inference or use the supported llama.cpp launcher. INT8 reduces stored weight size; weights are dequantized to FP32 when loaded, so it does not promise faster inference. |
| Use the API and dashboard | Upload data, submit and monitor jobs, manage deployments, and queue inference through the authenticated Rust API and its React dashboard. |
| Train across workers | Use CPU DDP with Gloo, or use the separate partitioned pipeline to split a new model's layers across local or SSH workers. DDP replicates the model and optimizer on each rank; it does not combine worker memory. |

Training loss and small synthetic workflows help check that the software runs; they do not establish the language quality of a model.

## Product goal and current scope

Paracore's long-term goal is to make model training more accessible by using Linux CPU computers that organizations already own. The current product supplies an end-to-end CPU language-model workflow: data preparation, training, recovery, evaluation, export, local inference, and operations. It is a practical base for small internal models and experiments; the verified workflows do not establish the training capacity or language quality of a production-scale foundation model such as a future Hillgan/KaziAI model.

| Objective | Current implementation | Verified boundary |
| --- | --- | --- |
| CPU-native training | Rust supervises isolated Python workers using CPU-only PyTorch. The native decoder can be trained from scratch, continued, or fully fine-tuned. | GPU execution is not supported. Model size and duration depend on each host's CPU, memory, and storage. |
| Distributed training | PyTorch DDP synchronizes CPU ranks through Gloo. The separate partitioned pipeline divides a newly initialized model into layer stages over local or SSH workers. | DDP keeps a complete model and optimizer copy on every rank; it does not pool RAM. The pipeline has different placement and checkpoint requirements. |
| Background use of office computers | Per-job thread counts, cgroup-aware capacity discovery, API CPU budgets, and memory admission limit resource use. | There is no user-activity or idle-CPU detection, automatic pause/yield policy, or dedicated low-priority training mode. A thread limit is a cap, not a promise that only otherwise-idle CPU time will be consumed. |
| Fine-tuning | Continued pretraining, full-weight fine-tuning, LoRA, and a documented CPU QLoRA path for supported dense Qwen checkpoints. | QLoRA support has checkpoint, context, and adapter-use limits; see the [CPU worker guide](docs/implementation/ml.md#pretrained-qwen-models). |
| Resource management | Runtime admission accounts for visible CPU affinity/quota and memory headroom. API jobs share configured CPU, worker, and memory budgets. | --memory-limit-bytes and --worker-memory-limit-bytes constrain virtual address space; use a service cgroup for strict aggregate resident-memory enforcement. |
| Unified management | The CLI runs local jobs and launches distributed DDP or partitioned-pipeline jobs. The authenticated Rust API and React dashboard manage projects, local jobs, deployments, and inference. | Distributed DDP and pipeline execution are CLI-led. The dashboard can display a pipeline status snapshot, but the API does not yet register and schedule a remote worker fleet as managed jobs. |

### Architecture

| Component | Implementation |
| --- | --- |
| Runtime, CLI, API, and orchestration | Rust |
| Numerical training and data operations | Isolated Python worker with CPU-only PyTorch |
| Data-parallel synchronization | Gloo through PyTorch DDP |
| Operating system and target architectures | Linux; x86-64 and ARM64, with verification tied to the revisions and environments in the [roadmap](ROADMAP.md) |
| Web dashboard | React and TypeScript, served through the Rust API |
| Model artifacts | Safetensors, row-wise INT8 storage, and GGUF |

### The 20-computer office scenario

A 20-computer office cluster is a deployment goal, not a tested scale claim. Each host needs a matching Paracore installation, compatible prepared-data and model artifacts, and enough local resources for its assigned work. Use DDP only when each participating machine can hold a full model, its optimizer state, and training activations. Use the partitioned pipeline when dividing a newly initialized model into layer ranges is a better fit; each stage must still fit its assigned layers, and the coordinator must have room to assemble the final model.

Keep Gloo peer traffic on a trusted private network, pin SSH host keys for remote rank control, and set per-host thread and memory budgets from the capacity actually available to the Paracore process. The [distributed deployment guide](docs/deployment/distributed.md) has a two-worker inventory and recovery procedure. Current multi-host evidence covers two VMs; no 20-host throughput, reliability, or cost result is claimed. Distributed training is not guaranteed to be faster: the recorded two-VM comparison measured 0.367x the single-rank training throughput in that workload. Later DDP reducer measurements compare implementations at the same two-rank allocation and do not establish scaling beyond a single worker. See [distributed benchmark results](docs/benchmarking/two-vm-gloo.md) and [DDP reducer measurements](docs/benchmarking/ddp-cpu-2026-12-05.md).

## How it is put together

- **Rust runtime and CLI** profile Linux CPU and memory limits, admit worker resources, supervise worker processes, manage job state, and provide the authenticated HTTP API.
- **Python worker** runs the versioned, allowlisted data and machine-learning operations with locked CPU-only PyTorch and tokenizer/data dependencies.
- **PostgreSQL** stores API projects, jobs, events, deployments, and audit records. It is optional for direct CLI workflows.
- **Project workspace** holds uploaded sources, prepared datasets, models, exports, and checkpoints. PostgreSQL and project files should be backed up together.
- **React dashboard** uses the Rust HTTP API; it does not access the database or worker directly.

See [Architecture](ARCHITECTURE.md) and the [HTTP API contract](docs/architecture/http-api.md) for the component boundaries and API routes.

## Choose a way to run it

| Mode | Use it when | Needs |
| --- | --- | --- |
| Local CLI | You want to prepare data, train, evaluate, export, or infer in one local project workspace. | Linux, the installed CLI and Python worker. PostgreSQL and the dashboard are optional. |
| API and dashboard | You want persistent job history, uploads, deployments, browser workflows, or API clients. | PostgreSQL, a private bearer-token file, and a workspace. The service listens on loopback by default. |
| Distributed DDP | You want data-parallel CPU training across workers. | Matching Paracore and dataset versions, worker capacity for a full model copy on every rank, and a trusted private Gloo network. SSH rank control uses pinned host keys. |
| Partitioned pipeline | You want to divide a newly initialized model's layers among local or SSH workers. | A per-worker workspace and capacity for each assigned layer; the coordinator also needs space to assemble the final model. |

For distributed training, follow the [deployment guide](docs/deployment/distributed.md). Qwen fine-tuning uses the single-worker QLoRA path described in the [CPU worker guide](docs/implementation/ml.md).

## Requirements and tested scope

- Linux on **x86-64 or ARM64**. The installer rejects other operating systems and CPU architectures.
- Rustup with Rust 1.100.1 as pinned in [rust-toolchain.toml](rust-toolchain.toml), uv 0.13.7, and a C build toolchain.
- Python 3.12 for the worker. The installer can provision it through uv.
- Node.js 22.13 or later in the 22 series, or Node.js 24 or later, to build and install the dashboard.
- PostgreSQL for the API service; it is not needed for direct CLI runs.

The deployment workflow targets Ubuntu 22.04/24.04 and Debian 12/13 on x86-64 and ARM64. Actual verification is tied to specific source revisions and environments. Check [ROADMAP.md](ROADMAP.md), [TASKS.md](TASKS.md), and the [release candidate report](remediation/RELEASE_CANDIDATE_REPORT.md) for executed evidence and remaining scope; workflow definitions alone do not establish that a run passed.

Paracore is CPU-only. GPU execution is not supported. It is a single-operator service, not a multitenant sandbox. Qwen support is limited to the documented dense text checkpoints: image/video processing, chat templates, mixture-of-experts checkpoints, and prequantized source weights are outside that path.

## Install

Use a regular, dedicated, unprivileged Linux account. On Ubuntu or Debian, install the build and file utilities:

~~~bash
sudo apt-get update
sudo apt-get install build-essential ca-certificates curl git libssl-dev openssl pkg-config util-linux
~~~

Install [Rustup](https://rustup.rs/), [uv](https://docs.astral.sh/uv/getting-started/installation/), and Node.js if you want the dashboard. Then install from this repository checkout:

~~~bash
git clone https://github.com/MosetiReagan/paracore.git
cd paracore
./scripts/install.sh
export PATH="$HOME/.local/bin:$PATH"
paracore hardware
paracore-manage doctor
~~~

The installer builds the Rust runtime, CPU worker, and dashboard on the host. To install just the CLI and worker without Node.js, run:

~~~bash
./scripts/install.sh install --without-dashboard
~~~

The installed commands are `paracore` and `paracore-manage`. The installer also provides the legacy `local-ai` and `local-ai-manage` aliases and keeps the existing Local AI install root so upgrades can reuse prior installations. Full source-archive installation, checksum verification, custom paths, upgrade, rollback, and uninstall instructions are in the [Linux deployment guide](docs/deployment/README.md).

## Run a local CPU workflow

The CLI works without PostgreSQL or the API. This example creates and verifies a small synthetic text dataset, trains a model, evaluates its validation split, exports the model, and generates a continuation. It is a software smoke test, not a language-quality benchmark.

~~~bash
mkdir -p workspace
for n in $(seq 1 30); do
    printf 'Document %s. Train a domain language model with repeatable CPU workloads.\n' "$n"
done > workspace/corpus.txt

paracore run prepare_dataset --workspace workspace --spec - <<'JSON'
{"sources":["corpus.txt"],"output":"datasets/demo","vocab_size":300,"block_size":16,"validation_fraction":0.2}
JSON

paracore run verify_dataset --workspace workspace --spec - <<'JSON'
{"dataset":"datasets/demo"}
JSON

paracore run train --workspace workspace --spec - <<'JSON'
{"dataset":"datasets/demo","output":"runs/demo","steps":10,"batch_size":2,"checkpoint_every":2}
JSON

paracore run evaluate --workspace workspace --spec - <<'JSON'
{"dataset":"datasets/demo","model":"runs/demo/model"}
JSON

paracore run export_model --workspace workspace --spec - <<'JSON'
{"model":"runs/demo/model","output":"exports/demo","format":"safetensors"}
JSON

paracore run infer --workspace workspace --spec - <<'JSON'
{"model":"runs/demo/model","prompt":"Document","max_new_tokens":8}
JSON
~~~

Paths in operation specifications are relative to the workspace. Each command prints progress events to stderr and its final JSON result to stdout. Set --threads N to choose a numerical thread budget. For local training, --optimize-cpu can tune the training batch and recomputation within the admitted resource budget. The optional --memory-limit-bytes applies a Linux virtual-address-space limit; it is not a resident-memory limit. See [Linux runtime](docs/implementation/runtime.md).

To resume a training run, submit the same training specification and output path with "resume": true. The dataset, model, training settings, thread count, and PyTorch version must match the saved run. See [training and checkpoint recovery](docs/implementation/ml.md#checkpoints-and-recovery).

## Prepare and inspect your own data

Put source files inside the workspace and refer to them with workspace-relative paths. Preparation accepts UTF-8 text, CSV, JSONL, and Parquet. Text files are read one document per line; CSV, JSONL, and Parquet use a string column, named `text` by default. A JSONL file contains one object per nonblank line.

For a JSONL corpus, save a specification such as `prepare.json`:

~~~json
{
  "sources": ["sources/corpus.jsonl"],
  "output": "datasets/domain-v1",
  "vocab_size": 2048,
  "block_size": 128,
  "validation_fraction": 0.1,
  "seed": 11,
  "text_column": "text",
  "min_chars": 1
}
~~~

Run preparation and then verify the published dataset:

~~~bash
paracore run prepare_dataset --workspace workspace --threads 4 --spec prepare.json
paracore run verify_dataset --workspace workspace --spec - <<'JSON'
{"dataset":"datasets/domain-v1"}
JSON
~~~

Preparation normalizes line endings and Unicode, removes NUL bytes and surrounding whitespace, filters short records, and deduplicates cleaned documents. It assigns whole documents to deterministic training and validation splits before packing token windows; long documents are not silently truncated. Review the manifest's counts and the tokenizer's unknown-token counts before training, especially when choosing a small vocabulary.

A prepared dataset contains `tokenizer.json`, `manifest.json`, `train.parquet`, `validation.parquet`, and `provenance.parquet`. The manifest records configuration, source and artifact hashes, and data counts. Verification checks those recorded identities and validates the packed rows, token ranges, document boundaries, and counts. Keep the original source files if you need to independently reproduce the preparation: hashes in the prepared artifact do not replace the source data.

To reuse a tokenizer from a prepared dataset or model, follow the tokenizer identity and compatibility requirements in [Prepared datasets](docs/architecture/datasets.md). Training and evaluation require the dataset tokenizer to match the model tokenizer; matching vocabulary sizes alone is not enough.

## Train, resume, and evaluate

A training specification selects a prepared dataset, a new run directory, and the workload. For example, save this as `train.json`:

~~~json
{
  "dataset": "datasets/domain-v1",
  "output": "runs/domain",
  "steps": 1000,
  "batch_size": 4,
  "checkpoint_every": 100,
  "seed": 42
}
~~~

Start the job from the same workspace:

~~~bash
paracore run train --workspace workspace --threads 4 --spec train.json
~~~

The worker writes progress events to stderr and its final JSON result to stdout. Keep both streams when recording an experiment. The thread count is part of the run configuration. If the host is constrained, inspect `paracore hardware` first; use `--optimize-cpu` only with `train`, and remember that `--memory-limit-bytes` limits virtual address space rather than resident memory.

A compatible interrupted run can resume from its existing output directory. Keep the same dataset, model, training settings, thread count, and Python/PyTorch environment, then add `"resume": true` to the original training specification and rerun the same command. Do not change the run's inputs or output path between the original request and recovery. The [training guide](docs/implementation/ml.md#checkpoints-and-recovery) explains checkpoint compatibility and recovery behavior.

Evaluate a saved model on the dataset's held-out split:

~~~bash
paracore run evaluate --workspace workspace --threads 4 --spec - <<'JSON'
{"model":"runs/domain/model","dataset":"datasets/domain-v1","batch_size":4}
JSON
~~~

Evaluation reports token-weighted cross-entropy and perplexity together with timing and memory telemetry. For a regression gate, supply a compatible `baseline` model and a `max_loss_increase` threshold in the same specification. Inspect the returned `comparison.passed` field: the evaluation job can finish successfully while the comparison reports a regression. A validation loss comparison measures that fixed tokenized split; it does not establish general language quality or domain-specific behavior. See [Evaluation, export, and inference](docs/implementation/operations.md) for provenance and interpretation.

## Serve the API and dashboard

The API requires PostgreSQL and an owner-only bearer-token file. It binds to 127.0.0.1:8020 by default. The following setup is for a local PostgreSQL service using peer authentication:

~~~bash
sudo -u postgres createuser -- "$USER"
sudo -u postgres createdb --owner="$USER" paracore

export DATABASE_URL="postgresql:///paracore?host=/var/run/postgresql&user=$USER"
config_dir="${XDG_CONFIG_HOME:-$HOME/.config}/local-ai"
workspace="${XDG_DATA_HOME:-$HOME/.local/share}/local-ai-projects"
mkdir -p -- "$workspace"
(
    umask 077
    mkdir -p -- "$config_dir"
    set -o noclobber
    openssl rand -hex 32 > "$config_dir/api-token"
)

paracore serve --workspace "$workspace" --token-file "$config_dir/api-token"
~~~

Open [http://127.0.0.1:8020/](http://127.0.0.1:8020/) and enter the token. GET /healthz checks service and database availability. The API routes, job lifecycle, queue behavior, upload recovery, and TLS options are documented in the [HTTP API guide](docs/architecture/http-api.md).

For non-loopback access, pass --allow-remote and TLS certificate/key files. Put a public endpoint behind an authenticated TLS proxy and restrict network access. One bearer token grants operator access to all projects in the instance; do not expose it to untrusted users.

## Use the HTTP API

The dashboard and API use the same authenticated Rust service. Every `/api/v1` request needs the bearer token; `/healthz` is public. The API manages projects, source uploads, jobs, event history, deployments, and queued generation. It stores metadata in PostgreSQL and keeps large project files in the workspace.

After starting the service in the previous section, set the local endpoint and read the token from its private file:

~~~bash
API=http://127.0.0.1:8020
TOKEN_FILE="${XDG_CONFIG_HOME:-$HOME/.config}/local-ai/api-token"
TOKEN="$(cat "$TOKEN_FILE")"
curl -fsS "$API/healthz"
~~~

Create a project and copy the returned project ID into `PROJECT_ID`:

~~~bash
curl -fsS -X POST "$API/api/v1/projects" \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"name":"domain-model"}'
~~~

Upload a source file into that project's `sources/` directory:

~~~bash
export PROJECT_ID='paste-the-project-id-here'
curl -fsS -X PUT "$API/api/v1/projects/$PROJECT_ID/sources/corpus.txt" \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/octet-stream" \
  --data-binary @workspace/corpus.txt
~~~

Submit work by posting an operation and its JSON specification. This example prepares the uploaded file:

~~~bash
curl -fsS -X POST "$API/api/v1/projects/$PROJECT_ID/jobs" \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"operation":"prepare_dataset","threads":2,"spec":{"sources":["sources/corpus.txt"],"output":"datasets/domain","vocab_size":2048,"block_size":128,"validation_fraction":0.1}}'
~~~

The response includes a job ID. Use it to inspect current state and progress events:

~~~bash
export JOB_ID='paste-the-job-id-here'
curl -fsS "$API/api/v1/jobs/$JOB_ID" \
  -H "Authorization: Bearer $TOKEN"
curl -fsS "$API/api/v1/jobs/$JOB_ID/events?after=0" \
  -H "Authorization: Bearer $TOKEN"
~~~

The same job interface supports training, evaluation, export, cancellation, and eligible training recovery. Project deployments can register a model and queue generation through the API. A project runs one worker at a time, and the global scheduler applies configured job and CPU budgets. Read the [HTTP API guide](docs/architecture/http-api.md) before building automation: it documents route payloads, upload idempotency, job states, recovery, deadlines, database/workspace binding, and response limits.

The API is intended for one trusted operator. It binds to loopback by default; exposing it outside the host requires explicit remote access and TLS configuration. Do not put the token in browser scripts, logs, source control, or shared shell history.

## Pretrained Qwen fine-tuning

The worker uses checkpoint files supplied by the operator; it does not download or execute model code. It accepts documented local floating-point Safetensors layouts for dense Qwen2, Qwen2.5, Qwen3, and the text decoder of Qwen3.5. QLoRA uses INT4 packed base matrices with FP32 computation and saves the adapter separately. Keep the complete base checkpoint for inference and recovery.

This path does not support image/video inputs, chat-template processing, mixture-of-experts models, prequantized input weights, or using the resulting QLoRA adapter with native adapter merge, GGUF export, or registered API deployments. See [Pretrained Qwen models](docs/implementation/ml.md#pretrained-qwen-models) for checkpoint layout, data/tokenizer setup, memory notes, and commands.

## Choose a distributed execution mode

Paracore has two different multi-worker workflows. Choose based on how model state fits on each machine:

| Mode | What is split | Memory requirement | Command |
| --- | --- | --- | --- |
| CPU DDP | Training data batches and gradient computation are distributed across ranks. | Every rank holds a full copy of the model, gradients, optimizer state, and activations. Worker memory is not pooled. | `paracore distributed run --config inventory.json` |
| Partitioned pipeline | A newly initialized model's layer ranges are assigned to stages. Activations and gradients move between stages. | Each worker must fit its assigned layers; the coordinator also needs room to assemble the final model. | `paracore pipeline plan --config pipeline.json`, then `paracore pipeline run --config pipeline.json` |

Start with the examples in [Distributed CPU training](docs/deployment/distributed.md). Use the pipeline `plan` command to check worker placement before starting a run. For DDP, provide the same Paracore release and prepared dataset manifest on every host. Rank control over SSH uses pinned host keys; Gloo peer traffic needs a trusted private network and reachable rendezvous and peer ports. Neither adding hosts nor adding threads guarantees higher throughput, so measure the intended model and context on the target machines.

Qwen fine-tuning uses the single-worker QLoRA path described below; the partitioned pipeline is for a newly initialized model. DDP does not shard model memory. These distinctions matter when assessing whether a workload fits.

## Common operational checks

- Run `paracore hardware` to inspect the Linux resources and limits visible to the process. CPU affinity and cgroup quotas can reduce the usable capacity below the host's advertised totals.
- If the worker cannot find its Python environment, set `PARACORE_PYTHON` or pass `--python /path/to/python`. For a source checkout, install the locked worker dependencies with `uv sync --locked --python 3.12`.
- If training or evaluation reports a tokenizer mismatch, prepare the dataset with the model's tokenizer or verify that the exact tokenizer bytes and configuration match. A same-sized vocabulary is not sufficient.
- If an API job stops when the service is restarted, inspect its persisted status and use the API or dashboard recovery flow for eligible training. Keep the database and workspace path consistent with the original service configuration.
- Before upgrades, back up PostgreSQL and the project workspace together. A binary rollback does not roll a database schema back; restore the matching database backup if an older release cannot use the migrated schema.
- Use `paracore-manage doctor` to inspect the installed release and its runtime prerequisites. For source-checkout issues, use the verification commands in [Contributing](CONTRIBUTING.md) and the independent procedures in [Verification](docs/testing/README.md).

## Security and operations

- Keep the API token private; it is an administrative credential for the whole instance.
- Run the service as a dedicated unprivileged account. Workers share the service account's operating-system identity.
- Keep distributed Gloo traffic on a trusted private network. Gloo does not provide its own peer authentication or encryption; SSH protects rank-control traffic.
- Back up PostgreSQL and project files together. A software rollback does not reverse a database migration; restoring an older schema requires the matching database backup.
- Monitor service logs, disk space, PostgreSQL, and paracore-manage doctor. Before an upgrade, stop or account for active jobs and take coordinated backups.

The full threat model and token/network boundaries are in [Security](docs/security/README.md). Upgrade and rollback procedures are in the [deployment guide](docs/deployment/README.md).

## Development and verification

Read [Contributing](CONTRIBUTING.md), [Architecture](ARCHITECTURE.md), and the [Verification guide](docs/testing/README.md) before changing the runtime, worker, or dashboard. The contribution guide lists the locked Rust, Python, and dashboard lint/build/test commands.

To make and check a source archive from a clean checkout:

~~~bash
./scripts/test-package.sh "$PWD"
./scripts/package.sh
~~~

The package test checks archive reproducibility, exact source inventory, permissions, checksums, tamper detection, and unsafe inputs. `scripts/test-install.sh` exercises the installed CPU workflow, checkpoint recovery, failed upgrade, rollback, and data-preserving uninstall. Both scripts require the build prerequisites; install tests also need network access for locked dependencies. For CLI, PostgreSQL/API, dashboard, distributed, and measurement procedures, follow [Verification](docs/testing/README.md).

## Documentation map

| Guide | Use it for |
| --- | --- |
| [Architecture](ARCHITECTURE.md) | Runtime, worker, database, artifact, and dashboard boundaries |
| [Prepared datasets](docs/architecture/datasets.md) | Input formats, tokenizers, manifests, integrity, and provenance |
| [CPU model and training](docs/implementation/ml.md) | Model creation, training, fine-tuning, checkpoints, and Qwen |
| [Evaluation, export, and inference](docs/implementation/operations.md) | Metrics, baseline comparisons, artifact formats, and inference |
| [Linux deployment](docs/deployment/README.md) | Source archives, installation, service setup, upgrades, rollback, and uninstall |
| [Distributed CPU training](docs/deployment/distributed.md) | Gloo/DDP and partitioned pipeline setup and limits |
| [HTTP API](docs/architecture/http-api.md) | Routes, authentication, scheduling, uploads, and recovery |
| [Security boundaries](docs/security/README.md) | Operator model, tokens, filesystem, and network limits |
| [Verification](docs/testing/README.md) | End-to-end checks, database workflows, and measurements |
| [Roadmap and engineering evidence](ROADMAP.md) · [Task history](TASKS.md) · [Release report](remediation/RELEASE_CANDIDATE_REPORT.md) | Revision-specific progress, test evidence, and open gates |

Paracore is licensed under the [Apache License 2.0](LICENSE).
