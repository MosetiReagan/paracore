# Paracore

Paracore is a production-scoped, single-operator platform for preparing data, training and fine-tuning language models, evaluating checkpoints, exporting GGUF, and serving inference on Linux CPUs. Rust handles the CLI, resource admission, job lifecycle and authenticated API. Isolated Python workers run the locked CPU-only PyTorch operations. PostgreSQL stores management state; datasets, model files and checkpoints stay in the operator's project workspace.

## Release scope

This release is intended for a dedicated operator account on Linux x86-64 or ARM64, using Ubuntu 22.04/24.04 or Debian 12/13. The hosted CI and installer workflows passed on both architectures for source revision [`7b5df37`](https://github.com/MosetiReagan/local_ai/commit/7b5df376d41a83fd5b33a51d0ea5984f04a00bb5), including the eight runner/userspace installer combinations. See [CI](https://github.com/MosetiReagan/local_ai/actions/runs/47341864867) and [installation results](https://github.com/MosetiReagan/local_ai/actions/runs/47341864954).

The tested performance scope is six constrained CPU cores, with normal and contended runs. Focused hardware-profile checks also ran on the stock kernels for all four listed distributions. Full application suites were not run on each of those stock kernels. Cgroup v1 CPU and memory observation was smoke-tested on Ubuntu 22.04; full worker admission, lifecycle and recovery under v1 were not tested. Use the default cgroup v2 configuration for production deployments. These coverage limits define the release boundary; they are not claims of broader certification.

Paracore is designed for one trusted operator, not as a multitenant sandbox. Workers share the service account's UID. GPU execution is not supported; workloads use CPU tensors. Training examples and lower evaluation loss do not establish language quality.

## Install

Use a regular, dedicated, unprivileged Linux account. Install from a source archive or clean Git checkout using the [Linux deployment guide](docs/deployment/README.md). For an Ubuntu or Debian host, install build prerequisites:

```bash
sudo apt-get update
sudo apt-get install build-essential ca-certificates curl git libssl-dev openssl pkg-config util-linux
```

The installer uses Rust 1.100.1, uv 0.13.7 and Python 3.12. Install [Rustup](https://rustup.rs/) and [uv](https://docs.astral.sh/uv/getting-started/installation/) for your deployment account; the installer can provision the locked Python interpreter. To build the dashboard, install [Node.js](https://nodejs.org/en/download) 22.13 or later in the 22 series, or Node.js 24 or later, which includes npm. PostgreSQL is optional for local CLI workflows and required for the API/dashboard.

Verify the archive checksum using a copy obtained from a trusted release channel, then verify the extracted source manifest before installing:

```bash
archive='paracore-<full-commit-hash>.tar.gz' # Replace the placeholder with the exact archive filename.
sha256sum --check "$archive.sha256"
tar -xzf "$archive"
cd "${archive%.tar.gz}"
sha256sum --check --strict SOURCE_MANIFEST.sha256
./scripts/install.sh
export PATH="$HOME/.local/bin:$PATH"
paracore hardware
paracore-manage doctor
```

The installer builds the runtime, CPU worker and dashboard on the target machine. It can also install the CLI and worker without Node.js using `./scripts/install.sh install --without-dashboard`. It installs `paracore` and `paracore-manage`, with `local-ai` and `local-ai-manage` retained as command aliases. The managed release root remains `$HOME/.local/share/local-ai` so upgrades reuse existing installations; see the deployment guide to override it.

## Run a local CPU workflow

The CLI runs without PostgreSQL or the API. This small synthetic example exercises preparation, training, evaluation and inference; it is not a language-quality benchmark.

```bash
mkdir -p workspace
for n in $(seq 1 30); do
    printf 'Document %s. Train a domain language model with repeatable CPU workloads.\n' "$n"
done > workspace/corpus.txt

paracore run prepare_dataset --workspace workspace --spec - <<'JSON'
{"sources":["corpus.txt"],"output":"datasets/demo","vocab_size":300,"block_size":16,"validation_fraction":0.2}
JSON

paracore run train --workspace workspace --spec - <<'JSON'
{"dataset":"datasets/demo","output":"runs/demo","steps":10,"batch_size":2,"checkpoint_every":2}
JSON

paracore run evaluate --workspace workspace --spec - <<'JSON'
{"dataset":"datasets/demo","model":"runs/demo/model"}
JSON

paracore run infer --workspace workspace --spec - <<'JSON'
{"model":"runs/demo/model","prompt":"Document","max_new_tokens":8}
JSON
```

For checkpoint continuation, resubmit the training specification with `"resume": true` and the same run output path.

For [4-bit CPU fine-tuning of pretrained Qwen models](docs/implementation/ml.md#pretrained-qwen-models), use the checkpoint tokenizer when preparing data and select QLoRA for training. Dense Qwen3.5 checkpoints support text-only training, evaluation and direct inference.

For local training, [optional CPU tuning](docs/implementation/ml.md#optional-cpu-tuning) can adjust the batch size and recomputation within the worker budget. To train a new model across workers, see [partitioned training](docs/deployment/distributed.md#partitioned-training).

## Serve the API and dashboard

The API requires PostgreSQL and a private bearer-token file. The deployment guide has complete setup instructions. The default listener is `127.0.0.1:8020`; keep it on loopback when accessing it locally. Non-loopback access requires `--allow-remote`, TLS certificate/key files and a bearer token. Put any public endpoint behind an authenticated TLS proxy and restrict network access.

For a local PostgreSQL service using peer authentication, provision a role and database once:

```bash
sudo -u postgres createuser -- "$USER"
sudo -u postgres createdb --owner="$USER" paracore
```

Then start the API as the database-owning service account:

```bash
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
```

Run the foreground service under your process manager for restart and log handling. The dashboard is available at `http://127.0.0.1:8020/`; enter the token created above. `GET /healthz` reports service/database health without exposing connection details.

## Operate safely

- Keep the API token readable only by the service account. One token grants operator access to every project in the instance.
- Treat local origin-less GGUF clients as trusted. Run distributed Gloo jobs only across a trusted private network; Gloo does not provide its own authentication or encryption.
- Back up PostgreSQL and project files together. A software rollback does not reverse database schema migrations; restoring an older schema requires the matching database backup.
- Keep disk space and audit/database retention under operator control. File unlinking does not erase copies in snapshots, copy-on-write layers or backups.
- Monitor `paracore-manage doctor`, API health, service logs, free disk and PostgreSQL. Before an upgrade, stop or account for running jobs and take coordinated backups.

Upgrade by verifying and installing a newer source archive with the same install paths, then restart the API. Use `paracore-manage rollback` to select the previous installed build. Stop jobs and the service before `paracore-manage uninstall`; project data, configuration and database state are preserved. Full procedures are in [the deployment guide](docs/deployment/README.md).

## Development and verification

Read [architecture](ARCHITECTURE.md), [API contract](docs/architecture/http-api.md), [verification guide](docs/testing/README.md), [roadmap](ROADMAP.md), and [contributing](CONTRIBUTING.md). To create and verify a source archive from a clean checkout:

```bash
./scripts/test-package.sh "$PWD"
./scripts/package.sh
```

The package test checks reproducible archives, exact source inventory, permissions, checksums, tamper detection and rejection of unsafe inputs. `scripts/test-install.sh` exercises installed CPU workflows, checkpoint recovery, failed upgrade, rollback and data-preserving uninstall; it requires build prerequisites and network access for locked dependencies.

Paracore is available under the [Apache License 2.0](LICENSE).
