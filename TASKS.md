# Engineering tasks and evidence

The working repository began clean at `31f8a99` with only a README. Work proceeded in separate worktrees, with artifact formats and the process protocol agreed before integration.

| Specialist | Ownership and completed work |
| --- | --- |
| Principal Architect | Pinned toolchains, CI, source packaging, installation and Rust dependency review |
| Rust Systems Engineer | Linux host profile, resource admission, worker supervision, GGUF interoperability and SSH coordination |
| ML Systems Engineer | Transformer, CPU training, deterministic checkpoints, fine-tuning and Gloo rank execution |
| Data Engineering Specialist | Streaming source processing, tokenizer, packed Parquet, integrity and independent Debian workflow |
| Frontend Engineer | React dashboard, authenticated API integration, deployment controls and headed browser checks |
| QA and Security Engineer | Independent CLI, recovery and distributed tests, fixed-workload benchmarks and security boundaries |
| Independent Reviewer | Integration and security review of scheduling, filesystem handling, input validation, numerical and deployment boundaries |
| Lead | Interface contracts, API, scheduling/persistence, integration, verification and documentation |

## Verified workflows

- Rust tests cover Linux resource fixtures, process isolation, protocol limits and rank admission.
- Worker tests cover deterministic data and models, CPU gradient updates, corruption detection, adapters and two-rank recovery.
- The independent [CLI and API suites](docs/testing/README.md) check mathematical loss, checkpoint replay and live PostgreSQL scheduling. The headed dashboard test exercised login, upload, training, recovery, evaluation, deployment controls, inference and artifact downloads.
- A pinned CPU llama.cpp build loaded GGUF artifacts and matched greedy tokens and next-token log probabilities on eight prompts. [GGUF checks](docs/implementation/gguf.md)
- Ubuntu 24.04 and Debian 12 x86-64 installers exercised the packaged worker, upgrade, rollback and data-preserving uninstall. [Installation](docs/deployment/README.md)
- The local and SSH Gloo example exercised a separate Docker network namespace on the x86-64 VM. Two-rank testing killed a worker and resumed to byte-identical final weights. [Distributed deployment](docs/deployment/distributed.md)

## Release gates

- Run the configured installation matrix on native ARM64 and the remaining Ubuntu/Debian versions.
- Measure the fixed workload on independent 8-core/16 GiB and 16-core/32 GiB hosts, including ARM64. [Four-core measurements](docs/benchmarking/ubuntu-24.04-x86_64-smoke.md)
- Repeat Gloo failover and scaling across distinct physical or virtual hosts. [Same-host scaling](docs/benchmarking/distributed.md)
- Collect the compatibility, performance, recovery and dependency evidence into a release certificate after the outstanding runs.
