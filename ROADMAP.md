# Roadmap

Statuses describe the acceptance evidence in [TASKS.md](TASKS.md). Tests with native runners and distinct machines are tracked separately from builds and container exercises.

| Milestone | State | Acceptance evidence and remaining gate |
| --- | --- | --- |
| M0 Foundation | VERIFIED | Locked workspace, versioned interfaces, local validation and CI definitions |
| M1 Runtime | VERIFIED | Native x86-64 and ARM64 hardware detection, worker lifecycle and process recovery. A native Ubuntu 22.04 cgroup v1 profile/resource-observation smoke test is recorded separately; full worker admission under v1 remains open |
| M2 Data | VERIFIED | Four ingestion formats, deterministic preparation, manifests, packed data and integrity rejection |
| M3 Models | VERIFIED | Validated CPU decoder, model reload and independent forward checks |
| M4 Training | VERIFIED | Genuine parameter updates, independently computed loss and measured CPU telemetry |
| M5 Recovery | VERIFIED | Verified checkpoint writes, corrupt fallback, retention and bit-exact interrupted recovery |
| M6 Fine-tuning | VERIFIED | Continued and full updates, LoRA freeze, adapter integrity and merge parity |
| M7 Evaluation | VERIFIED | Reference perplexity, throughput, reloadable Safetensors, int8 storage, GGUF and llama.cpp CPU inference |
| M8 Interfaces | VERIFIED | Rust CLI, durable PostgreSQL API, TLS and browser workflows through inference deployments |
| M9 Installation | VERIFIED | Source installation, upgrade, rollback and data-preserving uninstall exercised on native x86-64 and ARM64 runners across Ubuntu 22.04/24.04 and Debian 12/13 container userspaces |
| M10 Distributed | VERIFIED | Authenticated SSH across two x86-64 VMs, worker loss, bit-exact recovery and measured two-rank scaling |
| M11 Certification | SEE REPORT | The revised six-core performance gate is complete. Corrected source `7b5df37` passed CI and the installation matrix, including native x86-64 and ARM64 runner jobs. Focused stock-kernel profile probes passed on Ubuntu 22.04/24.04 and Debian 12/13; native Ubuntu 22.04 cgroup v1 CPU/memory observation passed. Full application suites on those kernels and worker admission/recovery under v1 remain unverified. See the [release candidate report](remediation/RELEASE_CANDIDATE_REPORT.md) |
