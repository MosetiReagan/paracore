# Roadmap

Statuses describe the acceptance evidence in [TASKS.md](TASKS.md). Tests with native runners and distinct machines are tracked separately from builds and container exercises.

| Milestone | State | Acceptance evidence and remaining gate |
| --- | --- | --- |
| M0 Foundation | VERIFIED | Locked workspace, versioned interfaces, local validation and CI definitions |
| M1 Runtime | VERIFIED | Native x86-64 and ARM64 hardware detection, worker lifecycle and process recovery. Constrained x86-64 controller checks and legacy cgroup v1 coverage are recorded separately |
| M2 Data | VERIFIED | Four ingestion formats, deterministic preparation, manifests, packed data and integrity rejection |
| M3 Models | VERIFIED | Validated CPU decoder, model reload and independent forward checks |
| M4 Training | VERIFIED | Genuine parameter updates, independently computed loss and measured CPU telemetry |
| M5 Recovery | VERIFIED | Verified checkpoint writes, corrupt fallback, retention and bit-exact interrupted recovery |
| M6 Fine-tuning | VERIFIED | Continued and full updates, LoRA freeze, adapter integrity and merge parity |
| M7 Evaluation | VERIFIED | Reference perplexity, throughput, reloadable Safetensors, int8 storage, GGUF and llama.cpp CPU inference |
| M8 Interfaces | VERIFIED | Rust CLI, durable PostgreSQL API, TLS and browser workflows through inference deployments |
| M9 Installation | VERIFIED | Source installation, upgrade, rollback and data-preserving uninstall exercised on native x86-64 and ARM64 runners across Ubuntu 22.04/24.04 and Debian 12/13 container userspaces |
| M10 Distributed | VERIFIED | Authenticated SSH across two x86-64 VMs, worker loss, bit-exact recovery and measured two-rank scaling |
| M11 Certification | SEE REPORT | The revised six-core performance gate is complete with three normal and three contended samples. Hosted run 47330081663 on `76bdd29` exposed a browser artifact-render race and an immediate Gloo-thread teardown sample on both worker architectures. Local bounded fixes pass; the corrected source still needs a hosted rerun, and native ARM64 certification remains open. See the [release candidate report](remediation/RELEASE_CANDIDATE_REPORT.md) |
