# Roadmap

Statuses describe the acceptance evidence in [TASKS.md](TASKS.md). Tests with native runners and distinct machines are tracked separately from builds and container exercises.

| Milestone | State | Acceptance evidence and remaining gate |
| --- | --- | --- |
| M0 Foundation | VERIFIED | Locked workspace, versioned interfaces, local validation and CI definitions |
| M1 Runtime | TESTED | Native and constrained x86-64 profile and lifecycle tests; native ARM64 execution pending |
| M2 Data | VERIFIED | Four ingestion formats, deterministic preparation, manifests, packed data and integrity rejection |
| M3 Models | VERIFIED | Validated CPU decoder, model reload and independent forward checks |
| M4 Training | VERIFIED | Genuine parameter updates, independently computed loss and measured CPU telemetry |
| M5 Recovery | VERIFIED | Verified checkpoint writes, corrupt fallback, retention and bit-exact interrupted recovery |
| M6 Fine-tuning | VERIFIED | Continued and full updates, LoRA freeze, adapter integrity and merge parity |
| M7 Evaluation | VERIFIED | Reference perplexity, throughput, reloadable Safetensors, int8 storage, GGUF and llama.cpp CPU inference |
| M8 Interfaces | VERIFIED | Rust CLI, durable PostgreSQL API, TLS and browser workflows through inference deployments |
| M9 Installation | TESTED | Source installation, upgrade, rollback and data-preserving uninstall exercised on x86-64; exact revision/distribution coverage is retained in the repository's remediation evidence; native ARM64 execution pending |
| M10 Distributed | VERIFIED | Authenticated SSH across two x86-64 VMs, worker loss, bit-exact recovery and measured two-rank scaling |
| M11 Certification | IN PROGRESS | The user-revised six-core/32 GiB benchmark is complete: three normal and three contended samples, independently checked. Native ARM64 execution and hosted CI still require execution evidence. On 2026-12-04 the user replaced the sixteen-core benchmark requirement with six cores; historical sixteen-core results remain unverified. Containers and cross-compilation do not certify native execution |
