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
| M9 Installation | TESTED | Ubuntu 24.04 and Debian 12 source install on x86-64; remaining distribution/architecture matrix pending |
| M10 Distributed | TESTED | Two local Gloo ranks and SSH to a network-isolated container; physical multi-host failure and scaling tests pending |
| M11 Certification | BLOCKED | Native ARM64, independent multi-machine tests and the 8-core/16 GiB and 16-core/32 GiB benchmark tiers remain outstanding |
