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
| M12 Product identity | VERIFIED | Paracore brand, CLI/package/archive names and dashboard identity updated; legacy commands/configuration and persisted install/workspace data remain supported. Clean-snapshot package and installer checks passed on Linux x86-64 |


## Product goals not covered by current verified milestones

A milestone marked VERIFIED has passed its stated acceptance evidence; it does not mean every part of the long-term CPU-native platform vision is complete.

| Product goal | Current state | Follow-up acceptance needed |
| --- | --- | --- |
| Background use on employee workstations | Per-job thread limits, cgroup-aware capacity discovery, scheduler CPU budgets, and memory admission exist. Paracore does not detect user activity, identify idle CPU time, automatically yield/pause work, or set a dedicated low-priority policy. | Add and measure an explicit background policy under interactive CPU load, including responsiveness, resource ceilings, cancellation, and recovery. |
| One management plane for a remote fleet | The CLI launches DDP and partitioned-pipeline workers. The API scheduler manages local project jobs; the dashboard can read pipeline status but does not own distributed worker registration or job lifecycle. | Define an authenticated API and dashboard workflow for remote worker enrollment, placement, progress, failure recovery, and resource accounting before claiming unified fleet management. |
| Twenty-computer deployment | Multi-host DDP and worker-loss recovery were verified across two x86-64 VMs. The documented 20-host office topology has not been executed. | Run a representative multi-host acceptance trial and report throughput, resource use, failure recovery, and network requirements for the selected workload. |
| Distributed CPU efficiency | The recorded two-VM sample reached 0.367x single-rank training throughput. Later reducer comparisons show improvements against the prior reducer at the same two-rank allocation; they do not show that two ranks beat one rank. | Measure single-rank versus multi-rank performance on controlled target hardware, with matched workloads, full-job wall time, per-rank memory, and validation results. |
| Foundation-model capacity and quality | Small decoders can be trained from scratch, and fine-tuning workflows exist. Current evidence does not certify large-scale foundation-model capacity or model quality. | Set a target model/workload and publish CPU-hour, memory, recovery, evaluation, and quality criteria before sizing a production training plan. |

## README documentation update (2026-12-24)

The README now includes real-data preparation, training recovery and evaluation, authenticated API requests, distributed-mode selection, and operational guidance. Its Markdown links and local heading anchors resolve, and `git diff --check` passed. This documentation-only update does not change a release gate; milestone evidence and open scope above remain unchanged.

## CPU DDP acceleration and AWS access (2026-12-05)

- Native CPU DDP/Gloo buckets with asynchronous SUM, accumulation-aware synchronization, safe empty-rank behavior and unchanged checkpoint artifacts are implemented. Same-engine three-rank multi-bucket recovery and loading existing manual-reducer checkpoints were exercised. Mixed reducer versions reject before initialization.
- Final Linux x86-64 worker suite: 113 passed, eight llama.cpp-runtime skips. Actual Rust coordinator training equivalence, rank-loss/exact recovery and disagreement checks pass. Full maintained Python lint/format and Rust formatting pass.
- [Controlled local measurements](docs/benchmarking/ddp-cpu-2026-12-05.md) show 1.838x / 1.231x update-throughput gains and 15.07% / 11.41% shorter worker wall times for the control / 9.64M-parameter workload versus the former reducer at the same two-rank CPU allocation. This is loopback/tmpfs evidence, not EC2 or 1B scaling evidence.
- [AWS MCP setup](docs/deployment/aws-mcp.md) identifies the official managed service, verified client configuration examples and IAM boundaries. Authentication and bounded provisioning remain operator setup; no AWS resources were created.
- Open work remains real multi-host/EC2 cost and throughput measurement, the new DDP path on native ARM64, and 1B-size memory/runtime pilots. Model/state sharding and pipeline parallelism remain separate features.

## GitHub publication checks (2026-12-12)

The current Paracore rename, CPU DDP changes and retained benchmark documentation passed fresh Linux x86-64 Rust, Python, dashboard, CLI, distributed recovery, PostgreSQL/API/TLS and source-package checks, with independent QA and source/security review. Publication review also corrected a long-benchmark output-pipe stall and a procfs disappearance race in the lifecycle test. Eight llama.cpp cases remain skipped locally; fresh hosted/native ARM64, full installer-matrix and headed-browser results remain separate evidence. See [publication validation and scope](TASKS.md#github-publication-2026-12-12).

## Partitioned CPU pipeline (2026-12-14)

The CLI completed [two-host training and recovery](TASKS.md#memory-aware-cpu-pipeline-2026-12-14) across Linux x86-64 hosts. The existing DDP workflow remains separate. The test covered a small six-layer model, encrypted transport, distributed AdamW state, assembly, inference and held-out evaluation. Larger-than-host workloads, speedup and three physical hosts remain unverified.

## CPU fine-tuning (2026-12-14)

The [Qwen3.5-4B trial](TASKS.md#single-worker-trial) exercised two text-only CPU updates, recovery, inference and evaluation. The [release checks](TASKS.md#december-14-release-checks) cover local tuning and small two-rank QLoRA fixtures. Distributed 4B training and language quality remain open.
