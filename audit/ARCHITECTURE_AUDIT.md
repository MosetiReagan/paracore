# Architecture audit

Commit `37e31c35ac0330b1dfb8ef3467b50e10ab66e20d` was recorded before execution. The audit built a clean local clone and used separately created databases, workspaces and install roots. Repository refs, index and tracked bytes were preserved. [Baseline](evidence/repository/before.log) · [Clean checkout](evidence/repository/clean-checkout.log)

| Boundary | Verified implementation and proof |
| --- | --- |
| Rust CLI and server | Clap dispatches hardware, local run, HTTP serve and distributed commands in `crates/local-ai/src/main.rs`. A live PostgreSQL job created and reaped the Python child. |
| Persistence and scheduling | `api.rs`, `api/db.rs`, `api/deployments.rs` and three embedded migrations implement projects, jobs, event streams, artifacts, deployments and audit rows. Real HTTP tests persisted state through restarts and real upgrades. |
| Process IPC | `worker.rs` emits protocol v1 to the allowlisted `__main__.py` worker. Python handles training operations; Rust uses the private process group for termination. `/proc` confirmed isolated Python mode, environment scrubbing, same service UID, no-new-privileges and resource settings. |
| Numerical and data work | The worker modules perform Arrow/Parquet, tokenization, Transformer arithmetic, training, checkpoint save/restore, evaluation and inference. Independent tensor checks and the real-corpus test verified parameter updates and loss. |
| Frontend | Vite/React/TypeScript static assets are served by Rust. `dashboard/src/api.ts` issues bearer-authenticated API requests. Headed Chromium submitted real UI forms and updated database-backed state. |
| Distributed | `distributed.rs` supplies inventory, pinned SSH, rank dispatch and heartbeat/reaping. Python uses real Gloo collectives. Two separate VMs reconciled checkpoints through the documented rank-zero artifact copy. |

The architecture matches the principal boundaries in [ARCHITECTURE.md](../ARCHITECTURE.md). The exposed worker operations resolve to implemented functions. The architecture scan found a static liveness response at `/healthz`; the feature paths exercised here returned runtime measurements or persisted data. No cross-component dependency cycle or placeholder workflow was identified. The unused-dependency and dead-code review was a manual and import/dependency inventory, so exhaustive reachability remains partial. The comparative regression-evaluation interface is absent. [Source inventory](evidence/repository/source-inventory.log) · [Observed processes](evidence/rust/10-live-worker-and-queue-probe.log) · [Feature ledger](FEATURE_VERIFICATION.md)
