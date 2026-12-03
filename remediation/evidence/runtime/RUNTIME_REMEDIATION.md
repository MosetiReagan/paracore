# Runtime remediation evidence

Audited baseline: `37e31c35ac0330b1dfb8ef3467b50e10ab66e20d`. Implementation worktree: `/home/boxd/local_ai-remediation-runtime`, branch `remediation/runtime-20261203`. The original audit files are unchanged. All PostgreSQL clusters, source fixtures, models, checkpoints and upload streams used here were disposable and outside Git.

## Findings and changes

| Finding | Root cause | Change and verification |
| --- | --- | --- |
| R07 | Resume bypassed thread admission; claims silently excluded historical jobs that exceeded reduced limits. | Resume revalidates capacity transactionally; historical incompatible queued jobs become failed with a reason. The exact two-thread→one-thread restart now rejects resume400 without mutating the canceled job, an injected historical queue entry becomes actionable failed, eligible work completes, and restoring capacity resumes the genuine checkpoint. |
| S04 | File publication preceded the audit transaction, so an audit fault left a readable unaudited source. | Source registry states receiving/staged/ready/failed; validated, fsynced staged content precedes non-overwriting filesystem publication; ready and success audit commit together. Listing, download and preparation admission/execution gate on registration and expected bytes/hash. Original DB constraint now yields500/404/retry500 and no success event; restoring persistence reconciles exactly one ready/checksummed success. Actual process death during partial streams and inside final audit publication also recover. |
| S03 | Authentication denial returned before durable audit insertion. | Fixed `auth.failure` event records each normal denial, without credentials, header values, request paths, query strings, bodies or token-derived material. Audit outage emits a fixed diagnostic while access stays denied. The original source probe's missing-denial observation is preserved; the independent security suite verifies the corrected policy. |
| Queue capacity/resource accounting | Queue was unbounded and independent source-validation helpers could evade worker accounting. | Transactional queue bound defaults256; HTTP429 backpressure, queue deadline86400s, CPU/max-worker/memory permits shared with source validation. Concurrent-worker configurations require an enforced virtual address-space limit, reservations cover the limit, and summed reservations fit the scheduler memory budget. At most2 streaming uploads; active streams survive orphan sweeps; excess streams/validation return429. |
| DB and process failure | Scheduler early errors could abort child tasks without orderly explicit draining. | Lease/persistence failure always cancels and reaps every child before service exit. PostgreSQL lease-backend termination and a complete server outage both fail-stop and recover checkpointed jobs after restart. Startup/idle/total worker deadlines are exposed; total deadline fails with a useful error. |
| Spool startup trace | Startup cleanup could otherwise be only ephemeral output. | Each managed project's startup report is persisted as structured `dataset.spool.cleanup` audit details; failure has a credential-free fixed action. Preparation cleanup uses existing durable job events. |

Files: `crates/local-ai/src/api.rs`, `api/{db,deployments,uploads}.rs`, `src/main.rs`, migration `0004_runtime_hardening.sql`, `docs/architecture/http-api.md`, `docs/implementation/job-lifecycle.md`; regression script `tests/e2e/verify_runtime_hardening.py`. Worker supervision and data implementation are supplied by the separately owned lead/data commits.

The independent reviewer `/root/review` identified two integration defects during source review: source preparation could bypass registration and validation helpers needed shared resource permits. Both were corrected before core commit `d802710`; the new script checks both failure paths. Final independent release acceptance belongs to the lead/reviewer and must use the integrated candidate.

## Executed checks

- `cargo fmt --all -- --check`: passed (`format.log`).
- `cargo clippy --locked --workspace --all-targets -- -D warnings`: passed (`clippy.log`).
- `cargo test --locked --workspace`: 16 unit +10 worker-lifecycle tests passed (`rust-tests.log`).
- `cargo build --locked --workspace`: passed (`build.log`).
- `uv sync --locked --python 3.12`: passed with this worktree installed editable (`worker-environment.log`).
- `python tests/e2e/verify_api.py --binary target/debug/local-ai --verify-tls` against a new real PostgreSQL database: passed the unchanged API, numerical worker, restart, download, deployment and TLS/rotation tests (`api-full-regression.log`).
- `python tests/e2e/verify_runtime_hardening.py --binary target/debug/local-ai --baseline-binary /home/boxd/.cache/local-ai-independent-audit/source/target/debug/local-ai`: passed17 real fault/recovery cases (`real-fault-matrix.log`). This invokes actual CPU training workers, PostgreSQL, sockets and process termination. It does not substitute simulated numerical workers.
- Ruff lint/format on the new test script: passed (`regression-quality.log`).

The fault matrix proves schema3→4 migration/source import and data-preserving rollback by restoring a real pre-upgrade `pg_dump` backup and launching the audited binary. Binary-only rollback is intentionally not claimed. It also covers queue overflow/cancellation, four concurrent duplicate resumes (one additional start), quota reduction/history, missing/corrupted checkpoints, worker kill immediately after startup and during resume, database lease loss, complete database outage, and total deadlines. Upload cases include the exact original audit constraint, blocked preparation of unregistered data, actual write-permission failure, two active slow streams with overflow429 and periodic cleanup preservation, partial-upload SIGKILL, and SIGKILL during the filesystem-to-audit finalization transaction.

`real-fault-matrix-attempt1.log` records a harness invocation error: new CLI flags were initially supplied to the old audited binary. The harness was corrected to apply flags only to the candidate. The original passing12-case and expanded14-case transcripts are retained, followed by the final17-case pass; no product assertion was removed or relaxed.

## Limits

These are native Linux x86-64 tests on this VM, not native ARM64 or a distribution-wide certificate. Filesystem ordering uses successful file/directory fsyncs; a physical power-loss test was not performed. Enforced memory limits use virtual address space (`RLIMIT_AS`); strict aggregate resident-memory limits additionally require a service cgroup. Operator-managed audit/database retention remains necessary. A genuinely mismatched staged source remains hidden with a repair requirement; automatic recovery never overwrites an existing different file. The final integrated release still requires the lead's full regression, independent security review and external certification gates.
