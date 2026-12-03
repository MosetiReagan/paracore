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

## Continuation verification (2026-12-03)

The earlier lead session stopped at its turn limit during integration. The runtime worktree was clean at `80d50b4`; commits `d802710` and `80d50b4` had not yet been integrated. The lead integrated them with the remaining specialist work into candidate `b9e0b48b1175a52443ddc6f268ded7e5db1068ec`. This continuation adds regression probes and evidence; it changes no runtime product behavior.

| Execution | Actual outcome and evidence |
| --- | --- |
| Runtime-worktree format, strict Clippy, locked Rust tests and build | Passed; 16 unit tests and 10 lifecycle tests. `continuation-{format,clippy,rust-tests,build}.log`. These counts describe the runtime worktree, not the lead's independently rerun larger integrated suite. |
| Original 17-case runtime fault matrix, including the audited schema-3 binary for rollback | Passed again; `continuation-real-fault-matrix.log`. |
| Expanded 19-case matrix against immutable integrated candidate | Passed; `continuation-integrated-19-cases.log`. A copied integrated binary and `git archive b9e0b48` source snapshot were used with a fresh locked environment, so concurrent specialist edits could not change the running worker. The log retains candidate, binary, harness and worker-source hashes and verifies CPU-only PyTorch. |
| Genuine training-progress backlog plus complete PostgreSQL outage | Passed twice; `backlogged-outage-first-probe.log` and `backlogged-outage-candidate.log`. PostgreSQL deliberately delayed a real progress INSERT while the numerical worker advanced durable checkpoints 128→512, exceeding the 256-event channel capacity. After the database stopped, the service exited with an error in 0.102 seconds and the Python worker was reaped. Restart reconciled the job, resumed its real checkpoint and handled cancellation. No speculative shutdown change was necessary. |
| Added Python regression-script lint and format | Passed; `backlogged-outage-candidate.log`. The initial formatting-only check output is retained in `continuation-backlog-format-initial.log`; applying Ruff formatting changed no assertions. |

The integrated binary SHA-256 was `511d22f8963f0d21d6794d03a3756fef8271bf46da51d5d8ad33b400c099faaa`. The Linux x86-64 hardware snapshot is `continuation-hardware.json`. Model weights, checkpoints, databases, generated token files and raw source fixtures remain outside Git.

The added matrix probes independently examine two proposed bypasses. `./sources/audit-fault.txt` cannot consume staged content: although admitted as a job, the worker's path contract rejects its dot component before reading and no dataset is published. `sources/../sources/...` and duplicate-slash aliases are rejected by API admission. Concurrent staged retries use distinct private stream files. One retry's completion and a periodic recovery sweep leave another still-streaming file intact; only the already validated original bytes can become ready, and exactly one final upload audit event is committed. Both invariants passed without changing the existing upload guard or loosening path rules.

Run the added standalone backlog check with `uv run --locked python tests/e2e/verify_runtime_backlog.py --binary target/debug/local-ai` from the repository root. Like the full runtime matrix, it requires local PostgreSQL 16 tools, creates and destroys its own disposable cluster, and exercises real CPU workers. Independent QA owns the separate final integration/security acceptance. These results certify neither later Python-only changes nor the unavailable native ARM64, other distribution hosts, 16-core performance tier or hosted CI execution.

## R11: nonresponsive database backend (2026-12-03)

Independent review identified a distinct failure missed by the successful complete-database-stop checks above. A real PostgreSQL backend was stopped with SIGSTOP during the progress INSERT, after that transaction had locked its job row. Other database sessions remained usable, but the stopped backend could not run PostgreSQL's own statement timeout. SIGTERM then left the runtime and genuine training worker alive after twelve seconds. The author independently reproduced this unchanged negative on exact integrated source `d98b4b5dbeed6c4fd765b5c9112337c0c78aefd7`, binary SHA-256 `63b3d00c6f15496f95fdc2231a9048d329ad9f690d5e2aa67f7309c22361a4a2`; transcript `stalled-postgres-before-d98b4b5.log`. Every stopped backend belonged to a disposable cluster and was resumed in finally before cluster cleanup.

The correction changes only `crates/local-ai/src/api.rs` and `api/uploads.rs`: configurable application database deadlines (default ten seconds), cancellation-aware scheduler waits, child reaping before one capped five-second final-state flush, completed-result retention across canceled acknowledgements and idempotent terminal-state retry. Ordinary HTTP/auth waits and logical upload database phases are bounded. The short deadline excludes raw streams, numerical upload validation and legacy numerical validation. No model, tokenizer, dataset format, database schema, dependency or existing acceptance assertion changed. The exact original independent stopped-backend script passed with default settings: runtime exit/reaping in 5.029 seconds (`stalled-postgres-after-default.log`).

`tests/e2e/verify_database_deadlines.py` adds ten real PostgreSQL/CPU fault and control cases. On final API patch binary SHA-256 `f8ece896ec78a6e7980c3f3fbbe311fad5ed9f238daa9ebc9612cc28e5032a9c`, all ten passed (`database-deadlines-full.log`):

- Default-policy stopped progress backend plus SIGTERM: worker reaped, normal exit in 5.080 seconds.
- Two-second configured client deadline, stopped progress backend, other database sessions healthy: automatic fail-stop in 3.976 seconds, reaping and genuine checkpoint recovery.
- Stopped ordinary HTTP SELECT: actionable 503 and subsequent recovery.
- Stopped auth-denial audit: bounded 401, fixed diagnostic, no test credential in logs.
- A valid stream lasting 2.4 seconds exceeds that configured two-second database deadline and still publishes correct bytes, verifying that streaming/validation use their independent policy. This is not a claimed full 300-second timing measurement.
- Stopped upload registration: 503, no source publication, successful clean retry after database restoration.
- Stopped final upload audit: physical name remains hidden/staged, then exact bytes and exactly one success audit become ready after restoration.
- Stopped queue admission: bounded fail-stop; restart executes the accepted job once, with one attempt and a genuine checkpoint.
- Healthy graceful shutdown: actual worker reaped and durable interrupted state persisted normally.
- Stopped startup recovery of a deliberately constructed stale running row backed by a genuine checkpoint: bounded exit; restored database resumes that checkpoint. Existing separate fault tests cover actual runtime SIGKILL.

The new harness's first attempt had an over-specific diagnostic-text assertion: either PostgreSQL's five-second query error or the aggregate five-second client deadline can win during shutdown flushing. Its trace is retained in `database-deadlines-attempt1-harness.log`. The predicate now checks the fixed final-persistence diagnostic, while the unchanged twelve-second bound, reaping, actual backend stop and positive-step checkpoint requirements remain. The independent original negative/positive probe is unchanged. The author also ran strict Clippy, Rust format/build and all 27 integrated Rust tests successfully. The unchanged full API/TLS suite passed (`database-deadlines-api-tls.log`), the unchanged 19-case fault matrix passed (`database-deadlines-runtime-regression.log`), and the unchanged genuine progress-backlog/outage/recovery probe passed (`database-deadlines-backlog-regression.log`). Independent final review and the lead's integrated release verdict remain separate gates.

Run `uv run --locked python tests/e2e/verify_database_deadlines.py --binary target/debug/local-ai`. It uses the same local PostgreSQL 16 tools and disposable-cluster ownership as the other runtime suites. Its optional `--python` and `--postgres-bin` arguments select the installed worker and PostgreSQL tools. Client timeouts do not repair PostgreSQL or guarantee that an unacknowledged write rolled back; the documented state inspection and database-restoration requirements still apply.
