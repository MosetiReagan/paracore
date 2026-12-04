# Security closure

The [original security audit](../audit/SECURITY_AUDIT.md) remains unchanged. These results cover the documented single-operator Linux service and the tested x86-64 configurations. They are not a multitenant sandbox certification or a universal security guarantee. Independent QA/Security Reviewer `/root/review` is separate from product implementers.

## Corrected findings

| Finding | Implemented boundary | Executed evidence |
|---|---|---|
| D06 / High input integrity | Reject incompatible tokenizer behavior before publication; exact identity/configuration/vocabulary/special IDs; full token packing and document provenance | Exact original 95-token case, long/short/both-split controls, forgery checks and independent real CLI gate pass. [Data record](DATA_REMEDIATION.md). |
| S04 / Medium upload/audit inconsistency | Validated/fsynced private stages; DB ready state and audit commit together; immutable hash-checked source visibility; recoverable/idempotent finalization | Original forced audit failure, storage/DB faults, actual partial/finalization process death, corruption, aliases and overlapping active retry cases pass independently. [Runtime record](evidence/runtime/RUNTIME_REMEDIATION.md). |
| D07 / Medium raw text retention | Owner markers/flocks through publication, active-safe cleanup, bounded explicit retention, crash/startup reconciliation and auditable outcomes | Real SIGINT, worker/supervisor SIGKILL, active-stage control and retention tests pass. Markerless historical stages are inventoried for reviewed quiescent cleanup. [Dataset lifecycle](../docs/architecture/datasets.md). |
| D08 / Medium aggregate raw-spool budget | Safely retained project writer lock bounds mutable ingestion; current aggregate usage is rechecked before allocation and raw data growth is bounded | Five-process race reproduced; correction/timeout/death/unsafe-file tests and independent affected-code suite pass. Per-request policy and consistent-limit requirement are explicit. [Continuation](evidence/data/CONTINUATION_REVIEW.md). |
| D05 / Low semantic manifest | Reconstruct physical framing/counts/token hashes and validate provenance/configuration/count algebra | Original refreshed-fingerprint forgery and algebraically consistent metadata forgery rejected; original-source authentication limits documented. [Data record](DATA_REMEDIATION.md). |
| S03 / Low denial logging | Fixed durable auth-failure action; no headers/body/query/token/key fingerprints; credential-free diagnostic if persistence fails | Real valid/invalid/missing auth and denial-log/secrecy assertions pass. [Runtime policy](../docs/implementation/job-lifecycle.md). |
| S07 / Medium local GGUF HTTP origin boundary | Explicit same-origin middleware in the pinned server, beyond loopback binding | Actual hostile/null preflight has no CORS grant; simple/JSON cross-origin POST, cross-site metadata, different-port origins and hostile/rebinding Host requests get 403; trusted local/same-origin generation succeeds. Independent standalone HTTP probe also passes. [ML record](ML_REMEDIATION.md). |
| Q03 / Medium regression-gate integrity | Explicit Bash/pipefail for every CI test-to-tee pipeline, retained test logs and pinned audited baseline rollback check | Negative fixture demonstrates masked exit 0 before and actual exit 23 after; actionlint/source dependency review passes. Hosted execution is still unavailable. [CI probe](evidence/release/ci-pipeline-failure-probe.log). |
| R11 / Medium database availability | Application deadlines cover database phases; scheduler cancellation reaps workers before one capped shutdown-persistence budget; terminal retry preserves acknowledged state/audit uniqueness | Independent original stopped-backend case, all ten real deadline/control scenarios and an additional completed-result shutdown/uncertain-acknowledgement case pass. Bounded auth denial still returns 401 without credential logging. [Original retest](evidence/review/final-stalled-postgres-independent.log), [deadline controls](evidence/review/final-database-deadlines-independent.log), [completion control](evidence/review/final-completed-result-independent.log). |

The numerical GGUF abort, native group-lifetime defect and reserved-token inference mismatch also affect reliability/integrity; their exact corrections, independent checks and historical evidence limits are recorded in [the defect register](DEFECT_REGISTER.md) and [ML record](ML_REMEDIATION.md). R11's independent stopped-session test covers a different failure from the earlier fast-failing whole-database outage tests. Client deadlines cannot repair PostgreSQL or prove that a timed-out transaction rolled back.

## Verified controls

- API defaults to loopback; nonloopback startup requires explicit remote opt-in, TLS and the bearer credential. Real TLS trust, old-token rejection after rotation and insecure-startup refusals passed.
- Owner-only regular token files, symlink/path traversal refusal, project namespaces, no-overwrite source publication, artifact attachment behavior and recorded content integrity passed real interface checks.
- Workers use isolated Python, a private process group, no-new-privileges, bounded protocol frames/diagnostics and cleared inherited application credentials. Actual `/proc`/environment and cancellation/reaping checks supplement controlled protocol tests.
- Queue, CPU and worker permits are bounded. Concurrent workers require enforceable virtual-address limits whose reservations fit the memory budget. Strict resident-memory isolation additionally requires a service cgroup; reservation alone is not presented as kernel enforcement.
- Checkpoint/model/optimizer tensors use Safetensors plus validated scalar metadata, rather than executable pickle artifacts. Corruption rejects or falls back only to an earlier committed valid checkpoint; all-corrupt state fails.
- Source packages validate inventory/content/checksums and reject tested credential/data/weight/link paths. Historical evidence remains in Git and is excluded from releases. A filename policy cannot find every arbitrarily named secret; source review remains necessary.

## Dependency results

Fresh recorded 2026-12-04 scans report **zero known affected dependencies** within their scopes: Rust OSV querybatch covers 229 registry versions, pinned uv 0.13.7 scans 36 dependencies, and npm's 302-entry scope reports zero known advisories. The logs retain lockfile hashes and actual advisory responses. [Rust](evidence/release/final-osv-audit.log), [Python](evidence/release/final-uv-audit.log), [npm](evidence/release/final-npm-audit.log). These are actual advisory results at execution time, distinct from application-level security tests and from future advisory coverage.

## Threat model and remaining assurance limits

One bearer token administers the instance and all its projects. Python shares the service UID; an operator-controlled interpreter/workspace is required. A hostile local process with that identity is outside the isolation promise. Run as a dedicated unprivileged account.

Origin-less local GGUF clients are intentionally trusted and do not inherit Rust API bearer authentication. Remote GGUF serving requires an authenticated TLS proxy. Gloo has no independent channel authentication/encryption and requires the documented trusted private network; SSH control uses pinned host keys.

Cleanup unlinks files; physical erasure from SSD/COW/snapshots/backups is not promised. Use encrypted storage and deliberate backup/snapshot retention where those copies matter. Audit/database retention and disk headroom remain operator responsibilities. Database and project artifacts must be backed up/restored together; binary rollback across schema changes requires the matching DB backup.

No physical power-loss test, native ARM64/legacy-controller run or successful hosted CI execution is claimed. Final independent disposition and product hashes are recorded in [the release report](RELEASE_CANDIDATE_REPORT.md); release certification remains blocked until its outstanding gates are actually executed.
