# Job and upload recovery

The Rust scheduler owns job state, the PostgreSQL lease and a file lock on the managed workspace. A worker cannot register itself, enqueue work or change a job state. State transitions and their audit events commit in one transaction.

| Current state | Event | Result |
| --- | --- | --- |
| queued | resource claim | running, increment attempt |
| queued | cancel | canceled |
| queued | incompatible capacity or queue deadline | failed, actionable error |
| running | completed publication | succeeded, even if cancel raced with publication |
| running | worker exit/protocol error/deadline | failed, bounded error |
| running | requested cancel | canceled after worker reaping |
| running | graceful service stop | interrupted (or canceled if requested) |
| stale running after restart | canceled request | canceled |
| stale running after restart | training with checkpoint, compatible resources, queue capacity, fewer than three attempts | queued with resume |
| stale running after restart | other | interrupted with recovery requirements |
| failed/canceled/interrupted training | admitted manual resume | queued with original spec plus resume |
| queued/running resume | duplicate resume | same job; no additional execution |

Resume revalidates CPU limits before updating state and refuses a missing run/checkpoint. The numerical worker validates every checkpoint digest, original run metadata, dataset/tokenizer identity, optimizer, scheduler and RNG state. It falls back only to a previously published valid checkpoint; corruption or missing state never silently restarts training. Manual recovery is explicit; automatic restart recovery stops after three starts. Queued records whose limits are no longer compatible become failed with a reason. They are preserved for inspection and can be resumed after capacity is restored.

Queue admissions use a database transaction advisory lock shared by ordinary jobs, deployment generation, resume and claims. `--max-queued-jobs` defaults to 256, separate from `--max-jobs` running operations. Overflow is HTTP 429. Historical queue overflow becomes a failed record with its original spec preserved. `--max-queue-wait-seconds` defaults to 86,400; a queued or resumed job cannot wait forever for resources. FIFO order applies within available capacity; one project executes one scheduled job at a time.

CPU, simultaneous worker and memory reservations are shared by scheduled jobs and source validation workers. `--worker-memory-reservation-bytes` defaults to 512 MiB; when a virtual address-space limit is configured, its larger amount becomes the reservation. The scheduler memory budget defaults to 80% of initially available memory and can be set with `--scheduler-memory-budget-bytes`. Actual headroom is checked again before scheduled launches. Configurations with `--max-jobs > 1` must set `--worker-memory-limit-bytes`; startup rejects earlier unrestricted concurrent-worker configurations with a precise migration message. This ensures the sum of enforced worker virtual-address limits fits the scheduler memory budget, including upload validators. A reservation is admission accounting, not a resident-memory kernel limit: existing cgroup limits apply and `--worker-memory-limit-bytes` adds `RLIMIT_AS`. The numerical worker also estimates model/training allocations before creating tensors. Use a service cgroup for strict aggregate resident-memory enforcement.

The API exposes current counts and configured limits at authenticated `GET /api/v1/queue`. Worker startup, idle-frame and total deadlines default to 120 seconds, 900 seconds and seven days. Configure the matching `--worker-*-timeout-seconds` options for longer legitimate operations. Partial protocol bytes do not renew idle time. Upload streams have a separate 300-second deadline, source validation is bounded by that deadline, and at most two upload streams are accepted concurrently (`--max-concurrent-uploads`). Full validation capacity returns HTTP 429 and the client can retry the upload.

A PostgreSQL lease or persistence failure makes the scheduler fail-stop. It cancels and reaps all children before releasing its workspace lock. The service exits with the error; a process manager can restart it when the database is available. Requests cannot create a competing scheduler while the old process owns either lock. Startup reconciles the persisted running state. `/healthz` checks database availability and returns HTTP 503 if it is unavailable; health output does not expose connection details.

Uploads have `receiving`, `staged`, `ready` and `failed` states in PostgreSQL. Private source staging files hold the stream until size limits, complete format validation, exact bytes/SHA-256 checks and file fsync succeed. Text, CSV and JSONL require valid UTF-8 and valid record structure; Parquet is actually decoded, including every row group. A durable staged record precedes a non-overwriting hard-link publication. The final `ready` change and `source.upload` audit event commit together. Artifact listing/download and dataset preparation require a ready source, so a crash or DB audit fault cannot expose a merely published name as a complete upload. Downloads also check the recorded checksum. Uploaded sources are raw records; the prepared dataset applies its configured content column, cleaning and filters.

The authenticated `GET /api/v1/projects/{id}/uploads` endpoint reports source state, expected size/checksum and recovery error. An audit finalization fault leaves `staged`, hidden bytes that can be retried or reconciled. Startup and the periodic five-second sweep finish verified staged files, fail interrupted receiving rows, and remove private orphan files without touching live upload IDs. A staged integrity mismatch remains hidden with a repair requirement; restore the expected bytes or use a different filename. The service preserves original source bytes and never overwrites an existing different source.

A ready filename is immutable: another ordinary PUT returns HTTP 409. A printable 1–128 byte `Idempotency-Key` enables a retry to return HTTP 200 if both its key and entire content match the ready upload. Only the key's SHA-256 is stored. A retry of staged content without a key can also finish finalization after the fault is removed. Different contents are rejected. Interrupted/invalid attempts are marked failed and may be retried. A failed request does not prove the final database commit failed: inspect the upload endpoint or retry with the same key.

Upgrading from earlier releases imports existing complete source files after validating their contents, recording checksum/size and a `source.import` event. Invalid legacy files remain on disk and unregistered for operator repair. Database and project directory backups must be restored together. Schema version 4 adds the upload registry and structured audit details; binary rollback to an earlier schema requires restoring the matching database backup.

Authentication denials create a durable fixed `auth.failure` event. No token, header, query string, body, token hash or idempotency key is included. If audit persistence itself fails, a fixed credential-free diagnostic is emitted and access remains denied. Treat audit retention and PostgreSQL disk headroom as operator-managed data. Startup dataset-spool cleanup outcomes are retained as `dataset.spool.cleanup` structured audit details; cleanup failures produce `dataset.spool.cleanup_failed` and a diagnostic. Live preparation cleanup is captured in job events.
