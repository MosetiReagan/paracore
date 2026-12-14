# HTTP API v1

Start `paracore serve` with an owner-only token file, a workspace and a PostgreSQL connection in `DATABASE_URL`. The default listener is `127.0.0.1:8020`. Non-loopback binding requires `--allow-remote --tls-cert PATH --tls-key PATH`. Supply `Authorization: Bearer TOKEN` on every `/api/v1` request. `GET /healthz` is public. The API has one operator security domain.

| Method | Path under `/api/v1` | Behavior |
| --- | --- | --- |
| GET | `/hardware`, `/settings` | Live Linux resources and configured admission limits |
| GET | `/pipeline` | Latest CLI pipeline snapshot, or JSON `null` if unconfigured or missing |
| GET, POST | `/projects` | List projects or create with `{"name":"Example"}` |
| PUT | `/projects/{id}/sources/{filename}` | Upload a raw TXT, CSV, JSONL or Parquet stream into `sources/` |
| GET | `/projects/{id}/artifacts` | List files and directories up to eight levels and 5,000 entries |
| GET | `/projects/{id}/artifacts/{path}` | Stream a project file as an attachment |
| GET, POST | `/projects/{id}/jobs` | List jobs or submit `{"operation":"train","threads":1,"spec":{…}}` |
| GET | `/jobs/{id}` | Current status, latest progress, result and error |
| GET | `/jobs/{id}/events?after=0` | Up to 200 progress events in cursor order |
| POST | `/jobs/{id}/cancel`, `/jobs/{id}/resume` | Cancel queued/running jobs or resume eligible training |
| GET, POST | `/projects/{id}/deployments` | List or register a named model with `{"name":"Text","model":"runs/demo/model","dataset":"datasets/demo"}`; dataset is optional for models with a tokenizer |
| PATCH | `/deployments/{id}` | Enable or disable an existing deployment with `{"enabled":true}` |
| POST | `/deployments/{id}/generate` | Queue inference with `{"prompt":"Example","threads":1}`; optional keys are `max_new_tokens`, `temperature` and `seed` |

Job writes return the accepted resource so callers can poll its UUID. States are `queued`, `running`, `succeeded`, `failed`, `canceled` and `interrupted`. A project runs at most one worker at a time. The global scheduler admits workers within configured job and CPU thread budgets. Optional per-worker virtual memory enforcement uses Linux `RLIMIT_AS`.

The registry and audit log live in PostgreSQL. The scheduler takes a PostgreSQL advisory lock and a Linux file lock on the workspace. Use one database per managed workspace. The workspace binding records its absolute path. Keep that path stable when restoring a backup, or migrate the binding deliberately with the service stopped. Back up the database and project directory together.

## Pipeline monitoring

Set `serve --pipeline-status-file PATH` or `PARACORE_PIPELINE_STATUS_FILE` to the same absolute path as the inventory's `status_file`. Place the file in a private directory outside the served dashboard. The authenticated, read-only `GET /api/v1/pipeline` endpoint reads this path on each request, returns `Cache-Control: no-store` and accepts no path input. A malformed or unreadable file, symbolic link, nonregular file or snapshot larger than 64 KiB returns 503 without disclosing file contents.

Version 1 reports `updated_at` in Unix seconds, `state` (`planned`, `running`, `completed` or `failed`), `step`, `steps`, nullable `loss` and 2–64 `workers`. Each worker includes its zero-based rank, transport, assigned threads, parameter count, zero-based layer range with an exclusive end, estimated bytes and nullable RSS and CPU usage. CPU usage of 100% represents one logical CPU. Count effective threads and total and available RAM once per `host` alias such as `host-1`. These capacities reflect planning time. Use the timestamp to identify stale runs. CLI pipelines run independently of the PostgreSQL job scheduler.

## Recovery and deadlines

After an unexpected service exit, the scheduler checks interrupted training for the published run metadata and requeues recoverable jobs. The worker verifies checkpoint digests and selects the newest valid checkpoint. Automatic recovery is bounded to the first three attempts. After a deliberate service stop, resume an interrupted job in the API or dashboard. An in-flight successful publication wins over a late cancellation.

The hardened API adds `GET /queue` for active/queued counts and limits and `GET /projects/{id}/uploads` for durable upload states and repair requirements. `PUT` accepts an optional `Idempotency-Key`; a matching completed retry returns 200, a new successful upload returns 201, and another immutable filename collision returns 409. Queue and upload capacity exhaustion returns 429. Historical jobs are revalidated after capacity changes instead of staying silently queued. See [job and upload recovery](../implementation/job-lifecycle.md) for transition rules, reservations, deadlines, fault handling and security events.

`--database-timeout-seconds` defaults to 10 and bounds application-side database phases and ordinary API handlers independently of PostgreSQL's own statement timeout. A timed-out authenticated request returns 503; inspect persisted state before retrying a write because its commit acknowledgement may be uncertain. Authentication denials remain 401 even when their audit deadline expires. Raw upload streaming and numerical validation keep their separate 300-second policy; their registration, staging and final audit transactions use the database deadline. Settings expose the configured database deadline.
