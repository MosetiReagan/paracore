# Worker protocol v1

Rust invokes `python -m local_ai_worker` in the selected project workspace. The Python package must be installed in the selected interpreter. The worker receives one UTF-8 JSON line on stdin and writes newline-delimited JSON events to stdout. Diagnostics go to stderr.

Request example:

```json
{"version":1,"operation":"verify_dataset","workspace":"/absolute/project","threads":2,"spec":{"dataset":"datasets/demo"}}
```

Events have `version: 1`, `type` and `data`. Types are `progress`, `result` and `error`. A result or error ends the stream. Progress data uses operation-specific fields, and errors include a `message` string. Successful operations exit zero. Operations must keep paths inside the project workspace, reject unsafe inputs, and avoid loading executable artifacts. Rust must independently check framing, operation names, worker exit status and resource admission.

Operations and payload keys are documented as each implementation lands. The shared training input is a prepared directory containing a manifest, a tokenizer, and packed train/validation token blocks.

The normal operations are `prepare_dataset`, `verify_dataset`, `create_model`, `train`, `merge_adapter`, `evaluate`, `export_model` and `infer`. See the [dataset manifest](datasets.md), [training](../implementation/ml.md) and [model operations](../implementation/operations.md) documentation for specifications.

Both request and event lines are limited to 1 MiB. The Rust runtime uses the worker stdout only for protocol events, bounds stderr buffering, and clears inherited application credentials. The local subprocess inherits the operating-system identity of the CLI or API process. The internal `train_distributed_rank` operation is reserved for the coordinator. SSH coordination uses a separate lease and heartbeat protocol. [Distributed CPU training](../deployment/distributed.md)

Local worker supervision uses positive startup, idle and total deadlines (120 seconds before the first complete event, 900 seconds between complete events, seven days total by default). A partial frame does not renew the deadline. Timeout or process death produces a failed operation and the runtime reaps its process group. The API can configure these deadlines; direct CLI uses the documented defaults. These are event deadlines, so size workloads and the idle policy for the longest expected numerical step.

`cleanup_dataset_spools` is an allowlisted data maintenance operation. It reconciles exclusively locked, marked preparation staging directories, skips active locks and returns cleanup counts and bytes. The runtime invokes it after preparation termination when spools are present and during API startup. `validate_source` validates an unpublished uploaded source with its declared format before finalization.
