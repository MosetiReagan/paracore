# Worker protocol v1

Rust invokes `python -m local_ai_worker` in the selected project workspace. The Python package must be installed in the selected interpreter. The worker receives one UTF-8 JSON line on stdin and writes newline-delimited JSON events to stdout. Diagnostics go to stderr.

Request example:

```json
{"version":1,"operation":"verify_dataset","workspace":"/absolute/project","threads":2,"spec":{"dataset":"datasets/demo"}}
```

Events have `version: 1`, `type` and `data`. Types are `progress`, `result` and `error`. A result or error ends the stream. Progress data uses operation-specific fields, and errors include a `message` string. Successful operations exit zero. Operations must keep paths inside the project workspace, reject unsafe inputs, and avoid loading executable artifacts. Rust must independently check framing, operation names, worker exit status and resource admission.

Operations and payload keys are documented as each implementation lands. The shared training input is a prepared directory containing a manifest, a tokenizer, and packed train/validation token blocks.
