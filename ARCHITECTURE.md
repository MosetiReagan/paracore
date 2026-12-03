# Architecture

The Rust runtime owns host profiling, resource admission, worker process execution, job state, the CLI, and the authenticated HTTP API. PostgreSQL stores application metadata. Large artifacts stay on a local filesystem under project directories. The React application uses the [HTTP API](docs/architecture/http-api.md). Direct CLI operations can use a local workspace without starting the API.

An isolated Python process owns the numerical operations and tokenizer/data dependencies. Rust and Python share a versioned process protocol. Workers receive one request, use CPU tensors, and report structured progress, results and errors. See [Worker protocol](docs/architecture/worker.md).

Single-machine training, durable checkpoints and tested recovery precede distributed coordination. See [ADR 0001](docs/decisions/0001-worker-process.md) for the process boundary.

The deployment registry points to managed model paths and queues inference through the same scheduler. The CLI can export GGUF for local llama.cpp serving. Gloo synchronizes CPU ranks over a private network with rank-zero checkpoint publication. See the [distributed worker contract](docs/implementation/distributed-worker.md).
