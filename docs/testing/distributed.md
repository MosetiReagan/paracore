# Distributed verification

Build the Rust runtime, install the pinned CPU worker, and run the independent coordinator check from the repository. The host must have Linux, Gloo and capacity for two one-thread ranks.

```bash
cargo build --locked
uv run --locked python tests/e2e/verify_distributed.py --binary target/debug/local-ai
```

The suite uses two local worker processes with separate input directories. It checks rank agreement, compares their model with a single process training on the same global batch, and sends SIGKILL to one rank after rank 0 publishes a checkpoint. To exercise recovery with separate worker directories, the test copies the surviving run and resumes both ranks. It verifies that the recovered tensors and loss exactly match an uninterrupted run, and that a dataset fingerprint mismatch causes both ranks to exit with no valid output.

The single-run loopback timing includes startup and checkpoints. It describes the local workload on that host and is unsuitable for estimating scaling across physical machines.
