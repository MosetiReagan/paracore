# Distributed verification

Build the Rust runtime, install the pinned CPU worker, and run the independent coordinator check from the repository. The host must have Linux, Gloo and capacity for two one-thread ranks.

```bash
cargo build --locked
uv run --locked python tests/e2e/verify_distributed.py --binary target/debug/paracore
```

The suite uses two local worker processes with separate input directories. It checks rank agreement, compares their model with a single process training on the same global batch, and sends SIGKILL to one rank after rank 0 publishes a checkpoint. To exercise recovery with separate worker directories, the test copies the surviving run and resumes both ranks. It verifies that the recovered tensors and loss exactly match an uninterrupted run, and that a dataset fingerprint mismatch causes both ranks to exit with no valid output.

The single-run loopback timing includes startup and checkpoints. It describes the local workload on that host and is unsuitable for estimating scaling across physical machines.

## DDP worker regressions

```bash
uv run --locked pytest -q tests/test_distributed.py tests/test_ddp.py
```

The additional DDP checks observe actual asynchronous gradient-bucket reductions
and compare normalized gradients before clipping with a single global-batch
reference. They exercise accumulation, natural empty epoch-tail ranks,
padding-only ranks, globally empty targets, and adapter-only training. A
three-rank test forces multiple buckets, interrupts a rank after checkpoint
publication, and requires exact restored model, Adam and per-rank RNG tensors.
It also verifies that the zero-row bucket preparation pass preserves weights and
RNG state, clears gradients, and performs no gradient network transfer. Existing
fresh-process Gloo group/thread cleanup assertions remain in place.

For performance, `tests/e2e/benchmark_distributed.py --help` lists model, context,
rank-count, global-batch and source-root settings. Keep workload and thread
budgets identical when comparing reducer implementations. The harness records
worker-source hashes and rejects source drift during a run; it also reports
complete process wall time separately from optimizer-update throughput.
