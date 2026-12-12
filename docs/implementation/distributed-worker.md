# Distributed CPU worker

The Python worker protocol includes an internal `train_distributed_rank` operation
for trusted process coordinators. Each participating CPU worker executes the same
training spec, plus these fields.

| Field | Meaning |
| --- | --- |
| `rank` | Zero-based rank. Rank 0 owns the output run. |
| `world_size` | Number of participating ranks from 2 to 64. |
| `master_addr` | DNS hostname or IP address reachable by all ranks. |
| `master_port` | Rendezvous TCP port from 1024 to 65535. |
| `timeout_seconds` | Gloo initialization and collective timeout, default 60, range 10 to 600. |
| `interface` | Optional local Linux network interface for Gloo. |

All ranks read matching prepared dataset and model artifacts. They exchange hashes
of the training configuration, PyTorch version, CPU thread count, and input artifact
manifests before starting. The worker reads a bounded global batch from Parquet
and each rank consumes a different contiguous subset. `batch_size` is per rank.
The gradient collective sums gradients of the token-loss sum and the number of
non-padding target tokens. All ranks divide by that global count before clipping
and updating their local model with the same optimizer step.

The agreement digest also includes the gradient-reducer identity. Mixed manual
and DDP peers therefore reject one another before entering incompatible
collectives. This handshake-only identity is excluded from stored run metadata
and checkpoint fingerprints so existing checkpoint artifacts remain loadable.

CPU gradient synchronization uses native PyTorch `DistributedDataParallel` (DDP)
over Gloo. DDP groups gradients into buckets and can overlap asynchronous bucket
all-reduces with the remaining backward computation. A SUM communication hook
preserves the token-weighted objective; DDP's default rank averaging would not
match the worker's existing global-token normalization. The first `grad_accum - 1`
forward/backward microbatches run inside `no_sync()` and the final microbatch
synchronizes the accumulated gradients. Empty or all-padding local batches still
participate in distributed backward so peers cannot be left waiting for a bucket.

The optimizer, checkpoint writer and final artifact publisher retain the original
decoder, not the DDP wrapper. Checkpoint tensor names and optimizer state keep
their existing format. Model parameters, gradients and optimizer state are still
replicated on every rank: distributed execution does not pool host RAM.

Before fresh training or checkpoint restoration, DDP runs a deterministic
zero-row forward/backward pass to establish its bucket order. Its provably zero
gradient futures complete locally without network reduction. The pass preserves
the rank's CPU RNG and model weights and clears gradients before restoration.
This avoids fresh-versus-rebuilt bucket rounding differences on a resumed update.

Every rank reports progress after each completed optimizer update so its worker
supervisor can enforce startup and idle deadlines while training continues.
Rank 0 publishes checkpoints and the final model or adapter. A distributed
checkpoint contains the common training state plus every rank's CPU RNG state. Ranks
resume the same checkpoint and data cursor with the same rank count and settings.
Each nonzero rank needs read access to rank 0's run metadata and committed checkpoints
for recovery, through shared storage or an identical operator-managed copy. Fresh
training allows separate local copies of matching input artifacts. A peer failure
interrupts the update at a collective, preserving previously committed checkpoints.
The coordinator can relaunch every rank with `resume: true`.

Gloo transport is unauthenticated and unencrypted. Use a trusted private network
with firewall rules restricting the rendezvous and worker peer ports to the
participating hosts. `interface` selects the peer traffic interface. TCPStore can
listen on multiple interfaces. Restrict the rendezvous port with the host firewall.
Treat the hosts and rank processes as one trust boundary.

Worker tests on Linux x86-64 with PyTorch CPU 2.15.0 run over loopback with
separate input workspaces, compare equivalent single-process global-batch
training, and verify rank-loss recovery. Three-rank forced-multiple-bucket
regressions compare restored model, optimizer and per-rank RNG tensors exactly.
Other checks cover bucket communication frequency, direct normalized gradients,
empty/padding-only ranks, LoRA and configuration disagreement. Run
`uv run --locked pytest -q tests/test_distributed.py tests/test_ddp.py` to reproduce
these checks. Rank 0 reports its own process RSS and CPU time.
`tokens_per_second` is global token count divided by rank 0's update wall time.

Each rank destroys its Gloo process group before returning a successful worker
result. The worker initializes PyTorch's public distributed-autograd helpers before
creating that group: the pinned library otherwise captures a live default group
in import-time function defaults during AdamW's lazy imports, retaining native
threads until interpreter shutdown. A fresh-process regression requires both
group release and native Gloo/TCPStore thread cleanup before publishing success.
Rank failure and recovery tests continue to require genuine process exit statuses
and exact restored model tensors.
