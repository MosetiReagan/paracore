# Two-VM Gloo verification

This run used two Ubuntu 24.04.5 x86-64 KVM guests reporting AMD EPYC. Rank 0 ran on a four-vCPU guest provisioned with 16 GiB and kept its dataset and checkpoints on tmpfs. Rank 1 ran on an eight-vCPU guest provisioned with 32 GiB and read a verified copy of the data from ext4. Each rank used a single CPU thread with PyTorch 2.15.0+cpu and PyArrow 24.0.0.

The coordinator registered rank 1 over OpenSSH with a pinned host key and an ephemeral public key restricted to the coordinator's private address. Gloo used TCP over the two guests' private Ethernet interfaces.

## Recovery

A test sent SIGKILL to rank 1 after rank 0 published the step-2 checkpoint. The coordinator surfaced the rank failure. The operator copied the rank-0 run directory, including its checkpoint and run metadata, into the distinct rank-1 workspace and restarted with `"resume": true`. Resumed and uninterrupted two-rank jobs each processed 12,144 global tokens in 32 optimizer updates, recorded loss of 3.667436768, and produced byte-identical final `model.safetensors` files.

The SSH lease was also exercised with an Ubuntu container on a separate bridge network. The remote interpreter started after a controlled 21-second wait and the job completed with 5-second coordinator heartbeats. A second authenticated session kept its stdin connection open without sending heartbeats. The server reported lease expiry after the 20-second deadline and reaped the live worker.

## Scaling sample

| Setting | One rank | Two VMs, one rank each |
| --- | ---: | ---: |
| Threads per rank | 1 | 1 |
| Examples per rank per microbatch | 32 | 16 |
| Optimizer updates | 32 | 32 |
| Global tokens | 12,144 | 12,144 |
| Training loop elapsed | 0.455524 s | 1.241776 s |
| Full CLI wall time | 3.351 s | 4.642 s |
| Training throughput | 26,659.41 tokens/s | 9,779.54 tokens/s |
| Training cadence | 70.25 steps/s | 25.77 steps/s |
| Peak RSS by rank | 465,760,256 bytes | 467,734,528 and 499,191,808 bytes |

Two-rank loop throughput was 0.367× single-rank throughput, giving 18.34% efficiency against the two-thread budget. This was one sample of a 48-wide Transformer and includes checkpoint publication during the training loop. Full wall time includes SSH registration, worker startup, training, and teardown.

## Reproduce

Generate the same 48 records from the `dataset()` fixture in [test_training.py](../../tests/test_training.py), with vocabulary size 64, block size 6, and validation fraction 0.2. Transfer the prepared dataset directory to the peer and verify its manifest. Use the inventory format in [Distributed CPU training](../deployment/distributed.md).

Run two ranks with this training spec and one thread each.

```json
{
  "dataset": "packed",
  "output": "two-rank",
  "steps": 32,
  "batch_size": 16,
  "grad_accum": 2,
  "seed": 77,
  "checkpoint_every": 2,
  "activation_checkpointing": true,
  "config": {"d_model": 48, "n_heads": 4, "n_layers": 2, "d_ff": 64, "dropout": 0.2}
}
```

Run a single CPU worker with `paracore run --workspace DIR --spec SPEC.json --threads 1 train`, changing `batch_size` to 32 and choosing a fresh output directory. Record wall time around both commands. Compare the single result's `seconds`, `tokens_per_second`, and `steps_per_second` with the corresponding values in `ranks[0]` for the distributed result.
