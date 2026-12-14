# Distributed CPU training

The Rust coordinator registers every rank before training, checks aggregate thread and configured memory budgets per host, and starts one PyTorch CPU worker per rank. Use the same Paracore release and prepared dataset manifest on each host. Fresh runs may use verified local copies of the dataset. Resume requires the durable run metadata and checkpoints from rank 0 in every rank's workspace. Shared storage simplifies recovery. Rank 0 publishes checkpoints and the final model.

Use a trusted private network for Gloo. SSH authenticates rank control traffic using an explicit client identity and pinned host keys. Gloo peer traffic travels directly between ranks. Allow the rendezvous port on rank 0 and the dynamic Gloo peer ports on the selected interfaces. Use one canonical address per SSH host so the coordinator can group its ranks for resource admission. Budget against the operating system's limits when running independent coordinators concurrently.

This example runs rank 0 locally and rank 1 over SSH. Set `master_addr` to the rank 0 address reachable by the group. `workspace` and `python` on SSH workers are absolute paths on the remote node. The SSH client runs `paracore` from the remote account's noninteractive PATH, or from the optional absolute `executable` path. The SSH identity and known-hosts files live on the coordinator. A local-only inventory can use two local workers and loopback if their combined budgets fit the host.

```json
{
  "version": 1,
  "master_addr": "192.168.20.10",
  "master_port": 29501,
  "timeout_seconds": 60,
  "spec": {
    "dataset": "datasets/example",
    "output": "runs/distributed",
    "steps": 8,
    "batch_size": 2,
    "checkpoint_every": 2
  },
  "workers": [
    {
      "kind": "local",
      "workspace": "/home/operator/project",
      "python": "/home/operator/.venv/bin/python",
      "threads": 2,
      "interface": "eth0"
    },
    {
      "kind": "ssh",
      "host": "192.168.20.11",
      "port": 22,
      "user": "operator",
      "identity_file": "/home/operator/.ssh/paracore-worker",
      "known_hosts": "/home/operator/.ssh/paracore-known-hosts",
      "executable": "/home/operator/.local/bin/paracore",
      "workspace": "/home/operator/project",
      "python": "/home/operator/.venv/bin/python",
      "threads": 2,
      "interface": "eth0"
    }
  ]
}
```

```bash
paracore distributed run --config inventory.json
```

The CLI writes versioned progress JSON to stderr and a rank-ordered result to stdout. On rank failure or interruption, it cancels the remaining ranks. The coordinator renews the SSH stdin lease every five seconds. The remote worker is cancelled if stdin closes, a heartbeat is malformed, or 20 seconds pass without a valid heartbeat. Restart with the same dataset, rank count, thread settings and training specification, setting `"resume": true` in `spec`.

## Performance and memory

Distributed runs use PyTorch DDP over the CPU Gloo backend automatically; the
inventory format is unchanged. Gradient buckets can synchronize while backward
computation continues, and gradient accumulation avoids synchronizing on every
microbatch. These operations preserve normalization by the global count of
non-padding target tokens.

Every worker must independently fit the complete model, gradients, optimizer
state and activations. Ten workers with 8 GB each do not provide one 80 GB memory
pool. Full 1B-parameter training exceeds an 8 GB worker's current admission budget.
Model/state sharding and pipeline parallelism are separate work, not features of
this DDP path.

Measure the intended model and context length with one worker, then two, before
expanding the cluster. Keep the global batch and training-token budget comparable;
`batch_size` is per rank, so adding ranks without adjusting it changes the global
batch. Record optimizer-update throughput, complete wall time including startup
and checkpoints, peak memory per rank, and validation loss. Check sustained peer
bandwidth rather than assuming a provider's advertised burst rate is available
throughout a training run. Extra CPU threads and extra hosts are not a guarantee
of higher throughput.

The [2026-12-05 DDP measurements](../benchmarking/ddp-cpu-2026-12-05.md) compare
the old and new reducers at the same two-rank CPU allocation and retain the raw
commands, source hashes, timings and correctness evidence. They are local
loopback/tmpfs results, not a prediction for EC2 or a ten-host deployment.

For AWS access setup, see [AWS MCP access](aws-mcp.md). Connecting an MCP server
does not create workers or change the memory requirements above.

## Partitioned training

Use `paracore pipeline` to train a new decoder from scratch. Each worker holds a contiguous group of layers and its own optimizer state. The coordinator relays activations and gradients through local pipes or SSH and assembles the final model in the first workspace. For pretrained Qwen datasets use [QLoRA](../implementation/ml.md#pretrained-qwen-models).

To adapt the two-worker inventory above, remove `master_addr`, `master_port`, `timeout_seconds` and each worker's `interface`. Save it as `pipeline.json`. Use a local first worker, a separate workspace per stage and matching prepared data in each. Set at least one model layer per worker and use a fresh output path. Each host must fit its assigned stages. Allow space on the coordinator for the assembled model. An optional top-level `status_file` enables [dashboard monitoring](../architecture/http-api.md#pipeline-monitoring).

```bash
paracore pipeline plan --config pipeline.json
paracore pipeline run --config pipeline.json
```

Planning checks placement without creating the run. For recovery, keep every workspace and the original inventory, set `"resume": true` inside `spec` and repeat the run command. The coordinator restores a common checkpoint across stages. Preserve all stage directories if recovery reports incompatible checkpoints.
