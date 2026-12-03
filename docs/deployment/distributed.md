# Distributed CPU training

The Rust coordinator registers every rank before training, checks aggregate thread and configured memory budgets per host, and starts one PyTorch CPU worker per rank. Use the same Local AI release and prepared dataset manifest on each host. Fresh runs may use verified local copies of the dataset. Resume requires the durable run metadata and checkpoints from rank 0 in every rank's workspace. Shared storage simplifies recovery. Rank 0 publishes checkpoints and the final model.

Use a trusted private network for Gloo. SSH authenticates rank control traffic using an explicit client identity and pinned host keys. Gloo peer traffic travels directly between ranks. Allow the rendezvous port on rank 0 and the dynamic Gloo peer ports on the selected interfaces. Use one canonical address per SSH host so the coordinator can group its ranks for resource admission. Budget against the operating system's limits when running independent coordinators concurrently.

This example runs rank 0 locally and rank 1 over SSH. Set `master_addr` to the rank 0 address reachable by the group. `workspace` and `python` on SSH workers are absolute paths on the remote node. The SSH client runs `local-ai` from the remote account's noninteractive PATH, or from the optional absolute `executable` path. The SSH identity and known-hosts files live on the coordinator. A local-only inventory can use two local workers and loopback if their combined budgets fit the host.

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
      "identity_file": "/home/operator/.ssh/local-ai-worker",
      "known_hosts": "/home/operator/.ssh/local-ai-known-hosts",
      "executable": "/home/operator/.local/bin/local-ai",
      "workspace": "/home/operator/project",
      "python": "/home/operator/.venv/bin/python",
      "threads": 2,
      "interface": "eth0"
    }
  ]
}
```

```bash
local-ai distributed run --config inventory.json
```

The CLI writes versioned progress JSON to stderr and a rank-ordered result to stdout. On rank failure or interruption, it cancels the remaining ranks. The coordinator renews the SSH stdin lease every five seconds. The remote worker is cancelled if stdin closes, a heartbeat is malformed, or 20 seconds pass without a valid heartbeat. Restart with the same dataset, rank count, thread settings and training specification, setting `"resume": true` in `spec`.
