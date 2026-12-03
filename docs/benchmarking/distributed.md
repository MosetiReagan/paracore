# Same-host CPU Gloo scaling

Measured on 2026-12-03 with PyTorch 2.15.0 CPU and Python 3.12.3 on the Ubuntu
24.04.5 development VM. The VM exposed four x86-64 AMD EPYC logical CPUs and
16,015 MiB RAM. Other build and validation jobs shared the host. The Linux
one-minute load average reached 15–18 during the run.

Run the pilot from the repository root.

```bash
uv run python tests/e2e/benchmark_distributed.py --steps 60 --threads-per-rank 2 --repetitions 3
```

The harness prepares 1,024 synthetic text records, trains a two-layer 64-wide
decoder with four attention heads, feed-forward width 128, context length 64,
and a requested vocabulary of 256, and alternates execution order across
repetitions. Global batch size is eight, with two accumulation microbatches per
update. Both configurations processed 61,280 non-padding targets in each run and
wrote one final checkpoint. The single-rank configuration has two PyTorch threads.
The two-rank configuration has two PyTorch threads per rank and uses Gloo over TCP
loopback. Each measured update includes data reads and gradient communication.

| Repetition | Single rank tokens/s | Two ranks tokens/s | Single rank update wall time | Two ranks update wall time |
| --- | ---: | ---: | ---: | ---: |
| 1 | 3,414 | 1,025 | 17.95 s | 59.77 s |
| 2 | 1,346 | 1,324 | 45.52 s | 46.29 s |
| 3 | 984 | 932 | 62.27 s | 65.75 s |
| Median | 1,346 | 1,025 | 45.52 s | 59.77 s |

Median step throughput was 1.32 updates/s for one rank and 1.00 updates/s for
two ranks. The median throughput ratio was 0.762, equivalent to a parallel
efficiency of 0.381 after dividing by the two-rank resource ratio. Process peak
RSS rounded to 452–453 MiB for each rank. The pilot measures this workload's
loopback scaling under shared VM load. See the separate [two-VM run](two-vm-gloo.md) for a private-network scaling and
recovery sample. Native ARM64 and the largest hardware tier are still pending.
