# Ubuntu x86-64 CPU smoke measurements

Measured on 2026-12-03 on an Ubuntu 24.04.5 x86-64 VM with four AMD EPYC logical CPUs, 16,793,759,744 bytes of RAM, Python 3.12.3 and PyTorch 2.15.0+cpu. The Rust release CLI was built from `d2bf71c` and ran the Python worker code from `8da32ed`. Temporary artifacts, including checkpoints, were written to a tmpfs mount. The capped invocation ran on the same VM inside a cgroup with an 8 GiB memory limit and a 400% CPU quota. Both runs shared the machine with concurrent development work. Initial one-minute load averages were 17.21 for the native run and 14.48 for the capped run.

Each row measures one execution over 128 generated records, 6 optimizer steps, batch size 2, context length 16, and a one-layer decoder with width 32. The CLI publishes checkpoints at steps 2, 4, and 6. Throughput includes worker startup and artifact I/O. CPU utilization uses one logical CPU as 100%.

| Scope | Threads | Dataset docs/s | Train tokens/s | Steps/s | Mean RSS MiB | Peak sampled RSS MiB | Train CPU utilization | Median checkpoint ms | Eval tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Native | 1 | 364 | 29.93 | 0.935 | 319 | 451 | 46% | 3.14 | 146.6 |
| Native | 4 | 323 | 22.17 | 0.693 | 384 | 451 | 103% | 3.99 | 134.1 |
| 8 GiB cgroup | 1 | 540 | 58.85 | 1.839 | 317 | 451 | 90% | 3.07 | 311.7 |
| 8 GiB cgroup | 4 | 448 | 28.83 | 0.901 | 387 | 451 | 126% | 3.68 | 150.1 |

Individual samples and the complete hardware profiles are available for the [native run](results/ubuntu-24.04-x86_64-smoke-native.json) and the [8 GiB cgroup run](results/ubuntu-24.04-x86_64-smoke-8g-scope.json). The sample count and differing background load limit conclusions about CPU threads or memory limits. Native 4-core/8 GB, 8-core/16 GB, 16-core/32 GB and ARM64 performance remain unmeasured.

Build the Rust release binary and sync the pinned Python environment from the respective revisions. From a checkout containing the benchmark harness, use the measured binary and worker interpreter with the following options. Use an idle host and repeat measurements for a performance comparison.

```bash
/path/to/measured/.venv/bin/python tests/e2e/benchmark_cli.py \
  --binary /path/to/measured/target/release/local-ai \
  --revision d2bf71c --threads 1 4 --documents 128 --width 32 --layers 1 \
  --context 16 --batch 2 --steps 6 --checkpoint-every 2 --with-evaluation
```

To reproduce the cgroup settings on a systemd host, run the command above through `systemd-run --user --scope --quiet -p MemoryMax=8G -p CPUQuota=400%`.
