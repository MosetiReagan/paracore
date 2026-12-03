# Ubuntu x86-64 benchmarks with four- and eight-vCPU scopes

Measured on 2026-12-03 on a dedicated Ubuntu 24.04.5 x86-64 VM with eight AMD EPYC vCPUs and 33,679,323,136 bytes of guest RAM. The benchmark ran in a Linux cgroup with a 16 GiB memory limit and an eight-CPU quota. Temporary datasets and checkpoints used the VM's ext4 filesystem. Initial one-minute load average was 1.66 after the release build. A later run on the same guest pinned work to four vCPUs and applied a 400% CPU quota and an 8 GiB cgroup cap. Its initial one-minute load average was 0.12.

The Rust release CLI and locked Python worker came from revision `b5755728a84325adee236b10c3f86e6909a0706e`. The VM used Rust 1.100.1, Python 3.12.3, PyTorch 2.15.0+cpu and PyArrow 24.0.0.

The harness varied worker threads over three sequential repetitions per setting. Each run processed 4,096 synthetic documents and trained a two-layer decoder with width 96 and context length 64 for 40 optimizer steps, with batch size four. Each run processed 10,240 training target tokens and 16,445 held-out target tokens. It published four checkpoints. Throughput includes worker startup and artifact I/O.

| Scope | Worker threads | Dataset documents/s | Train tokens/s | Steps/s | Mean RSS MiB | Peak RSS MiB | Train CPU | Checkpoint ms | Eval tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 vCPUs / 8 GiB | 4 | 7,778 | 3,263 | 12.75 | 362 | 479 | 153% | 11.22 | 11,072 |
| 8 vCPUs / 16 GiB | 4 | 7,732 | 3,326 | 12.99 | 360 | 493 | 149% | 11.35 | 11,070 |
| 8 vCPUs / 16 GiB | 8 | 8,014 | 3,315 | 12.95 | 362 | 481 | 220% | 10.55 | 11,182 |

Values are medians across the three runs except peak RSS, which is the largest process-tree sample at each thread count. Checkpoint time is the median of 12 publications per setting. One logical CPU corresponds to 100% CPU utilization. In the eight-vCPU scope, doubling the configured thread count raised median CPU usage from 149% to 220% while median training throughput stayed within 1%. The four-thread repetitions ranged from 1,863 to 3,330 training tokens/s, and the eight-thread repetitions ranged from 3,228 to 3,403. These samples describe this VM and workload.

[Raw four-vCPU samples](results/ubuntu-24.04-x86_64-4vcpu-8g-repeated.json) · [Raw eight-vCPU samples](results/ubuntu-24.04-x86_64-8vcpu-16g-scope.json)

## Reproduce

Build and sync the measured revision. On a systemd host, use the user scope below. Store scratch artifacts on the filesystem you intend to measure.

```bash
cargo build --locked --release -j 6
uv sync --locked
mkdir -p .benchmark-scratch
env TMPDIR="$PWD/.benchmark-scratch" systemd-run --user --scope --quiet \
  -p MemoryMax=16G -p CPUQuota=800% .venv/bin/python tests/e2e/benchmark_cli.py \
  --binary target/release/local-ai --revision "$(git rev-parse HEAD)" \
  --threads 4 8 --repeats 3 --with-evaluation
```

For the four-vCPU repetition on this eight-vCPU guest, change the scope to `MemoryMax=8G` and `CPUQuota=400%`, run Python through `taskset -c 0-3`, and use `--threads 4`.
