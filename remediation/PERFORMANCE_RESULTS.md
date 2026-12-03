# Performance results

Recorded on 2026-12-03. Completed measurements below belong to intermediate source `b9e0b48b1175a52443ddc6f268ded7e5db1068ec`. The final product boundary remains on hold while the independently reproduced stalled-database shutdown finding R11 is corrected and reviewed. No later revision inherits these results automatically.

## Source and environment

| Item | Observed value |
|---|---|
| Source archive SHA-256 | `2a6e03f0e8078fb3c74b8224b0c0d44cfcb852180e7396af778cb02e6a706a39` |
| Built runtime SHA-256 | `5f998ab973045123f9ef56b2b9f0240a44bac800b41330458d0a7b21e24c0908` |
| Environment | Dedicated KVM x86-64 guest, AMD EPYC, eight online CPUs, one NUMA node |
| Guest OS and kernel | Ubuntu 24.04.5 LTS; Linux `6.18.0+` |
| Guest memory | Nominal 32 GiB; Linux reported 33,679,323,136 bytes |
| Compiler and worker | Rust/Cargo 1.100.1; CPython 3.12.3; PyTorch `2.15.0+cpu`, MKL/oneDNN/OpenMP, AVX512 |
| Package manager actually used for this run | uv 0.13.10; this differs from the documented/CI pin 0.13.7 |
| Workload | 4,096 synthetic documents / 716,707 input bytes; width 96, four heads, two layers, feed-forward width 384, context 64 |
| Training | Seed 41; 40 scratch-training steps, batch four, accumulation one, 10,240 targets per sample; checkpoint every ten steps |
| Evaluation and inference | 16,445 evaluation targets; greedy prompt `Manual entry`, maximum 32 generated tokens, temperature zero, seed 41 |

[Raw environment and binary/lock hashes](evidence/release/benchmark-environment-b9e0b48.log), [source/package verification](evidence/release/package-b9e0b48.log), [actual runner](evidence/release/benchmark-b9e0b48-runner.log).

The pinned uv 0.13.7 was subsequently installed in an isolated tool environment. Its offline locked-resolution check and parsing of the CI audit command passed. This checks the declared tool version without rerunning the earlier workload; the b9 measurements retain their actual uv 0.13.10 provenance. [Tool compatibility](evidence/release/uv-0137-compatibility.log).

## Kernel resource controls

The two envelopes ran sequentially on the same eight-vCPU guest. They are resource-constrained observations, not measurements from two independent physical machines.

| Envelope | CPU affinity | cgroup CPU quota/period | Memory maximum | Swap maximum |
|---|---|---|---:|---:|
| Four vCPU / 8 GiB | 0–3 | 400000 / 100000 microseconds | 8,589,934,592 bytes | 0 |
| Eight vCPU / 16 GiB | 0–7 | 800000 / 100000 microseconds | 17,179,869,184 bytes | 0 |

The live scope helper asserted affinity and all three limits before execution. A separate kernel-enforcement probe attempted a 128-MiB allocation inside a 64-MiB/no-swap scope: the child exited 137 and `memory.events` recorded `oom_kill=1`. The benchmark stayed below its larger memory limits; the allocation probe provides the independent enforcement check. [Scope checks](evidence/release/assert-benchmark-scope.py), [actual OOM enforcement](evidence/release/memory-cap-enforcement.log).

## Completed b9 intermediate measurements

Each setting has three complete sequential repeats. Values below are medians except the sampled peak RSS, which is the maximum across repeats. No outliers were removed.

| Envelope | Worker threads | Documents/s | Train targets/s | Steps/s | Eval targets/s | Inference targets/s, end to end | Inference targets/s, generation loop |
|---|---:|---:|---:|---:|---:|---:|---:|
| Four vCPU / 8 GiB | 4 | 7,103 | 3,336 | 13.03 | 11,108 | 22.50 | 1,636 |
| Eight vCPU / 16 GiB | 4 | 6,683 | 3,186 | 12.45 | 10,448 | 21.09 | 1,446 |
| Eight vCPU / 16 GiB | 8 | 6,885 | 3,207 | 12.53 | 10,364 | 22.00 | 1,252 |

| Envelope / threads | Median average training RSS, MiB | Maximum sampled training RSS, MiB | Median CPU use, percent of one logical CPU | Median checkpoint duration, ms |
|---|---:|---:|---:|---:|
| Four vCPU / 4 threads | 365.60 | 498.51 | 140.53 | 10.43 |
| Eight vCPU / 4 threads | 365.69 | 486.10 | 148.68 | 10.85 |
| Eight vCPU / 8 threads | 368.78 | 487.83 | 217.02 | 10.73 |

[Four-core raw samples](evidence/release/benchmark-4cpu-b9e0b48.log), [eight-core raw samples](evidence/release/benchmark-8cpu-b9e0b48.log), [validated numerical summary](evidence/release/benchmark-b9e0b48-summary.json), [reproduction of the summary](evidence/release/summarize-b9e0b48-benchmarks.py).

All nine samples used corpus SHA-256 `a3af8dbfed2562d1e8099e506bff68a4338eda8e76ea7647ac3f1da348196a22`, dataset fingerprint `b0505704248308c901683f251775f6860d78d8c52eaa4b08b708e39a8610f7ef` and tokenizer SHA-256 `e083f2ca90524859c3ca4f628628055678486dbe7be2c54093fa00f3944c6a71`. All completed 32 generated tokens and produced the same greedy token IDs. Evaluation loss was 4.432400363308567 with four threads and 4.432400383721662 with eight threads, a measured difference of approximately `2.04e-8`.

Timings include worker startup, loading and artifact I/O. Inference also reports its shorter generation-loop interval separately. RSS is sampled at 25 ms over the process tree, can count shared pages more than once and can miss brief peaks. One hundred percent CPU represents one logical CPU. These synthetic measurements quantify the recorded workload; they do not establish general model quality, capacity or a scaling guarantee. The original audit's measurements remain separate historical evidence and are not silently replaced. [Original performance audit](../audit/PERFORMANCE_AUDIT.md).

## Contention and remaining performance gates

The additional CPU-contention fixture is prepared and its resource controls and cleanup were actually exercised. Four sibling load processes used the same affinity 0–3 under a separate four-CPU/128-MiB/no-swap scope, consumed approximately 2.24 CPU-seconds in 0.56 seconds, peaked at 14.39 MiB and all exited zero after requested termination. Its full measurement lifetime is capped at 180 seconds. This short validation is a load-fixture result, not a contended model-throughput measurement. [Actual fixture validation](evidence/release/contention-fixture-smoke.log), [bounded load](evidence/release/cpu-contention-load.py), [measurement runner](evidence/release/run-contention-scope.sh).

| Gate | Current disposition |
|---|---|
| b9 four/eight-core fixed workload | Measured with three repetitions per setting and actual kernel limits |
| Final corrected source, normal and contended measurements | Held for the lead's reviewed R11 product boundary; no later measurements claimed |
| Native ARM64 performance | Not measured; requires actual ARM64 execution and retained environment/workload evidence |
| Sixteen cores / 32 GiB | Not measured; the verified boxd account ceiling is eight vCPUs, and no sixteen-core execution environment has been obtained |

The sixteen-core gate requires an actual sixteen-core allocation, a verified 32-GiB memory envelope/no-swap policy and the same fixed workload with preparation, training, evaluation, inference, RSS/CPU and checkpoint records. Combining two eight-core measurements or extrapolating these rows does not satisfy it. [Infrastructure constraints](evidence/release/certification-infrastructure.log).

## Reproduction commands

Run from a clean, pinned repository checkout on an eight-CPU Linux host with the documented build dependencies, systemd user scopes and CPUs 0–7 available. Keep the exact source revision with each output. The helper is a retained verification record in Git; it is intentionally excluded from source-release archives.

```bash
uv sync --locked --python 3.12
cargo build --locked --release --target-dir target
release_revision=$(git rev-parse HEAD)
systemd-run --user --scope --quiet \
  -p CPUQuota=400% -p MemoryMax=8589934592 -p MemorySwapMax=0 \
  taskset -c 0-3 .venv/bin/python remediation/evidence/release/assert-benchmark-scope.py \
  4 8589934592 .venv/bin/python tests/e2e/benchmark_cli.py \
  --binary target/release/local-ai --revision "$release_revision" \
  --threads 4 --repeats 3 --with-evaluation --with-inference > four-cpu.json-sequence
systemd-run --user --scope --quiet \
  -p CPUQuota=800% -p MemoryMax=17179869184 -p MemorySwapMax=0 \
  taskset -c 0-7 .venv/bin/python remediation/evidence/release/assert-benchmark-scope.py \
  8 17179869184 .venv/bin/python tests/e2e/benchmark_cli.py \
  --binary target/release/local-ai --revision "$release_revision" \
  --threads 4 8 --repeats 3 --with-evaluation --with-inference > eight-cpu.json-sequence
```

Each output contains the live scope JSON followed by the complete benchmark JSON. The [candidate-parameterized analyzer](evidence/release/summarize-candidate-benchmarks.py) validates the revision, limits, identities and all repeats; when contention is enabled it also validates measured background CPU use, bounded memory and clean child exits.
