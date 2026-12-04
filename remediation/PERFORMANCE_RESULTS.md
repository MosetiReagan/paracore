# Performance results

Measured on 2026-12-04 from final extracted source `6dcb3a0b74ca27a1877140e5d001f94bdf8ae72d`. Twelve genuine CPU preparation/training/evaluation/inference samples completed: three repetitions at each of four settings, including actual competing CPU work. Native ARM64 and sixteen-core measurements remain unavailable and unverified.

## Source and environment

| Item | Observed value |
|---|---|
| Source archive SHA-256 | `29cb5b97809961fc04609f6fe0fe3aa46cb6b5ff5debb99d8c6b8003d419db73` |
| Source-manifest SHA-256 | `130a0e6b3978c4efda5fb8d495996a1f43a3d13690a2d446adbd447adc9e8e6a` |
| Built runtime SHA-256 | `5608e5428d08295c5937b0ef4f5afa8dd5cf89ce2d003b75e29aa2dc2afd83e0` |
| Execution environment | Dedicated native x86-64 KVM guest, AMD EPYC, eight online CPUs, one NUMA node |
| Guest OS / kernel | Ubuntu 24.04.5 LTS; Linux `6.18.0+` |
| Guest memory | Nominal 32 GiB; Linux reported 33,679,323,136 bytes |
| Actual tool versions | uv `0.13.7`, Rust/Cargo `1.100.1`, CPython `3.12.3`, PyTorch `2.15.0+cpu` |
| CPU numerical backends | MKL, oneDNN, OpenMP, AVX512; CUDA and HIP absent |
| Source workload | 4,096 synthetic documents / 716,707 input bytes |
| Model / training | Width 96, four heads, two layers, feed-forward width 384, context 64; seed 41, 40 updates, batch four, accumulation one |
| Targets / checkpoints | 10,240 training targets per sample; checkpoints every ten updates; 16,445 evaluation targets |
| Inference | Prompt `Manual entry`, greedy decoding, maximum 32 generated tokens, temperature zero, seed 41 |

[Exact environment, backend, lock and runtime identities](evidence/release/benchmark-environment-6dcb3a0.log), [final archive checks](evidence/release/package-6dcb3a0.log), [locked bootstrap/build](evidence/release/final-vm-bootstrap-build.log), [CPU-only and process cleanup](evidence/release/final-vm-cleanup.log).

## Verified resource controls

All settings ran sequentially on the same guest. These are resource-constrained observations on one eight-vCPU machine, not measurements from independently provisioned physical four/eight-core machines.

| Benchmark envelope | Affinity | Live cgroup CPU quota / period, microseconds | Memory maximum | Swap maximum |
|---|---|---|---:|---:|
| Four CPU / 8 GiB, normal and contended | 0–3 | 400000 / 100000 | 8,589,934,592 bytes | 0 |
| Eight CPU / 16 GiB | 0–7 | 800000 / 100000 | 17,179,869,184 bytes | 0 |
| Separate four-process competing load | 0–3 | 400000 / 100000 | 134,217,728 bytes | 0 |

The scope helper asserted all controls before every measured setting. A separate 128-MiB allocation in a 64-MiB/no-swap scope actually exited 137 and incremented `oom_kill=1`, checking kernel enforcement on this fresh guest without exhausting it. The first enforcement fixture terminated its observer under systemd's OOM policy and failed its observation assertion; that output is retained. Explicit `OOMPolicy=continue` keeps the observation shell alive so the same allocation-kill/counter requirements can be checked. No application code, benchmark envelope or acceptance threshold changed. [Initial fixture result](evidence/release/final-memory-enforcement-initial.log), [actual kernel enforcement](evidence/release/final-memory-enforcement.log), [observer fixture](evidence/release/probe-memory-enforcement.sh), [shell validation](evidence/release/final-fixture-shellcheck.log).

## Actual repeated results

Values are medians except sampled peak RSS, which is the maximum across the three repetitions. Every sample is retained; no outliers were discarded. Inference end-to-end timing includes process startup, loading and artifact I/O; its generation-loop interval is reported separately.

| Setting | Worker threads | Documents/s | Train targets/s | Observed train range | Steps/s | Eval targets/s | Inference targets/s, end to end | Inference targets/s, generation loop |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Four CPU / 8 GiB | 4 | 6,734 | 3,251 | 1,602–3,401 | 12.70 | 10,351 | 22.88 | 1,548 |
| Eight CPU / 16 GiB | 4 | 6,671 | 2,875 | 2,818–3,028 | 11.23 | 10,239 | 22.19 | 1,494 |
| Eight CPU / 16 GiB | 8 | 6,886 | 3,221 | 2,786–3,348 | 12.58 | 10,813 | 22.73 | 1,291 |
| Four CPU / 8 GiB plus competing CPU load | 4 | 4,512 | 361 | 167–994 | 1.41 | 3,519 | 13.57 | 109 |

| Setting / threads | Median average sampled training RSS, MiB | Maximum sampled training RSS, MiB | Median CPU use, percent of one logical CPU | Median checkpoint duration, ms |
|---|---:|---:|---:|---:|
| Four CPU / 4 threads | 357.69 | 493.79 | 142.93 | 11.58 |
| Eight CPU / 4 threads | 364.99 | 477.28 | 149.09 | 12.12 |
| Eight CPU / 8 threads | 364.20 | 481.57 | 228.10 | 10.88 |
| Four CPU / 4 threads, contended | 458.04 | 479.75 | 170.34 | 20.50 |

[Four-CPU samples](evidence/release/benchmark-4cpu-6dcb3a0.log), [eight-CPU samples](evidence/release/benchmark-8cpu-6dcb3a0.log), [contended samples](evidence/release/benchmark-4cpu-contended-6dcb3a0.log), [validated complete numerical summary](evidence/release/benchmark-6dcb3a0-summary.json), [normal runner](evidence/release/benchmark-6dcb3a0-runner.log), [contention runner](evidence/release/benchmark-6dcb3a0-contention-runner.log).

All twelve samples use corpus SHA-256 `a3af8dbfed2562d1e8099e506bff68a4338eda8e76ea7647ac3f1da348196a22`, identical dataset/tokenizer identities and the same 32 generated greedy token IDs. Four-thread evaluation loss is `4.432400363308567` and eight-thread loss is `4.432400383721662`, a difference of approximately `2.04e-8`. Both the normal and competing-load settings preserve the numerical result and complete all 40 updates.

The four sibling load children consumed 308.624 CPU-seconds over 136.896 wall-seconds: 225.44% of one logical CPU. Their maximum cgroup memory was 14.16 MiB. The fixture requested shutdown after the model samples; all four children exited zero within its 180-second maximum lifetime. This is measured competing activity throughout a completed model workload, rather than only a load-fixture smoke. [Actual controls, CPU counters and exits](evidence/release/benchmark-contention-load-6dcb3a0.log).

The small workload shows substantial run-to-run variability and contention sensitivity. Three repeats do not support a scaling guarantee or a statistical significance claim; the eight-CPU settings do not demonstrate faster training than the four-CPU setting here. Startup/loading/I/O affect throughput. RSS is sampled every 25 ms over the process tree, can count shared pages multiple times and can miss brief peaks; it is separate from cgroup memory enforcement. One hundred percent CPU means one logical CPU. Synthetic loss/throughput does not establish useful language quality, large-model capacity or performance of unrelated workloads.

## Historical evidence and outstanding gates

Intermediate `b9e0b48` measurements remain intact in Git with their own archive/runtime identities, raw samples and [summary](evidence/release/benchmark-b9e0b48-summary.json). That run actually used uv `0.13.10`. The final measurements above actually use the documented uv `0.13.7`; earlier outputs are not relabelled as final-source runs. The original [performance audit](../audit/PERFORMANCE_AUDIT.md) likewise remains historical evidence.

| Gate | Actual disposition |
|---|---|
| Final-source four/eight-CPU fixed workload | Completed; three repeats for each normal setting with asserted kernel controls |
| Final-source controlled contention | Completed; three full model repeats plus measured competing CPU use, bounded memory and clean child exits |
| Native ARM64 performance | Unverified; no native ARM64 host has been obtained |
| Sixteen CPU / 32 GiB | Unverified; available boxd machine sizes stop at eight vCPUs, and no sixteen-core execution host has been obtained |

An eight-core guest with 32 GiB does not satisfy the sixteen-core gate. That gate still requires actual sixteen-core execution, a verified 32-GiB/no-swap envelope and the same workload/targets, training/evaluation/inference, RSS/CPU and checkpoint records. Combining two eight-core runs or extrapolating these numbers does not satisfy it. Native ARM64 also requires real hardware execution. [Infrastructure and platform scope](PLATFORM_CERTIFICATION.md).

The previous benchmark VM expired before this continuation. A fresh explicitly timed disposable eight-vCPU guest was created for the final measurements, preventing local parallel test/build activity from consuming its allocated CPUs. All raw evidence was fetched before the guest was removed, and the worker/load-process absence was checked. [Provision](evidence/release/final-vm-provision.json), [cleanup](evidence/release/final-vm-cleanup.log). Unrelated machines and the main workspace were retained.

## Reproduction

The preserved [normal runner](evidence/release/run-benchmark-scopes.sh), [contention runner](evidence/release/run-contention-scope.sh), [scope assertions](evidence/release/assert-benchmark-scope.py) and [bounded load](evidence/release/cpu-contention-load.py) execute the exact extracted archive on a clean eight-CPU Linux guest with the declared tools and systemd user scopes. Preserve the environment and source/archive hashes with each run.

After collecting the four raw transcripts, reproduce the checked summary from the repository root:

```bash
python3 remediation/evidence/release/summarize-candidate-benchmarks.py \
  --candidate 6dcb3a0b74ca27a1877140e5d001f94bdf8ae72d \
  --prefix 6dcb3a0 --with-contention
```

The analyzer checks live CPU/affinity/memory/swap settings, source revision, all repetitions, dataset/tokenizer identity, update/target/token counts and actual competing CPU/memory/child-exit records. It retains every sample rather than selecting favorable runs.
