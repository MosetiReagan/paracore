# Performance results

The user revised the former sixteen-core benchmark requirement to six cores on 2026-12-04. That revised six-core requirement is **COMPLETE within the measured scope**: three normal and three contended CPU preparation/training/evaluation/inference samples actually executed with six worker threads, affinity 0–5, 600% CPU quota, a 32-GiB cgroup ceiling and no swap. This is six constrained vCPUs on a nominal 32-GiB eight-vCPU guest. No sixteen-core execution is claimed. [Explicit scope revision](evidence/release/sixcpu-scope-change.json).

All eighteen samples recorded here use extracted source `6dcb3a0b74ca27a1877140e5d001f94bdf8ae72d`: the earlier twelve samples across four/eight-core settings and the six new six-core samples. Native ARM64 performance remains unverified.

## Revised six-core requirement: executed results

The six-core run used a fresh native x86-64 KVM guest with eight online AMD EPYC CPUs, one NUMA node, Ubuntu 24.04.5 LTS and Linux `6.18.0+`. Actual tools were uv `0.13.7`, Rust/Cargo `1.100.1`, CPython `3.12.3` and CPU-only PyTorch `2.15.0+cpu`. The workload is unchanged: 4,096 documents, width 96/two-layer/context-64 model, forty updates, 10,240 training targets, four checkpoints and 16,445 held-out evaluation targets per sample. [Environment and executable/worker hashes](evidence/release/sixcpu-environment.log), [locked archive/build](evidence/release/sixcpu-bootstrap-build.log).

Before each setting the scope check asserted affinity `[0,1,2,3,4,5]`, `cpu.max=600000 100000`, `memory.max=34359738368` and `memory.swap.max=0`. Runtime hardware detection independently reported `effective_threads=6`, `affinity_threads=6` and `cpu_quota=6.0`; its eight logical/physical guest CPUs remain visible in the retained hardware report. The guest size was nominally 32 GiB and Linux reported 33,679,323,136 usable bytes (about 31.37 GiB), below the configured 32-GiB ceiling. The small workload used under 500 MiB sampled training RSS, so this is not a claim that a full 32-GiB allocation was exercised. It is a measured six-vCPU envelope on an eight-vCPU guest, not a dedicated six-core physical server.

| Six-core / six-thread setting | Repeats | Documents/s | Train targets/s | Observed train range | Steps/s | Eval targets/s | Inference targets/s, end to end | Inference targets/s, generation loop |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Normal | 3 | 6,412 | 2,899 | 1,585–2,998 | 11.32 | 10,458 | 21.54 | 1,330 |
| Six competing CPU processes | 3 | 4,480 | 163 | 155–221 | 0.64 | 948 | 4.37 | 5.84 |

| Six-core setting | Median average sampled training RSS, MiB | Maximum sampled training RSS, MiB | Median CPU use, percent of one logical CPU | Median checkpoint duration, ms |
|---|---:|---:|---:|---:|
| Normal | 373.33 | 499.97 | 185.21 | 13.18 |
| Contended | 476.10 | 484.69 | 279.87 | 19.09 |

The table values are medians except maximum sampled RSS; all three repetitions and their ranges are retained, with no outliers discarded. Each sample completed all forty updates, the same dataset/tokenizer identities, evaluation loss `4.432400383721662` and the same 32 greedy token IDs. [Three normal samples](evidence/release/sixcpu-normal.log), [three contended samples](evidence/release/sixcpu-contended.log), [validated numerical summary](evidence/release/sixcpu-summary.json), [runner completion](evidence/release/sixcpu-runner.log).

Six actual sibling load processes competed on the same CPUs 0–5 in a separate 600%-CPU/128-MiB/no-swap cgroup. They consumed 793.711 CPU-seconds over 246.708 wall-seconds (321.72% of one logical CPU), peaked at 16.63 MiB cgroup memory and all exited zero after requested shutdown before their 300-second maximum. The benchmark remained under its separate six-CPU quota throughout. The bounded load provides a reproducible contention condition; it does not represent every background workload. [Actual load controls, CPU counters and child exits](evidence/release/sixcpu-contention-load.log).

The measured archive SHA-256 remains `29cb5b97809961fc04609f6fe0fe3aa46cb6b5ff5debb99d8c6b8003d419db73`. The newly built runtime has the same SHA-256 as the earlier final-source benchmark binary, `5608e5428d08295c5937b0ef4f5afa8dd5cf89ce2d003b75e29aa2dc2afd83e0`. All 123 archive Git source blobs match reviewed lead commit `e83526d`; subsequent compared lead commit `6577479` changes only `ROADMAP.md` and `TASKS.md`. Product, worker, test, package and lock bytes are unchanged. Exact commits and worker digests are retained in [source identities](evidence/release/sixcpu-source-identities.json). Later CI/documentation changes need their own recorded provenance and are not relabelled as numerical product changes.

The six-process load and numerical workers were reaped, all evidence was fetched, and the timed disposable guest was destroyed. Unrelated VMs and the main workspace were retained. [Provisioning](evidence/release/sixcpu-vm-provision.json), [no orphan workers and removal](evidence/release/sixcpu-vm-cleanup.log). The retained helpers passed Ruff and ShellCheck; initial formatting/import/closure-binding feedback was corrected in the helper before result analysis, with the workload/count/control requirements unchanged. [Helper checks](evidence/release/sixcpu-fixture-quality.log), [initial feedback](evidence/release/sixcpu-fixture-quality-initial.log).

The next continuation recovered the committed measurements without repeating the workload. Recomputed summaries match the retained summary byte for byte; a separate raw-log check confirms all six samples, scope controls, numerical identities, real contention and clean load exits. It also rechecked all 123 archive source files against both recorded lead commits, the archive digest and report links. [Continuation verification](evidence/release/sixcpu-continuation-verification.json), [helper validation and current VM inventory](evidence/release/sixcpu-continuation-checks.log).

## Earlier four/eight-core source and environment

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

## Earlier four/eight-core resource controls

All settings ran sequentially on the same guest. These are resource-constrained observations on one eight-vCPU machine, not measurements from independently provisioned physical four/eight-core machines.

| Benchmark envelope | Affinity | Live cgroup CPU quota / period, microseconds | Memory maximum | Swap maximum |
|---|---|---|---:|---:|
| Four CPU / 8 GiB, normal and contended | 0–3 | 400000 / 100000 | 8,589,934,592 bytes | 0 |
| Eight CPU / 16 GiB | 0–7 | 800000 / 100000 | 17,179,869,184 bytes | 0 |
| Separate four-process competing load | 0–3 | 400000 / 100000 | 134,217,728 bytes | 0 |

The scope helper asserted all controls before every measured setting. A separate 128-MiB allocation in a 64-MiB/no-swap scope actually exited 137 and incremented `oom_kill=1`, checking kernel enforcement on this fresh guest without exhausting it. The first enforcement fixture terminated its observer under systemd's OOM policy and failed its observation assertion; that output is retained. Explicit `OOMPolicy=continue` keeps the observation shell alive so the same allocation-kill/counter requirements can be checked. No application code, benchmark envelope or acceptance threshold changed. [Initial fixture result](evidence/release/final-memory-enforcement-initial.log), [actual kernel enforcement](evidence/release/final-memory-enforcement.log), [observer fixture](evidence/release/probe-memory-enforcement.sh), [shell validation](evidence/release/final-fixture-shellcheck.log).

## Earlier four/eight-core repeated results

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
| Revised six CPU / nominal 32 GiB | COMPLETE within the stated scope; three actual normal and three contended six-thread runs with verified six-vCPU limits |
| Historical sixteen CPU / 32 GiB | Superseded by the user's explicit six-core revision; no sixteen-core execution or PASS is asserted |

The original audit's sixteen-core requirement and its historical unverified status remain preserved. The user explicitly replaced that active requirement with six cores; this record closes the revised scope through actual execution, rather than calling an eight-core or six-core result a sixteen-core PASS. Native ARM64 still requires real hardware execution. [Explicit scope change](evidence/release/sixcpu-scope-change.json), [platform scope](PLATFORM_CERTIFICATION.md).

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

Reproduce the revised six-core summary from its retained transcripts:

```bash
python3 remediation/evidence/release/sixcpu-summarize.py
```

The [six-core runner](evidence/release/sixcpu-run-scopes.sh) invokes the unchanged archive benchmark with `--threads 6 --repeats 3 --with-evaluation --with-inference` for each normal/contended setting. Its [bounded competing load](evidence/release/sixcpu-contention-load.py) and analyzer enforce six actual children, exact live quotas/affinity/memory/no-swap, all six samples, all target/update/completion counts and clean exits.
