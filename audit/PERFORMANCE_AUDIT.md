# Performance audit

The audited commit built in release mode on a fresh eight-vCPU x86-64 Ubuntu VM. Each setting used three sequential repeats, 4,096 synthetic documents, a width-96 two-layer decoder, 40 steps, ext4 scratch storage and the locked PyTorch CPU worker. The 4-vCPU/8 GiB and 8-vCPU/16 GiB settings used Linux affinity and cgroup restrictions on that guest. The underlying guest had 32 GiB. These runs exercise the requested resource envelopes without representing a pair of independently provisioned physical machines. [Commands](evidence/performance/remote-retry.log) · [4-vCPU data](evidence/performance/4cpu.json) · [8-vCPU data](evidence/performance/8cpu.json)

| Effective scope | Worker threads | Documents/s | Train tokens/s | Steps/s | Avg RSS MiB | Max sampled RSS MiB | CPU utilization | Checkpoint ms | Eval tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 vCPU, 8 GiB | 4 | 7,719 | 3,220 | 12.58 | 343 | 464 | 150% | 11.06 | 11,049 |
| 8 vCPU, 16 GiB | 4 | 7,773 | 3,305 | 12.91 | 339 | 450 | 151% | 11.41 | 10,876 |
| 8 vCPU, 16 GiB | 8 | 8,031 | 3,274 | 12.79 | 342 | 451 | 218% | 10.71 | 10,708 |

Throughput and average RSS are medians across the three runs. Peak RSS is the largest sampled value, and checkpoint time is the median of all recorded publication durations. 100% CPU equals one logical CPU. Worker startup is part of end-to-end CLI timing. RSS is sampled process-tree data and can count shared pages across processes. Close percentages do not establish hardware-wide speed differences.

The fixed-batch same-VM Gloo trial measured 53,574 single-rank versus 46,061 two-rank training tokens/s, for 0.860× speedup and 43.0% efficiency against the doubled thread budget. The separate two-VM run measured 3.974 versus 5.968 seconds wall time for one rank versus two, or 0.666× wall speedup and 33.3% wall efficiency. Rank zero's update rate was 7,639 tokens/s and rank one's was 6,368; one rank reached 20,140 tokens/s. These samples use different workloads and timing boundaries. [Same-VM raw trials](evidence/performance/distributed.json) · [Two-VM execution](evidence/rust/11-two-vm-gloo.log)

No 16-core/32 GiB or native ARM64 performance measurement was available. Prior reports disclose contended hosts, mixed software revisions and limited sample counts; those older figures are smoke evidence. A certified scaling claim needs repeated runs on controlled hardware using matching commits, datasets, optimizer settings, network conditions and timing boundaries. [Existing methodology](../docs/benchmarking/README.md) · [Ledger F01–F04](FEATURE_VERIFICATION.md#f01--4-vcpu8-gib-and-8-vcpu16-gib-workloads)
