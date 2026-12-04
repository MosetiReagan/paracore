# Native kernel and legacy cgroup smoke probes

Recorded 2026-12-04 in disposable x86-64 KVM guests. These are focused profile probes, not a rerun of the full installer, numerical, recovery, API, or browser suites.

## Stock distribution kernels

Official Ubuntu cloud images (`cloud-images.ubuntu.com/{jammy,noble}/current`) and Debian cloud images (`cloud.debian.org/images/cloud/{bookworm,trixie}/latest`) were booted under QEMU 8.2.2 with KVM. Image SHA-256 values identify the exact downloads:

| Guest image | Kernel observed by guest | Image SHA-256 | Result |
|---|---|---|---|
| Ubuntu 22.04.5 | `5.15.0-203-generic` | `77d19e53656f87c95f1f6c6be59c789083b3f77fa08f9d88011ee04085c61f87` | `local-ai hardware` emitted valid JSON; x86-64, one guest CPU |
| Ubuntu 24.04.5 | `6.8.0-147-generic` | `04e8f2461a16a44e78a370284471f29616cdd9baf1893df25807b71f985b6c94` | `local-ai hardware` emitted valid JSON; x86-64, one guest CPU |
| Debian 12 (bookworm) | `6.1.0-57-amd64` | `16e92fff4a0d9038885cf4b5db5e6e3d2749f1c0d77388dd05c87957b91807ce` | `local-ai hardware` emitted valid JSON; x86-64, one guest CPU |
| Debian 13 (trixie) | `6.12.118+deb13-amd64` | `c0f41265017c18124897401ccdd335dd4e1a0c262092384d5e6723855acb7446` | `local-ai hardware` emitted valid JSON; x86-64, one guest CPU |

The tested executable was `/home/boxd/local_ai/target/debug/local-ai`, copied and stripped for transfer; SHA-256 `9fa2863e0d629c0334b65b734bdf1ae2d4fbe34ccb18d7cabfdf29230e116dc8`. It returned valid profile JSON on all four guests. Ubuntu 22.04 and Debian 12 printed a non-fatal loader warning that weak `GLIBC_2.39` was unavailable; the command still exited 0. Therefore this smoke check validates the profile path on those kernels, but does not replace native builds/installations or the full application suites there.

## Native cgroup v1 CPU and memory

Ubuntu 22.04 was rebooted on its stock kernel with `systemd.unified_cgroup_hierarchy=0`. `/proc/self/cgroup` exposed v1 `memory` and `cpu,cpuacct` memberships and `/proc/self/mountinfo` showed real kernel cgroup mounts. The Rust hardware profiler ran inside those groups after setting `memory.limit_in_bytes=536870912`, `cpu.cfs_quota_us=50000`, and `cpu.cfs_period_us=100000`; it reported:

```text
cpu_quota: 0.5
cgroup_memory_limit_bytes: 536870912
cgroup_memory_available_bytes: 520916992
```

The unmodified worker helper `python/local_ai_worker/resources.py` (SHA-256 `c8ac5fe47b724d686d48e3c8e1c6a083914ff2b966c9619aa5049bb84b80328d`) ran in the same 512 MiB v1 memory group and returned `available_memory=518311936`, below the imposed limit and above zero. Both runtime assertions passed. The profiler executable hash is listed above.

This closes the native v1 profile/resource-observation smoke gap for the tested Ubuntu 22.04 x86-64 kernel and memory/CPU controllers. Full numerical-worker allocation/admission, process lifecycle, installation, and recovery suites were not run inside the v1 guest. The distro-kernel probes likewise do not certify full installation or application workflows on all four stock kernels, and they do not cover ARM64 kernels.
