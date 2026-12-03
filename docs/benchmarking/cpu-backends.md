# CPU backend capability probe

This probe reports compiled features for the locked PyTorch distribution. Run it on the machine you want to profile.

```bash
uv run --locked python - <<'PY'
import platform
import torch
import torch.distributed as distributed

print(platform.machine(), platform.libc_ver(), torch.__version__)
print("oneDNN:", torch.backends.mkldnn.is_available())
print("MKL:", torch.backends.mkl.is_available())
print("OpenMP:", torch.backends.openmp.is_available())
print("Gloo:", distributed.is_gloo_available())
print("MPI:", distributed.is_mpi_available())
print(torch.__config__.show())
PY
```

On the initial Ubuntu 24.04 x86-64 VM, PyTorch 2.15.0+cpu reported oneDNN, MKL, OpenMP, and Gloo available. The build did not include MPI. PyTorch reported AVX512 as the detected CPU capability. These are feature checks. Timing, memory and scaling require workload benchmarks, and ARM64 capability requires a separate run.

The numerical worker resolves memory controllers from procfs mount information, including cgroup v1, v2, namespace roots and mounted-controller paths. It considers each visible ancestor headroom plus RLIMIT_AS and MemAvailable. Fixture tests cover v1 parsing; native cgroup v1 certification still requires a real legacy-controller host.
