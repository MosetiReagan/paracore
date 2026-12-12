# Linux runtime

`paracore hardware` emits a JSON snapshot. The processor architecture is the Rust target architecture. Online CPU and core counts come from sysfs, and the process affinity mask comes from procfs. Instruction flags are reported only when the kernel advertises them for every CPU in the affinity mask. NUMA node membership and total memory come from sysfs where available.

Effective worker threads are limited by the affinity mask and the smallest CPU quota in the visible cgroup hierarchy. Fractional quotas below one allow a single worker thread. The reported memory available to the runtime is the smaller of kernel `MemAvailable` and the lowest visible cgroup memory headroom. Headroom is computed at each level from its own limit and usage. Swap total and free fields describe the host. Cgroup v2 swap limits are reported separately where present.

`paracore run --workspace DIR --spec SPEC.json train` executes a single operation. It prints progress events to stderr and the result payload to stdout. Supply `--python /path/to/venv/bin/python` or set `PARACORE_PYTHON` to select the environment containing the installed worker. The previous `LOCAL_AI_PYTHON` environment variable remains supported. Supply `--threads N` to set the numerical backend thread budget.

The optional `--memory-limit-bytes N` applies Linux `RLIMIT_AS` to the worker before loading Python. It bounds virtual address space, including mapped files and reserved allocator regions. Estimate this separately from peak resident RAM. The limit must fit the reported available memory at admission. The kernel's existing cgroup limits continue to apply.

Each worker starts in a separate process group with Python isolated imports, an explicit environment, and Linux no-new-privileges. Workers run under the caller's OS account, so host permissions govern filesystem access. The process runner validates protocol versions, event sizes and ordering, and terminal exit status. SIGINT and SIGTERM cancel direct CLI runs. Explicit cancellation terminates the process group and waits for the worker. Linux parent-death signaling covers the worker process when the runtime exits abruptly.
