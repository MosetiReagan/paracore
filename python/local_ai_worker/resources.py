"""Linux resource observations for numerical allocation estimates."""

import os
import resource
from pathlib import Path


def available_memory() -> int | None:
    candidates = []
    with Path("/proc/meminfo").open(encoding="utf-8") as stream:
        for line in stream:
            if line.startswith("MemAvailable:"):
                candidates.append(int(line.split()[1]) * 1024)
                break
    root = Path("/sys/fs/cgroup")
    with Path("/proc/self/cgroup").open(encoding="utf-8") as stream:
        for line in stream:
            if line.startswith("0::/"):
                relative = line.strip().partition("::/")[2]
                group = root / relative
                if not group.is_relative_to(root) or ".." in group.parts:
                    break
                for directory in (group, *group.parents):
                    if not directory.is_relative_to(root):
                        break
                    try:
                        limit = (directory / "memory.max").read_text().strip()
                        if limit != "max":
                            used = int((directory / "memory.current").read_text())
                            candidates.append(max(1, int(limit) - used))
                    except FileNotFoundError:
                        continue
                break
    limit, _ = resource.getrlimit(resource.RLIMIT_AS)
    if limit != resource.RLIM_INFINITY:
        with Path("/proc/self/statm").open(encoding="utf-8") as stream:
            used = int(stream.read().split()[0]) * os.sysconf("SC_PAGE_SIZE")
        candidates.append(max(1, limit - used))
    return min(candidates, default=None)


def rss_bytes() -> int:
    with Path("/proc/self/statm").open(encoding="utf-8") as stream:
        return int(stream.readline().split()[1]) * os.sysconf("SC_PAGE_SIZE")


def peak_rss_bytes() -> int:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
