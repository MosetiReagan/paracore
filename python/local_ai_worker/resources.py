"""Linux resource observations for numerical allocation estimates."""

import os
import resource
from pathlib import Path


def _mount_path(value: str) -> str:
    # procfs uses octal escapes for mount names containing whitespace/backslashes.
    for encoded, decoded in (("\\040", " "), ("\\011", "\t"), ("\\012", "\n"), ("\\134", "\\")):
        value = value.replace(encoded, decoded)
    return value


def _cgroup_memory(membership: str, mountinfo: str) -> list[int]:
    members = {}
    for line in membership.splitlines():
        parts = line.split(":", 2)
        if len(parts) == 3:
            for controller in parts[1].split(","):
                members[controller] = parts[2]
    candidates = []
    for line in mountinfo.splitlines():
        before, separator, after = line.partition(" - ")
        left, right = before.split(), after.split()
        if not separator or len(left) < 5 or len(right) < 3:
            continue
        unified = right[0] == "cgroup2"
        if not unified and not (right[0] == "cgroup" and "memory" in right[2].split(",")):
            continue
        location = members.get("" if unified else "memory")
        if location is None:
            continue
        root, mount = Path(_mount_path(left[3])), Path(_mount_path(left[4]))
        path = Path(location)
        if not path.is_absolute() or ".." in path.parts or not mount.is_absolute():
            continue
        relative = path.relative_to(root) if path.is_relative_to(root) else path.relative_to("/")
        group = mount / relative
        for directory in (group, *group.parents):
            if not directory.is_relative_to(mount):
                break
            limit_name, used_name = (
                ("memory.max", "memory.current")
                if unified
                else ("memory.limit_in_bytes", "memory.usage_in_bytes")
            )
            try:
                raw_limit = (directory / limit_name).read_text().strip()
                if raw_limit == "max":
                    continue
                limit = int(raw_limit)
                if limit < 0 or (not unified and limit >= 1 << 60):
                    continue
                used = int((directory / used_name).read_text())
                candidates.append(max(0, limit - used))
            except FileNotFoundError:
                continue
    return candidates


def available_memory() -> int | None:
    candidates = []
    with Path("/proc/meminfo").open(encoding="utf-8") as stream:
        for line in stream:
            if line.startswith("MemAvailable:"):
                candidates.append(int(line.split()[1]) * 1024)
                break
    candidates.extend(
        _cgroup_memory(
            Path("/proc/self/cgroup").read_text(), Path("/proc/self/mountinfo").read_text()
        )
    )
    limit, _ = resource.getrlimit(resource.RLIMIT_AS)
    if limit != resource.RLIM_INFINITY:
        with Path("/proc/self/statm").open(encoding="utf-8") as stream:
            used = int(stream.read().split()[0]) * os.sysconf("SC_PAGE_SIZE")
        candidates.append(max(0, limit - used))
    return min(candidates, default=None)


def rss_bytes() -> int:
    with Path("/proc/self/statm").open(encoding="utf-8") as stream:
        return int(stream.readline().split()[1]) * os.sysconf("SC_PAGE_SIZE")


def peak_rss_bytes() -> int:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
