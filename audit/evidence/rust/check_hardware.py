"""Compare the executable's hardware JSON with independent Linux observations."""
import json
import os
from pathlib import Path
import platform
import subprocess
import sys


def id_set(text):
    result = set()
    for item in text.strip().split(","):
        ranges = item.split("-", 1)
        result.update(range(int(ranges[0]), int(ranges[-1]) + 1))
    return result


def quantity(text, name):
    return int(next(line.split()[1] for line in text.splitlines() if line.startswith(name + ":"))) * 1024


binary = sys.argv[1]
report = json.loads(subprocess.check_output([binary, "hardware"], text=True))
online = id_set(Path("/sys/devices/system/cpu/online").read_text())
affinity = os.sched_getaffinity(0)
core_sets = {
    frozenset(id_set(Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list").read_text()))
    for cpu in online
}
proc_cpus = {}
for block in Path("/proc/cpuinfo").read_text().split("\n\n"):
    fields = {a.strip(): b.strip() for line in block.splitlines() if ":" in line for a, b in [line.split(":", 1)]}
    if "processor" in fields and int(fields["processor"]) in affinity:
        proc_cpus[int(fields["processor"])] = set(fields.get("flags", fields.get("Features", "")).split())
capabilities = set.intersection(*proc_cpus.values())
kernel = Path("/proc/meminfo").read_text()
assert report["architecture"] == platform.machine(), report
assert report["logical_cpus"] == len(online), report
assert report["affinity_threads"] == len(affinity), report
assert report["physical_cores"] == len(core_sets), report
assert set(report["instruction_sets"]) == capabilities, report
assert report["memory_total_bytes"] == quantity(kernel, "MemTotal"), report
assert report["swap_total_bytes"] == quantity(kernel, "SwapTotal"), report
assert abs(report["swap_free_bytes"] - quantity(kernel, "SwapFree")) <= 64 * 2**20, report
assert abs(report["host_memory_available_bytes"] - quantity(kernel, "MemAvailable")) <= 256 * 2**20, report
assert 0 <= report["memory_available_bytes"] <= report["host_memory_available_bytes"], report
expected_numa = [
    {
        "id": int(path.name[4:]),
        "cpus": sorted(id_set((path / "cpulist").read_text())),
        "memory_total_bytes": int(next(line.split()[3] for line in (path / "meminfo").read_text().splitlines() if "MemTotal:" in line)) * 1024,
    }
    for path in sorted(Path("/sys/devices/system/node").glob("node[0-9]*"))
]
assert report["numa_nodes"] == expected_numa, report
if len(sys.argv) == 3:
    scope = Path("/sys/fs/cgroup") / Path(Path("/proc/self/cgroup").read_text().strip().split("::")[1]).relative_to("/")
    cpu_quota, cpu_period = (int(value) for value in (scope / "cpu.max").read_text().split())
    memory_limit = int((scope / "memory.max").read_text())
    swap_limit = int((scope / "memory.swap.max").read_text())
    assert cpu_quota / cpu_period == report["cpu_quota"] == 1.5, report
    assert report["cgroup_memory_limit_bytes"] == memory_limit == 4 * 2**30, report
    assert report["cgroup_swap_limit_bytes"] == swap_limit == 0, report
    assert 0 < report["cgroup_memory_available_bytes"] <= memory_limit, report
    assert report["effective_threads"] == 1, report
    print("scope:", scope)
    print("kernel controller values:", (scope / "cpu.max").read_text().strip(), memory_limit, swap_limit)
else:
    assert 1 <= report["effective_threads"] <= len(affinity), report
print(json.dumps(report, indent=2))
print("Kernel comparison assertions passed")
