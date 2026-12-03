"""Check the live kernel controls before executing a benchmark in that scope."""

import json
import os
import sys
from pathlib import Path

cpus, memory = map(int, sys.argv[1:3])
assert len(os.sched_getaffinity(0)) == cpus
path = next(
    line.split(":", 2)[2]
    for line in Path("/proc/self/cgroup").read_text().splitlines()
    if line.startswith("0::")
)
base = Path("/sys/fs/cgroup") / path.lstrip("/")
quota, period = (base / "cpu.max").read_text().split()
assert quota != "max" and int(quota) / int(period) == cpus
assert int((base / "memory.max").read_text()) == memory
assert int((base / "memory.swap.max").read_text()) == 0
controls = {
    name: (base / name).read_text().strip()
    for name in ("cpu.max", "memory.max", "memory.swap.max", "memory.events", "cpu.stat")
}
print(
    json.dumps(
        {"scope": path, "affinity": sorted(os.sched_getaffinity(0)), "controls": controls}, indent=2
    ),
    flush=True,
)
os.execvp(sys.argv[3], sys.argv[3:])
