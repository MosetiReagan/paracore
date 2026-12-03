"""Stop one real numerical worker in the disposable SSH job workspace."""
from pathlib import Path
import os
import signal
import sys

workspace = Path(sys.argv[1])
matches = []
for proc in Path("/proc").iterdir():
    if not proc.name.isdigit():
        continue
    try:
        if proc.stat().st_uid != os.getuid():
            continue
        if proc.joinpath("cwd").readlink() != workspace:
            continue
        cmd = proc.joinpath("cmdline").read_bytes().split(b"\0")
        if cmd[1:5] != [b"-I", b"-u", b"-m", b"local_ai_worker"]:
            continue
        matches.append(int(proc.name))
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        continue
assert len(matches) == 1, matches
with os.fdopen(os.pidfd_open(matches[0]), "rb") as descriptor:
    signal.pidfd_send_signal(descriptor.fileno(), signal.SIGKILL)
print(f"Stopped the sole remote audit Python rank {matches[0]}.")
