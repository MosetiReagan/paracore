"""Bounded six-process CPU contention for the revised six-core benchmark scope."""

import argparse
import json
import multiprocessing
import os
import time
from pathlib import Path


def burn(deadline, stopped):
    value = 1
    while time.monotonic() < deadline and not stopped.is_set():
        for _ in range(10000):
            value = (value * 1664525 + 1013904223) & 0xFFFFFFFF


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ready-file", required=True, type=Path)
    parser.add_argument("--stop-file", required=True, type=Path)
    parser.add_argument("--seconds", default=300, type=float)
    args = parser.parse_args()
    if not 0 < args.seconds <= 300:
        raise ValueError("Load lifetime must be between zero and 300 seconds")

    relative = next(
        line.split(":", 2)[2]
        for line in Path("/proc/self/cgroup").read_text().splitlines()
        if line.startswith("0::")
    )
    group = Path("/sys/fs/cgroup") / relative.lstrip("/")

    def controls():
        return {
            key: (group / key).read_text().strip()
            for key in ("cpu.max", "cpu.stat", "memory.max", "memory.peak", "memory.swap.max")
        }

    before = controls()
    assert os.sched_getaffinity(0) == {0, 1, 2, 3, 4, 5}
    assert before["cpu.max"] == "600000 100000"
    assert int(before["memory.max"]) == 128 * 2**20
    assert before["memory.swap.max"] == "0"

    started = time.monotonic()
    deadline = started + args.seconds
    stopped = multiprocessing.Event()
    workers = [multiprocessing.Process(target=burn, args=(deadline, stopped)) for _ in range(6)]
    for worker in workers:
        worker.start()
    try:
        assert all(worker.is_alive() for worker in workers)
        info = {
            "scope": relative,
            "affinity": sorted(os.sched_getaffinity(0)),
            "worker_pids": [worker.pid for worker in workers],
            "maximum_lifetime_seconds": args.seconds,
            "controls_before": before,
        }
        args.ready_file.write_text(json.dumps(info) + "\n")
        print(json.dumps({"start": info}), flush=True)
        while time.monotonic() < deadline and not args.stop_file.exists():
            time.sleep(0.05)
        reason = "requested" if args.stop_file.exists() else "deadline"
    finally:
        stopped.set()
        for worker in workers:
            worker.join(timeout=4)
            if worker.is_alive():
                worker.kill()
                worker.join(timeout=4)
        assert all(worker.exitcode == 0 for worker in workers)
    after = controls()
    print(
        json.dumps(
            {
                "stop_reason": reason,
                "wall_seconds": time.monotonic() - started,
                "worker_exitcodes": [worker.exitcode for worker in workers],
                "controls_after": after,
            }
        ),
        flush=True,
    )
    assert reason == "requested", "Load ended before the benchmark requested termination"


if __name__ == "__main__":
    main()
