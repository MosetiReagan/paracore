"""Repeat real two-rank completion and require clean native process teardown.

Optional --abort-trace loads the companion diagnostic abort-trace.c shared
library in children. SIGABRT remains a failure; no retries or exit rewriting.
"""

import argparse
import json
import os
import resource
import shutil
import sys
import tempfile
import time
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempts", type=int, default=40)
    parser.add_argument("--abort-trace", type=Path)
    args = parser.parse_args()
    if not 1 <= args.attempts <= 1000:
        parser.error("attempts must be between 1 and 1000")
    # Use the existing acceptance harness, including its native exit checks.
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tests"))
    from test_distributed import _config, _ranks, _receive
    from test_training import dataset

    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if args.abort_trace is not None:
        os.environ["LD_PRELOAD"] = str(args.abort_trace.resolve(strict=True))
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(prefix="local-ai-gloo-teardown-stress-") as directory:
        workspace = Path(directory)
        dataset(workspace)
        follower = workspace / "follower"
        follower.mkdir()
        shutil.copytree(workspace / "packed", follower / "packed")
        reference = None
        for attempt in range(1, args.attempts + 1):
            started = time.monotonic()
            spec = {
                "dataset": "packed",
                "output": f"run-{attempt:03d}",
                "config": _config(),
                "steps": 3,
                "batch_size": 7,
                "grad_accum": 3,
                "seed": 91,
                "checkpoint_every": 2,
            }
            with _ranks([workspace, follower], spec) as workers:
                main, peer = (_receive(worker) for worker in workers)
            metrics = main[-1]["data"]
            if reference is None:
                reference = metrics["loss"]
            assert metrics["loss"] == reference
            assert metrics["step"] == 3 and metrics["tokens"] == 756
            assert peer[-1]["data"]["rank"] == 1
            print(
                json.dumps(
                    {
                        "attempt": attempt,
                        "seconds": round(time.monotonic() - started, 3),
                        "loss": metrics["loss"],
                        "two_real_worker_exits": "both 0",
                        "result": "PASS",
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
            shutil.rmtree(workspace / spec["output"])


if __name__ == "__main__":
    main()
