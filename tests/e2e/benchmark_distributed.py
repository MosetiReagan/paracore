"""Measure same-host strong scaling at a fixed global batch and thread count per rank."""

import argparse
import json
import os
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def run_workers(workspace, operation, specs, thread_count):
    workers = []
    try:
        for spec in specs:
            request = {
                "version": 1,
                "operation": operation,
                "workspace": str(workspace),
                "threads": thread_count,
                "spec": spec,
            }
            process = subprocess.Popen(
                [sys.executable, "-m", "local_ai_worker"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            workers.append(process)
            process.stdin.write(json.dumps(request) + "\n")
            process.stdin.close()
            process.stdin = None
        results = []
        for worker in workers:
            output, diagnostics = worker.communicate(timeout=300)
            events = [json.loads(line) for line in output.splitlines()]
            if worker.returncode or not events or events[-1]["type"] != "result":
                raise RuntimeError(f"worker failed: {events[-1:]}\n{diagnostics}")
            checkpoints = [
                event["data"]["checkpoint_seconds"]
                for event in events
                if event["type"] == "progress" and "checkpoint_seconds" in event["data"]
            ]
            results.append(events[-1]["data"] | {"checkpoint_seconds": sum(checkpoints)})
        return results
    finally:
        for worker in workers:
            if worker.poll() is None:
                worker.kill()
                worker.wait()


def measure(workspace, spec, ranks, thread_count):
    if ranks == 1:
        operation, specs = "train", [spec]
    else:
        operation = "train_distributed_rank"
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        specs = [
            spec
            | {
                "rank": rank,
                "world_size": ranks,
                "master_addr": "127.0.0.1",
                "master_port": port,
                "interface": "lo",
                "batch_size": spec["batch_size"] // ranks,
            }
            for rank in range(ranks)
        ]
    started = time.monotonic()
    ranks_result = run_workers(workspace, operation, specs, thread_count)
    leader = ranks_result[0]
    return {
        "wall_seconds": time.monotonic() - started,
        "training_seconds": leader["seconds"],
        "tokens": leader["tokens"],
        "tokens_per_second": leader["tokens_per_second"],
        "steps_per_second": leader["steps_per_second"],
        "rank_peak_rss_bytes": [result["peak_rss_bytes"] for result in ranks_result],
        "rank_average_rss_bytes": [result["average_rss_bytes"] for result in ranks_result],
        "checkpoint_seconds": leader["checkpoint_seconds"],
        "rank_average_cpu_percent": [
            100 * result["cpu_seconds"] / result["seconds"] for result in ranks_result
        ],
        "rank_cpu_seconds": [result["cpu_seconds"] for result in ranks_result],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", default=60, type=int)
    parser.add_argument("--threads-per-rank", default=2, type=int)
    parser.add_argument("--repetitions", default=3, type=int)
    args = parser.parse_args()
    cpu_count = len(os.sched_getaffinity(0))
    if not 1 <= args.threads_per_rank <= cpu_count // 2:
        parser.error("the two rank allocation must fit available CPU affinity")
    if args.steps < 1 or args.repetitions < 1:
        parser.error("steps and repetitions must be positive")
    results = {"single": [], "two_ranks": []}
    with tempfile.TemporaryDirectory(prefix="local-ai-gloo-benchmark-") as tempdir:
        workspace = Path(tempdir)
        (workspace / "corpus.txt").write_text(
            "\n".join(
                f"Record {index:04d} for the catalog. "
                f"Day {index % 31:02d} has temperature {(index * 3) % 51:02d} degrees. "
                f"Sensor {index % 7:02d} reports humidity {index % 79:02d} percent."
                for index in range(1024)
            ),
            encoding="utf-8",
        )
        run_workers(
            workspace,
            "prepare_dataset",
            [{"sources": ["corpus.txt"], "output": "data", "vocab_size": 256, "block_size": 64}],
            1,
        )
        spec = {
            "dataset": "data",
            "steps": args.steps,
            "batch_size": 8,
            "grad_accum": 2,
            "seed": 2026,
            "checkpoint_every": args.steps,
            "config": {"d_model": 64, "n_heads": 4, "n_layers": 2, "d_ff": 128},
        }
        for repetition in range(args.repetitions):
            # Alternate run order to account for system load changing over time.
            order = [("single", 1), ("two_ranks", 2)]
            if repetition % 2:
                order.reverse()
            for name, ranks in order:
                result = measure(
                    workspace,
                    spec | {"output": f"run-{name}-{repetition}"},
                    ranks,
                    args.threads_per_rank,
                )
                results[name].append(result)
    single_rate, two_rate = (
        statistics.median(run["tokens_per_second"] for run in results[name])
        for name in ("single", "two_ranks")
    )
    if len({run["tokens"] for series in results.values() for run in series}) != 1:
        raise RuntimeError("worker counts differ across configurations")
    print(
        json.dumps(
            {
                "workload": spec,
                "logical_cpus": cpu_count,
                "threads_per_rank": args.threads_per_rank,
                "repetitions": args.repetitions,
                "median_single_tokens_per_second": single_rate,
                "median_two_ranks_tokens_per_second": two_rate,
                "speedup": two_rate / single_rate,
                "parallel_efficiency": two_rate / single_rate / 2,
                "runs": results,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
