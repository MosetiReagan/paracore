"""Measure same-host strong scaling at a fixed global batch and thread count per rank."""

import argparse
import hashlib
import json
import os
import platform
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path


def run_workers(workspace, operation, specs, thread_count, *, environment=None, timeout=300):
    workers = []
    readers = ThreadPoolExecutor(max_workers=max(1, len(specs)))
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
                env=environment,
            )
            workers.append(process)
            process.stdin.write(json.dumps(request) + "\n")
            process.stdin.close()
            process.stdin = None
        # Every rank emits progress. Drain all pipes while collectives run so a
        # follower cannot block its peers when its output exceeds pipe capacity.
        outputs = [readers.submit(worker.communicate, timeout=timeout) for worker in workers]
        results = []
        for worker, output in zip(workers, outputs):
            output, diagnostics = output.result()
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
        # Stop every peer before joining readers, including timeout/failure paths.
        readers.shutdown(wait=True)
        for worker in workers:
            worker.communicate(timeout=10)


def measure(workspace, spec, ranks, thread_count, *, environment=None, timeout=300):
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
    ranks_result = run_workers(
        workspace, operation, specs, thread_count, environment=environment, timeout=timeout
    )
    leader = ranks_result[0]
    run_metadata = json.loads((workspace / spec["output"] / "run.json").read_text())
    return {
        "wall_seconds": time.monotonic() - started,
        "training_seconds": leader["seconds"],
        "step": leader["step"],
        "examples": leader["examples"],
        "tokens": leader["tokens"],
        "loss": leader["loss"],
        "trainable_parameters": leader["trainable_parameters"],
        "torch_version": run_metadata["torch_version"],
        "model_config": run_metadata["model_config"],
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


def source_environment(root):
    package = root / "python" / "local_ai_worker"
    if not (package / "__main__.py").is_file():
        raise ValueError("source root must contain python/local_ai_worker/__main__.py")
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(root / "python") + (
        os.pathsep + environment["PYTHONPATH"] if environment.get("PYTHONPATH") else ""
    )
    hashes = {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(package.glob("*.py"))
    }
    tree_hash = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True, capture_output=True, check=False
    )
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--", "python", "pyproject.toml", "uv.lock"],
        cwd=root,
        text=True,
        capture_output=True,
        check=False,
    )
    return environment, {
        "root": str(root),
        "git_revision": revision.stdout.strip() if revision.returncode == 0 else None,
        "worker_dirty": bool(dirty.stdout.strip()) if dirty.returncode == 0 else None,
        "worker_tree_sha256": tree_hash,
        "worker_files_sha256": hashes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", default=60, type=int)
    parser.add_argument("--threads-per-rank", default=2, type=int)
    parser.add_argument("--repetitions", default=3, type=int)
    parser.add_argument("--ranks", nargs="+", default=[1, 2], type=int)
    parser.add_argument("--width", default=64, type=int)
    parser.add_argument("--heads", default=4, type=int)
    parser.add_argument("--layers", default=2, type=int)
    parser.add_argument("--ffn-width", default=128, type=int)
    parser.add_argument("--context", default=64, type=int)
    parser.add_argument("--vocab-size", default=256, type=int)
    parser.add_argument("--global-batch-size", default=8, type=int)
    parser.add_argument("--grad-accum", default=2, type=int)
    parser.add_argument("--documents", default=1024, type=int)
    parser.add_argument("--activation-checkpointing", action="store_true")
    parser.add_argument("--timeout-seconds", default=300, type=int)
    parser.add_argument("--label", default="unlabelled")
    parser.add_argument("--source-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    cpu_count = len(os.sched_getaffinity(0))
    if len(set(args.ranks)) != len(args.ranks) or any(not 1 <= rank <= 64 for rank in args.ranks):
        parser.error("ranks must be distinct integers from 1 to 64")
    if not 1 <= args.threads_per_rank or max(args.ranks) * args.threads_per_rank > cpu_count:
        parser.error("the largest rank allocation must fit available CPU affinity")
    if args.steps < 1 or args.repetitions < 1:
        parser.error("steps and repetitions must be positive")
    if not 4 <= args.width <= 32768 or not 1 <= args.heads <= 1024:
        parser.error("width or head count is outside the model factory limits")
    if args.width % args.heads:
        parser.error("model width must be divisible by head count")
    if not 1 <= args.layers <= 1024 or not 4 <= args.ffn_width <= 131072:
        parser.error("layer count or feed-forward width is outside the model factory limits")
    if not 1 <= args.context <= 4096 or not 16 <= args.vocab_size <= 100000:
        parser.error("context or vocabulary is outside the dataset preparation limits")
    if not 1 <= args.global_batch_size <= 4096 or any(
        args.global_batch_size % rank for rank in args.ranks
    ):
        parser.error("global batch size must be from 1 to 4096 and divisible by every rank count")
    if not 1 <= args.grad_accum <= 4096 or args.documents < 2 or args.timeout_seconds < 10:
        parser.error("invalid accumulation count, document count or timeout")
    try:
        environment, source = source_environment(args.source_root.resolve(strict=True))
    except (ValueError, OSError) as error:
        parser.error(str(error))

    names = {rank: {1: "single", 2: "two_ranks"}.get(rank, f"{rank}_ranks") for rank in args.ranks}
    results = {name: [] for name in names.values()}
    starting_load = os.getloadavg()
    with tempfile.TemporaryDirectory(prefix="paracore-gloo-benchmark-") as tempdir:
        workspace = Path(tempdir)
        (workspace / "corpus.txt").write_text(
            "\n".join(
                f"Record {index:04d} for the catalog. "
                f"Day {index % 31:02d} has temperature {(index * 3) % 51:02d} degrees. "
                f"Sensor {index % 7:02d} reports humidity {index % 79:02d} percent."
                for index in range(args.documents)
            ),
            encoding="utf-8",
        )
        prepared = run_workers(
            workspace,
            "prepare_dataset",
            [
                {
                    "sources": ["corpus.txt"],
                    "output": "data",
                    "vocab_size": args.vocab_size,
                    "block_size": args.context,
                }
            ],
            1,
            environment=environment,
            timeout=args.timeout_seconds,
        )[0]
        spec = {
            "dataset": "data",
            "steps": args.steps,
            "batch_size": args.global_batch_size,
            "grad_accum": args.grad_accum,
            "seed": 2026,
            "checkpoint_every": args.steps,
            "activation_checkpointing": args.activation_checkpointing,
            "config": {
                "d_model": args.width,
                "n_heads": args.heads,
                "n_layers": args.layers,
                "d_ff": args.ffn_width,
            },
        }
        for repetition in range(args.repetitions):
            # Alternate run order to account for system load changing over time.
            order = list(names.items())
            if repetition % 2:
                order.reverse()
            for ranks, name in order:
                result = measure(
                    workspace,
                    spec | {"output": f"run-{name}-{repetition}"},
                    ranks,
                    args.threads_per_rank,
                    environment=environment,
                    timeout=args.timeout_seconds,
                )
                results[name].append(result)
    _, final_source = source_environment(args.source_root.resolve(strict=True))
    if final_source["worker_tree_sha256"] != source["worker_tree_sha256"]:
        raise RuntimeError("worker source changed while the benchmark was running")
    medians = {
        name: statistics.median(run["tokens_per_second"] for run in series)
        for name, series in results.items()
    }
    for field in ("tokens", "examples", "step"):
        if len({run[field] for series in results.values() for run in series}) != 1:
            raise RuntimeError(f"worker {field} counts differ across configurations")
    report = {
        "measured_at": datetime.now(UTC).isoformat(),
        "label": args.label,
        "source": source,
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "load_average_at_start": starting_load,
        "load_average_at_finish": os.getloadavg(),
        "workload": spec,
        "dataset": {
            "documents_requested": args.documents,
            "manifest_id": prepared["manifest"]["id"],
            "vocab_size": prepared["manifest"]["vocab_size"],
            "block_size": prepared["manifest"]["block_size"],
        },
        "logical_cpus": cpu_count,
        "threads_per_rank": args.threads_per_rank,
        "repetitions": args.repetitions,
        "median_tokens_per_second": medians,
        "torch_version": next(iter(results.values()))[0]["torch_version"],
        "trainable_parameters": next(iter(results.values()))[0]["trainable_parameters"],
        "runs": results,
    }
    if {1, 2} <= names.keys():
        single_rate, two_rate = medians["single"], medians["two_ranks"]
        report.update(
            median_single_tokens_per_second=single_rate,
            median_two_ranks_tokens_per_second=two_rate,
            speedup=two_rate / single_rate,
            parallel_efficiency=two_rate / single_rate / 2,
        )
    encoded = json.dumps(report, indent=2) + "\n"
    if args.output is not None:
        args.output.write_text(encoded, encoding="utf-8")
    print(encoded, end="")


if __name__ == "__main__":
    main()
