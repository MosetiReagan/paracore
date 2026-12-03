"""Measure a reproducible generated corpus and CPU training workload through local-ai."""

import argparse
import hashlib
import json
import platform
import resource
import subprocess
import sys
import tempfile
import time
from itertools import product
from pathlib import Path

import torch
from verify_cli import Cli

_SAMPLE_SECONDS = 0.025


def process_tree_rss(pid):
    """Return sum of sampled resident bytes for the command and its descendants."""
    pending = [pid]
    visited = set()
    total = 0
    while pending:
        current = pending.pop()
        if current in visited:
            continue
        visited.add(current)
        proc = Path(f"/proc/{current}")
        try:
            lines = (proc / "status").read_text().splitlines()
        except FileNotFoundError:
            continue
        for line in lines:
            if line.startswith("VmRSS:"):
                total += int(line.split()[1]) * 1024
                break
        for thread in (proc / "task").glob("*/children"):
            try:
                pending.extend(int(child) for child in thread.read_text().split())
            except (FileNotFoundError, ProcessLookupError):
                continue
    return total


def measure(cli, operation, spec, threads, timeout):
    command = cli.command(operation, spec, threads)
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    peak_rss = 0
    total_rss_time = 0
    rss = 0
    start = time.monotonic()
    last_sample = start
    with (
        tempfile.TemporaryFile(mode="w+t", encoding="utf-8") as result_file,
        tempfile.TemporaryFile(mode="w+t", encoding="utf-8") as progress_file,
        subprocess.Popen(command, stdout=result_file, stderr=progress_file) as process,
    ):
        try:
            while process.poll() is None:
                sampled_at = time.monotonic()
                if sampled_at - start >= timeout:
                    raise TimeoutError(f"{operation} exceeded the {timeout}s benchmark deadline")
                total_rss_time += rss * (sampled_at - last_sample)
                last_sample = sampled_at
                rss = process_tree_rss(process.pid)
                peak_rss = max(peak_rss, rss)
                time.sleep(_SAMPLE_SECONDS)
        except BaseException:
            process.terminate()
            process.wait(timeout=10)
            raise
        end = time.monotonic()
        total_rss_time += rss * (end - last_sample)
        result_file.seek(0)
        progress_file.seek(0)
        diagnostics = progress_file.read()
        if process.returncode:
            raise RuntimeError(f"{operation} failed: {diagnostics}")
        result = json.load(result_file)
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    wall_seconds = end - start
    cpu_seconds = after.ru_utime - before.ru_utime + after.ru_stime - before.ru_stime
    progress = []
    for line in diagnostics.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict) and event.get("type") == "progress":
            progress.append(event["data"])
    return (
        result,
        progress,
        {
            "wall_seconds": wall_seconds,
            "cpu_seconds": cpu_seconds,
            "cpu_percent_one_logical_cpu": 100 * cpu_seconds / wall_seconds,
            "peak_sampled_rss_bytes": peak_rss,
            "average_sampled_rss_bytes": round(total_rss_time / wall_seconds),
        },
    )


def create_corpus(workspace, documents):
    path = workspace / "corpus.jsonl"
    topics = ["antenna", "camera", "network", "motor", "sensor", "relay", "controller"]
    with path.open("w", encoding="utf-8") as handle:
        for index in range(documents):
            text = (
                f"Manual entry {index:07}. Inspect the {topics[index % len(topics)]}. "
                "Record the input voltage, clean the contacts, and resume operation. "
                f"The logged measurement for sample {index} was {index % 31} volts."
            )
            handle.write(json.dumps({"text": text}) + "\n")
    return path.stat().st_size


def benchmark(cli, args):
    hardware = json.loads(subprocess.check_output([cli.binary, "hardware"], text=True, timeout=30))
    thread_counts = sorted(set(args.threads or [1, hardware["effective_threads"]]))
    if any(not 1 <= count <= hardware["effective_threads"] for count in thread_counts):
        raise ValueError(f"thread counts must be within 1–{hardware['effective_threads']}")
    bytes_in = create_corpus(cli.workspace, args.documents)
    with (cli.workspace / "corpus.jsonl").open("rb") as corpus:
        corpus_sha256 = hashlib.file_digest(corpus, "sha256").hexdigest()
    samples = []
    for repetition, threads in product(range(1, args.repeats + 1), thread_counts):
        name = f"r{repetition}-t{threads}"
        dataset, _, preparation = measure(
            cli,
            "prepare_dataset",
            {
                "sources": ["corpus.jsonl"],
                "output": f"datasets/{name}",
                "block_size": args.context,
                "vocab_size": 384,
                "validation_fraction": 0.1,
                "seed": 41,
            },
            threads,
            args.timeout,
        )
        documents = sum(split["documents"] for split in dataset["manifest"]["splits"].values())
        preparation.update(
            documents=documents,
            input_bytes=bytes_in,
            documents_per_second=documents / preparation["wall_seconds"],
            input_bytes_per_second=bytes_in / preparation["wall_seconds"],
            dataset_fingerprint=dataset["manifest"]["id"],
            tokenizer_sha256=dataset["manifest"]["files"]["tokenizer.json"]["sha256"],
        )
        result, progress, training = measure(
            cli,
            "train",
            {
                "dataset": dataset["dataset"],
                "output": f"runs/{name}",
                "mode": "scratch",
                "config": {
                    "d_model": args.width,
                    "n_heads": 4,
                    "n_layers": args.layers,
                    "d_ff": args.width * 4,
                },
                "steps": args.steps,
                "batch_size": args.batch,
                "grad_accum": 1,
                "checkpoint_every": args.checkpoint_every,
                "seed": 41,
            },
            threads,
            args.timeout,
        )
        training.update(
            steps=result["steps"],
            tokens=result["tokens"],
            loss=result["loss"],
            steps_per_second=result["steps"] / training["wall_seconds"],
            tokens_per_second=result["tokens"] / training["wall_seconds"],
            checkpoint_seconds=[
                event["checkpoint_seconds"] for event in progress if "checkpoint_seconds" in event
            ],
        )
        sample = {
            "threads": threads,
            "repetition": repetition,
            "dataset": preparation,
            "training": training,
        }
        if args.with_evaluation:
            evaluated, _, evaluation = measure(
                cli,
                "evaluate",
                {
                    "model": result["model"],
                    "dataset": dataset["dataset"],
                    "batch_size": args.batch,
                },
                threads,
                args.timeout,
            )
            evaluation.update(
                tokens=evaluated["tokens"],
                loss=evaluated["loss"],
                perplexity=evaluated["perplexity"],
                tokens_per_second=evaluated["tokens"] / evaluation["wall_seconds"],
            )
            sample["evaluation"] = evaluation
        if args.with_inference:
            generated, _, inference = measure(
                cli,
                "infer",
                {
                    "model": result["model"],
                    "dataset": dataset["dataset"],
                    "prompt": "Manual entry",
                    "max_new_tokens": 32,
                    "temperature": 0,
                    "seed": 41,
                },
                threads,
                args.timeout,
            )
            inference.update(
                tokens=generated["tokens"],
                tokens_per_second=generated["tokens"] / inference["wall_seconds"],
                generation_tokens_per_second=generated["tokens_per_second"],
                generation_seconds=generated["elapsed_seconds"],
                stop_reason=generated["stop_reason"],
                token_ids=generated["token_ids"],
            )
            sample["inference"] = inference
        samples.append(sample)
    return {
        "schema_version": 1,
        "source_revision": args.revision,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "hardware": hardware,
        "configuration": {
            "documents": args.documents,
            "steps": args.steps,
            "batch_size": args.batch,
            "model_width": args.width,
            "model_layers": args.layers,
            "context": args.context,
            "checkpoint_every": args.checkpoint_every,
            "rss_sample_seconds": _SAMPLE_SECONDS,
            "repetitions": args.repeats,
            "corpus_sha256": corpus_sha256,
            "inference": {
                "enabled": args.with_inference,
                "prompt": "Manual entry",
                "max_new_tokens": 32,
                "temperature": 0,
                "seed": 41,
            },
        },
        "samples": samples,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--revision", required=True)
    parser.add_argument("--threads", type=int, nargs="+")
    parser.add_argument("--documents", type=int, default=4096)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--width", type=int, default=96)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--context", type=int, default=64)
    parser.add_argument("--checkpoint-every", type=int, default=10)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--with-evaluation", action="store_true")
    parser.add_argument("--with-inference", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1 or args.timeout < 1:
        parser.error("--repeats and --timeout must be positive")
    with tempfile.TemporaryDirectory(prefix="local-ai-benchmark-") as directory:
        cli = Cli(args.binary.absolute(), args.python.absolute(), Path(directory))
        print(json.dumps(benchmark(cli, args), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
