"""Exercise the CLI and independently inspect the artifacts it produces."""

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import selectors
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from safetensors.torch import load_file

TIMEOUT = 120
SUITES = ("runtime", "data", "model", "training", "recovery", "finetuning")


class Cli:
    def __init__(self, binary, python, workspace):
        self.binary = binary
        self.python = python
        self.workspace = workspace
        self.spec = workspace / "request.json"

    def command(self, operation, spec, threads=1, memory_limit=None):
        self.spec.write_text(json.dumps(spec), encoding="utf-8")
        command = [
            self.binary,
            "run",
            "--workspace",
            self.workspace,
            "--spec",
            self.spec,
            "--python",
            self.python,
            "--threads",
            str(threads),
        ]
        if memory_limit is not None:
            command.extend(("--memory-limit-bytes", str(memory_limit)))
        return [*command, operation]

    def run(self, operation, spec, *, fail=False, threads=1, memory_limit=None):
        result = subprocess.run(
            self.command(operation, spec, threads, memory_limit),
            capture_output=True,
            text=True,
            timeout=TIMEOUT,
            check=False,
        )
        if fail:
            assert result.returncode != 0, f"{operation} unexpectedly succeeded: {result.stdout}"
            assert result.stderr.strip(), f"{operation} failed without a diagnostic"
            return result.stderr
        assert result.returncode == 0, f"{operation} failed: {result.stderr}"
        return json.loads(result.stdout)

    def interrupt_training(self, spec):
        with (
            subprocess.Popen(
                self.command("train", spec),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            ) as process,
            selectors.DefaultSelector() as selector,
        ):
            assert process.stderr is not None
            selector.register(process.stderr, selectors.EVENT_READ)
            output = b""
            diagnostics = []
            deadline = time.monotonic() + TIMEOUT
            checkpoint = None
            try:
                while checkpoint is None:
                    if not selector.select(max(0, deadline - time.monotonic())):
                        raise AssertionError(f"checkpoint wait timed out: {diagnostics}")
                    chunk = os.read(process.stderr.fileno(), 8192)
                    if not chunk:
                        raise AssertionError(
                            f"training exited before a durable checkpoint: {diagnostics}"
                        )
                    output += chunk
                    while b"\n" in output:
                        line, output = output.split(b"\n", 1)
                        try:
                            event = json.loads(line)
                        except ValueError:
                            diagnostics.append(line.decode(errors="replace"))
                            continue
                        if event["type"] != "progress":
                            diagnostics.append(event)
                            continue
                        checkpoint = event["data"].get("checkpoint")
                        if checkpoint:
                            assert event["data"]["step"] < spec["steps"]
                            assert (self.workspace / checkpoint).is_dir()
                            break
                process.send_signal(signal.SIGTERM)
                assert process.wait(timeout=10) != 0, "interrupted training reported success"
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=10)
        return checkpoint


def create_corpus(workspace):
    inputs = workspace / "inputs"
    inputs.mkdir()
    subjects = [
        "camera",
        "network",
        "motor",
        "sensor",
        "relay",
        "antenna",
        "controller",
    ]
    records = [
        f"Manual entry {index:03}: inspect the {subjects[index % len(subjects)]}. "
        "Record the reading, clean the contacts, and resume operation."
        for index in range(128)
    ]
    with (inputs / "records.jsonl").open("w", encoding="utf-8") as handle:
        for record in records[:32]:
            handle.write(json.dumps({"text": record}) + "\n")
    with (inputs / "records.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["text"])
        writer.writerows([[record] for record in records[32:64]])
    (inputs / "records.txt").write_text(
        "\n".join([*records[64:96], records[0], "  ", "x"]) + "\n",
        encoding="utf-8",
    )
    pq.write_table(pa.table({"text": records[96:]}), inputs / "records.parquet")


def dataset_spec(output="datasets/base"):
    return {
        "sources": [f"inputs/records.{ext}" for ext in ("jsonl", "csv", "txt", "parquet")],
        "output": output,
        "vocab_size": 288,
        "block_size": 16,
        "validation_fraction": 0.25,
        "seed": 42,
        "min_chars": 8,
    }


def verify_runtime(cli):
    result = subprocess.run(
        [cli.binary, "hardware"], capture_output=True, text=True, timeout=30, check=True
    )
    hardware = json.loads(result.stdout)
    expected_architecture = {"aarch64": "arm64", "x86_64": "x86_64"}[platform.machine()]
    assert hardware["architecture"] in (platform.machine(), expected_architecture)
    assert 1 <= hardware["effective_threads"] <= len(os.sched_getaffinity(0))
    assert hardware["memory_available_bytes"] > 0
    for threads in (0, hardware["effective_threads"] + 1):
        rejection = cli.run(
            "verify_dataset", {"dataset": "nonexistent"}, fail=True, threads=threads
        )
        assert "thread" in rejection.lower(), rejection


def verify_dataset_contents(workspace, manifest):
    assert manifest["version"] == 1
    assert manifest["block_size"] == 16
    assert 260 <= manifest["vocab_size"] <= 288
    for name, file_entry in manifest["files"].items():
        artifact = workspace / name
        assert artifact.is_file()
        assert artifact.stat().st_size == file_entry["bytes"]
        with artifact.open("rb") as handle:
            assert hashlib.file_digest(handle, "sha256").hexdigest() == file_entry["sha256"]
    documents = 0
    for split in ("train", "validation"):
        split_items = manifest["splits"][split]
        documents += split_items["documents"]
        table = pq.read_table(workspace / f"{split}.parquet")
        assert table.column_names == ["input_ids"]
        assert table.num_rows == split_items["rows"] > 0
        for row in table["input_ids"].to_pylist():
            assert len(row) == 17
            assert all(
                isinstance(token, int) and 0 <= token < manifest["vocab_size"] for token in row
            )
    assert documents == 128, "duplicate or short documents reached the packed dataset"


def verify_data(cli):
    create_corpus(cli.workspace)
    prepared = cli.run("prepare_dataset", dataset_spec())
    manifest = prepared["manifest"]
    dataset_path = cli.workspace / prepared["dataset"]
    verify_dataset_contents(dataset_path, manifest)
    assert cli.run("verify_dataset", {"dataset": prepared["dataset"]})["manifest"] == manifest
    cli.run(
        "verify_dataset",
        {"dataset": prepared["dataset"]},
        fail=True,
        memory_limit=1_048_576,
    )
    repeated = cli.run("prepare_dataset", dataset_spec("datasets/repeat"))
    assert repeated["manifest"]["files"] == manifest["files"], "packing was not reproducible"

    with tempfile.TemporaryDirectory() as outside_name:
        outside = Path(outside_name)
        outside_dataset = outside / "dataset"
        shutil.copytree(dataset_path, outside_dataset)
        (cli.workspace / "linked-dataset").symlink_to(outside_dataset, target_is_directory=True)
        cli.run("verify_dataset", {"dataset": str(outside_dataset)}, fail=True)
        cli.run(
            "verify_dataset",
            {"dataset": os.path.relpath(outside_dataset, cli.workspace)},
            fail=True,
        )
        cli.run("verify_dataset", {"dataset": "linked-dataset"}, fail=True)
        os.replace(dataset_path / "tokenizer.json", outside / "tokenizer.json")
        (dataset_path / "tokenizer.json").symlink_to(outside / "tokenizer.json")
        cli.run("verify_dataset", {"dataset": prepared["dataset"]}, fail=True)
        (dataset_path / "tokenizer.json").unlink()
        os.replace(outside / "tokenizer.json", dataset_path / "tokenizer.json")

    artifact = dataset_path / "train.parquet"
    original = artifact.read_bytes()
    modified = bytearray(original)
    modified[len(modified) // 2] ^= 1
    artifact.write_bytes(modified)
    cli.run("verify_dataset", {"dataset": prepared["dataset"]}, fail=True)
    artifact.write_bytes(original)
    cli.run("verify_dataset", {"dataset": prepared["dataset"]})
    return manifest


def model_spec(manifest, output="models/initial"):
    return {
        "output": output,
        "seed": 29,
        "config": {
            "vocab_size": manifest["vocab_size"],
            "block_size": manifest["block_size"],
            "d_model": 32,
            "n_heads": 4,
            "n_layers": 2,
            "d_ff": 64,
            "dropout": 0.2,
        },
    }


def model_weights(cli, artifact):
    return load_file(cli.workspace / artifact / "model.safetensors", device="cpu")


def assert_equal_weights(expected, actual):
    assert expected.keys() == actual.keys()
    for name in expected:
        assert torch.equal(expected[name], actual[name]), f"tensor differs: {name}"


def verify_model(cli, manifest):
    result = cli.run("create_model", model_spec(manifest))
    initial = model_weights(cli, result["model"])
    assert initial
    assert sum(tensor.numel() for tensor in initial.values()) == result["parameters"]
    assert all(torch.isfinite(tensor).all() for tensor in initial.values())
    repeated = cli.run("create_model", model_spec(manifest, "models/repeat"))
    assert_equal_weights(initial, model_weights(cli, repeated["model"]))
    invalid = model_spec(manifest, "models/invalid")
    invalid["config"]["n_heads"] = 3
    cli.run("create_model", invalid, fail=True)
    assert not (cli.workspace / invalid["output"]).exists()
    return result["model"]


def train_spec(model, output="runs/uninterrupted"):
    return {
        "dataset": "datasets/base",
        "model": model,
        "output": output,
        "mode": "scratch",
        "steps": 40,
        "batch_size": 4,
        "grad_accum": 3,
        "learning_rate": 0.002,
        "warmup_steps": 3,
        "seed": 41,
        "checkpoint_every": 2,
        "keep_checkpoints": 2,
        "activation_checkpointing": True,
    }


def verify_training(cli, model):
    spec = train_spec(model)
    result = cli.run("train", spec)
    assert result["steps"] == spec["steps"]
    assert math.isfinite(result["loss"]) and result["loss"] > 0
    assert 0 < result["tokens"] <= spec["steps"] * spec["batch_size"] * spec["grad_accum"] * 16
    initial = model_weights(cli, model)
    trained = model_weights(cli, result["model"])
    assert trained.keys() == initial.keys()
    assert all(torch.isfinite(tensor).all() for tensor in trained.values())
    assert any(not torch.equal(trained[name], initial[name]) for name in initial)
    checkpoints = cli.workspace / spec["output"] / "checkpoints"
    published = sorted(path for path in checkpoints.glob("step-*") if path.is_dir())
    assert len(published) == spec["keep_checkpoints"]
    assert cli.workspace / result["checkpoint"] == published[-1]
    return result


def verify_recovery(cli, model, uninterrupted):
    spec = train_spec(model, "runs/interrupted")
    checkpoint = cli.interrupt_training(spec)
    assert not (cli.workspace / spec["output"] / "model").exists()
    candidates = sorted((cli.workspace / checkpoint).parent.glob("step-*/*.safetensors"))
    assert candidates, "checkpoint lacks a weights artifact"
    originals = {artifact: artifact.read_bytes() for artifact in candidates}
    try:
        for artifact, content in originals.items():
            artifact.write_bytes(bytes([content[0] ^ 1]) + content[1:])
        rejection = cli.run("train", {**spec, "resume": True}, fail=True)
        assert "integrity" in rejection.lower() or "checkpoint" in rejection.lower(), rejection
    finally:
        for artifact, content in originals.items():
            artifact.write_bytes(content)

    resumed = cli.run("train", {**spec, "resume": True})
    assert resumed["steps"] == uninterrupted["steps"]
    assert resumed["tokens"] == uninterrupted["tokens"]
    assert resumed["loss"] == uninterrupted["loss"]
    assert_equal_weights(
        model_weights(cli, uninterrupted["model"]),
        model_weights(cli, resumed["model"]),
    )


def verify_finetuning(cli, trained):
    base_path = trained["model"]
    base = model_weights(cli, base_path)
    spec = {**train_spec(base_path), "steps": 4, "warmup_steps": 0}
    for mode in ("continued", "full"):
        result = cli.run("train", {**spec, "mode": mode, "output": f"runs/{mode}"})
        updated = model_weights(cli, result["model"])
        assert result["steps"] == 4
        assert any(not torch.equal(base[name], updated[name]) for name in base)
        assert_equal_weights(base, model_weights(cli, base_path))

    adapter = cli.run("train", {**spec, "mode": "lora", "output": "runs/lora"})["adapter"]
    merged = cli.run(
        "merge_adapter",
        {"model": base_path, "adapter": adapter, "output": "models/merged"},
    )
    updated = model_weights(cli, merged["model"])
    assert updated.keys() == base.keys()
    assert any(not torch.equal(base[name], updated[name]) for name in base)
    assert_equal_weights(base, model_weights(cli, base_path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--through", choices=SUITES, default=SUITES[-1])
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="local-ai-cli-") as directory:
        cli = Cli(args.binary.absolute(), args.python.absolute(), Path(directory))
        stages = SUITES[: SUITES.index(args.through) + 1]
        verify_runtime(cli)
        print("PASS runtime", flush=True)
        if "data" in stages:
            manifest = verify_data(cli)
            print("PASS datasets", flush=True)
        if "model" in stages:
            model = verify_model(cli, manifest)
            print("PASS model initialization and reload", flush=True)
        if "training" in stages:
            trained = verify_training(cli, model)
            print("PASS CPU training and checkpoint retention", flush=True)
        if "recovery" in stages:
            verify_recovery(cli, model, trained)
            print("PASS interruption, integrity, and deterministic recovery", flush=True)
        if "finetuning" in stages:
            verify_finetuning(cli, trained)
            print(
                "PASS continued pretraining, full fine-tuning and LoRA merge",
                flush=True,
            )


if __name__ == "__main__":
    main()
