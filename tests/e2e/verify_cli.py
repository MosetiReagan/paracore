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
SUITES = ("runtime", "data", "model", "training", "recovery", "finetuning", "evaluation")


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


def interrupt_after_checkpoint(command, workspace, steps, interrupt):
    with (
        subprocess.Popen(
            command,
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
                        assert event["data"]["step"] < steps
                        assert (workspace / checkpoint).is_dir()
                        break
            interrupt(process)
            _, remaining = process.communicate(timeout=30)
            assert process.returncode != 0, "interrupted training reported success"
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)
    return checkpoint, b"\n".join([output, remaining]).decode(errors="replace")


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
    assert repeated["manifest"] == manifest, "packing was not reproducible"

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


def reference_loss(cli, model_path, split, limit=None):
    from local_ai_worker.model import load_model

    dataset = cli.workspace / "datasets/base"
    manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    rows = pq.read_table(dataset / f"{split}.parquet")["input_ids"].to_pylist()
    tokens = torch.tensor(rows[:limit], dtype=torch.int64)
    model = load_model(cli.workspace / model_path).eval()
    with torch.inference_mode():
        logits = model(tokens[:, :-1])
        labels = tokens[:, 1:]
        mask = labels != manifest["pad_token_id"]
        log_probs = torch.log_softmax(logits, dim=-1)
        loss = -log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)[mask].mean().item()
    return loss, int(mask.sum())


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
    return result


def verify_training_loss(cli, manifest):
    config = model_spec(manifest, "models/loss-reference")
    config["config"]["dropout"] = 0.0
    model = cli.run("create_model", config)["model"]
    loss, tokens = reference_loss(cli, model, "train", limit=4)
    measured = cli.run(
        "train",
        {
            **train_spec(model, "runs/loss-reference"),
            "steps": 1,
            "grad_accum": 1,
            "warmup_steps": 0,
        },
    )
    assert measured["tokens"] == tokens
    assert math.isclose(measured["loss"], loss, rel_tol=1e-6)


def use_small_row_groups(cli):
    dataset = cli.workspace / "datasets/base"
    train = dataset / "train.parquet"
    table = pq.read_table(train)
    pq.write_table(table, train, row_group_size=4)
    manifest_path = dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    contents = train.read_bytes()
    manifest["files"]["train.parquet"] = {
        "sha256": hashlib.sha256(contents).hexdigest(),
        "bytes": len(contents),
    }
    del manifest["id"]
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
    manifest["id"] = hashlib.sha256(canonical.encode()).hexdigest()
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")


def verify_recovery(cli, model):
    use_small_row_groups(cli)
    cli.run("verify_dataset", {"dataset": "datasets/base"})
    spec = {
        **train_spec(model, "runs/resume-baseline"),
        "batch_size": 3,
        "grad_accum": 2,
        "checkpoint_every": 1,
        "keep_checkpoints": 2,
    }
    uninterrupted = cli.run("train", spec)
    checkpoints = cli.workspace / spec["output"] / "checkpoints"
    published = sorted(path for path in checkpoints.glob("step-*") if path.is_dir())
    assert len(published) == spec["keep_checkpoints"]
    assert cli.workspace / uninterrupted["checkpoint"] == published[-1]

    spec["output"] = "runs/interrupted"
    checkpoint, _ = interrupt_after_checkpoint(
        cli.command("train", spec),
        cli.workspace,
        spec["steps"],
        lambda process: process.send_signal(signal.SIGTERM),
    )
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
    reused_tokenizer = f"{base_path}/tokenizer.json"
    reused = cli.run(
        "prepare_dataset",
        {**dataset_spec("datasets/reused"), "tokenizer": reused_tokenizer},
    )
    assert (cli.workspace / reused["dataset"] / "tokenizer.json").read_bytes() == (
        cli.workspace / reused_tokenizer
    ).read_bytes()
    spec = {
        **train_spec(base_path),
        "dataset": reused["dataset"],
        "steps": 4,
        "warmup_steps": 0,
    }
    variants = {}
    for mode in ("continued", "full"):
        result = cli.run("train", {**spec, "mode": mode, "output": f"runs/{mode}"})
        variants[mode] = result["model"]
        updated = model_weights(cli, result["model"])
        assert result["steps"] == 4
        assert any(not torch.equal(base[name], updated[name]) for name in base)
        assert_equal_weights(base, model_weights(cli, base_path))

    adapter = cli.run("train", {**spec, "mode": "lora", "output": "runs/lora"})["adapter"]
    merge = {"model": base_path, "adapter": adapter, "output": "models/merged"}
    cli.run(
        "merge_adapter",
        {**merge, "model": variants["full"], "output": "models/incorrect-base"},
        fail=True,
    )
    merged = cli.run("merge_adapter", merge)
    updated = model_weights(cli, merged["model"])
    assert updated.keys() == base.keys()
    artifact = cli.workspace / adapter
    adapter_weights = load_file(artifact / "adapter.safetensors", device="cpu")
    metadata = json.loads((artifact / "adapter.json").read_text(encoding="utf-8"))
    expected = dict(base)
    assert adapter_weights
    for name, down in adapter_weights.items():
        if not name.endswith(".lora_a"):
            continue
        layer = name.removesuffix(".lora_a")
        up = adapter_weights[f"{layer}.lora_b"]
        key = f"{layer}.weight"
        expected[key] = base[key] + (up @ down) * (metadata["alpha"] / metadata["rank"])
    assert any(not torch.equal(base[name], expected[name]) for name in base)
    for name in base:
        torch.testing.assert_close(updated[name], expected[name])
    assert_equal_weights(base, model_weights(cli, base_path))

    tokenizer = json.loads((cli.workspace / reused_tokenizer).read_text(encoding="utf-8"))
    vocab = tokenizer["model"]["vocab"]
    ordinary = sorted((token for token in vocab if vocab[token] >= 4), key=vocab.get)
    first, second = ordinary[:2]
    vocab[first], vocab[second] = vocab[second], vocab[first]
    alternate = "inputs/alternate-tokenizer.json"
    (cli.workspace / alternate).write_text(json.dumps(tokenizer), encoding="utf-8")
    wrong = cli.run(
        "prepare_dataset",
        {**dataset_spec("datasets/alternate-tokenizer"), "tokenizer": alternate},
    )
    assert wrong["manifest"]["vocab_size"] == reused["manifest"]["vocab_size"]
    rejection = cli.run(
        "train",
        {
            **spec,
            "dataset": wrong["dataset"],
            "mode": "continued",
            "output": "runs/incorrect-tokenizer",
        },
        fail=True,
    )
    assert "tokenizer" in rejection.lower(), rejection


def verify_evaluation(cli, trained, llama_completion):
    model = trained["model"]
    spec = {"model": model, "dataset": "datasets/base", "batch_size": 3}
    evaluated = cli.run("evaluate", spec)
    expected_loss, expected_tokens = reference_loss(cli, model, "validation")
    assert evaluated["tokens"] == expected_tokens
    assert math.isclose(evaluated["loss"], expected_loss, rel_tol=1e-6)
    assert math.isclose(evaluated["perplexity"], math.exp(expected_loss), rel_tol=1e-6)
    assert evaluated["tokens_per_second"] > 0
    rejection = cli.run("evaluate", {**spec, "dataset": "datasets/alternate-tokenizer"}, fail=True)
    assert "tokenizer" in rejection.lower(), rejection

    exported = cli.run(
        "export_model",
        {"model": model, "output": "exports/safe", "format": "safetensors"},
    )
    assert_equal_weights(model_weights(cli, model), model_weights(cli, exported["artifact"]))
    infer_spec = {
        "model": exported["artifact"],
        "prompt": "Manual entry",
        "max_new_tokens": 8,
        "temperature": 0,
        "seed": 1,
    }
    inferred = cli.run("infer", infer_spec)
    assert isinstance(inferred["text"], str)
    assert 1 <= inferred["tokens"] == len(inferred["token_ids"]) <= infer_spec["max_new_tokens"]
    repeated = cli.run("infer", {**infer_spec, "seed": 2})
    assert repeated["text"] == inferred["text"]
    assert repeated["token_ids"] == inferred["token_ids"]

    quantized = cli.run(
        "export_model",
        {"model": model, "output": "exports/int8", "format": "int8"},
    )
    quant_path = cli.workspace / quantized["artifact"]
    quantized_weights = load_file(quant_path / "model.int8.safetensors", device="cpu")
    assert any(tensor.dtype == torch.int8 for tensor in quantized_weights.values())
    quant_eval = cli.run("evaluate", {**spec, "model": quantized["artifact"]})
    assert quant_eval["tokens"] == expected_tokens
    assert abs(quant_eval["loss"] - expected_loss) < 0.1
    assert cli.run("infer", {**infer_spec, "model": quantized["artifact"]})["tokens"] > 0

    gguf = cli.run("export_model", {"model": model, "output": "exports/gguf", "format": "gguf"})
    gguf_path = cli.workspace / gguf["artifact"]
    if gguf_path.is_dir():
        (gguf_path,) = gguf_path.glob("*.gguf")
    with gguf_path.open("rb") as handle:
        assert handle.read(4) == b"GGUF"
        assert int.from_bytes(handle.read(4), "little") >= 3
    if llama_completion:
        completed = subprocess.run(
            [
                llama_completion,
                "--model",
                gguf_path,
                "--prompt",
                "Manual entry",
                "--predict",
                "3",
                "--temp",
                "0",
                "--threads",
                "1",
                "--gpu-layers",
                "0",
                "--no-conversation",
                "--no-display-prompt",
                "--simple-io",
            ],
            capture_output=True,
            text=True,
            timeout=TIMEOUT,
            check=False,
        )
        assert completed.returncode == 0, completed.stderr
        assert completed.stdout.strip(), "llama.cpp emitted no continuation"
        print("PASS llama.cpp CPU load and generation", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--through", choices=SUITES, default=SUITES[-1])
    parser.add_argument("--llama-completion", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(prefix="paracore-cli-") as directory:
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
            verify_training_loss(cli, manifest)
            trained = verify_training(cli, model)
            print("PASS CPU training, parameter changes and causal loss", flush=True)
        if "recovery" in stages:
            verify_recovery(cli, model)
            print("PASS interruption, integrity, and deterministic recovery", flush=True)
        if "finetuning" in stages:
            verify_finetuning(cli, trained)
            print(
                "PASS continued pretraining, full fine-tuning and LoRA merge",
                flush=True,
            )
        if "evaluation" in stages:
            verify_evaluation(cli, trained, args.llama_completion)
            print("PASS evaluation, inference, quantization and export", flush=True)


if __name__ == "__main__":
    main()
