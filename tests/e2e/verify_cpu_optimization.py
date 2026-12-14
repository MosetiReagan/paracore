"""Check opt-in CPU training against explicit settings and recover from a bad checkpoint."""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from safetensors.torch import load_file
from verify_cli import (
    TIMEOUT,
    Cli,
    assert_equal_weights,
    create_corpus,
    dataset_spec,
    model_spec,
    model_weights,
)


def optimized(cli, spec, *, resume=False):
    if resume:
        command = cli.command("train", {**spec, "optimize_cpu": True, "resume": True})
    else:
        command = [*cli.command("train", spec), "--optimize-cpu"]
    result = subprocess.run(command, capture_output=True, text=True, timeout=TIMEOUT, check=False)
    assert result.returncode == 0, result.stderr
    output = json.loads(result.stdout)
    plan = output["cpu_plan"]
    assert plan["threads"] == 1
    assert plan["batch_size"] == 4 and plan["grad_accum"] == 1
    assert plan["activation_checkpointing"] is False
    progress = []
    for line in result.stderr.splitlines():
        if line.startswith("{"):
            event = json.loads(line)
            if event["type"] == "progress":
                progress.append(event["data"])
    updates = [p for p in progress if "step" in p]
    assert [p["step"] for p in updates] == ([2, 3, 4] if resume else [1, 2, 3, 4]), progress
    assert all(p["cpu_plan"] == plan for p in updates)
    if resume:
        assert any("checkpoint_rejected" in p for p in progress)
        assert updates[0]["resumed"] is True
    return output


def verify(cli):
    create_corpus(cli.workspace)
    manifest = cli.run("prepare_dataset", dataset_spec())["manifest"]
    assert manifest["splits"]["train"]["rows"] >= 16
    spec = {
        "dataset": "datasets/base",
        "output": "runs/auto",
        "config": model_spec(manifest)["config"],
        "seed": 41,
        "steps": 4,
        "batch_size": 2,
        "grad_accum": 2,
        "activation_checkpointing": True,
        "checkpoint_every": 2,
    }
    control = cli.run("train", {**spec, "output": "runs/control"})
    assert "cpu_plan" not in control
    config = json.loads((cli.workspace / "runs/control/run.json").read_text())["config"]
    for key in ("batch_size", "grad_accum", "activation_checkpointing"):
        assert config[key] == spec[key]

    manual = cli.run(
        "train",
        {
            **spec,
            "output": "runs/manual",
            "batch_size": 4,
            "grad_accum": 1,
            "activation_checkpointing": False,
        },
    )
    expected = model_weights(cli, manual["model"])
    for resume in (False, True):
        if resume:
            # Damage only the newest checkpoint. The CLI must replay steps 3 and 4.
            (cli.workspace / "runs/auto/checkpoints/step-00000004/model.safetensors").write_bytes(
                b"bad"
            )
        actual = optimized(cli, spec, resume=resume)
        assert actual["examples"] == manual["examples"] == control["examples"] == 16
        assert actual["tokens"] == manual["tokens"] == control["tokens"] > 0
        assert actual["loss"] == manual["loss"]
        assert_equal_weights(expected, model_weights(cli, actual["model"]))
        assert_equal_weights(expected, model_weights(cli, actual["checkpoint"]))
        assert_equal_weights(
            load_file(cli.workspace / manual["checkpoint"] / "optimizer.safetensors"),
            load_file(cli.workspace / actual["checkpoint"] / "optimizer.safetensors"),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="paracore-cpu-") as directory:
        verify(Cli(args.binary.absolute(), args.python.absolute(), Path(directory)))
    print("PASS CPU optimization, manual equivalence and checkpoint recovery")


if __name__ == "__main__":
    main()
