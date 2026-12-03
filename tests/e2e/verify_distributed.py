"""Check Rust-supervised distributed CPU training and worker failure recovery."""

import argparse
import json
import math
import os
import select
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch
from safetensors.torch import load_file
from verify_cli import (
    TIMEOUT,
    Cli,
    assert_equal_weights,
    create_corpus,
    dataset_spec,
    interrupt_after_checkpoint,
    model_spec,
    model_weights,
    train_spec,
)


def local_workers(clis, spec):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        master_port = listener.getsockname()[1]
    config = clis[0].workspace / "distributed.json"
    config.write_text(
        json.dumps(
            {
                "version": 1,
                "master_addr": "127.0.0.1",
                "master_port": master_port,
                "timeout_seconds": 10,
                "spec": spec,
                "workers": [
                    {
                        "kind": "local",
                        "workspace": str(cli.workspace),
                        "threads": 1,
                        "python": str(cli.python),
                        "interface": "lo",
                    }
                    for cli in clis
                ],
            }
        ),
        encoding="utf-8",
    )
    return [clis[0].binary, "distributed", "run", "--config", config]


def complete(clis, spec, should_fail=False):
    start = time.perf_counter()
    completed = subprocess.run(
        local_workers(clis, spec), capture_output=True, text=True, timeout=TIMEOUT, check=False
    )
    wall_seconds = time.perf_counter() - start
    if should_fail:
        assert completed.returncode != 0, completed.stdout
        return completed.stderr
    assert completed.returncode == 0, completed.stderr
    result = json.loads(completed.stdout)
    assert result["world_size"] == 2
    assert [rank["rank"] for rank in result["ranks"]] == [0, 1]
    leader, peer = result["ranks"]
    assert all(
        rank["world_size"] == 2 and rank["steps"] == spec["steps"] for rank in (leader, peer)
    )
    assert leader["tokens"] == peer["tokens"]
    assert leader["loss"] == peer["loss"]
    assert "model" not in peer
    assert "checkpoint" not in peer
    return leader, wall_seconds


def worker_processes(coordinator):
    children = set()
    for path in Path(f"/proc/{coordinator}/task").glob("*/children"):
        try:
            children.update(int(pid) for pid in path.read_text().split())
        except (FileNotFoundError, ProcessLookupError):
            continue
    return sorted(children)


def kill_one_worker(process):
    children = worker_processes(process.pid)
    assert len(children) == 2, f"expected two live rank workers, observed {children}"
    pidfd = os.pidfd_open(children[1])
    try:
        signal.pidfd_send_signal(pidfd, signal.SIGKILL)
        readable, _, _ = select.select([pidfd], [], [], 5)
        assert readable, "rank did not exit after SIGKILL"
    finally:
        os.close(pidfd)


def verify_equivalent_training(clis, manifest):
    leader, peer = clis
    params = model_spec(manifest, "models/single-reference")
    params["config"]["dropout"] = 0.0
    model = leader.run("create_model", params)["model"]
    shutil.copytree(leader.workspace / model, peer.workspace / model)
    spec = {
        **train_spec(model, "runs/single-reference"),
        "batch_size": 4,
        "steps": 12,
        "grad_accum": 2,
        "checkpoint_every": 4,
    }
    start = time.perf_counter()
    baseline = leader.run("train", spec)
    baseline_wall = time.perf_counter() - start
    expected = model_weights(leader, baseline["model"])
    result, distributed_wall = complete(clis, {**spec, "batch_size": 2, "output": "runs/two-ranks"})
    assert result["tokens"] == baseline["tokens"]
    assert math.isclose(result["loss"], baseline["loss"], rel_tol=1e-5)
    observed = model_weights(leader, result["model"])
    assert expected.keys() == observed.keys()
    for name in expected:
        torch.testing.assert_close(observed[name], expected[name], atol=2e-5, rtol=5e-4)
    assert not (peer.workspace / "runs/two-ranks").exists()
    print(
        json.dumps(
            {
                "loopback_comparison": {
                    "steps": spec["steps"],
                    "tokens": result["tokens"],
                    "single_cli_wall_seconds": baseline_wall,
                    "two_rank_cli_wall_seconds": distributed_wall,
                    "wall_speedup": baseline_wall / distributed_wall,
                    "wall_scaling_efficiency": baseline_wall / distributed_wall / 2,
                    "single_update_tokens_per_second": baseline["tokens_per_second"],
                    "two_rank_update_tokens_per_second": result["tokens_per_second"],
                    "update_scaling_efficiency": (
                        result["tokens_per_second"] / baseline["tokens_per_second"] / 2
                    ),
                }
            }
        ),
        flush=True,
    )
    print("PASS distributed gradient updates match an equivalent global batch", flush=True)


def verify_worker_failure(clis, manifest):
    leader, peer = clis
    model = leader.run("create_model", model_spec(manifest, "models/rng"))["model"]
    shutil.copytree(leader.workspace / model, peer.workspace / model)
    spec = {
        **train_spec(model, "runs/distributed-baseline"),
        "batch_size": 2,
        "grad_accum": 2,
        "checkpoint_every": 1,
    }
    uninterrupted, _ = complete(clis, spec)
    spec["output"] = "runs/distributed-recovery"
    checkpoint, _ = interrupt_after_checkpoint(
        local_workers(clis, spec), leader.workspace, spec["steps"], kill_one_worker
    )
    saved = load_file(leader.workspace / checkpoint / "optimizer.safetensors", device="cpu")
    assert "rng.0" in saved and "rng.1" in saved
    assert not torch.equal(saved["rng.0"], saved["rng.1"])
    assert not (leader.workspace / spec["output"] / "model").exists()
    shutil.copytree(leader.workspace / spec["output"], peer.workspace / spec["output"])
    resumed, _ = complete(clis, {**spec, "resume": True})
    assert resumed["tokens"] == uninterrupted["tokens"]
    assert resumed["loss"] == uninterrupted["loss"]
    assert_equal_weights(
        model_weights(leader, uninterrupted["model"]), model_weights(leader, resumed["model"])
    )
    print("PASS coordinator stops on worker loss and resumes bit-exactly", flush=True)


def verify_rank_mismatch(clis):
    leader, peer = clis
    before = peer.workspace / "datasets/base/manifest.json"
    # An extra newline keeps the dataset manifest valid while changing its file fingerprint.
    with before.open("ab") as handle:
        handle.write(b"\n")
    mismatch = complete(
        clis,
        {**train_spec("models/rng", "runs/distributed-mismatch"), "steps": 6},
        should_fail=True,
    )
    assert "disagree" in mismatch.lower(), mismatch
    assert not (leader.workspace / "runs/distributed-mismatch").exists()
    print("PASS ranks reject incompatible artifact fingerprints", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--python", default=Path(sys.executable), type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(prefix="local-ai-gloo-") as directory:
        base = Path(directory)
        leader = Cli(args.binary.absolute(), args.python.absolute(), base / "leader")
        peer = Cli(args.binary.absolute(), args.python.absolute(), base / "peer")
        leader.workspace.mkdir()
        create_corpus(leader.workspace)
        dataset = leader.run("prepare_dataset", dataset_spec())
        shutil.copytree(leader.workspace / "datasets", peer.workspace / "datasets")
        clis = (leader, peer)
        verify_equivalent_training(clis, dataset["manifest"])
        verify_worker_failure(clis, dataset["manifest"])
        verify_rank_mismatch(clis)


if __name__ == "__main__":
    main()
