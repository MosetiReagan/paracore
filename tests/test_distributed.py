import json
import shutil
import socket
import subprocess
import sys
from contextlib import contextmanager

import pytest
import torch
from local_ai_worker.model import load_model
from local_ai_worker.paths import sha256_file, write_json
from local_ai_worker.training import train
from test_training import dataset


@contextmanager
def _ranks(workspaces, spec, *, second_rank_overrides=None):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    workers = []
    try:
        for rank, workspace in enumerate(workspaces):
            request = {
                "version": 1,
                "operation": "train_distributed_rank",
                "workspace": str(workspace),
                "threads": 1,
                "spec": spec
                | {
                    "rank": rank,
                    "world_size": len(workspaces),
                    "master_addr": "127.0.0.1",
                    "master_port": port,
                    "interface": "lo",
                    "timeout_seconds": 15,
                }
                | (second_rank_overrides or {} if rank == 1 else {}),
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
        yield workers
    finally:
        for process in workers:
            if process.poll() is None:
                process.kill()
            process.communicate(timeout=10)


def _receive(worker, *, succeeded=True):
    stdout, stderr = worker.communicate(timeout=35)
    events = [json.loads(line) for line in stdout.splitlines()]
    assert (worker.returncode == 0) == succeeded, (stderr, events)
    assert events[-1]["type"] == ("result" if succeeded else "error")
    return events


def _config(dropout=0.0):
    return {"d_model": 16, "n_heads": 2, "n_layers": 1, "d_ff": 24, "dropout": dropout}


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="PyTorch lacks Gloo")
def test_distributed_updates_match_global_token_weighting(tmp_path):
    torch.set_num_threads(1)
    dataset(tmp_path)
    follower = tmp_path / "worker2"
    follower.mkdir()
    shutil.copytree(tmp_path / "packed", follower / "packed")
    spec = {
        "dataset": "packed",
        "output": "distributed",
        "config": _config(),
        "steps": 3,
        "batch_size": 7,
        "grad_accum": 3,
        "seed": 91,
        "checkpoint_every": 2,
    }
    with _ranks([tmp_path, follower], spec) as workers:
        main, other = (_receive(worker) for worker in workers)
    assert len(other) == 1 and other[-1]["data"]["rank"] == 1
    assert not (follower / "distributed").exists()
    assert main[-1]["data"]["rank"] == 0
    assert main[-1]["data"]["world_size"] == 2
    assert main[-1]["data"]["checkpoint"].endswith("step-00000003")
    local = train(
        tmp_path,
        spec | {"batch_size": 14, "output": "single"},
        lambda _: None,
    )
    distributed = main[-1]["data"]
    for key in ("tokens", "examples", "step"):
        assert local[key] == distributed[key]
    assert local["loss"] == pytest.approx(distributed["loss"], abs=1e-6)
    actual = load_model(tmp_path / distributed["model"]).state_dict()
    expected = load_model(tmp_path / local["model"]).state_dict()
    for key, tensor in expected.items():
        torch.testing.assert_close(actual[key], tensor, atol=2e-5, rtol=5e-4)


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="PyTorch lacks Gloo")
def test_lost_rank_preserves_checkpoint_and_resume_is_exact(tmp_path):
    torch.set_num_threads(1)
    dataset(tmp_path)
    spec = {
        "dataset": "packed",
        "output": "interrupted",
        "config": _config(0.2),
        "steps": 31,
        "batch_size": 4,
        "grad_accum": 2,
        "seed": 77,
        "activation_checkpointing": True,
        "checkpoint_every": 3,
    }
    with _ranks([tmp_path, tmp_path], spec) as workers:
        for line in workers[0].stdout:
            event = json.loads(line)
            if event["data"].get("checkpoint"):
                assert event["data"]["step"] == 3
                workers[1].kill()
                break
        assert _receive(workers[0], succeeded=False)[-1]["data"]["message"]
    with _ranks([tmp_path, tmp_path], spec | {"resume": True}) as workers:
        main, _ = (_receive(worker) for worker in workers)
    first = main[0]["data"]
    assert first["resumed"] is True and first["step"] < spec["steps"]
    resumed = main[-1]["data"]
    with _ranks([tmp_path, tmp_path], spec | {"output": "reference"}) as workers:
        main, _ = (_receive(worker) for worker in workers)
    reference = main[-1]["data"]
    for key in ("loss", "tokens", "examples"):
        assert resumed[key] == reference[key]
    recovered = load_model(tmp_path / resumed["model"]).state_dict()
    expected = load_model(tmp_path / reference["model"]).state_dict()
    for key, tensor in expected.items():
        torch.testing.assert_close(recovered[key], tensor, atol=0, rtol=0)


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="PyTorch lacks Gloo")
def test_gloo_rejects_different_training_configurations(tmp_path):
    dataset(tmp_path)
    spec = {"dataset": "packed", "output": "mismatch", "config": _config(), "steps": 2}
    with _ranks([tmp_path, tmp_path], spec, second_rank_overrides={"batch_size": 2}) as workers:
        for worker in workers:
            error = _receive(worker, succeeded=False)[-1]
            assert "disagree" in error["data"]["message"]
    assert not (tmp_path / "mismatch").exists()


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="PyTorch lacks Gloo")
def test_gloo_rejects_different_verified_checkpoints_at_the_same_step(tmp_path):
    dataset(tmp_path)
    follower = tmp_path / "worker2"
    follower.mkdir()
    shutil.copytree(tmp_path / "packed", follower / "packed")
    spec = {"dataset": "packed", "output": "run", "config": _config(), "steps": 1}
    with _ranks([tmp_path, follower], spec) as workers:
        main, _ = (_receive(worker) for worker in workers)
    shutil.copytree(tmp_path / "run", follower / "run")
    checkpoint = follower / main[-1]["data"]["checkpoint"]
    state_path = checkpoint / "state.json"
    state = json.loads(state_path.read_text())
    state["training"]["loss"] += 1
    write_json(state_path, state)
    manifest_path = checkpoint / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["files"]["state.json"] = sha256_file(state_path)
    write_json(manifest_path, manifest)

    with _ranks([tmp_path, follower], spec | {"resume": True}) as workers:
        for worker in workers:
            error = _receive(worker, succeeded=False)[-1]
            assert "disagree on the restored checkpoint manifest" in error["data"]["message"]
