import json
import os
import subprocess
import sys

import pytest
import torch
from local_ai_worker.model import Decoder, ModelConfig, load_model
from local_ai_worker.paths import atomic_directory, workspace_path


def config(**overrides):
    return ModelConfig.parse(
        {
            "vocab_size": 24,
            "block_size": 6,
            "d_model": 16,
            "n_heads": 2,
            "n_layers": 1,
            "d_ff": 32,
        }
        | overrides
    )


def worker(workspace, operation, spec, *, version=1):
    request = {
        "version": version,
        "operation": operation,
        "workspace": str(workspace),
        "threads": 1,
        "spec": spec,
    }
    completed = subprocess.run(
        [sys.executable, "-m", "local_ai_worker"],
        input=json.dumps(request) + "\n",
        text=True,
        capture_output=True,
        check=False,
    )
    return completed.returncode, [
        json.loads(line) for line in completed.stdout.splitlines()
    ]


def test_model_is_causal_and_reports_parameter_count():
    torch.manual_seed(1)
    model = Decoder(config()).eval()
    x = torch.tensor([[1, 2, 3, 4], [1, 2, 7, 8]])
    logits = model(x)
    assert logits.shape == (2, 4, 24)
    torch.testing.assert_close(logits[0, :2], logits[1, :2], rtol=0, atol=0)
    assert not torch.equal(logits[0, 2:], logits[1, 2:])
    assert model.config.parameter_count() == sum(p.numel() for p in model.parameters())


@pytest.mark.parametrize(
    "override", [{"n_heads": 3}, {"n_layers": True}, {"dropout": float("nan")}]
)
def test_invalid_model_config(override):
    with pytest.raises(ValueError):
        config(**override)


def test_worker_serializes_and_validates_model(tmp_path):
    spec = {"config": vars(config()), "output": "models/small", "seed": 10}
    code, events = worker(tmp_path, "create_model", spec)
    assert code == 0, events
    assert events == [
        {
            "version": 1,
            "type": "result",
            "data": {
                "model": "models/small",
                "config": spec["config"],
                "parameters": config().parameter_count(),
            },
        }
    ]
    torch.manual_seed(10)
    expected = Decoder(config()).eval()
    path = tmp_path / "models/small"
    actual = load_model(path).eval()
    tensor = torch.tensor([[4, 7, 2]])
    torch.testing.assert_close(actual(tensor), expected(tensor), rtol=0, atol=0)
    assert worker(tmp_path, "create_model", spec)[0] != 0
    with (path / "model.safetensors").open("ab") as corrupted:
        corrupted.write(b"x")
    with pytest.raises(ValueError, match="integrity"):
        load_model(path)


def test_worker_rejects_bad_protocol(tmp_path):
    code, events = worker(tmp_path, "create_model", {}, version=2)
    assert code == 1
    assert events[0]["type"] == "error"
    assert "version" in events[0]["data"]["message"]


def test_artifact_paths_reject_escape_and_atomic_write_preserves_existing(tmp_path):
    (tmp_path / "linked").symlink_to("/tmp", target_is_directory=True)
    (tmp_path / "repeated").write_text("content")
    for unsafe in ("../escape", "/tmp/escape", "linked/new", "repeated/repeated"):
        with pytest.raises(ValueError):
            workspace_path(tmp_path, unsafe, must_exist=False)
    path = workspace_path(tmp_path, "nested/artifact", must_exist=False)
    with pytest.raises(RuntimeError, match="abort"), atomic_directory(path) as staging:
        (staging / "file").write_text("staged")
        raise RuntimeError("abort")
    assert not path.exists()
    with atomic_directory(path) as staging:
        (staging / "file").write_text("committed")
    with pytest.raises(FileExistsError), atomic_directory(path):
        raise AssertionError("existing artifact accepted")
    assert (path / "file").read_text() == "committed"
    assert os.listdir(path.parent) == ["artifact"]
