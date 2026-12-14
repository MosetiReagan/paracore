"""Independent Decoder inputs for the streamed pipeline checkpoint publisher."""

import json
import subprocess
import sys
from dataclasses import asdict

import pytest
import torch
from local_ai_worker import pipeline_merge
from local_ai_worker.model import Decoder, ModelConfig, load_model
from local_ai_worker.paths import sha256_file
from safetensors.torch import save_file
from test_training import dataset


@pytest.fixture
def shards(tmp_path):
    prepared = dataset(tmp_path)
    config = ModelConfig(prepared.vocab_size, prepared.block_size, 16, 2, 4, 32)
    model = Decoder(config).eval()
    folder = tmp_path / "shards"
    folder.mkdir()
    ranges = [[0, 1], [1, 3], [3, 4]]
    hashes = []
    for rank, (start, end) in enumerate(ranges):
        prefixes = [f"blocks.{layer}." for layer in range(start, end)]
        if rank == 0:
            prefixes += ["tokens.", "positions."]
        if rank == len(ranges) - 1:
            prefixes += ["lm_head.", "norm."]
        path = folder / f"stage-{rank}.safetensors"
        save_file(
            {k: v for k, v in model.state_dict().items() if k.startswith(tuple(prefixes))}, path
        )
        hashes.append(sha256_file(path))
    return model, {
        "version": 1,
        "workspace": str(tmp_path),
        "dataset": "packed",
        "dataset_sha256": sha256_file(prepared.path / "manifest.json"),
        "output": "run",
        "shards": "shards",
        "config": asdict(config),
        "ranges": ranges,
        "shard_sha256": hashes,
    }


def test_merge_streams_original_weights_and_retries_idempotently(tmp_path, shards, monkeypatch):
    original, request = shards
    monkeypatch.setattr(pipeline_merge, "_CHUNK", 35)
    with monkeypatch.context() as patch:

        def forbid(*args, **kwargs):
            pytest.fail("merge constructed a full decoder")

        patch.setattr(Decoder, "__init__", forbid)
        assert pipeline_merge.merge(request) == {"model": "run/model"}
    result = tmp_path / "run/model"
    restored = load_model(result).eval()
    assert (result / "tokenizer.json").read_bytes() == (
        tmp_path / "packed/tokenizer.json"
    ).read_bytes()
    for name, weights in original.state_dict().items():
        assert torch.equal(weights, restored.state_dict()[name])
    prompt = torch.tensor([[1, 4, 5, 6]])
    assert torch.equal(original(prompt), restored(prompt))
    committed = (result / "model.safetensors").stat()
    assert pipeline_merge.merge(request) == {"model": "run/model"}
    assert (result / "model.safetensors").stat().st_ino == committed.st_ino
    path = tmp_path / "shards/stage-1.safetensors"
    data = bytearray(path.read_bytes())
    data[-1] ^= 1
    path.write_bytes(data)
    request["shard_sha256"][1] = sha256_file(path)
    with pytest.raises(ValueError, match="existing pipeline model differs"):
        pipeline_merge.merge(request)
    assert (result / "model.safetensors").stat().st_ino == committed.st_ino


@pytest.mark.parametrize("bad", ["names", "shape", "dtype", "overlap", "length", "duplicate"])
def test_merge_validates_tensor_layout_even_with_matching_digests(tmp_path, shards, bad):
    _, request = shards
    path = tmp_path / "shards/stage-0.safetensors"
    data = path.read_bytes()
    begin = 8 + int.from_bytes(data[:8], "little")
    metadata = json.loads(data[8:begin])
    if bad == "names":
        metadata["replacement.weight"] = metadata.pop("tokens.weight")
    if bad == "shape":
        metadata["tokens.weight"]["shape"].reverse()
    if bad == "dtype":
        metadata["tokens.weight"]["dtype"] = "I32"
    if bad == "overlap":
        metadata["tokens.weight"]["data_offsets"] = [
            value - 4 for value in metadata["tokens.weight"]["data_offsets"]
        ]
    raw = json.dumps(metadata).encode()
    if bad == "duplicate":
        raw = raw[:-1] + b"," + raw[1:]
    if bad == "length":
        data = data[:-1]
    path.write_bytes(len(raw).to_bytes(8, "little") + raw + data[begin:])
    request["shard_sha256"][0] = sha256_file(path)
    with pytest.raises(ValueError, match="tensor|shard|duplicate"):
        pipeline_merge.merge(request)
    assert not (tmp_path / "run/model").exists()


def test_merge_rejects_bad_inputs_without_publication(tmp_path, shards):
    _, request = shards
    for override, reason in [
        ({"shards": "../shards"}, "traversal"),
        ({"output": "/elsewhere"}, "traversal"),
        ({"dataset_sha256": "0" * 64}, "manifest changed"),
        ({"ranges": [[0, 1], [2, 3], [3, 4]]}, "ranges"),
        ({"shard_sha256": ["0" * 64] * 3}, "integrity"),
        ({"version": True}, "version"),
    ]:
        with pytest.raises(ValueError, match=reason):
            pipeline_merge.merge(request | override)
    assert not list((tmp_path / "run").iterdir())
    (tmp_path / "run/model").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="symbolic"):
        pipeline_merge.merge(request)
    (tmp_path / "packed/tokenizer.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="tokenizer integrity"):
        pipeline_merge.merge(request)


def test_merge_module_protocol(shards):
    _, request = shards
    command = [sys.executable, "-m", "local_ai_worker.pipeline_merge"]
    result = subprocess.run(
        command,
        check=False,
        input=json.dumps(request) + "\n",
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {"model": "run/model"}
    oversized = subprocess.run(
        command, check=False, input=b" " * (1 << 20) + b"\n", capture_output=True, timeout=30
    )
    assert oversized.returncode == 1 and not oversized.stdout and b"1 MiB" in oversized.stderr
