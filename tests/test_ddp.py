"""Independent subprocess checks for bucketed CPU DDP and accumulation boundaries."""

import json
import select
import shutil

import pytest
import torch
from local_ai_worker.adapters import merge_adapter, read_adapter
from local_ai_worker.batches import PackedDataset
from local_ai_worker.model import create_model, load_model, verify_model
from local_ai_worker.paths import sha256_file
from local_ai_worker.training import train
from safetensors.torch import load_file
from test_distributed import _config, _ranks, _receive
from test_training import dataset

pytestmark = pytest.mark.skipif(
    not torch.distributed.is_gloo_available(), reason="PyTorch lacks Gloo"
)


def test_follower_reports_completed_update_before_training_can_finish(tmp_path):
    dataset(tmp_path)
    follower = tmp_path / "follower"
    follower.mkdir()
    shutil.copytree(tmp_path / "packed", follower / "packed")
    gate = tmp_path / "continue-training"
    worker_code = r"""
import sys
import time
from pathlib import Path
from local_ai_worker import training
from local_ai_worker.__main__ import main

gate = Path(GATE_PATH)
original_update = training._update
def gated_update(*args, **kwargs):
    state = args[5]
    if state.step == 1:
        deadline = time.monotonic() + 25
        while not gate.exists():
            if time.monotonic() >= deadline:
                raise RuntimeError("No acknowledgement of follower progress")
            time.sleep(0.01)
    return original_update(*args, **kwargs)
training._update = gated_update
sys.exit(main())
""".replace("GATE_PATH", repr(str(gate)))
    spec = {
        "dataset": "packed",
        "output": "progress",
        "config": _config(),
        "steps": 3,
        "batch_size": 4,
        "grad_accum": 2,
        "seed": 2026,
        "checkpoint_every": 2,
    }
    with _ranks([tmp_path, follower], spec, worker_code=worker_code) as workers:
        readable, _, _ = select.select([workers[1].stdout], [], [], 20)
        assert readable, "Follower sent no progress while training remained active"
        first = json.loads(workers[1].stdout.readline())
        assert first["type"] == "progress", first
        assert first["data"]["step"] == 1
        assert first["data"]["tokens"] > 0 and first["data"]["examples"] > 0
        assert "checkpoint" not in first["data"]
        assert workers[1].poll() is None
        gate.write_text("acknowledged", encoding="utf-8")
        leader_events = _receive(workers[0])
        follower_events = [first, *_receive(workers[1])]
    assert [event["data"]["step"] for event in follower_events[:-1]] == [1, 2, 3]
    assert all(event["type"] == "progress" for event in follower_events[:-1])
    assert all("checkpoint" not in event["data"] for event in follower_events[:-1])
    assert "model" not in follower_events[-1]["data"]
    assert "checkpoint" not in follower_events[-1]["data"]
    assert leader_events[-1]["data"]["checkpoint"].endswith("step-00000003")
    assert not (follower / "progress").exists()


_COUNT_BUCKETS = r"""
import json
import sys
import torch
from safetensors.torch import save_file
from local_ai_worker import distributed as worker
from local_ai_worker.__main__ import main

calls = []
wrap_checks = []
gradients = {}
original_clip = torch.nn.utils.clip_grad_norm_
def recorded_clip(parameters, *args, **kwargs):
    parameters = list(parameters)
    gradients[f"update.{len(gradients)}"] = torch.cat([
        parameter.grad.detach().reshape(-1)
        for parameter in parameters if parameter.grad is not None
    ]).clone()
    return original_clip(parameters, *args, **kwargs)
torch.nn.utils.clip_grad_norm_ = recorded_clip
original_reduce = torch.distributed.all_reduce
def counted_reduce(tensor, *args, **kwargs):
    if tensor.dtype == torch.float32:
        calls.append({"numel": tensor.numel(), "async_op": kwargs.get("async_op", False)})
    return original_reduce(tensor, *args, **kwargs)
torch.distributed.all_reduce = counted_reduce
original_wrap = getattr(worker.GlooRank, "wrap_model", None)
if original_wrap is not None:
    def checked_wrap(self, model):
        rng = torch.get_rng_state().clone()
        weights = {name: tensor.clone() for name, tensor in model.state_dict().items()}
        result = original_wrap(self, model)
        checks = {
            "rng_unchanged": torch.equal(rng, torch.get_rng_state()),
            "weights_unchanged": all(
                torch.equal(tensor, model.state_dict()[name]) for name, tensor in weights.items()
            ),
            "no_gradients": all(parameter.grad is None for parameter in model.parameters()),
        }
        assert all(checks.values()), checks
        wrap_checks.append(checks)
        return result
    worker.GlooRank.wrap_model = checked_wrap
original_rank = worker.train_rank
def recorded_rank(workspace, spec, progress):
    result = original_rank(workspace, spec, progress)
    (workspace / f"rank-{spec['rank']}-collectives.json").write_text(
        json.dumps({"calls": calls, "wrap_checks": wrap_checks})
    )
    save_file(gradients, workspace / f"rank-{spec['rank']}-gradients.safetensors")
    return result
worker.train_rank = recorded_rank
sys.exit(main())
"""

_ALL_PADDING = r"""
import sys
import torch
from local_ai_worker.batches import PackedDataset
from local_ai_worker.__main__ import main

original_batches = PackedDataset.batches
def padded_batches(self, *args, **kwargs):
    # Inject an unusable numerical batch after normal manifest/file verification.
    # This is a failure-path probe, not a supposedly valid published dataset.
    for batch in original_batches(self, *args, **kwargs):
        yield torch.full_like(batch, self.pad_token_id)
PackedDataset.batches = padded_batches
sys.exit(main())
"""

_SMALL_BUCKETS = r"""
import json
import sys
import torch
import torch.nn.parallel as parallel

original_ddp = parallel.DistributedDataParallel
class SmallBucketDDP(original_ddp):
    def __init__(self, *args, **kwargs):
        kwargs["bucket_cap_mb"] = 0.001
        super().__init__(*args, **kwargs)
parallel.DistributedDataParallel = SmallBucketDDP

from local_ai_worker import distributed as worker, training
from local_ai_worker.__main__ import main

calls = []
updates = []
original_reduce = torch.distributed.all_reduce
def counted_reduce(tensor, *args, **kwargs):
    if tensor.dtype == torch.float32:
        calls.append(tensor.numel())
    return original_reduce(tensor, *args, **kwargs)
torch.distributed.all_reduce = counted_reduce
original_update = training._update
def recorded_update(*args, **kwargs):
    start = len(calls)
    try:
        return original_update(*args, **kwargs)
    finally:
        updates.append(calls[start:])
training._update = recorded_update
original_rank = worker.train_rank
def recorded_rank(workspace, spec, progress):
    try:
        return original_rank(workspace, spec, progress)
    finally:
        phase = "resume" if spec.get("resume") else "fresh"
        (workspace / f"{spec['output']}-{phase}-rank-{spec['rank']}-buckets.json").write_text(
            json.dumps(updates)
        )
worker.train_rank = recorded_rank
sys.exit(main())
"""


def _assert_global_reference(workspace, spec, distributed, *, world_size=2):
    reference = train(
        workspace,
        spec | {"batch_size": spec["batch_size"] * world_size, "output": "single"},
        lambda _: None,
    )
    for name in ("step", "examples", "tokens"):
        assert distributed[name] == reference[name]
    assert distributed["loss"] == pytest.approx(reference["loss"], abs=1e-6)
    expected = load_model(workspace / reference["model"]).state_dict()
    actual = load_model(workspace / distributed["model"]).state_dict()
    assert actual.keys() == expected.keys()
    assert not any(name.startswith("module.") for name in actual)
    for name, tensor in expected.items():
        torch.testing.assert_close(actual[name], tensor, atol=2e-5, rtol=5e-4)


def test_ddp_buckets_reduce_once_per_update_after_accumulation(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    dataset(tmp_path)
    spec = {
        "dataset": "packed",
        "output": "bucketed",
        "config": _config(),
        "steps": 4,
        "batch_size": 3,
        "grad_accum": 3,
        "seed": 42,
        "checkpoint_every": 4,
    }
    with _ranks([tmp_path, tmp_path], spec, worker_code=_COUNT_BUCKETS) as workers:
        result, _ = (_receive(worker)[-1]["data"] for worker in workers)
    parameter_count = sum(
        tensor.numel() for tensor in load_model(tmp_path / result["model"]).parameters()
    )
    for rank in range(2):
        recorded = json.loads((tmp_path / f"rank-{rank}-collectives.json").read_text())
        calls = recorded["calls"]
        assert len(calls) == spec["steps"], calls
        assert all(call["async_op"] for call in calls), calls
        assert all(call["numel"] == parameter_count for call in calls), calls
        assert len(recorded["wrap_checks"]) == 1
        assert all(recorded["wrap_checks"][0].values())

    # Adam largely cancels a constant gradient scaling error. Inspect normalized
    # gradients before clipping, so a missing DDP world-size correction cannot
    # hide behind a numerically similar final model.
    gradients = {}
    original_clip = torch.nn.utils.clip_grad_norm_

    def recorded_clip(parameters, *args, **kwargs):
        parameters = list(parameters)
        gradients[f"update.{len(gradients)}"] = torch.cat(
            [
                parameter.grad.detach().reshape(-1)
                for parameter in parameters
                if parameter.grad is not None
            ]
        ).clone()
        return original_clip(parameters, *args, **kwargs)

    with monkeypatch.context() as scoped:
        scoped.setattr(torch.nn.utils, "clip_grad_norm_", recorded_clip)
        _assert_global_reference(tmp_path, spec, result)
    assert len(gradients) == spec["steps"]
    for rank in range(2):
        actual = load_file(tmp_path / f"rank-{rank}-gradients.safetensors")
        assert actual.keys() == gradients.keys()
        for name, tensor in gradients.items():
            torch.testing.assert_close(actual[name], tensor, atol=2e-7, rtol=3e-5)


@pytest.mark.parametrize("empty_microbatches", ["all", "last"])
def test_ddp_empty_rank_at_epoch_tail_matches_global_batch(tmp_path, empty_microbatches):
    torch.set_num_threads(1)
    prepared = dataset(tmp_path)
    rows = prepared.rows("train")
    if empty_microbatches == "all":
        # The real global batch has only `rows` examples: rank 1 receives [0, T].
        batch_size, grad_accum = rows, 2
    else:
        # First microbatch reaches both ranks; final epoch-tail microbatch has
        # at most batch_size rows and gives rank 1 an empty tensor.
        batch_size, grad_accum = (rows + 2) // 3, 2
        assert 2 * batch_size < rows <= 3 * batch_size
    assert batch_size <= 4096
    spec = {
        "dataset": "packed",
        "output": "tail",
        "config": _config(),
        "steps": 3,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "seed": 109,
        "activation_checkpointing": True,
        "checkpoint_every": 3,
    }
    with _ranks([tmp_path, tmp_path], spec) as workers:
        result, other = (_receive(worker)[-1]["data"] for worker in workers)
    assert result["tokens"] == other["tokens"] > 0
    _assert_global_reference(tmp_path, spec, result)


def test_ddp_nonempty_padding_only_follower_matches_global_batch(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    dataset(tmp_path)
    injected_batches = r"""
import sys
from local_ai_worker.batches import PackedDataset
from local_ai_worker.__main__ import main

original_batches = PackedDataset.batches
def padded_follower(self, split, batch_size, **kwargs):
    for batch in original_batches(self, split, batch_size, **kwargs):
        batch = batch.clone()
        batch[batch_size // 2:, 1:] = self.pad_token_id
        yield batch
PackedDataset.batches = padded_follower
sys.exit(main())
"""
    spec = {
        "dataset": "packed",
        "output": "padded-follower",
        "config": _config(),
        "steps": 3,
        "batch_size": 7,
        "grad_accum": 3,
        "seed": 82,
        "checkpoint_every": 3,
    }
    with _ranks([tmp_path, tmp_path], spec, worker_code=injected_batches) as workers:
        result, _ = (_receive(worker)[-1]["data"] for worker in workers)
    original_batches = PackedDataset.batches

    def padded_follower(self, split, batch_size, **kwargs):
        for batch in original_batches(self, split, batch_size, **kwargs):
            batch = batch.clone()
            batch[batch_size // 2 :, 1:] = self.pad_token_id
            yield batch

    monkeypatch.setattr(PackedDataset, "batches", padded_follower)
    _assert_global_reference(tmp_path, spec, result)


def test_ddp_all_padding_on_all_ranks_fails_without_checkpoint(tmp_path):
    dataset(tmp_path)
    spec = {
        "dataset": "packed",
        "output": "all-padding",
        "config": _config(),
        "steps": 2,
        "batch_size": 2,
        "grad_accum": 3,
    }
    with _ranks([tmp_path, tmp_path], spec, worker_code=_ALL_PADDING) as workers:
        for worker in workers:
            error = _receive(worker, succeeded=False)[-1]["data"]["message"]
            assert "no non-padding targets" in error, error
    assert not list((tmp_path / "all-padding" / "checkpoints").glob("step-*"))


def test_ddp_rejects_legacy_gradient_handshake_before_artifacts_or_reduction(tmp_path):
    dataset(tmp_path)
    legacy_handshake = r"""
import json
import sys
import torch
from local_ai_worker import distributed as worker
from local_ai_worker.__main__ import main

observed = {"wrap_calls": 0, "gradient_calls": 0}
original_validate = worker.GlooRank.validate_run
def legacy_validate(self, metadata):
    metadata = dict(metadata)
    if self.rank == 1:
        assert metadata.pop("gradient_sync") == "ddp-gloo-sum-v1"
    return original_validate(self, metadata)
worker.GlooRank.validate_run = legacy_validate
original_wrap = worker.GlooRank.wrap_model
def counted_wrap(self, *args, **kwargs):
    observed["wrap_calls"] += 1
    return original_wrap(self, *args, **kwargs)
worker.GlooRank.wrap_model = counted_wrap
original_reduce = torch.distributed.all_reduce
def counted_reduce(tensor, *args, **kwargs):
    if tensor.dtype == torch.float32:
        observed["gradient_calls"] += 1
    return original_reduce(tensor, *args, **kwargs)
torch.distributed.all_reduce = counted_reduce
original_rank = worker.train_rank
def recorded_rank(workspace, spec, progress):
    try:
        return original_rank(workspace, spec, progress)
    finally:
        (workspace / f"mixed-rank-{spec['rank']}.json").write_text(json.dumps(observed))
worker.train_rank = recorded_rank
sys.exit(main())
"""
    spec = {"dataset": "packed", "output": "mixed", "config": _config(), "steps": 2}
    with _ranks([tmp_path, tmp_path], spec, worker_code=legacy_handshake) as workers:
        for worker in workers:
            error = _receive(worker, succeeded=False)[-1]["data"]["message"]
            assert "Gloo ranks disagree" in error, error
    assert not (tmp_path / "mixed").exists()
    for rank in range(2):
        observed = json.loads((tmp_path / f"mixed-rank-{rank}.json").read_text())
        assert observed == {"wrap_calls": 0, "gradient_calls": 0}


def test_ddp_lora_preserves_base_and_publishes_reloadable_adapter(tmp_path):
    torch.set_num_threads(1)
    prepared = dataset(tmp_path)
    base = create_model(
        tmp_path,
        {
            "output": "base",
            "seed": 61,
            "config": _config()
            | {"vocab_size": prepared.vocab_size, "block_size": prepared.block_size},
        },
        lambda _: None,
    )["model"]
    original_hash = sha256_file(tmp_path / base / "model.safetensors")
    spec = {
        "dataset": "packed",
        "output": "adapter-run",
        "model": base,
        "mode": "lora",
        "lora_rank": 2,
        "lora_alpha": 4.0,
        "steps": 3,
        "batch_size": 7,
        "grad_accum": 3,
        "seed": 91,
        "activation_checkpointing": True,
        "checkpoint_every": 3,
    }
    with _ranks([tmp_path, tmp_path], spec) as workers:
        result, _ = (_receive(worker)[-1]["data"] for worker in workers)
    assert result["model"] == base
    assert sha256_file(tmp_path / base / "model.safetensors") == original_hash
    assert (
        0
        < result["trainable_parameters"]
        < sum(parameter.numel() for parameter in load_model(tmp_path / base).parameters())
    )
    reference = train(
        tmp_path,
        spec | {"batch_size": spec["batch_size"] * 2, "output": "single"},
        lambda _: None,
    )
    model = load_model(tmp_path / base)
    _, metadata = verify_model(tmp_path / base)
    config, actual = read_adapter(tmp_path / result["adapter"], model, metadata)
    _, expected = read_adapter(tmp_path / reference["adapter"], model, metadata)
    assert config.rank == 2 and config.alpha == 4.0
    assert actual.keys() == expected.keys()
    assert not any(name.startswith("module.") for name in actual)
    assert any(
        bool(tensor.ne(0).any()) for name, tensor in actual.items() if name.endswith("lora_b")
    )
    for name, tensor in expected.items():
        torch.testing.assert_close(actual[name], tensor, atol=2e-5, rtol=5e-4)
    checkpoint = load_file(tmp_path / result["checkpoint"] / "model.safetensors")
    assert not any(name.startswith("module.") for name in checkpoint)
    merged = merge_adapter(
        tmp_path,
        {"model": base, "adapter": result["adapter"], "output": "merged"},
        lambda _: None,
    )
    restored = load_model(tmp_path / merged["model"])
    assert any(
        not torch.equal(value, restored.state_dict()[name])
        for name, value in model.state_dict().items()
    )


def test_three_rank_multibucket_recovery_matches_uninterrupted_tensors(tmp_path):
    torch.set_num_threads(1)
    dataset(tmp_path)
    spec = {
        "dataset": "packed",
        "output": "interrupted",
        "config": {"d_model": 32, "n_heads": 4, "n_layers": 2, "d_ff": 64, "dropout": 0.2},
        "steps": 9,
        "batch_size": 4,
        "grad_accum": 2,
        "seed": 77,
        "activation_checkpointing": True,
        "checkpoint_every": 2,
    }
    with _ranks([tmp_path] * 3, spec, worker_code=_SMALL_BUCKETS) as workers:
        observed_checkpoint = False
        for line in workers[0].stdout:
            event = json.loads(line)
            if event["data"].get("checkpoint"):
                assert event["data"]["step"] == 2
                observed_checkpoint = True
                workers[-1].kill()
                break
        assert observed_checkpoint
        assert _receive(workers[0], succeeded=False)[-1]["data"]["message"]
    with _ranks([tmp_path] * 3, spec | {"resume": True}, worker_code=_SMALL_BUCKETS) as workers:
        completed = [_receive(worker) for worker in workers]
    assert completed[0][0]["data"]["resumed"] is True
    resumed = completed[0][-1]["data"]
    with _ranks(
        [tmp_path] * 3, spec | {"output": "reference"}, worker_code=_SMALL_BUCKETS
    ) as workers:
        reference_events = [_receive(worker) for worker in workers]
        reference = reference_events[0][-1]["data"]
    for key in ("loss", "tokens", "examples"):
        assert resumed[key] == reference[key]
    for rank in range(3):
        initial_buckets = json.loads(
            (tmp_path / f"reference-fresh-rank-{rank}-buckets.json").read_text()
        )
        resumed_buckets = json.loads(
            (tmp_path / f"interrupted-resume-rank-{rank}-buckets.json").read_text()
        )
        assert any(len(buckets) > 1 for buckets in initial_buckets), initial_buckets
        assert resumed_buckets[0] == initial_buckets[0], (resumed_buckets, initial_buckets)
    for filename in ("model.safetensors", "optimizer.safetensors"):
        actual = load_file(tmp_path / resumed["checkpoint"] / filename)
        expected = load_file(tmp_path / reference["checkpoint"] / filename)
        assert actual.keys() == expected.keys()
        for name, tensor in expected.items():
            torch.testing.assert_close(actual[name], tensor, atol=0, rtol=0)
