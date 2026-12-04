import itertools

import pytest
import torch
from local_ai_worker import training
from local_ai_worker.batches import open_dataset
from local_ai_worker.data import prepare
from local_ai_worker.model import create_model, load_model
from local_ai_worker.training import train


def dataset(workspace):
    text = workspace / "train.txt"
    text.write_text(
        "\n".join(
            f"domain corpus record {i:03d} with unique token sequence {i + 52}" for i in range(48)
        ),
        encoding="utf-8",
    )
    prepare(
        workspace,
        {
            "sources": ["train.txt"],
            "output": "packed",
            "block_size": 6,
            "vocab_size": 64,
            "validation_fraction": 0.2,
        },
        lambda _: None,
    )
    return open_dataset(workspace, "packed")


def initial_model(workspace, prepared):
    return create_model(
        workspace,
        {
            "output": "initial",
            "seed": 55,
            "config": {
                "vocab_size": prepared.vocab_size,
                "block_size": prepared.block_size,
                "d_model": 16,
                "n_heads": 2,
                "n_layers": 1,
                "d_ff": 24,
                "dropout": 0.1,
            },
        },
        lambda _: None,
    )["model"]


def test_average_rss_does_not_round_above_peak(monkeypatch):
    peak = 499_998_720
    seconds = 0.7
    byte_seconds = peak * seconds
    assert byte_seconds / seconds > peak
    monkeypatch.setattr(training, "peak_rss_bytes", lambda: peak)

    result = training._metrics(
        training.TrainingState(
            seconds=seconds,
            rss_byte_seconds=byte_seconds,
            peak_rss_bytes=peak,
        ),
        steps=1,
    )

    assert result["peak_rss_bytes"] == peak
    assert result["average_rss_bytes"] == peak


def test_cpu_training_changes_parameters_and_emits_real_loss(tmp_path):
    torch.set_num_threads(1)
    prepared = dataset(tmp_path)
    model_ref = initial_model(tmp_path, prepared)
    events = []
    result = train(
        tmp_path,
        {
            "dataset": "packed",
            "output": "run",
            "model": model_ref,
            "steps": 3,
            "batch_size": 3,
            "grad_accum": 2,
            "activation_checkpointing": True,
            "warmup_steps": 1,
        },
        events.append,
    )
    old, trained = (
        load_model(tmp_path / model_ref),
        load_model(tmp_path / result["model"]),
    )
    assert result["step"] == len(events) == 3
    assert result["examples"] == 18 and result["tokens"] > 0
    assert all(0 < event["loss"] < 20 for event in events)
    assert result["tokens_per_second"] > 0
    assert result["peak_rss_bytes"] >= result["average_rss_bytes"] > 0
    assert any(
        not torch.equal(input_value, trained.state_dict()[key])
        for key, input_value in old.state_dict().items()
    )
    assert (
        tmp_path / result["model"] / "tokenizer.json"
    ).read_bytes() == prepared.tokenizer.read_bytes()


def test_batch_cursor_matches_uninterrupted_batches(tmp_path):
    prepared = dataset(tmp_path)
    full = prepared.batches("train", 3, cycle=True)
    count = sum(len(next(full)) for _ in range(5))
    resumed = prepared.batches("train", 3, start=count, cycle=True)
    for expected, resumed_batch in itertools.islice(zip(full, resumed), 12):
        torch.testing.assert_close(expected, resumed_batch, rtol=0, atol=0)


class PauseTraining(Exception):
    pass


def test_checkpoint_restores_exact_weights_and_schedule(tmp_path):
    torch.set_num_threads(1)
    prepared = dataset(tmp_path)
    initial = initial_model(tmp_path, prepared)
    spec = {
        "dataset": "packed",
        "output": "interrupted",
        "model": initial,
        "steps": 6,
        "batch_size": 4,
        "grad_accum": 3,
        "warmup_steps": 2,
        "seed": 71,
        "checkpoint_every": 2,
        "keep_checkpoints": 2,
        "activation_checkpointing": True,
    }

    def stop_after_checkpoint(event):
        if event.get("checkpoint"):
            assert "checkpoint_seconds" in event
            assert event["checkpoint"].endswith("step-00000002")
            raise PauseTraining

    with pytest.raises(PauseTraining):
        train(tmp_path, spec, stop_after_checkpoint)
    progress = []
    resumed = train(tmp_path, spec | {"resume": True}, progress.append)
    uninterrupted = train(tmp_path, spec | {"output": "reference"}, lambda _: None)
    assert [event["step"] for event in progress] == [2, 3, 4, 5, 6]
    assert progress[0]["resumed"] is True
    assert resumed["loss"] == uninterrupted["loss"]
    assert resumed["tokens"] == uninterrupted["tokens"]
    assert resumed["examples"] == uninterrupted["examples"]
    weights = load_model(tmp_path / resumed["model"]).state_dict()
    expected = load_model(tmp_path / uninterrupted["model"]).state_dict()
    for key, tensor in expected.items():
        torch.testing.assert_close(weights[key], tensor, rtol=0, atol=0)
    assert sorted(p.name for p in (tmp_path / "interrupted/checkpoints").iterdir()) == [
        "step-00000004",
        "step-00000006",
    ]
    repeated = train(tmp_path, spec | {"resume": True}, lambda _: None)
    assert repeated["model"] == resumed["model"]
    with pytest.raises(ValueError, match="differs"):
        train(tmp_path, spec | {"resume": True, "batch_size": 2}, lambda _: None)


def test_checkpoint_corruption_falls_back_to_last_valid_step(tmp_path):
    torch.set_num_threads(1)
    prepared = dataset(tmp_path)
    initial = initial_model(tmp_path, prepared)
    spec = {
        "dataset": "packed",
        "output": "run",
        "model": initial,
        "steps": 3,
        "keep_checkpoints": 2,
    }
    original = train(tmp_path, spec, lambda _: None)
    with (tmp_path / original["checkpoint"] / "optimizer.safetensors").open("ab") as stream:
        stream.write(b"corruption")
    events = []
    restored = train(tmp_path, spec | {"resume": True}, events.append)
    assert restored["loss"] == original["loss"]
    assert restored["checkpoint"] == original["checkpoint"]
    assert events[0]["checkpoint_rejected"] == original["checkpoint"]
    assert events[1]["step"] == 2
    assert events[1]["resumed"] is True
    assert len(list((tmp_path / "run/checkpoints").glob(".corrupt-step-00000003-*"))) == 1


def test_no_committed_checkpoint_reports_replay_and_matches_initialization(tmp_path):
    torch.set_num_threads(1)
    prepared = dataset(tmp_path)
    initial = initial_model(tmp_path, prepared)
    spec = {
        "dataset": "packed",
        "output": "before-first-checkpoint",
        "model": initial,
        "steps": 3,
        "checkpoint_every": 10,
        "seed": 71,
    }

    def interrupt(event):
        if event.get("step") == 1:
            raise PauseTraining

    with pytest.raises(PauseTraining):
        train(tmp_path, spec, interrupt)
    assert list((tmp_path / spec["output"] / "checkpoints").iterdir()) == []
    events = []
    resumed = train(tmp_path, spec | {"resume": True}, events.append)
    reference = train(tmp_path, spec | {"output": "reference"}, lambda _: None)
    assert events[0]["step"] == 0
    assert events[0]["resumed"] is False
    assert events[0]["recovery"] == "original_initialization"
    assert "No committed checkpoint" in events[0]["recovery_reason"]
    assert resumed["loss"] == reference["loss"]
    actual = load_model(tmp_path / resumed["model"]).state_dict()
    expected = load_model(tmp_path / reference["model"]).state_dict()
    for name, weight in expected.items():
        torch.testing.assert_close(actual[name], weight, rtol=0, atol=0)


def test_all_corrupt_checkpoints_fail_without_replaying_from_scratch(tmp_path):
    torch.set_num_threads(1)
    prepared = dataset(tmp_path)
    initial = initial_model(tmp_path, prepared)
    spec = {
        "dataset": "packed",
        "output": "run",
        "model": initial,
        "steps": 1,
    }
    result = train(tmp_path, spec, lambda _: None)
    checkpoint = tmp_path / result["checkpoint"] / "optimizer.safetensors"
    with checkpoint.open("ab") as stream:
        stream.write(b"corruption")
    events = []
    with pytest.raises(ValueError, match="no valid checkpoint"):
        train(tmp_path, spec | {"resume": True}, events.append)
    assert events[0]["checkpoint_rejected"] == result["checkpoint"]
    assert not any(event.get("recovery") == "original_initialization" for event in events)
    assert checkpoint.read_bytes().endswith(b"corruption")
