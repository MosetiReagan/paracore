import itertools

import torch
from local_ai_worker.batches import open_dataset
from local_ai_worker.data import prepare
from local_ai_worker.model import create_model, load_model
from local_ai_worker.training import train


def dataset(workspace):
    text = workspace / "train.txt"
    text.write_text(
        "\n".join(
            f"domain corpus record {i:03d} with unique token sequence {i + 52}"
            for i in range(48)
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
    assert result["tokens_per_second"] > 0 and result["peak_rss_bytes"] > 0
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
