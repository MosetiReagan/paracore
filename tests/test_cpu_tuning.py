from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest
from local_ai_worker import cpu_tuning
from local_ai_worker.model import ModelConfig
from local_ai_worker.training import TrainingConfig, _training_bytes


def request(**changes):
    return TrainingConfig.parse(
        {"steps": 30, "batch_size": 2, "grad_accum": 2, "activation_checkpointing": True} | changes
    )


def test_core_limit_counts_only_distinct_allowed_siblings(monkeypatch):
    monkeypatch.setattr(cpu_tuning.os, "sched_getaffinity", lambda _: {0, 1, 3})
    monkeypatch.setattr(Path, "read_text", lambda path: "2-3" if "cpu3" in str(path) else "0-1")
    assert cpu_tuning.physical_threads(3) == 2
    assert cpu_tuning.physical_threads(1) == 1
    monkeypatch.setattr(Path, "read_text", lambda _: "")
    assert cpu_tuning.physical_threads(3) == 3


def test_tuning_preserves_update_cursor_when_last_batch_is_short():
    # 71 old batches per epoch. Pairing them changes which examples go into update 36.
    assert next(cpu_tuning.candidates(request(), 142)).batch_size == 4
    assert next(cpu_tuning.candidates(request(steps=36), 142)).batch_size == 2
    assert next(cpu_tuning.candidates(request(steps=36), 143)).batch_size == 4

    def cursors(config, rows):
        cursor = 0
        for _ in range(config.steps):
            for _ in range(config.grad_accum):
                cursor += min(config.batch_size, rows - cursor % rows)
            yield cursor

    for rows in range(1, 25):
        original = request(batch_size=3, grad_accum=6)
        for selected in cpu_tuning.candidates(original, rows):
            assert list(cursors(original, rows)) == list(cursors(selected, rows))


def test_checkpointed_deep_model_charges_retained_inputs_and_keeps_headroom():
    model = ModelConfig(300, 32, d_model=64, n_heads=1, n_layers=1024, d_ff=64)
    config = request(batch_size=32, grad_accum=16)

    def estimate(candidate):
        return _training_bytes(model, SimpleNamespace(block_size=32), candidate, None, 1)

    available = 2 << 30
    chosen, _ = cpu_tuning.resolve(config, 65536, 1, available, estimate, None)
    assert chosen.activation_checkpointing and chosen.batch_size < 512
    assert estimate(chosen) <= available * 3 // 4
    assert estimate(chosen) > 4 * chosen.batch_size * 32 * 64 * 1024
    assert cpu_tuning.resolve(config, 65536, 1, None, estimate, None) == (config, 1)


def test_resume_reuses_saved_choice_and_rejects_changed_batch_or_thread_limits():
    original = request()
    saved = {"config": asdict(original), "threads": 1}
    assert cpu_tuning.resolve(original, 142, 2, 10**12, lambda _: 1, saved) == (original, 1)
    with pytest.raises(ValueError, match="threads"):
        cpu_tuning.resolve(original, 142, 1, 10**12, lambda _: 1, saved | {"threads": 2})
    saved["config"]["batch_size"] = 4
    with pytest.raises(ValueError, match="incompatible"):
        cpu_tuning.resolve(original, 142, 2, 10**12, lambda _: 1, saved)
