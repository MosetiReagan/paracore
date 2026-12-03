"""Comparative quality gates with independently reconstructed validation loss."""

import hashlib
import json
import math

import pytest
import torch
from local_ai_worker.model import load_model, save_model
from local_ai_worker.operations import evaluate, export
from local_ai_worker.paths import atomic_directory
from local_ai_worker.training import train
from test_training import dataset, initial_model


def test_comparison_pins_versions_and_reproduces_reference_loss(tmp_path):
    torch.set_num_threads(1)
    prepared = dataset(tmp_path)
    initial = initial_model(tmp_path, prepared)
    spec = {"model": initial, "dataset": "packed", "baseline": initial, "batch_size": 3}
    result = evaluate(tmp_path, spec, lambda _: None)
    comparison = result["comparison"]
    assert comparison["passed"] is True and comparison["loss_delta"] == 0
    assert comparison["max_loss_increase"] == 0
    reference = comparison["baseline"]
    assert result["provenance"] == reference["provenance"]
    assert result["tokens"] == reference["tokens"]
    model = load_model(tmp_path / initial).eval()
    total = 0.0
    count = 0
    # Reference computes individual token log probabilities rather than using
    # the evaluator's cross_entropy call or its batching configuration.
    with torch.inference_mode():
        for row in prepared.batches("validation", 1):
            values = model(row[:, :-1])[0].double().log_softmax(dim=-1)
            for position, token in enumerate(row[0, 1:]):
                if token != prepared.pad_token_id:
                    total -= float(values[position, token])
                    count += 1
    assert result["tokens"] == count
    assert result["loss"] == pytest.approx(total / count, abs=1e-6)
    assert result["perplexity"] == pytest.approx(math.exp(result["loss"]), abs=1e-8)
    provenance = result["provenance"]
    assert provenance["dataset"]["id"] == prepared.manifest["id"]
    assert (
        provenance["tokenizer_sha256"]
        == hashlib.sha256(prepared.tokenizer.read_bytes()).hexdigest()
    )
    assert (
        provenance["model"]["files"]["model.safetensors"]
        == hashlib.sha256((tmp_path / initial / "model.safetensors").read_bytes()).hexdigest()
    )
    repeated = evaluate(tmp_path, spec, lambda _: None)
    assert repeated["loss"] == result["loss"]
    assert repeated["provenance"] == result["provenance"]


def test_measured_regression_fails_and_tolerance_is_explicit(tmp_path):
    torch.set_num_threads(1)
    prepared = dataset(tmp_path)
    initial = initial_model(tmp_path, prepared)
    poor = load_model(tmp_path / initial)
    with torch.no_grad():
        poor.lm_head.weight.mul_(100)
    with atomic_directory(tmp_path / "regressed") as stage:
        save_model(poor, stage, tokenizer=prepared.tokenizer)
    spec = {"model": "regressed", "dataset": "packed", "baseline": initial, "max_batches": 2}
    events = []
    result = evaluate(tmp_path, spec, events.append)
    comparison = result["comparison"]
    assert comparison["loss_delta"] > 0.5
    assert comparison["passed"] is False
    assert {event["evaluation_role"] for event in events} == {"baseline", "candidate"}
    assert comparison["loss_delta"] == result["loss"] - comparison["baseline"]["loss"]
    assert (
        result["provenance"]["model"]["id"] != comparison["baseline"]["provenance"]["model"]["id"]
    )
    tolerated = evaluate(
        tmp_path, spec | {"max_loss_increase": comparison["loss_delta"] + 1e-6}, lambda _: None
    )
    assert tolerated["comparison"]["passed"] is True


@pytest.mark.parametrize("mode", ["full", "continued"])
def test_comparison_covers_trained_quantized_and_reloaded_models(tmp_path, mode):
    torch.set_num_threads(1)
    prepared = dataset(tmp_path)
    initial = initial_model(tmp_path, prepared)
    trained = train(
        tmp_path,
        {"model": initial, "dataset": "packed", "output": "run", "mode": mode, "steps": 2},
        lambda _: None,
    )
    spec = {"model": trained["model"], "baseline": initial, "dataset": "packed", "max_batches": 2}
    trained_score = evaluate(tmp_path, spec, lambda _: None)
    for kind in ("safetensors", "int8"):
        portable = export(
            tmp_path,
            {"model": trained["model"], "format": kind, "output": kind},
            lambda _: None,
        )
        score = evaluate(tmp_path, spec | {"model": portable["artifact"]}, lambda _: None)
        assert score["provenance"]["dataset"] == trained_score["provenance"]["dataset"]
        assert (
            score["provenance"]["configuration_id"]
            == trained_score["provenance"]["configuration_id"]
        )
        assert (
            score["comparison"]["baseline"]["provenance"]["model"]
            == trained_score["comparison"]["baseline"]["provenance"]["model"]
        )
        if kind == "safetensors":
            assert score["loss"] == trained_score["loss"]
            assert score["provenance"]["model"]["id"] == trained_score["provenance"]["model"]["id"]
        else:
            assert score["provenance"]["model"]["format"] == "int8-rowwise"
            assert abs(score["loss"] - trained_score["loss"]) < 0.01


def test_comparison_rejects_tokenizer_mismatch_and_invalid_gate(tmp_path):
    torch.set_num_threads(1)
    prepared = dataset(tmp_path)
    initial = initial_model(tmp_path, prepared)
    with atomic_directory(tmp_path / "wrong-tokenizer") as stage:
        save_model(load_model(tmp_path / initial), stage, tokenizer=prepared.tokenizer)
    # A tokenizer with the exact same size and reserved IDs can have different
    # byte vocabulary semantics. Refresh the artifact digests as a valid producer
    # would; the comparison must still reject the semantic identity mismatch.
    tokenizer_path = tmp_path / "wrong-tokenizer/tokenizer.json"
    tokenizer = json.loads(tokenizer_path.read_text())
    vocab = tokenizer["model"]["vocab"]
    a, b = sorted(set(vocab) - {"<pad>", "<bos>", "<eos>", "<unk>"})[:2]
    vocab[a], vocab[b] = vocab[b], vocab[a]
    tokenizer_path.write_text(json.dumps(tokenizer))
    meta_path = tmp_path / "wrong-tokenizer/artifact.json"
    metadata = json.loads(meta_path.read_text())
    metadata["files"]["tokenizer.json"] = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
    meta_path.write_text(json.dumps(metadata))
    spec = {"model": initial, "dataset": "packed", "baseline": "wrong-tokenizer"}
    with pytest.raises(ValueError, match="different tokenizers"):
        evaluate(tmp_path, spec, lambda _: None)
    for threshold in (-1, float("nan"), True):
        with pytest.raises(ValueError, match="max_loss_increase"):
            evaluate(tmp_path, spec | {"max_loss_increase": threshold}, lambda _: None)
    with pytest.raises(ValueError, match="requires a baseline"):
        evaluate(
            tmp_path,
            {"model": initial, "dataset": "packed", "max_loss_increase": 1},
            lambda _: None,
        )


@pytest.mark.parametrize("changed", ["model", "dataset"])
def test_evaluation_refuses_version_changes_during_execution(tmp_path, changed):
    torch.set_num_threads(1)
    prepared = dataset(tmp_path)
    initial = initial_model(tmp_path, prepared)
    target = (
        tmp_path / initial / "model.safetensors"
        if changed == "model"
        else prepared.path / "validation.parquet"
    )

    def change_after_loading(_):
        with target.open("ab") as stream:
            stream.write(b"modification after evaluation started")

    with pytest.raises(ValueError, match="changed during evaluation|integrity"):
        evaluate(
            tmp_path,
            {"model": initial, "dataset": "packed", "max_batches": 1},
            change_after_loading,
        )
