import pytest
import torch
from local_ai_worker.adapters import add_adapters, merge_adapter, read_adapter
from local_ai_worker.data import prepare
from local_ai_worker.model import load_model, verify_model
from local_ai_worker.training import train
from test_training import dataset, initial_model


def _different(old, new):
    return any(
        not torch.equal(old.state_dict()[key], value) for key, value in new.state_dict().items()
    )


@pytest.mark.parametrize("mode", ["continued", "full"])
def test_fine_tuning_modes_use_and_update_base(tmp_path, mode):
    torch.set_num_threads(1)
    prepared = dataset(tmp_path)
    initial = initial_model(tmp_path, prepared)
    result = train(
        tmp_path,
        {
            "dataset": "packed",
            "output": "run",
            "model": initial,
            "steps": 2,
            "mode": mode,
        },
        lambda _: None,
    )
    assert _different(load_model(tmp_path / initial), load_model(tmp_path / result["model"]))
    assert result["trainable_parameters"] == load_model(tmp_path / initial).config.parameter_count()


def test_lora_trains_merges_and_rejects_wrong_base(tmp_path):
    torch.set_num_threads(1)
    prepared = dataset(tmp_path)
    initial = initial_model(tmp_path, prepared)
    base_path = tmp_path / initial
    _, base_meta = verify_model(base_path)
    spec = {
        "dataset": "packed",
        "output": "small-run",
        "model": initial,
        "steps": 3,
        "mode": "lora",
        "lora_rank": 2,
        "lora_alpha": 4,
    }
    trained = train(tmp_path, spec, lambda _: None)
    assert trained["model"] == initial
    assert trained["trainable_parameters"] == 6 * 16 * 2
    base, active = load_model(base_path).eval(), load_model(base_path)
    adapter = tmp_path / trained["adapter"]
    config, tensors = read_adapter(adapter, active, base_meta)
    assert config.scale == 2
    assert any(tensor.count_nonzero() for key, tensor in tensors.items() if key.endswith(".lora_b"))
    add_adapters(active, config)
    with torch.no_grad():
        for key, parameter in active.named_parameters():
            if key in tensors:
                parameter.copy_(tensors[key])
            else:
                assert parameter.requires_grad is False
    active.eval()
    merged_artifact = merge_adapter(
        tmp_path,
        {
            "model": initial,
            "adapter": trained["adapter"],
            "output": "merged",
        },
        lambda _: None,
    )
    merged = load_model(tmp_path / merged_artifact["model"]).eval()
    tokens = torch.tensor([[1, 2, 4, 5]])
    with torch.inference_mode():
        assert not torch.equal(base(tokens), merged(tokens))
        torch.testing.assert_close(merged(tokens), active(tokens), atol=1e-6, rtol=1e-5)
    assert verify_model(base_path)[1] == base_meta
    assert train(tmp_path, spec | {"resume": True}, lambda _: None)["adapter"] == trained["adapter"]
    with pytest.raises(ValueError, match="different base"):
        merge_adapter(
            tmp_path,
            {
                "model": merged_artifact["model"],
                "adapter": trained["adapter"],
                "output": "wrong",
            },
            lambda _: None,
        )


def test_reuse_original_tokenizer_for_domain_adaptation(tmp_path):
    torch.set_num_threads(1)
    prepared = dataset(tmp_path)
    initial = initial_model(tmp_path, prepared)
    base_result = train(
        tmp_path,
        {
            "dataset": "packed",
            "model": initial,
            "output": "base-run",
            "steps": 2,
        },
        lambda _: None,
    )
    (tmp_path / "domain.txt").write_text(
        "\n".join(
            f"astronomy observatory catalog exhibits star magnitude {i:03d}" for i in range(40)
        ),
        encoding="utf-8",
    )
    requested = {
        "sources": ["domain.txt"],
        "vocab_size": prepared.vocab_size,
        "block_size": prepared.block_size,
        "output": "other-packed",
        "validation_fraction": 0.0,
    }
    prepare(tmp_path, requested, lambda _: None)
    spec = {
        "dataset": "other-packed",
        "model": base_result["model"],
        "output": "domain-run",
        "steps": 2,
        "mode": "continued",
    }
    with pytest.raises(ValueError, match="tokenizer differs"):
        train(tmp_path, spec, lambda _: None)
    prepare(
        tmp_path,
        requested
        | {"output": "compatible-packed", "tokenizer": f"{base_result['model']}/tokenizer.json"},
        lambda _: None,
    )
    result = train(tmp_path, spec | {"dataset": "compatible-packed"}, lambda _: None)
    assert (
        tmp_path / result["model"] / "tokenizer.json"
    ).read_bytes() == prepared.tokenizer.read_bytes()
