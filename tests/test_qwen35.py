"""Qwen3.5 checkpoint boundaries and hybrid allocation accounting."""

from dataclasses import asdict

import pytest
import torch
from local_ai_worker import qlora
from local_ai_worker.adapters import LoRAConfig
from local_ai_worker.paths import read_json, write_json
from local_ai_worker.qwen import QwenConfig, inspect_qwen, load_qwen
from safetensors.torch import save_file


def _text():
    return {
        "model_type": "qwen3_5_text",
        "hidden_size": 16,
        "intermediate_size": 20,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 8,
        "num_hidden_layers": 2,
        "layer_types": ["linear_attention", "full_attention"],
        "linear_conv_kernel_dim": 4,
        "linear_num_key_heads": 1,
        "linear_num_value_heads": 2,
        "linear_key_head_dim": 3,
        "linear_value_head_dim": 5,
        "vocab_size": 40,
        "max_position_embeddings": 256,
        "eos_token_id": 7,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10_000_000},
    }


def _fixture(path, *, nested=True):
    raw = _text()
    if nested:
        raw = {"model_type": "qwen3_5", "text_config": raw}
    config = QwenConfig.parse(raw)
    write_json(path / "config.json", raw)
    write_json(path / "tokenizer.json", {})
    rng = torch.Generator().manual_seed(90)
    weights = {
        key: torch.randn(*shape, generator=rng) / 10 for key, shape in config.shapes().items()
    }
    if nested:
        # Ignored payloads are never transformed, but must remain hash-bound.
        weights["model.visual.patch_embed.proj.weight"] = torch.full((1, 1), torch.nan)
        weights["mtp.norm.weight"] = torch.ones(3)
    save_file(weights, path / "model.safetensors")
    return weights


def test_partial_rotary_and_serialized_identity():
    raw = _text()
    assert QwenConfig.parse(raw).rotary_dim == 2
    assert QwenConfig.parse(raw | {"partial_rotary_factor": 0.5}).rotary_dim == 4
    raw["rope_parameters"]["partial_rotary_factor"] = 0.75
    config = QwenConfig.parse(raw)
    assert config.rotary_dim == 6
    raw["layer_types"].clear()
    assert asdict(config)["layer_types"] == ["linear_attention", "full_attention"]


@pytest.mark.parametrize(
    "changes",
    [
        {"layer_types": ["linear_attention"]},
        {"layer_types": ["hybrid", "full_attention"]},
        {"linear_num_key_heads": 3},
        {"linear_conv_kernel_dim": 0},
        {"attn_output_gate": False},
        {"rope_parameters": {"rope_type": "yarn", "rope_theta": 10000}},
        {"partial_rotary_factor": 0.125},
        {"quantization_config": {"bits": 4}},
        {"num_experts": 32},
    ],
)
def test_unsupported_config(changes):
    with pytest.raises(ValueError):
        QwenConfig.parse({"model_type": "qwen3_5", "text_config": _text() | changes})


@pytest.mark.parametrize("nested", [True, False])
def test_hybrid_memory_and_adapter_accounting(tmp_path, nested, monkeypatch):
    weights = _fixture(tmp_path, nested=nested)
    config, metadata = inspect_qwen(tmp_path)
    lora = LoRAConfig(rank=2, alpha=4)
    model = load_qwen(tmp_path, config, metadata, lora, lambda _: None)
    assert config.packed_bytes() == model.packed_bytes
    assert config.parameter_count() == sum(weights[k].numel() for k in config.shapes())
    params = sum(p.numel() for p in model.parameters())
    assert params == 2 * (16 + 16 + 10 + 16 + 16 + 32 + 16 + 8)
    training = qlora.estimate_bytes(config, lora, 1, 65, training=True)
    assert training - qlora.estimate_bytes(config, None, 1, 65, training=True) == params * 40
    assert training > qlora.estimate_bytes(config, lora, 1, 65, training=True, checkpoint=True)
    assert torch.isfinite(model(torch.tensor([[2, 3, 8]]))).all()
    monkeypatch.setattr(qlora, "available_memory", lambda: 100)
    with pytest.raises(ValueError, match="exceeds available RAM"):
        qlora.load_for_prediction(
            tmp_path, config, metadata, None, lambda _: None, batch=1, length=1
        )


def test_adapter_binds_targets_and_unused_weights(tmp_path):
    weights = _fixture(tmp_path)
    config, original = inspect_qwen(tmp_path)
    lora = LoRAConfig(rank=2, alpha=4)
    model = load_qwen(tmp_path, config, original, lora, lambda _: None)
    adapter = tmp_path / "adapter"
    qlora.publish(adapter, model, original, lora)
    manifest = adapter / "qlora.json"
    original_manifest = read_json(manifest)
    write_json(manifest, original_manifest | {"targets": ["q_proj", "v_proj"]})
    with pytest.raises(ValueError, match="incompatible"):
        qlora.Adapter.inspect(adapter, config, original)
    write_json(manifest, original_manifest)
    weights["mtp.norm.weight"].zero_()
    save_file(weights, tmp_path / "model.safetensors")
    _, changed = inspect_qwen(tmp_path)
    with pytest.raises(ValueError, match="incompatible"):
        qlora.Adapter.inspect(adapter, config, changed)


@pytest.mark.parametrize("error", ["missing", "extra", "conv", "gate", "nonfinite_bias"])
def test_reject_incomplete_or_malformed_text_weights(tmp_path, error):
    weights = _fixture(tmp_path)
    prefix = "model.language_model.layers."
    if error == "missing":
        weights.pop(prefix + "0.linear_attn.A_log")
    elif error == "extra":
        weights[prefix + "0.unexpected.weight"] = torch.ones(2)
    elif error == "conv":
        weights[prefix + "0.linear_attn.conv1d.weight"] = torch.ones(16, 4)
    elif error == "gate":
        weights[prefix + "1.self_attn.q_proj.weight"] = torch.ones(16, 16)
    else:
        weights[prefix + "0.linear_attn.dt_bias"][0] = torch.inf
    save_file(weights, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="tensor|shape"):
        config, meta = inspect_qwen(tmp_path)
        load_qwen(tmp_path, config, meta, None, lambda _: None)
