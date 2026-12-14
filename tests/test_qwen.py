"""Independent dense reference calculations and checks for Qwen HF imports."""

import math

import pytest
import torch
from local_ai_worker.adapters import LoRAConfig
from local_ai_worker.paths import read_json, sha256_file, write_json
from local_ai_worker.qwen import QwenConfig, inspect_qwen, load_qwen
from safetensors.torch import save_file


def _fixture(path, *, kind="qwen3", sharded=False):
    config = {
        "model_type": kind,
        "hidden_size": 16,
        "intermediate_size": 31,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "num_hidden_layers": 2,
        "vocab_size": 35,
        "max_position_embeddings": 32,
        "bos_token_id": None,
        "eos_token_id": 2,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000,
        "tie_word_embeddings": kind == "qwen3",
    }
    if kind == "qwen3":
        config["head_dim"] = 6  # GQA output width 24 differs from residual width 16.
    write_json(path / "config.json", config)
    write_json(path / "tokenizer.json", {})
    generator = torch.Generator().manual_seed(1043)
    weights = {}
    for name, shape in QwenConfig.parse(config).shapes().items():
        value = torch.randn(*shape, generator=generator) * 0.13
        if "norm" in name:
            value += 1
        weights[name] = value.to(torch.bfloat16 if kind == "qwen3" else torch.float16)
    if sharded:
        mapping = {}
        for i in range(2):
            filename = f"model-0000{i + 1}-of-00002.safetensors"
            tensors = {name: weights[name] for name in list(weights)[i::2]}
            save_file(tensors, path / filename)
            mapping.update(dict.fromkeys(tensors, filename))
        write_json(path / "model.safetensors.index.json", {"weight_map": mapping})
    else:
        save_file(weights, path / "model.safetensors")
    return weights


def _reference(weights, ids, kind):
    # Here every row fits in a single INT4 group. Reconstruct the rounded
    # weights independently, without using the worker's pack or unpack methods.
    w = {}
    for name, tensor in weights.items():
        tensor = tensor.float()
        if tensor.ndim == 2:
            scale = tensor.abs().amax(dim=1, keepdim=True) / 7
            tensor = (tensor / scale).round() * scale
        w[name] = tensor
    dim = 6 if kind == "qwen3" else 4
    length = ids.shape[1]
    positions = torch.arange(length).unsqueeze(1)
    angles = positions * (1_000_000 ** (-torch.arange(dim // 2) / (dim // 2)))
    phases = torch.polar(torch.ones_like(angles), angles)
    mask = torch.ones(length, length, dtype=torch.bool).triu(1)

    def norm(x, weight):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * weight

    def rotate(x):
        z = torch.complex(*x.chunk(2, dim=-1)) * phases
        return torch.cat([z.real, z.imag], -1)

    hidden = w["model.embed_tokens.weight"][ids]
    for layer in range(2):
        prefix = f"model.layers.{layer}."
        h = norm(hidden, w[prefix + "input_layernorm.weight"])
        outputs = []
        for key in ("q", "k", "v"):
            name = prefix + f"self_attn.{key}_proj"
            series = h @ w[name + ".weight"].T + w.get(name + ".bias", 0)
            series = series.reshape(len(ids), length, -1, dim).transpose(1, 2)
            if key != "v":
                if kind == "qwen3":
                    series = norm(series, w[prefix + f"self_attn.{key}_norm.weight"])
                series = rotate(series)
            outputs.append(series)
        query, key, value = outputs
        heads = []
        for i in range(4):
            scores = query[:, i] @ key[:, i // 2].transpose(1, 2) / math.sqrt(dim)
            probabilities = scores.masked_fill(mask, -torch.inf).softmax(-1)
            heads.append(probabilities @ value[:, i // 2])
        hidden = hidden + torch.cat(heads, -1) @ w[prefix + "self_attn.o_proj.weight"].T
        h = norm(hidden, w[prefix + "post_attention_layernorm.weight"])
        gate = h @ w[prefix + "mlp.gate_proj.weight"].T
        up = h @ w[prefix + "mlp.up_proj.weight"].T
        hidden = hidden + (gate * gate.sigmoid() * up) @ w[prefix + "mlp.down_proj.weight"].T
    return (
        norm(hidden, w["model.norm.weight"])
        @ w.get("lm_head.weight", w["model.embed_tokens.weight"]).T
    )


@pytest.mark.parametrize("kind, sharded", [("qwen2", False), ("qwen3", True)])
def test_qwen_matches_reference(tmp_path, kind, sharded):
    weights = _fixture(tmp_path, kind=kind, sharded=sharded)
    config, meta = inspect_qwen(tmp_path)
    assert meta["files"] == {path.name: sha256_file(path) for path in tmp_path.iterdir()}
    events = []
    model = load_qwen(tmp_path, config, meta, None, events.append)
    assert events[-1]["tensors"] == len(weights)
    assert config.parameter_count() == sum(value.numel() for value in weights.values())
    assert config.packed_bytes() == model.packed_bytes
    assert (model.lm_head is model.tokens) == config.tie_word_embeddings
    assert not model.state_dict() and not list(model.parameters())
    ids = torch.tensor([[1, 2, 4, 3, 9], [15, 2, 5, 1, 12]])
    expected = _reference(weights, ids, kind)
    torch.testing.assert_close(model(ids), expected, rtol=1e-5, atol=2e-6)
    torch.testing.assert_close(model(ids, last_only=True), expected[:, -1:])
    with pytest.raises(ValueError, match="context"):
        model(torch.zeros(1, 33, dtype=torch.long))


@pytest.mark.parametrize("checkpoint", [False, True])
def test_adapters_only_and_empty_ddp_batch(tmp_path, checkpoint):
    _fixture(tmp_path)
    config, meta = inspect_qwen(tmp_path)
    lora = LoRAConfig(rank=3, alpha=6)
    model = load_qwen(tmp_path, config, meta, lora, lambda _: None)
    model.activation_checkpointing = checkpoint
    assert set(model.state_dict()) == {
        f"blocks.{i}.{name}.lora_{suffix}"
        for i in range(2)
        for name in ("q_proj", "v_proj")
        for suffix in ("a", "b")
    }
    empty = model(torch.empty(0, 1, dtype=torch.long))
    assert empty.shape == (0, 1, config.vocab_size)
    empty.sum().backward()
    assert all(t.grad is not None and t.grad.count_nonzero() == 0 for t in model.parameters())
    model.zero_grad(set_to_none=True)
    ids = torch.tensor([[1, 2, 4, 3]])
    original = model(ids)
    original.square().mean().backward()
    for name, param in model.named_parameters():
        assert torch.isfinite(param.grad).all()
        if name.endswith("lora_b"):
            assert param.grad.abs().sum() > 0
    torch.optim.AdamW(model.parameters(), lr=0.01).step()
    assert not torch.equal(model(ids), original)
    assert inspect_qwen(tmp_path) == (config, meta)


@pytest.mark.parametrize(
    "filename",
    ["../outside.safetensors", "sub/name.safetensors", "aXsafetensors", "a/safetensors", None],
)
def test_unmanaged_shard_names_rejected(tmp_path, filename):
    _fixture(tmp_path, sharded=True)
    index = tmp_path / "model.safetensors.index.json"
    raw = read_json(index)
    raw["weight_map"]["model.norm.weight"] = filename
    write_json(index, raw)
    with pytest.raises(ValueError, match="shard filename"):
        inspect_qwen(tmp_path)


@pytest.mark.parametrize("invalid", ["name", "shape", "dtype", "symlink", "modified", "nan"])
def test_invalid_weights_rejected(tmp_path, invalid):
    weights = _fixture(tmp_path)
    config, meta = inspect_qwen(tmp_path)
    source = tmp_path / "model.safetensors"
    if invalid == "symlink":
        source.rename(tmp_path / "actual")
        source.symlink_to("actual")
    else:
        name = "model.norm.weight"
        if invalid == "name":
            weights["extra"] = weights.pop(name)
        if invalid == "shape":
            weights[name] = weights[name][:8]
        if invalid == "dtype":
            weights[name] = weights[name].byte()
        if invalid == "nan":
            weights[name][0] = torch.nan
        if invalid == "modified":
            weights[name][0] += 1
        save_file(weights, source)
    if invalid in {"nan", "modified"}:
        with pytest.raises(ValueError, match="non-finite|changed"):
            load_qwen(tmp_path, config, meta, None, lambda _: None)
    else:
        with pytest.raises(ValueError, match="tensor|symbolic"):
            inspect_qwen(tmp_path)


@pytest.mark.parametrize(
    "change",
    [
        {"model_type": "qwen3_moe"},
        {"rope_scaling": {}},
        {"head_dim": 3},
        {"use_sliding_window": True},
        {"num_key_value_heads": 3},
        {"quantization_config": {"bits": 4}},
    ],
)
def test_unsupported_config_fails_closed(tmp_path, change):
    _fixture(tmp_path)
    raw = read_json(tmp_path / "config.json")
    with pytest.raises(ValueError):
        QwenConfig.parse(raw | change)
