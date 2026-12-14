"""Numerical checks for Qwen3.5's CPU linear attention and its adapters."""

from types import SimpleNamespace

import pytest
import torch
from local_ai_worker.adapters import LoRAConfig
from local_ai_worker.gated_delta import GatedDeltaNet, _delta_rule
from local_ai_worker.int4 import PackedWeight
from local_ai_worker.qwen import _Projection
from torch.utils.checkpoint import checkpoint


def _recurrent(query, key, value, beta, decay):
    # Independent reference. Apply one write at a time without triangular solves.
    state = query.new_zeros((*query.shape[:2], query.size(-1), value.size(-1)))
    outputs = []
    for i in range(query.size(2)):
        state = state * decay[:, :, i, None, None].exp()
        k = key[:, :, i, :, None]
        correction = value[:, :, i] - (state * k).sum(-2)
        state = state + k * (correction * beta[:, :, i, None]).unsqueeze(-2)
        outputs.append((state * query[:, :, i, :, None]).sum(-2))
    return torch.stack(outputs, dim=2)


@pytest.mark.parametrize("rate", [0.005, 10.0])
def test_chunk_carry_and_gradient_match_token_recurrence(rate):
    rng = torch.Generator().manual_seed(123)
    shape = (2, 4, 131)

    def random(*dims):
        return torch.rand(*shape, *dims, generator=rng, dtype=torch.float64)

    args = [random(3) - 0.5, random(3) - 0.5, random(5), random(), -random() * rate]
    for tensor in args:
        tensor.requires_grad_()
    out = _delta_rule(*args)
    expected = _recurrent(*args)
    torch.testing.assert_close(out, expected, rtol=1e-10, atol=1e-11)
    upstream = random(5)
    grads = torch.autograd.grad(out, args, upstream)
    ref_grads = torch.autograd.grad(expected, args, upstream)
    torch.testing.assert_close(grads, ref_grads, rtol=1e-10, atol=1e-11)


def _layer(lora):
    rng = torch.Generator().manual_seed(178)
    config = SimpleNamespace(
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=3,
        linear_value_head_dim=5,
        linear_conv_kernel_dim=4,
        rms_norm_eps=2e-5,
    )
    shapes = {
        "in_proj_qkv.weight": (32, 8),
        "in_proj_z.weight": (20, 8),
        "in_proj_a.weight": (4, 8),
        "in_proj_b.weight": (4, 8),
        "out_proj.weight": (8, 20),
        "conv1d.weight": (32, 1, 4),
        "dt_bias": (4,),
        "A_log": (4,),
        "norm.weight": (5,),
    }
    weights = {}
    reference = {}
    for name, shape in shapes.items():
        weight = torch.randn(*shape, generator=rng) * 0.3
        weights["linear_attn." + name] = PackedWeight(weight) if len(shape) == 2 else weight
        if len(shape) == 2:
            # All rows fit one quantization group.
            scale = weight.abs().amax(dim=-1, keepdim=True) / 7
            weight = (weight / scale).round() * scale
        reference[name] = weight
    layer = GatedDeltaNet(config, weights, "linear_attn.", lora, _Projection)
    assert not weights
    return layer, reference


def _layer_reference(x, weights):
    def linear(name):
        return x @ weights[name + ".weight"].T

    def silu(t):
        return t * t.sigmoid()

    def normalize(t):
        return t / (t.square().sum(-1, keepdim=True) + 1e-6).sqrt()

    mixed = linear("in_proj_qkv")
    padded = torch.cat([mixed.new_zeros(len(x), 3, 32), mixed], 1)
    convolved = (padded.unfold(1, 4, 1) * weights["conv1d.weight"][:, 0]).sum(-1)
    query, key, value = silu(convolved).split((6, 6, 20), dim=-1)
    query, key = [normalize(t.unflatten(-1, (2, 3)))[:, :, [0, 0, 1, 1]] for t in (query, key)]
    beta = linear("in_proj_b").sigmoid()
    decay = -weights["A_log"].exp() * (linear("in_proj_a") + weights["dt_bias"]).exp().log1p()
    out = _recurrent(
        query.transpose(1, 2) / 3**0.5,
        key.transpose(1, 2),
        value.unflatten(-1, (4, 5)).transpose(1, 2),
        beta.transpose(1, 2),
        decay.transpose(1, 2),
    )
    normalized = out / (out.square().mean(-1, keepdim=True) + 2e-5).sqrt()
    gated = (normalized * weights["norm.weight"]).transpose(1, 2).flatten(2) * silu(
        linear("in_proj_z")
    )
    return gated @ weights["out_proj.weight"].T


def test_grouped_heads_convolution_gated_norm_and_causality():
    layer, reference = _layer(None)
    assert not layer.state_dict() and not list(layer.parameters())
    x = torch.randn(2, 9, 8, generator=torch.Generator().manual_seed(30), requires_grad=True)
    out = layer(x)
    expected = _layer_reference(x, reference)
    torch.testing.assert_close(out, expected, rtol=1e-4, atol=2e-6)
    torch.testing.assert_close(layer(x[:, :4]), out[:, :4], rtol=1e-4, atol=2e-6)
    dx = torch.autograd.grad(out.sum(), x)
    dx_ref = torch.autograd.grad(expected.sum(), x)
    torch.testing.assert_close(dx, dx_ref, rtol=1e-4, atol=2e-6)


@pytest.mark.parametrize("recompute", [False, True])
def test_partial_and_empty_batches_keep_both_adapters_in_graph(recompute):
    layer, _ = _layer(LoRAConfig(rank=2, alpha=4))
    assert set(layer.state_dict()) == {
        f"{name}.lora_{suffix}" for name in ("in_proj_qkv", "out_proj") for suffix in "ab"
    }
    for batch, length in [(0, 1), (1, 1), (2, 65)]:
        layer.zero_grad(set_to_none=True)
        x = torch.randn(batch, length, 8, generator=torch.Generator().manual_seed(4))
        out = checkpoint(layer, x, use_reentrant=False) if recompute else layer(x)
        assert out.shape == x.shape
        out.square().sum().backward()
        for name, param in layer.named_parameters():
            assert param.grad is not None and torch.isfinite(param.grad).all()
            if batch and name.endswith("lora_b"):
                assert param.grad.count_nonzero() > 0
            else:
                assert param.grad.count_nonzero() == 0
