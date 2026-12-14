"""Qwen3.5 linear attention over a complete causal text sequence on CPU."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .adapters import LoRAConfig

if TYPE_CHECKING:
    from .qwen_config import Qwen35Config

CHUNK_SIZE = 64


def _delta_rule(query: Tensor, key: Tensor, value: Tensor, beta: Tensor, decay: Tensor) -> Tensor:
    """Process [batch, heads, tokens, dim] inputs, retaining state only between chunks."""
    outputs = []
    state = None
    length = query.size(2)
    for start in range(0, length, CHUNK_SIZE):
        section = slice(start, start + CHUNK_SIZE)
        q, k, v = (x[:, :, section] for x in (query, key, value))
        rate = beta[:, :, section, None]
        cumulative = decay[:, :, section].cumsum(-1)
        # Mask future positions before exponentiation, where reversed decay can overflow.
        future = torch.ones((q.size(2), q.size(2)), dtype=torch.bool, device=q.device).triu(1)
        distance = cumulative.unsqueeze(-1) - cumulative.unsqueeze(-2)
        retention = distance.masked_fill(future, -torch.inf).exp()

        # Each write corrects the prediction made by all earlier writes. The
        # strictly lower triangle gives their contributions to this correction.
        # Solving jointly avoids saving one key-by-value state per token.
        history = ((rate * k) @ k.transpose(-1, -2)) * retention
        scores = (q @ k.transpose(-1, -2)) * retention
        if state is not None:
            carry = cumulative.exp().unsqueeze(-1)
            v = v - (carry * k) @ state
        writes = torch.linalg.solve_triangular(history, rate * v, upper=False, unitriangular=True)
        read = scores @ writes
        if state is not None:
            read = read + (carry * q) @ state
        outputs.append(read)

        if start + CHUNK_SIZE < length:
            end = cumulative[..., -1:]
            weighted_keys = k * (end - cumulative).exp().unsqueeze(-1)
            update = weighted_keys.transpose(-1, -2) @ writes
            state = update if state is None else state * end.exp().unsqueeze(-1) + update
    return torch.cat(outputs, dim=2)


class GatedDeltaNet(nn.Module):
    """Frozen depthwise convolution and projections with optional QKV and output adapters."""

    def __init__(
        self,
        config: Qwen35Config,
        weights: dict,
        prefix: str,
        lora: LoRAConfig | None,
        projection: Callable[..., nn.Module],
    ) -> None:
        super().__init__()
        self.key_heads = config.linear_num_key_heads
        self.value_heads = config.linear_num_value_heads
        self.key_width = config.linear_key_head_dim
        self.value_width = config.linear_value_head_dim
        self.eps = config.rms_norm_eps
        self.in_proj_qkv = projection(weights, prefix + "in_proj_qkv", lora)
        self.out_proj = projection(weights, prefix + "out_proj", lora)
        self.in_proj_a = projection(weights, prefix + "in_proj_a")
        self.in_proj_b = projection(weights, prefix + "in_proj_b")
        self.in_proj_z = projection(weights, prefix + "in_proj_z")
        self.register_buffer("conv", weights.pop(prefix + "conv1d.weight"), persistent=False)
        self.register_buffer("dt_bias", weights.pop(prefix + "dt_bias"), persistent=False)
        self.register_buffer("a_log", weights.pop(prefix + "A_log"), persistent=False)
        self.register_buffer("norm", weights.pop(prefix + "norm.weight"), persistent=False)

    def _key_heads(self, x: Tensor) -> Tensor:
        x = x.unflatten(-1, (self.key_heads, self.key_width)).transpose(1, 2)
        x = x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)
        return x.repeat_interleave(self.value_heads // self.key_heads, dim=1)

    def forward(self, hidden: Tensor) -> Tensor:
        mixed = self.in_proj_qkv(hidden).transpose(1, 2)
        convolved = F.conv1d(mixed, self.conv, groups=mixed.size(1), padding=self.conv.size(-1) - 1)
        qkv = F.silu(convolved[..., : hidden.size(1)]).transpose(1, 2)
        keys = self.key_heads * self.key_width
        values = self.value_heads * self.value_width
        query, key, value = qkv.split((keys, keys, values), dim=-1)
        query = self._key_heads(query) * (self.key_width**-0.5)
        key = self._key_heads(key)
        value = value.unflatten(-1, (self.value_heads, self.value_width)).transpose(1, 2)
        beta = self.in_proj_b(hidden).sigmoid()
        decay = -self.a_log.exp() * F.softplus(self.in_proj_a(hidden) + self.dt_bias)
        output = _delta_rule(query, key, value, beta.transpose(1, 2), decay.transpose(1, 2))
        # Unlike decoder RMSNorm, the per-head scale here is stored directly.
        norm = F.rms_norm(output, (self.value_width,), self.norm, self.eps)
        gated = norm.transpose(1, 2).flatten(2) * F.silu(self.in_proj_z(hidden))
        return self.out_proj(gated)
