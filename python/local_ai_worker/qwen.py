"""CPU-only, dense Qwen2/2.5, Qwen3 and Qwen3.5 text decoders from local Hugging Face Safetensors."""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from pathlib import Path

import torch
from safetensors import safe_open
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .adapters import LoRAConfig
from .gated_delta import GatedDeltaNet
from .int4 import PackedWeight
from .paths import file_path, read_json, sha256_file
from .qwen_config import Qwen35Config, QwenConfig

_INDEX = "model.safetensors.index.json"
_SINGLE = "model.safetensors"


def _shards(path: Path, config: QwenConfig, shapes: dict) -> dict[str, set[str]]:
    indexed = (path / _INDEX).exists() or (path / _INDEX).is_symlink()
    if indexed:
        if (path / _SINGLE).exists() or (path / _SINGLE).is_symlink():
            raise ValueError("ambiguous Qwen weights, found both single and indexed Safetensors")
        index = read_json(file_path(path, _INDEX))
        mapping = index.get("weight_map") if isinstance(index, dict) else None
        if not isinstance(mapping, dict) or _SINGLE in mapping.values():
            raise ValueError("invalid Qwen weight index")
    else:
        with safe_open(file_path(path, _SINGLE), framework="pt", device="cpu") as shard:
            mapping = dict.fromkeys(shard.keys(), _SINGLE)
    # Preserve the full shard identity even when vision and multi-token prediction
    # tensors share a file with the text decoder. Never load those tensor payloads.
    extras = mapping.keys() - shapes.keys()
    if not shapes.keys() <= mapping.keys() or (
        extras
        and (
            config.model_type != "qwen3_5"
            or any(not key.startswith(("model.visual.", "mtp.")) for key in extras)
        )
    ):
        raise ValueError("Qwen weight index does not match model tensors")
    shards = {}
    for key, filename in mapping.items():
        if not isinstance(filename, str) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_.-]{0,200}[.]safetensors", filename
        ):
            raise ValueError("invalid Qwen shard filename")
        shards.setdefault(filename, set()).add(key)
    if len(shards) > 1024:
        raise ValueError("too many Qwen weight shards")
    return shards


def _validate_shard(path: Path, names: set[str], shapes: dict) -> None:
    # Inspect all tensor descriptors before touching the data regions.
    with safe_open(path, framework="pt", device="cpu") as shard:
        if set(shard.keys()) != names:
            raise ValueError(f"Qwen tensor names mismatch in {path.name}")
        for key in names & shapes.keys():
            descriptor = shard.get_slice(key)
            if tuple(descriptor.get_shape()) != shapes[key] or descriptor.get_dtype() not in {
                "F16",
                "BF16",
                "F32",
            }:
                raise ValueError(f"invalid Qwen tensor shape or dtype for {key}")


def inspect_qwen(path: Path) -> tuple[QwenConfig, dict]:
    config = QwenConfig.parse(read_json(file_path(path, "config.json")))
    shapes = config.shapes()
    shards = _shards(path, config, shapes)
    files = ["config.json", "tokenizer.json", *sorted(shards)]
    if _SINGLE not in shards:
        files.append(_INDEX)
    for filename, names in shards.items():
        _validate_shard(file_path(path, filename), names, shapes)
    return config, {
        "version": 1,
        "format": "hf-safetensors",
        "files": {name: sha256_file(file_path(path, name)) for name in files},
    }


def _pack_tensor(path: Path, key: str, shape: tuple[int, ...]) -> PackedWeight | Tensor:
    # Closing each mapping immediately also keeps resident file pages bounded on multi-GB shards.
    with safe_open(path, framework="pt", device="cpu") as shard:
        weight = shard.get_tensor(key)
        if tuple(weight.shape) != shape or weight.dtype not in (
            torch.float16,
            torch.bfloat16,
            torch.float32,
        ):
            raise ValueError(f"Qwen tensor changed while loading {key}")
        if weight.ndim == 2:
            return PackedWeight(weight)
        if not torch.isfinite(weight).all():
            raise ValueError(f"non-finite Qwen tensor {key}")
        return weight.to(dtype=torch.float32, copy=True)


def load_qwen(
    path: Path,
    config: QwenConfig,
    metadata: dict,
    lora: LoRAConfig | None,
    progress: Callable[[dict], None],
) -> QwenDecoder:
    shapes = config.shapes()
    shards = _shards(path, config, shapes)
    files = metadata["files"]
    expected_files = {"config.json", "tokenizer.json", *shards}
    if _SINGLE not in shards:
        expected_files.add(_INDEX)
    if (
        files.keys() != expected_files
        or QwenConfig.parse(read_json(file_path(path, "config.json"))) != config
    ):
        raise ValueError("Qwen metadata changed before loading")
    for filename in expected_files - shards.keys():
        if files[filename] != sha256_file(file_path(path, filename)):
            raise ValueError(f"Qwen artifact changed before loading {filename}")
    weights = {}
    for filename, names in shards.items():
        source = file_path(path, filename)
        _validate_shard(source, names, shapes)
        with safe_open(source, framework="pt", device="cpu") as shard:
            ordered = shard.offset_keys()
        for key in ordered:
            if key not in shapes:
                continue
            weights[key] = _pack_tensor(source, key, shapes[key])
            if len(weights) == 1 or len(weights) % 16 == 0 or len(weights) == len(shapes):
                progress(
                    {"phase": "quantize", "tensors": len(weights), "total_tensors": len(shapes)}
                )
        if files[filename] != sha256_file(file_path(path, filename)):
            raise ValueError(f"Qwen artifact changed during loading {filename}")
    return QwenDecoder(config, weights, lora)


class _Projection(nn.Module):
    def __init__(self, weights: dict, name: str, lora: LoRAConfig | None = None) -> None:
        super().__init__()
        self.base = weights.pop(name + ".weight")
        self.register_buffer("bias", weights.pop(name + ".bias", None), persistent=False)
        self.lora = lora
        if lora is not None:
            self.lora_a = nn.Parameter(torch.empty(lora.rank, self.base.in_features))
            self.lora_b = nn.Parameter(torch.zeros(self.base.out_features, lora.rank))
            nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, inputs: Tensor) -> Tensor:
        output = self.base.linear(inputs)
        if self.bias is not None:
            output = output + self.bias
        if self.lora is not None:
            output = output + F.linear(F.linear(inputs, self.lora_a), self.lora_b) * self.lora.scale
        return output


def _rotary(x: Tensor, cosine: Tensor, sine: Tensor) -> Tensor:
    dim = cosine.size(-1)
    first, second = x[..., :dim].chunk(2, dim=-1)
    rotated = x[..., :dim] * cosine + torch.cat((-second, first), dim=-1) * sine
    return rotated if dim == x.size(-1) else torch.cat((rotated, x[..., dim:]), -1)


def _norm_weight(config: QwenConfig, weights: dict, name: str) -> Tensor:
    # Qwen3.5 stores decoder and Q/K RMS scales as offsets from one.
    value = weights.pop(name)
    return value + 1 if isinstance(config, Qwen35Config) else value


class _Block(nn.Module):
    def __init__(
        self, config: QwenConfig, weights: dict, index: int, lora: LoRAConfig | None
    ) -> None:
        super().__init__()
        self.config = config
        prefix = f"{config.prefix}layers.{index}."
        self.linear_attn = None
        if config.is_linear(index):
            self.linear_attn = GatedDeltaNet(
                config, weights, prefix + "linear_attn.", lora, _Projection
            )
        else:
            attn = prefix + "self_attn."
            self.q_proj = _Projection(weights, attn + "q_proj", lora)
            self.k_proj = _Projection(weights, attn + "k_proj")
            self.v_proj = _Projection(weights, attn + "v_proj", lora)
            self.o_proj = _Projection(weights, attn + "o_proj")
            for name in ("q_norm", "k_norm"):
                weight = (
                    None
                    if config.model_type == "qwen2"
                    else _norm_weight(config, weights, attn + name + ".weight")
                )
                self.register_buffer(name, weight, persistent=False)
        self.gate = weights.pop(prefix + "mlp.gate_proj.weight")
        self.up = weights.pop(prefix + "mlp.up_proj.weight")
        self.down = weights.pop(prefix + "mlp.down_proj.weight")
        self.register_buffer(
            "input_norm",
            _norm_weight(config, weights, prefix + "input_layernorm.weight"),
            persistent=False,
        )
        self.register_buffer(
            "post_norm",
            _norm_weight(config, weights, prefix + "post_attention_layernorm.weight"),
            persistent=False,
        )

    def _attention(self, norm: Tensor, cosine: Tensor, sine: Tensor) -> Tensor:
        batch, length, _ = norm.shape
        dim, eps = self.config.head_dim, self.config.rms_norm_eps
        query = self.q_proj(norm)
        gate = None
        if isinstance(self.config, Qwen35Config):
            query, gate = query.view(batch, length, self.config.n_heads, 2 * dim).chunk(2, dim=-1)
        query = query.view(batch, length, self.config.n_heads, dim).transpose(1, 2)
        key = self.k_proj(norm).view(batch, length, self.config.n_kv_heads, dim).transpose(1, 2)
        value = self.v_proj(norm).view(batch, length, self.config.n_kv_heads, dim).transpose(1, 2)
        if self.q_norm is not None:
            query = F.rms_norm(query, (dim,), self.q_norm, eps)
            key = F.rms_norm(key, (dim,), self.k_norm, eps)
        query = _rotary(query, cosine, sine)
        key = _rotary(key, cosine, sine)
        repeats = self.config.n_heads // self.config.n_kv_heads
        if repeats > 1:
            key = key.repeat_interleave(repeats, dim=1)
            value = value.repeat_interleave(repeats, dim=1)
        attended = F.scaled_dot_product_attention(query, key, value, is_causal=True)
        output = attended.transpose(1, 2)
        if gate is not None:
            output = output * torch.sigmoid(gate)
        return self.o_proj(output.flatten(2))

    def forward(self, hidden: Tensor, cosine: Tensor, sine: Tensor) -> Tensor:
        width, eps = self.config.d_model, self.config.rms_norm_eps
        norm = F.rms_norm(hidden, (width,), self.input_norm, eps)
        if self.linear_attn is not None:
            hidden = hidden + self.linear_attn(norm)
        else:
            hidden = hidden + self._attention(norm, cosine, sine)
        norm = F.rms_norm(hidden, (width,), self.post_norm, eps)
        return hidden + self.down.linear(F.silu(self.gate.linear(norm)) * self.up.linear(norm))


class QwenDecoder(nn.Module):
    """The checkpoint state contains only low-rank adapters. Frozen weights are rebuilt from source."""

    def __init__(self, config: QwenConfig, weights: dict, lora: LoRAConfig | None) -> None:
        super().__init__()
        self.config = config
        self.activation_checkpointing = False
        self.tokens = weights.pop(config.prefix + "embed_tokens.weight")
        self.lm_head = self.tokens if config.tie_word_embeddings else weights.pop("lm_head.weight")
        self.register_buffer(
            "norm", _norm_weight(config, weights, config.prefix + "norm.weight"), persistent=False
        )
        self.blocks = nn.ModuleList(
            _Block(config, weights, i, lora) for i in range(config.n_layers)
        )
        if weights:
            raise ValueError("unexpected Qwen tensors")
        self.packed_bytes = sum(buffer.nbytes for buffer in self.buffers())

    def forward(self, input_ids: Tensor, *, last_only: bool = False) -> Tensor:
        if input_ids.ndim != 2 or not 1 <= input_ids.shape[1] <= self.config.block_size:
            raise ValueError(
                "input_ids must have shape [batch, positions] within the model context"
            )
        hidden = self.tokens.embedding(input_ids)
        dim = (
            self.config.rotary_dim
            if isinstance(self.config, Qwen35Config)
            else self.config.head_dim
        )
        inverse = 1.0 / (self.config.rope_theta ** (torch.arange(0, dim, 2).float() / dim))
        angles = torch.outer(torch.arange(input_ids.size(1)).float(), inverse).repeat(1, 2)
        cosine, sine = angles.cos(), angles.sin()
        for block in self.blocks:
            if self.activation_checkpointing and self.training:
                hidden = checkpoint(block, hidden, cosine, sine, use_reentrant=False)
            else:
                hidden = block(hidden, cosine, sine)
        if last_only:
            hidden = hidden[:, -1:]
        hidden = F.rms_norm(hidden, (self.config.d_model,), self.norm, self.config.rms_norm_eps)
        return self.lm_head.linear(hidden)
