"""Supported dense Qwen text architectures and their exact on-disk tensor shapes."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .config import boolean, integer, number
from .int4 import packed_bytes


@dataclass(frozen=True)
class QwenConfig:
    model_type: str
    d_model: int
    d_ff: int
    n_heads: int
    n_kv_heads: int
    n_layers: int
    head_dim: int
    vocab_size: int
    block_size: int
    bos_token_id: int | None
    eos_token_id: int
    tie_word_embeddings: bool
    rope_theta: float
    rms_norm_eps: float

    @classmethod
    def parse(cls, raw: object) -> QwenConfig:
        if not isinstance(raw, dict) or raw.get("model_type") not in (
            "qwen2",
            "qwen3",
            "qwen3_5",
            "qwen3_5_text",
        ):
            raise ValueError("expected a dense Qwen2, Qwen3 or Qwen3.5 pretrained model")
        kind = raw["model_type"]
        hybrid = kind in ("qwen3_5", "qwen3_5_text")
        if kind == "qwen3_5":
            expected = ["Qwen3_5ForConditionalGeneration"]
            if (
                raw.get("architectures", expected) != expected
                or raw.get("quantization_config") is not None
            ):
                raise ValueError("expected an unquantized Qwen3.5 checkpoint")
            outer = raw
            raw = outer.get("text_config")
            if not isinstance(raw, dict) or raw.get("model_type") != "qwen3_5_text":
                raise ValueError("expected a Qwen3.5 text configuration")
            tied = boolean(raw, "tie_word_embeddings")
            if boolean(outer, "tie_word_embeddings", tied) != tied:
                raise ValueError("inconsistent Qwen3.5 embedding configuration")
        arch = ["Qwen3_5ForCausalLM"] if hybrid else [f"Qwen{kind[-1]}ForCausalLM"]
        if raw.get("architectures", arch) != arch or raw.get("quantization_config") is not None:
            raise ValueError("expected unquantized Qwen causal language model weights")
        width = integer(raw, "hidden_size", 2, 32768)
        heads = integer(raw, "num_attention_heads", 1, 1024)
        kv = integer(raw, "num_key_value_heads", 1, heads, heads)
        layers = integer(raw, "num_hidden_layers", 1, 1024)
        vocab = integer(raw, "vocab_size", 4, 1048576)
        if "head_dim" not in raw and width % heads:
            raise ValueError(
                "hidden_size must be divisible by num_attention_heads without head_dim"
            )
        head_dim = integer(raw, "head_dim", 2, 4096, width // heads)
        if heads % kv or head_dim % 2:
            raise ValueError("Qwen requires grouped attention and an even head_dim")
        if (
            raw.get("hidden_act", "silu") != "silu"
            or boolean(raw, "attention_bias", kind == "qwen2") != (kind == "qwen2")
            or boolean(raw, "use_sliding_window")
            or boolean(raw, "use_mrope")
            or raw.get("rope_scaling") is not None
            or number(raw, "attention_dropout", 0, 1, 0) != 0
        ):
            raise ValueError("unsupported Qwen attention, activation or rotary configuration")
        if hybrid:
            extra = _hybrid_config(raw, layers, head_dim)
            rope = raw["rope_parameters"]
        else:
            if (
                raw.get("layer_types", ["full_attention"] * layers) != ["full_attention"] * layers
                or raw.get("rope_parameters") is not None
            ):
                raise ValueError("unsupported Qwen attention or rotary configuration")
            extra = {}
            rope = raw
        config_class = Qwen35Config if hybrid else QwenConfig
        return config_class(
            model_type=kind,
            d_model=width,
            d_ff=integer(raw, "intermediate_size", 2, 131072),
            n_heads=heads,
            n_kv_heads=kv,
            n_layers=layers,
            head_dim=head_dim,
            vocab_size=vocab,
            block_size=integer(raw, "max_position_embeddings", 1, 1048576),
            bos_token_id=(
                integer(raw, "bos_token_id", 0, vocab - 1)
                if raw.get("bos_token_id") is not None
                else None
            ),
            eos_token_id=integer(raw, "eos_token_id", 0, vocab - 1),
            tie_word_embeddings=boolean(raw, "tie_word_embeddings"),
            rope_theta=number(rope, "rope_theta", 1, 1e12, 10000),
            rms_norm_eps=number(raw, "rms_norm_eps", 1e-12, 1, 1e-6),
            **extra,
        )

    @property
    def prefix(self) -> str:
        return "model.language_model." if self.model_type == "qwen3_5" else "model."

    @property
    def adapter_targets(self) -> list[str]:
        return ["q_proj", "v_proj"]

    def is_linear(self, index: int) -> bool:
        return False

    def shapes(self) -> dict[str, tuple[int, ...]]:
        width, ff = self.d_model, self.d_ff
        query, kv = self.n_heads * self.head_dim, self.n_kv_heads * self.head_dim
        shapes = {
            self.prefix + "embed_tokens.weight": (self.vocab_size, width),
            self.prefix + "norm.weight": (width,),
        }
        if not self.tie_word_embeddings:
            shapes["lm_head.weight"] = (self.vocab_size, width)
        block = {
            "input_layernorm.weight": (width,),
            "post_attention_layernorm.weight": (width,),
            "mlp.gate_proj.weight": (ff, width),
            "mlp.up_proj.weight": (ff, width),
            "mlp.down_proj.weight": (width, ff),
        }
        attention = {
            "self_attn.q_proj.weight": (
                query * (2 if isinstance(self, Qwen35Config) else 1),
                width,
            ),
            "self_attn.k_proj.weight": (kv, width),
            "self_attn.v_proj.weight": (kv, width),
            "self_attn.o_proj.weight": (width, query),
        }
        if self.model_type != "qwen2":
            attention["self_attn.q_norm.weight"] = attention["self_attn.k_norm.weight"] = (
                self.head_dim,
            )
        else:
            attention["self_attn.q_proj.bias"] = (query,)
            attention["self_attn.k_proj.bias"] = attention["self_attn.v_proj.bias"] = (kv,)
        for i in range(self.n_layers):
            mixer = (
                self.linear_shapes()
                if isinstance(self, Qwen35Config) and self.is_linear(i)
                else attention
            )
            shapes.update(
                {
                    f"{self.prefix}layers.{i}.{name}": shape
                    for name, shape in (block | mixer).items()
                }
            )
        return shapes

    def parameter_count(self) -> int:
        return sum(math.prod(shape) for shape in self.shapes().values())

    def packed_bytes(self) -> int:
        return sum(
            packed_bytes(*shape) if len(shape) == 2 else 4 * math.prod(shape)
            for shape in self.shapes().values()
        )


@dataclass(frozen=True)
class Qwen35Config(QwenConfig):
    # Separate fields keep serialized Qwen2/3 run metadata unchanged on resume.
    layer_types: list[str]
    rotary_dim: int
    linear_conv_kernel_dim: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_num_key_heads: int
    linear_num_value_heads: int

    def is_linear(self, index: int) -> bool:
        return self.layer_types[index] == "linear_attention"

    @property
    def adapter_targets(self) -> list[str]:
        targets = super().adapter_targets if "full_attention" in self.layer_types else []
        if "linear_attention" in self.layer_types:
            targets.extend(["in_proj_qkv", "out_proj"])
        return targets

    def linear_shapes(self) -> dict[str, tuple[int, ...]]:
        keys = self.linear_num_key_heads * self.linear_key_head_dim
        heads = self.linear_num_value_heads
        values = heads * self.linear_value_head_dim
        channels = 2 * keys + values
        return {
            "linear_attn.in_proj_qkv.weight": (channels, self.d_model),
            "linear_attn.in_proj_z.weight": (values, self.d_model),
            "linear_attn.in_proj_a.weight": (heads, self.d_model),
            "linear_attn.in_proj_b.weight": (heads, self.d_model),
            "linear_attn.conv1d.weight": (channels, 1, self.linear_conv_kernel_dim),
            "linear_attn.dt_bias": (heads,),
            "linear_attn.A_log": (heads,),
            "linear_attn.norm.weight": (self.linear_value_head_dim,),
            "linear_attn.out_proj.weight": (self.d_model, values),
        }


def _hybrid_config(raw: dict, layers: int, head_dim: int) -> dict:
    layout = raw.get("layer_types")
    if (
        not isinstance(layout, list)
        or len(layout) != layers
        or any(name not in ("linear_attention", "full_attention") for name in layout)
        or not boolean(raw, "attn_output_gate", True)
        or raw.get("mlp_only_layers", []) != []
        or raw.get("num_experts") is not None
    ):
        raise ValueError("unsupported Qwen3.5 layer configuration")
    # All three MRoPE coordinates are identical for a text-only sequence.
    rope = raw.get("rope_parameters")
    if not isinstance(rope, dict) or rope.get("rope_type") != "default" or "rope_theta" not in rope:
        raise ValueError("unsupported Qwen3.5 rotary configuration")
    default = number(raw, "partial_rotary_factor", 0, 1, 0.25)
    factor = number(rope, "partial_rotary_factor", 0, 1, default)
    if "partial_rotary_factor" in raw and factor != default:
        raise ValueError("inconsistent Qwen3.5 rotary factors")
    dim = head_dim * factor
    if dim < 2 or dim % 2:
        raise ValueError("Qwen3.5 requires a positive even rotary width")
    keys = integer(raw, "linear_num_key_heads", 1, 1024)
    values = integer(raw, "linear_num_value_heads", 1, 1024)
    if values % keys:
        raise ValueError("Qwen3.5 linear value heads must be a multiple of key heads")
    return {
        "layer_types": layout.copy(),
        "rotary_dim": int(dim),
        "linear_num_key_heads": keys,
        "linear_num_value_heads": values,
        "linear_key_head_dim": integer(raw, "linear_key_head_dim", 1, 4096),
        "linear_value_head_dim": integer(raw, "linear_value_head_dim", 1, 4096),
        "linear_conv_kernel_dim": integer(raw, "linear_conv_kernel_dim", 1, 64),
    }
