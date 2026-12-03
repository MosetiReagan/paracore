"""CPU decoder-only Transformer and its versioned Safetensors artifact."""

import shutil
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .config import fields, integer, number
from .paths import (
    atomic_directory,
    file_path,
    read_json,
    sha256_file,
    workspace_path,
    write_json,
)

_WEIGHTS = "model.safetensors"
_CONFIG = "config.json"
_METADATA = "artifact.json"


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    block_size: int
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 512
    dropout: float = 0.0

    @classmethod
    def parse(cls, raw: object) -> "ModelConfig":
        spec = fields(raw, cls.__dataclass_fields__.keys())
        config = cls(
            vocab_size=integer(spec, "vocab_size", 4, 1_048_576),
            block_size=integer(spec, "block_size", 1, 32_768),
            d_model=integer(spec, "d_model", 4, 32_768, 128),
            n_heads=integer(spec, "n_heads", 1, 1024, 4),
            n_layers=integer(spec, "n_layers", 1, 1024, 2),
            d_ff=integer(spec, "d_ff", 4, 131_072, 512),
            dropout=number(spec, "dropout", 0.0, 0.95, 0.0),
        )
        if config.d_model % config.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        return config

    def parameter_count(self) -> int:
        width = self.d_model
        block = 4 * width**2 + 2 * width * self.d_ff + 9 * width + self.d_ff
        return (2 * self.vocab_size + self.block_size + 2) * width + self.n_layers * block


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        width = config.d_model
        self.n_heads = config.n_heads
        self.dropout = config.dropout
        self.attention_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, width * 3)
        self.attention_output = nn.Linear(width, width)
        self.ffn_norm = nn.LayerNorm(width)
        self.ffn_in = nn.Linear(width, config.d_ff)
        self.ffn_out = nn.Linear(config.d_ff, width)

    def forward(self, hidden: Tensor) -> Tensor:
        batch, positions, width = hidden.shape
        head_size = width // self.n_heads
        query, key, value = self.qkv(self.attention_norm(hidden)).split(width, dim=-1)
        query = query.reshape(batch, positions, self.n_heads, head_size).transpose(1, 2)
        key = key.reshape(batch, positions, self.n_heads, head_size).transpose(1, 2)
        value = value.reshape(batch, positions, self.n_heads, head_size).transpose(1, 2)
        attention = F.scaled_dot_product_attention(
            query,
            key,
            value,
            is_causal=True,
            dropout_p=self.dropout if self.training else 0.0,
        )
        attention = self.attention_output(
            attention.transpose(1, 2).reshape(batch, positions, width)
        )
        hidden = hidden + F.dropout(attention, self.dropout, self.training)
        ffn = self.ffn_out(F.gelu(self.ffn_in(self.ffn_norm(hidden)), approximate="tanh"))
        return hidden + F.dropout(ffn, self.dropout, self.training)


class Decoder(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.activation_checkpointing = False
        self.tokens = nn.Embedding(config.vocab_size, config.d_model)
        self.positions = nn.Embedding(config.block_size, config.d_model)
        self.blocks = nn.ModuleList(TransformerBlock(config) for _ in range(config.n_layers))
        self.norm = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.apply(self._initialize)

    @staticmethod
    def _initialize(layer: nn.Module) -> None:
        if isinstance(layer, (nn.Embedding, nn.Linear)):
            nn.init.normal_(layer.weight, mean=0.0, std=0.02)
        if isinstance(layer, nn.Linear) and layer.bias is not None:
            nn.init.zeros_(layer.bias)

    def forward(self, input_ids: Tensor) -> Tensor:
        if input_ids.ndim != 2 or not 1 <= input_ids.shape[1] <= self.config.block_size:
            raise ValueError(
                "input_ids must have shape [batch, positions] within the model context"
            )
        positions = torch.arange(input_ids.shape[1], device=input_ids.device)
        hidden = F.dropout(
            self.tokens(input_ids) + self.positions(positions),
            self.config.dropout,
            self.training,
        )
        for block in self.blocks:
            if self.activation_checkpointing and self.training:
                hidden = checkpoint(block, hidden, use_reentrant=False)
            else:
                hidden = block(hidden)
        return self.lm_head(self.norm(hidden))


def save_model(model: Decoder, path: Path, *, tokenizer: Path | None = None) -> None:
    write_json(path / _CONFIG, asdict(model.config))
    save_file(model.state_dict(), path / _WEIGHTS, metadata={"format": "pt"})
    filenames = [_CONFIG, _WEIGHTS]
    if tokenizer is not None:
        shutil.copyfile(tokenizer, path / "tokenizer.json")
        filenames.append("tokenizer.json")
    write_json(
        path / _METADATA,
        {"version": 1, "files": {name: sha256_file(path / name) for name in filenames}},
    )


def verify_model(path: Path) -> tuple[ModelConfig, dict]:
    metadata = read_json(file_path(path, _METADATA))
    if (
        not isinstance(metadata, dict)
        or type(metadata.get("version")) is not int
        or (metadata["version"] != 1)
    ):
        raise ValueError("invalid model artifact version")
    filenames = metadata.get("files")
    if not isinstance(filenames, dict) or filenames.keys() not in (
        {_CONFIG, _WEIGHTS},
        {_CONFIG, _WEIGHTS, "tokenizer.json"},
    ):
        raise ValueError("invalid model artifact file index")
    for name, expected in filenames.items():
        if sha256_file(file_path(path, name)) != expected:
            raise ValueError(f"model artifact integrity check failed: {name}")
    return ModelConfig.parse(read_json(file_path(path, _CONFIG))), metadata


def load_model(path: Path) -> Decoder:
    return load_model_with_manifest(path)[0]


def load_model_with_manifest(path: Path) -> tuple[Decoder, dict]:
    config, manifest = verify_model(path)
    admit_model(config)
    model = Decoder(config)
    model.load_state_dict(load_file(file_path(path, _WEIGHTS), device="cpu"), strict=True)
    return model, manifest


def admit_model(config: ModelConfig, *, multiplier: int = 3, extra_bytes: int = 0) -> None:
    """Reject an allocation whose conservative estimate exceeds host availability."""
    from .resources import available_memory

    needed = config.parameter_count() * 4 * multiplier + extra_bytes
    if (available := available_memory()) is not None and needed > available:
        raise ValueError(
            f"estimated model allocation ({needed} bytes) exceeds available RAM ({available} bytes)"
        )


def create_model(workspace: Path, spec: dict, progress: Callable[[dict], None]) -> dict:
    fields(spec, {"config", "output", "seed"})
    config = ModelConfig.parse(spec.get("config"))
    output = workspace_path(workspace, spec.get("output"), must_exist=False)
    seed = integer(spec, "seed", 0, 2**63 - 1, 0)
    admit_model(config)
    torch.manual_seed(seed)
    with atomic_directory(output) as staged:
        model = Decoder(config)
        save_model(model, staged)
    return {
        "model": output.relative_to(workspace).as_posix(),
        "parameters": config.parameter_count(),
        "config": asdict(config),
    }
