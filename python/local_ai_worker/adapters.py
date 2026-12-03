"""Trainable low-rank attention deltas, portable adapter artifacts, and merge."""

import math
import shutil
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import Tensor, nn
from torch.nn import functional as F

from .config import fields, integer, number
from .model import Decoder, load_model, save_model, verify_model
from .paths import atomic_directory, file_path, read_json, sha256_file, workspace_path, write_json

_TARGETS = ("qkv", "attention_output")
_WEIGHTS = "adapter.safetensors"


@dataclass(frozen=True)
class LoRAConfig:
    rank: int
    alpha: float

    @classmethod
    def parse(cls, spec: dict, width: int) -> "LoRAConfig":
        return cls(
            rank=integer(spec, "lora_rank", 1, width, 4),
            alpha=number(spec, "lora_alpha", 1e-6, 1e6, 8.0),
        )

    @property
    def scale(self) -> float:
        return self.alpha / self.rank


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, config: LoRAConfig) -> None:
        super().__init__()
        self.base = base
        self.scale = config.scale
        self.lora_a = nn.Parameter(base.weight.new_empty((config.rank, base.in_features)))
        self.lora_b = nn.Parameter(base.weight.new_zeros((base.out_features, config.rank)))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, inputs: Tensor) -> Tensor:
        return self.base(inputs) + F.linear(F.linear(inputs, self.lora_a), self.lora_b) * self.scale


def add_adapters(model: Decoder, config: LoRAConfig) -> None:
    model.requires_grad_(False)
    for block in model.blocks:
        for target in _TARGETS:
            setattr(block, target, LoRALinear(getattr(block, target), config))


def adapter_tensors(model: Decoder) -> dict[str, Tensor]:
    return {
        name: parameter.detach()
        for name, parameter in model.named_parameters()
        if name.split(".")[-1] in {"lora_a", "lora_b"}
    }


def save_adapter(
    model: Decoder,
    path: Path,
    config: LoRAConfig,
    base: dict,
    tokenizer: Path,
) -> None:
    save_file(adapter_tensors(model), path / _WEIGHTS, metadata={"format": "pt"})
    shutil.copyfile(tokenizer, path / "tokenizer.json")
    write_json(
        path / "adapter.json",
        {
            "version": 1,
            **asdict(config),
            "targets": list(_TARGETS),
            "base_files": base["files"],
            "files": {name: sha256_file(path / name) for name in (_WEIGHTS, "tokenizer.json")},
        },
    )


def read_adapter(path: Path, model: Decoder, base: dict) -> tuple[LoRAConfig, dict[str, Tensor]]:
    metadata = fields(
        read_json(file_path(path, "adapter.json")),
        {"version", "rank", "alpha", "targets", "base_files", "files"},
    )
    integer(metadata, "version", 1, 1)
    if metadata.get("base_files") != base["files"]:
        raise ValueError("adapter was trained on a different base model")
    if metadata.get("targets") != list(_TARGETS):
        raise ValueError("adapter target layers are incompatible")
    if "rank" not in metadata or "alpha" not in metadata:
        raise ValueError("adapter is missing rank or alpha")
    config = LoRAConfig.parse(
        {"lora_rank": metadata["rank"], "lora_alpha": metadata["alpha"]}, model.config.d_model
    )
    filenames = metadata.get("files")
    if not isinstance(filenames, dict) or filenames.keys() != {_WEIGHTS, "tokenizer.json"}:
        raise ValueError("invalid adapter file index")
    for name, digest in filenames.items():
        if sha256_file(file_path(path, name)) != digest:
            raise ValueError(f"adapter integrity check failed: {name}")
    if (
        "tokenizer.json" in base["files"]
        and base["files"]["tokenizer.json"] != filenames["tokenizer.json"]
    ):
        raise ValueError("base model and adapter tokenizer fingerprints differ")
    tensors = load_file(file_path(path, _WEIGHTS), device="cpu")
    expected_count = model.config.n_layers * len(_TARGETS) * 2
    if len(tensors) != expected_count:
        raise ValueError("incorrect number of adapter tensors")
    for index, block in enumerate(model.blocks):
        for target in _TARGETS:
            layer = getattr(block, target)
            base_linear = layer.base if isinstance(layer, LoRALinear) else layer
            prefix = f"blocks.{index}.{target}"
            required = {
                f"{prefix}.lora_a": (config.rank, base_linear.in_features),
                f"{prefix}.lora_b": (base_linear.out_features, config.rank),
            }
            for name, shape in required.items():
                tensor = tensors.get(name)
                if (
                    tensor is None
                    or tensor.shape != shape
                    or tensor.dtype != base_linear.weight.dtype
                    or not bool(torch.isfinite(tensor).all())
                ):
                    raise ValueError(f"invalid adapter tensor: {name}")
    return config, tensors


def merge_adapter(workspace: Path, spec: dict, progress: Callable[[dict], None]) -> dict:
    fields(spec, {"model", "adapter", "output"})
    base_path = workspace_path(workspace, spec.get("model"))
    adapter_path = workspace_path(workspace, spec.get("adapter"))
    output = workspace_path(workspace, spec.get("output"), must_exist=False)
    _, base = verify_model(base_path)
    model = load_model(base_path)
    config, tensors = read_adapter(adapter_path, model, base)
    with torch.no_grad():
        for index, block in enumerate(model.blocks):
            for target in _TARGETS:
                weight = getattr(block, target).weight
                prefix = f"blocks.{index}.{target}"
                weight.addmm_(
                    tensors[f"{prefix}.lora_b"], tensors[f"{prefix}.lora_a"], alpha=config.scale
                )
                if not bool(torch.isfinite(weight).all()):
                    raise ValueError(f"adapter merge overflowed {prefix}")
    with atomic_directory(output) as staged:
        save_model(model, staged, tokenizer=file_path(adapter_path, "tokenizer.json"))
    return {
        "model": output.relative_to(workspace).as_posix(),
        "parameters": model.config.parameter_count(),
        "config": asdict(model.config),
    }
