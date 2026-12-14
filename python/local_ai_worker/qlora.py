"""Admission, identity and adapter artifacts for local packed Qwen models."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer

from .adapters import LoRAConfig
from .batches import PackedDataset
from .config import fields, integer
from .data import read_pretrained_tokenizer
from .gated_delta import CHUNK_SIZE
from .int4 import GROUP_SIZE
from .paths import atomic_directory, file_path, read_json, sha256_file, write_json
from .qwen import QwenConfig, QwenDecoder, inspect_qwen, load_qwen
from .qwen_config import Qwen35Config
from .resources import available_memory

WEIGHTS = "adapter.safetensors"
MANIFEST = "qlora.json"
QUANTIZATION = {
    "version": 1,
    "format": "int4-symmetric",
    "group_size": GROUP_SIZE,
    "scale_dtype": "float32",
    "compute_dtype": "float32",
}


def is_pretrained(path: Path) -> bool:
    # Never bypass the verifier for a managed native artifact, even if damaged.
    for marker in ("artifact.json", "quantization.json"):
        if (path / marker).exists() or (path / marker).is_symlink():
            return False
    return (path / "config.json").exists() or (path / "config.json").is_symlink()


def inspect_base(
    path: Path, dataset: PackedDataset | None, progress: Callable[[dict], None]
) -> tuple[QwenConfig, dict, Tokenizer]:
    if not is_pretrained(path):
        raise ValueError("QLoRA requires a local pretrained Qwen Safetensors directory")
    progress({"phase": "inspect_pretrained"})
    tokenizer, identity = read_pretrained_tokenizer(path)
    if dataset is not None and (
        dataset.manifest.get("pretrained") != identity
        or dataset.manifest["tokenizer_identity"]["vocab_size"] != tokenizer.get_vocab_size()
        or sha256_file(dataset.tokenizer) != identity["tokenizer_sha256"]
    ):
        raise ValueError("prepare the dataset with the same pretrained model and tokenizer")
    config, metadata = inspect_qwen(path)
    if (
        metadata["files"]["config.json"] != identity["config_sha256"]
        or metadata["files"]["tokenizer.json"] != identity["tokenizer_sha256"]
    ):
        raise ValueError("pretrained model config or tokenizer changed during inspection")
    if dataset is not None and (
        dataset.block_size > config.block_size or dataset.vocab_size != config.vocab_size
    ):
        raise ValueError("pretrained model vocabulary or context does not match dataset")
    return config, metadata, tokenizer


def estimate_bytes(
    config: QwenConfig,
    lora: LoRAConfig | None,
    batch: int,
    length: int,
    *,
    training: bool = False,
    checkpoint: bool = False,
    last_only: bool = False,
) -> int:
    """Per-process estimate. The full frozen base is replicated on every DDP rank."""
    width = config.d_model
    query = config.n_heads * config.head_dim
    adapter = 0
    if lora:
        suffixes = tuple(f".{name}.weight" for name in config.adapter_targets)
        adapter = lora.rank * sum(
            sum(shape) for name, shape in config.shapes().items() if name.endswith(suffixes)
        )
    tokens = batch * length
    # FP32 logits, cross-entropy and gradients, plus intermediates for RMSNorm,
    # grouped attention and gated MLP. Recompute retains one input per block.
    logits = (batch if last_only else tokens) * config.vocab_size * 20
    common = 4 * tokens * (10 * width + 6 * config.d_ff)
    gated = isinstance(config, Qwen35Config)
    full = common + 4 * tokens * ((16 if gated else 12) * query + 4 * config.n_heads * length)
    linear = linear_layers = 0
    if gated:
        linear_layers = config.layer_types.count("linear_attention")
        keys, values = config.linear_key_head_dim, config.linear_value_head_dim
        chunks = (length + CHUNK_SIZE - 1) // CHUNK_SIZE
        # Chunk-local triangular solves and cross-chunk recurrent states.
        linear = common + 4 * batch * config.linear_num_value_heads * (
            length * (12 * keys + 12 * values + 9 * min(length, CHUNK_SIZE))
            + chunks * 3 * keys * values
        )
    full_layers = config.n_layers - linear_layers
    scratch = max(full if full_layers else 0, linear if linear_layers else 0)
    retained = 0
    if training:
        retained = (
            4 * tokens * width * config.n_layers
            if checkpoint
            else full_layers * full + linear_layers * linear
        )
    # Reserve working space for allocator overhead, tokenizer, conversion tiles
    # and PyTorch's lazy optimizer imports. Source tensors are memory mapped.
    return (
        config.packed_bytes()
        + (768 << 20)
        + logits
        + scratch
        + retained
        + adapter * (40 if training else 12)
    )


def _metadata(base: dict, lora: LoRAConfig, config: QwenConfig) -> dict:
    return {
        "version": 1,
        "quantization": QUANTIZATION,
        "targets": config.adapter_targets,
        **asdict(lora),
        "base_files": base["files"],
    }


@dataclass(frozen=True)
class Adapter:
    path: Path
    lora: LoRAConfig
    files: dict[str, str]

    @classmethod
    def inspect(cls, path: Path, config: QwenConfig, base: dict) -> Adapter:
        manifest = file_path(path, MANIFEST)
        digest = sha256_file(manifest)
        raw = fields(
            read_json(manifest),
            {"version", "quantization", "targets", "rank", "alpha", "base_files", "files"},
        )
        integer(raw, "version", 1, 1)
        lora = LoRAConfig.parse(
            {"lora_rank": raw.get("rank"), "lora_alpha": raw.get("alpha")}, config.d_model
        )
        files = raw.pop("files", None)
        if raw != _metadata(base, lora, config):
            raise ValueError("QLoRA adapter is incompatible with this base model or quantization")
        if not isinstance(files, dict) or files.keys() != {WEIGHTS}:
            raise ValueError("invalid QLoRA adapter file index")
        artifact = cls(path, lora, {MANIFEST: digest, **files})
        artifact.verify()
        return artifact

    def verify(self) -> None:
        for name, digest in self.files.items():
            if sha256_file(file_path(self.path, name)) != digest:
                raise ValueError(f"QLoRA adapter integrity check failed for {name}")

    def read(self, model: QwenDecoder) -> dict[str, torch.Tensor]:
        expected = model.state_dict()
        weights = load_file(file_path(self.path, WEIGHTS), device="cpu")
        if expected.keys() != weights.keys() or any(
            tensor.shape != expected[name].shape
            or tensor.dtype != torch.float32
            or not torch.isfinite(tensor).all()
            for name, tensor in weights.items()
        ):
            raise ValueError("invalid QLoRA adapter tensors")
        self.verify()
        return weights


def publish(path: Path, model: QwenDecoder, base: dict, lora: LoRAConfig) -> None:
    expected = model.state_dict()
    if path.exists():
        artifact = Adapter.inspect(path, model.config, base)
        saved = artifact.read(model)
        if artifact.lora != lora or any(
            not torch.equal(tensor, saved[name]) for name, tensor in expected.items()
        ):
            raise ValueError("published QLoRA adapter does not match the completed checkpoint")
        return
    if not expected or any(
        not name.endswith((".lora_a", ".lora_b")) or not torch.isfinite(tensor).all()
        for name, tensor in expected.items()
    ):
        raise ValueError("invalid trainable QLoRA state")
    with atomic_directory(path) as staged:
        save_file(expected, staged / WEIGHTS, metadata={"format": "pt"})
        write_json(
            staged / MANIFEST,
            {
                **_metadata(base, lora, model.config),
                "files": {WEIGHTS: sha256_file(staged / WEIGHTS)},
            },
        )


def load_for_prediction(
    path: Path,
    config: QwenConfig,
    base: dict,
    adapter_path: Path | None,
    progress: Callable[[dict], None],
    *,
    batch: int,
    length: int,
    last_only: bool = False,
) -> tuple[QwenDecoder, Adapter | None]:
    adapter = Adapter.inspect(adapter_path, config, base) if adapter_path is not None else None
    lora = adapter.lora if adapter else None
    needed = estimate_bytes(config, lora, batch, length, last_only=last_only)
    if (available := available_memory()) is not None and needed > available:
        raise ValueError(
            f"estimated model allocation ({needed} bytes) exceeds available RAM ({available} bytes)"
        )
    model = load_qwen(path, config, base, lora, progress)
    if adapter:
        model.load_state_dict(adapter.read(model), strict=True)
    return model.eval(), adapter
