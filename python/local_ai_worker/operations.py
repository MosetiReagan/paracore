"""Validation, portable model exports and local autoregressive inference."""

import hashlib
import json
import math
import platform
import resource
import shutil
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from torch.nn import functional as F

from . import qlora
from .batches import PackedDataset, open_dataset
from .config import fields, integer, number
from .model import Decoder, ModelConfig, admit_model, load_model_with_manifest, save_model
from .paths import (
    atomic_directory,
    file_path,
    read_json,
    sha256_file,
    workspace_path,
    write_json,
)

_QUANTIZED_FILE = "model.int8.safetensors"
_QUANTIZED_METADATA = "quantization.json"
_TOKENIZER = "tokenizer.json"


def _peak_rss() -> int:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def _verified_tokenizer(model_path: Path, files: dict, dataset_path: Path | None) -> Path | None:
    own = file_path(model_path, _TOKENIZER) if _TOKENIZER in files else None
    dataset = file_path(dataset_path, _TOKENIZER) if dataset_path is not None else None
    if own is not None and dataset is not None and sha256_file(own) != sha256_file(dataset):
        raise ValueError("model and dataset use different tokenizers")
    return own or dataset


def _load_quantized(path: Path) -> tuple[Decoder, dict]:
    manifest = read_json(file_path(path, _QUANTIZED_METADATA))
    manifest = fields(manifest, {"version", "format", "files"})
    integer(manifest, "version", 1, 1)
    if manifest.get("format") != "int8-rowwise":
        raise ValueError("unsupported quantization format")
    files = manifest.get("files")
    required = {_QUANTIZED_FILE, "config.json"}
    if not isinstance(files, dict) or files.keys() not in (required, required | {_TOKENIZER}):
        raise ValueError("invalid quantized model file index")
    for name, digest in files.items():
        if sha256_file(file_path(path, name)) != digest:
            raise ValueError(f"quantized model integrity check failed: {name}")
    config = ModelConfig.parse(read_json(file_path(path, "config.json")))
    admit_model(config)
    model = Decoder(config)
    stored = load_file(file_path(path, _QUANTIZED_FILE), device="cpu")
    weights = {}
    for name, expected in model.state_dict().items():
        weight = stored.pop(name, None)
        if weight is None or weight.shape != expected.shape:
            raise ValueError(f"quantized tensor shape mismatch: {name}")
        if expected.ndim == 2:
            scale = stored.pop(f"{name}.scale", None)
            if (
                weight.dtype != torch.int8
                or scale is None
                or scale.dtype != torch.float32
                or scale.shape != (weight.shape[0], 1)
                or not bool(torch.isfinite(scale).all() and (scale > 0).all())
            ):
                raise ValueError(f"invalid quantized tensor or scale: {name}")
            weight = weight.float().mul_(scale)
        elif weight.dtype != expected.dtype:
            raise ValueError(f"invalid tensor dtype: {name}")
        weights[name] = weight
    if stored:
        raise ValueError("unexpected quantized model tensors")
    model.load_state_dict(weights)
    return model, files


def _open_model(path: Path) -> tuple[Decoder, dict]:
    if (path / _QUANTIZED_METADATA).exists() or (path / _QUANTIZED_METADATA).is_symlink():
        model, files = _load_quantized(path)
    else:
        model, manifest = load_model_with_manifest(path)
        files = manifest["files"]
    return model.eval(), files


def _identity(value: dict) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _score_model(
    workspace: Path,
    relative: str,
    dataset: PackedDataset,
    configuration: dict,
    role: str,
    progress: Callable[[dict], None],
    adapter_path: Path | None = None,
) -> dict:
    model_path = workspace_path(workspace, relative)
    batch_size = configuration["batch_size"]
    maximum = configuration["max_batches"]
    pretrained = qlora.is_pretrained(model_path)
    adapter = None
    if pretrained:
        config, base, _ = qlora.inspect_base(model_path, dataset, progress)
        files = base["files"]
        model, adapter = qlora.load_for_prediction(
            model_path,
            config,
            base,
            adapter_path,
            progress,
            batch=batch_size,
            length=dataset.block_size,
        )
    else:
        if adapter_path is not None or "pretrained" in dataset.manifest:
            raise ValueError("pretrained datasets and QLoRA adapters require a Qwen base model")
        model, files = _open_model(model_path)
        admit_model(
            model.config,
            multiplier=1,
            extra_bytes=batch_size * dataset.block_size * model.config.vocab_size * 12,
        )
    if (
        model.config.vocab_size != dataset.vocab_size
        or model.config.block_size < dataset.block_size
    ):
        raise ValueError(f"{role} model vocabulary or context does not match dataset")
    tokenizer = _verified_tokenizer(model_path, files, dataset.path)
    start = time.perf_counter()
    loss_sum = 0.0
    batches = 0
    tokens = 0
    for batch in dataset.batches("validation", batch_size):
        targets = batch[:, 1:]
        used = int((targets != dataset.pad_token_id).sum())
        if used:
            inputs = batch[:, :-1]
            if pretrained:
                inputs = inputs.masked_fill(inputs == dataset.pad_token_id, 0)
            logits = model(inputs)
            loss_sum += float(
                F.cross_entropy(
                    logits.flatten(0, 1),
                    targets.reshape(-1),
                    ignore_index=dataset.pad_token_id,
                    reduction="sum",
                )
            )
            tokens += used
        batches += 1
        if batches == 1 or batches % 25 == 0:
            progress(
                {
                    "evaluation_role": role,
                    "batches": batches,
                    "tokens": tokens,
                    "loss": loss_sum / max(tokens, 1),
                }
            )
        if maximum is not None and batches >= maximum:
            break
    if not tokens:
        raise ValueError("the validation split contains no non-padding targets")
    elapsed = max(time.perf_counter() - start, 1e-9)
    loss = loss_sum / tokens
    if not math.isfinite(loss) or loss > 700:
        raise ValueError("validation loss is outside the finite perplexity range")
    # An operator may replace artifact files while an evaluation is running.
    # Do not attest the original version if the files changed after loading.
    for name, expected in files.items():
        if sha256_file(file_path(model_path, name)) != expected:
            raise ValueError(f"model artifact changed during evaluation: {name}")
    model_version = {
        "format": "int8-rowwise" if _QUANTIZED_FILE in files else "safetensors",
        "config": asdict(model.config),
        "files": files,
    }
    if pretrained:
        model_version.update(format="qwen-int4", quantization=qlora.QUANTIZATION)
        if adapter:
            adapter.verify()
            model_version["adapter_files"] = adapter.files
    provenance = {
        "version": 1,
        "model": {"path": relative, "id": _identity(model_version), **model_version},
        "dataset": {
            "path": dataset.path.relative_to(workspace).as_posix(),
            "id": dataset.manifest["id"],
            "manifest_sha256": sha256_file(file_path(dataset.path, "manifest.json")),
            "files": dataset.manifest["files"],
        },
        "tokenizer_sha256": sha256_file(tokenizer),
        "configuration": configuration,
        "configuration_id": _identity(configuration),
        "environment": {
            "torch_version": str(torch.__version__),
            "python_version": platform.python_version(),
            "machine": platform.machine(),
            "threads": torch.get_num_threads(),
            "interop_threads": torch.get_num_interop_threads(),
        },
    }
    return {
        "loss": loss,
        "perplexity": math.exp(loss),
        "batches": batches,
        "tokens": tokens,
        "tokens_per_second": tokens / elapsed,
        "elapsed_seconds": elapsed,
        "peak_rss_bytes": _peak_rss(),
        "provenance": provenance,
    }


@torch.inference_mode()
def evaluate(workspace: Path, spec: dict, progress: Callable[[dict], None]) -> dict:
    fields(
        spec,
        {
            "model",
            "adapter",
            "dataset",
            "batch_size",
            "max_batches",
            "baseline",
            "max_loss_increase",
        },
    )
    batch_size = integer(spec, "batch_size", 1, 4096, 1)
    maximum = integer(spec, "max_batches", 1, 10_000_000) if "max_batches" in spec else None
    baseline = spec.get("baseline")
    if "max_loss_increase" in spec and baseline is None:
        raise ValueError("max_loss_increase requires a baseline model")
    threshold = number(spec, "max_loss_increase", 0, 700, 0)
    # Resolve both paths before doing any numerical work. Loading each model in
    # turn avoids retaining two model allocations during comparative evaluation.
    model_path = workspace_path(workspace, spec.get("model"))
    baseline_path = workspace_path(workspace, baseline) if baseline is not None else None
    dataset = open_dataset(workspace, spec.get("dataset"))
    configuration = {
        "metric": "token-weighted-causal-cross-entropy-v1",
        "split": "validation",
        "batch_size": batch_size,
        "max_batches": maximum,
        "block_size": dataset.block_size,
        "pad_token_id": dataset.pad_token_id,
        "dtype": "float32",
    }
    result = _score_model(
        workspace,
        model_path.relative_to(workspace).as_posix(),
        dataset,
        configuration,
        "candidate",
        progress,
        workspace_path(workspace, spec["adapter"]) if "adapter" in spec else None,
    )
    if baseline_path is not None:
        reference = _score_model(
            workspace,
            baseline_path.relative_to(workspace).as_posix(),
            dataset,
            configuration,
            "baseline",
            progress,
        )
        if (result["tokens"], result["batches"]) != (reference["tokens"], reference["batches"]):
            raise ValueError("candidate and baseline evaluated different validation targets")
        delta = result["loss"] - reference["loss"]
        result["comparison"] = {
            "baseline": reference,
            "loss_delta": delta,
            "max_loss_increase": threshold,
            "passed": delta <= threshold,
        }
    if open_dataset(workspace, spec.get("dataset")).manifest != dataset.manifest:
        raise ValueError("dataset changed during evaluation")
    return result


def _write_int8(model: Decoder, path: Path, model_path: Path, tokenizer: Path | None) -> None:
    tensors = {}
    for name, weight in model.state_dict().items():
        if weight.ndim != 2:
            tensors[name] = weight
            continue
        if not bool(torch.isfinite(weight).all()):
            raise ValueError(f"cannot quantize non-finite tensor: {name}")
        scale = weight.abs().amax(dim=1, keepdim=True) / 127
        scale.masked_fill_(scale == 0, 1)
        tensors[name] = (weight / scale).round().clamp(-127, 127).to(torch.int8)
        tensors[f"{name}.scale"] = scale
    save_file(tensors, path / _QUANTIZED_FILE, metadata={"format": "int8-rowwise"})
    shutil.copyfile(file_path(model_path, "config.json"), path / "config.json")
    names = [_QUANTIZED_FILE, "config.json"]
    if tokenizer is not None:
        shutil.copyfile(tokenizer, path / _TOKENIZER)
        names.append(_TOKENIZER)
    write_json(
        path / _QUANTIZED_METADATA,
        {
            "version": 1,
            "format": "int8-rowwise",
            "files": {name: sha256_file(path / name) for name in names},
        },
    )


@torch.inference_mode()
def export(workspace: Path, spec: dict, progress: Callable[[dict], None]) -> dict:
    fields(spec, {"model", "output", "format", "dataset"})
    kind = spec.get("format", "safetensors")
    if not isinstance(kind, str) or kind not in {"safetensors", "int8", "gguf"}:
        raise ValueError("format must be safetensors, int8, or gguf")
    model_path = workspace_path(workspace, spec.get("model"))
    destination = workspace_path(workspace, spec.get("output"), must_exist=False)
    model, manifest = load_model_with_manifest(model_path)
    dataset_path = None
    if "dataset" in spec:
        dataset = open_dataset(workspace, spec["dataset"])
        if "pretrained" in dataset.manifest:
            raise ValueError("pretrained datasets cannot supply a native export tokenizer")
        if dataset.vocab_size != model.config.vocab_size:
            raise ValueError("dataset vocabulary does not match model")
        dataset_path = dataset.path
    tokenizer = _verified_tokenizer(model_path, manifest["files"], dataset_path)
    with atomic_directory(destination) as stage:
        match kind:
            case "safetensors":
                save_model(model, stage, tokenizer=tokenizer)
            case "int8":
                _write_int8(model, stage, model_path, tokenizer)
            case "gguf":
                from .gguf_export import write_gguf

                if tokenizer is None:
                    raise ValueError("GGUF export requires a model or dataset tokenizer")
                write_gguf(model, tokenizer, stage / "model.gguf")
    relative = destination.relative_to(workspace).as_posix()
    result = {
        "artifact": relative,
        "format": kind,
        "bytes": sum(file.stat().st_size for file in destination.iterdir()),
    }
    if kind == "gguf":
        result["file"] = f"{relative}/model.gguf"
        result["runtime_manifest"] = f"{relative}/model.runtime.json"
        result["cpu_runtime"] = read_json(destination / "model.runtime.json")["cpu_policy"]
    return result


@torch.inference_mode()
def infer(workspace: Path, spec: dict, progress: Callable[[dict], None]) -> dict:
    fields(spec, {"model", "adapter", "dataset", "prompt", "max_new_tokens", "seed", "temperature"})
    maximum = integer(spec, "max_new_tokens", 1, 2048, 32)
    seed = integer(spec, "seed", 0, 2**63 - 1, 0)
    temperature = number(spec, "temperature", 0, 10, 0)
    prompt = spec.get("prompt")
    if not isinstance(prompt, str) or not 1 <= len(prompt) <= 16384:
        raise ValueError("prompt must contain 1 to 16384 characters")

    path = workspace_path(workspace, spec.get("model"))
    dataset = open_dataset(workspace, spec["dataset"]) if "dataset" in spec else None
    pretrained = qlora.is_pretrained(path)
    if pretrained:
        config, base, tokenizer = qlora.inspect_base(path, dataset, progress)
        ids = tokenizer.encode(prompt, add_special_tokens=False).ids
        context, eos = config.block_size, config.eos_token_id
        blocked = [config.bos_token_id] if config.bos_token_id not in (None, eos) else []
        model, _ = qlora.load_for_prediction(
            path,
            config,
            base,
            workspace_path(workspace, spec["adapter"]) if "adapter" in spec else None,
            progress,
            batch=1,
            length=min(context, len(ids) + maximum - 1),
            last_only=True,
        )
    else:
        if "adapter" in spec or (dataset is not None and "pretrained" in dataset.manifest):
            raise ValueError("pretrained datasets and QLoRA adapters require a Qwen base model")
        model, files = _open_model(path)
        tokenizer_path = _verified_tokenizer(
            path, files, dataset.path if dataset is not None else None
        )
        if tokenizer_path is None:
            raise ValueError("inference requires a model tokenizer or a prepared dataset")
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        if tokenizer.truncation is not None or tokenizer.padding is not None:
            raise ValueError(
                "inference requires a tokenizer without embedded truncation or padding"
            )
        tokenizer.encode_special_tokens = True
        if tokenizer.get_vocab_size() != model.config.vocab_size:
            raise ValueError("tokenizer vocabulary does not match model")
        ids = tokenizer.encode(prompt, add_special_tokens=False).ids
        bos_id = tokenizer.token_to_id("<bos>")
        if ids and bos_id is not None:
            ids.insert(0, bos_id)
        eos = tokenizer.token_to_id("<eos>")
        pad_id = tokenizer.token_to_id("<pad>")
        blocked = [token for token in (bos_id, pad_id) if token is not None]
        context = model.config.block_size
        admit_model(model.config, multiplier=1, extra_bytes=context * model.config.vocab_size * 8)
    if not ids:
        raise ValueError("prompt produces no tokens")
    generated = []
    vocabulary = tokenizer.get_vocab_size()
    generator = torch.Generator(device="cpu").manual_seed(seed)
    start = time.perf_counter()
    for _ in range(maximum):
        tokens = torch.tensor([ids[-context:]], dtype=torch.long)
        scores = model(tokens, last_only=True) if pretrained else model(tokens)
        # Some pretrained checkpoints reserve output rows without tokenizer IDs.
        logits = scores[0, -1, :vocabulary]
        if not bool(torch.isfinite(logits).all()):
            raise ValueError("model produced non-finite logits")
        if blocked:
            logits[blocked] = -torch.inf
        if temperature:
            centered = logits.to(torch.float64) - logits.max()
            probabilities = torch.softmax(centered / temperature, dim=-1)
            token = int(torch.multinomial(probabilities, 1, generator=generator))
        else:
            token = int(logits.argmax())
        generated.append(token)
        if pretrained and (len(generated) == 1 or len(generated) % 4 == 0):
            progress({"phase": "generate", "tokens": len(generated)})
        if token == eos:
            break
        ids.append(token)
    elapsed = max(time.perf_counter() - start, 1e-9)
    return {
        "text": tokenizer.decode(generated, skip_special_tokens=True),
        "token_ids": generated,
        "tokens": len(generated),
        "tokens_per_second": len(generated) / elapsed,
        "elapsed_seconds": elapsed,
        "peak_rss_bytes": _peak_rss(),
        "stop_reason": "eos" if generated[-1] == eos else "limit",
    }
