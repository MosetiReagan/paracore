"""Publish pipeline FP32 checkpoints as one ordinary, reloadable decoder artifact."""

import hashlib
import json
import math
import os
import re
import shutil
import sys
from collections.abc import Iterator
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from typing import BinaryIO

import torch

from .config import fields, integer
from .data import load_manifest
from .model import ModelConfig, TransformerBlock, verify_model
from .paths import atomic_directory, file_path, sha256_file, workspace_path, write_json

_MAX_REQUEST = 1 << 20
_MAX_HEADER = 4 << 20  # Covers all 1,024 decoder blocks, independent of parameter count.
_CHUNK = 1 << 20


def _unique(pairs: list[tuple]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key")
    return result


def _shapes(config: ModelConfig, start: int, end: int) -> dict[str, list[int]]:
    # Derive tensor shapes from the real block without allocating any parameter storage.
    with torch.device("meta"):
        block = TransformerBlock(config)
    shapes = {
        f"blocks.{index}.{name}": list(tensor.shape)
        for index in range(start, end)
        for name, tensor in block.named_parameters()
    }
    if start == 0:
        shapes["tokens.weight"] = [config.vocab_size, config.d_model]
        shapes["positions.weight"] = [config.block_size, config.d_model]
    if end == config.n_layers:
        shapes["norm.weight"] = shapes["norm.bias"] = [config.d_model]
        shapes["lm_head.weight"] = [config.vocab_size, config.d_model]
    return shapes


def _shard_header(source: BinaryIO, expected: dict[str, list[int]]) -> tuple[bytes, dict, int]:
    prefix = source.read(8)
    size = int.from_bytes(prefix, "little")
    if len(prefix) != 8 or not 0 < size <= _MAX_HEADER:
        raise ValueError("invalid Safetensors header size")
    raw = source.read(size)
    if len(raw) != size or not raw.startswith(b"{"):
        raise ValueError("invalid Safetensors header")
    header = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
    if header.pop("__metadata__", {}) not in ({}, {"format": "pt"}):
        raise ValueError("unexpected pipeline shard metadata")
    if header.keys() != expected.keys():
        raise ValueError("unexpected tensor names in pipeline stage")
    for name, shape in expected.items():
        info = fields(header[name], {"dtype", "shape", "data_offsets"})
        offsets = info.get("data_offsets")
        if (
            info.get("dtype") != "F32"
            or info.get("shape") != shape
            or any(type(n) is not int for n in info["shape"])
            or not isinstance(offsets, list)
            or len(offsets) != 2
            or any(type(n) is not int for n in offsets)
            or offsets[1] - offsets[0] != 4 * math.prod(shape)
        ):
            raise ValueError(f"invalid pipeline tensor {name}")
    length = 0
    for start, end in sorted(item["data_offsets"] for item in header.values()):
        if start != length:
            raise ValueError("noncontiguous pipeline tensor offsets")
        length = end
    if os.fstat(source.fileno()).st_size != 8 + size + length:
        raise ValueError("incorrect pipeline shard length")
    return prefix + raw, header, length


def _weights(config: ModelConfig, ranges: list, shards: Path, digests: list) -> Iterator[bytes]:
    # A single output header precedes the concatenated payloads. Retain only the
    # small headers and at most one chunk, even when an embedding exceeds RAM.
    combined = {"__metadata__": {"format": "pt"}}
    offset = 0
    sources = []
    layer = 0
    with ExitStack() as stack:
        for rank, span in enumerate(ranges):
            if (
                not isinstance(span, list)
                or len(span) != 2
                or any(type(n) is not int for n in span)
                or span[0] != layer
                or not layer < span[1] <= config.n_layers
            ):
                raise ValueError("invalid pipeline layer ranges")
            source = stack.enter_context(file_path(shards, f"stage-{rank}.safetensors").open("rb"))
            raw, header, length = _shard_header(source, _shapes(config, *span))
            for name, info in header.items():
                info["data_offsets"] = [offset + n for n in info["data_offsets"]]
                combined[name] = info
            sources.append((source, hashlib.sha256(raw), length))
            offset += length
            layer = span[1]
        if layer != config.n_layers or offset != 4 * config.parameter_count():
            raise ValueError("incomplete pipeline model")
        encoded = json.dumps(combined, separators=(",", ":"), sort_keys=True).encode()
        encoded += b" " * (-len(encoded) % 8)
        yield len(encoded).to_bytes(8, "little") + encoded
        for (source, digest, length), expected in zip(sources, digests, strict=True):
            while length:
                chunk = source.read(min(length, _CHUNK))
                if not chunk:
                    raise ValueError("truncated pipeline shard")
                length -= len(chunk)
                digest.update(chunk)
                yield chunk
            if source.read(1) or digest.hexdigest() != expected:
                raise ValueError("pipeline shard integrity check failed")


def merge(request: object) -> dict:
    spec = fields(
        request,
        {
            "version",
            "workspace",
            "dataset",
            "dataset_sha256",
            "output",
            "config",
            "shards",
            "ranges",
            "shard_sha256",
        },
    )
    integer(spec, "version", 1, 1)
    root = Path(spec["workspace"])
    if not root.is_absolute() or not root.is_dir():
        raise ValueError("workspace must be an absolute directory")
    root = root.resolve(strict=True)
    config = ModelConfig.parse(spec.get("config"))
    ranges, digests = spec.get("ranges"), spec.get("shard_sha256")
    if (
        not isinstance(ranges, list)
        or not 2 <= len(ranges) <= 64
        or not isinstance(digests, list)
        or len(digests) != len(ranges)
        or any(not isinstance(d, str) or not re.fullmatch("[0-9a-f]{64}", d) for d in digests)
    ):
        raise ValueError("expected one SHA-256 digest per pipeline stage")
    dataset = workspace_path(root, spec.get("dataset"))
    if sha256_file(file_path(dataset, "manifest.json")) != spec.get("dataset_sha256"):
        raise ValueError("pipeline dataset manifest changed")
    manifest = load_manifest(dataset, verify_files=False)
    if config.vocab_size != manifest["vocab_size"] or config.block_size < manifest["block_size"]:
        raise ValueError("pipeline model is incompatible with dataset")
    tokenizer = file_path(dataset, "tokenizer.json")
    tokenizer_hash = manifest["files"]["tokenizer.json"]["sha256"]
    if sha256_file(tokenizer) != tokenizer_hash:
        raise ValueError("pipeline tokenizer integrity check failed")
    shards = workspace_path(root, spec.get("shards"))
    output = workspace_path(root, spec.get("output"), must_exist=False)
    dest = workspace_path(root, (output / "model").relative_to(root).as_posix(), must_exist=False)
    weights = _weights(config, ranges, shards, digests)
    digest = hashlib.sha256()
    if dest.exists():
        # A restart after atomic publication must match the complete committed artifact.
        existing, metadata = verify_model(dest)
        for chunk in weights:
            digest.update(chunk)
        if (
            existing != config
            or metadata["files"].get("tokenizer.json") != tokenizer_hash
            or metadata["files"]["model.safetensors"] != digest.hexdigest()
        ):
            raise ValueError("existing pipeline model differs from completed run")
    else:
        with atomic_directory(dest) as stage:
            with (stage / "model.safetensors").open("xb") as stream:
                for chunk in weights:
                    digest.update(chunk)
                    stream.write(chunk)
            write_json(stage / "config.json", asdict(config))
            shutil.copyfile(tokenizer, stage / "tokenizer.json")
            files = {
                "config.json": sha256_file(stage / "config.json"),
                "model.safetensors": digest.hexdigest(),
                "tokenizer.json": tokenizer_hash,
            }
            write_json(stage / "artifact.json", {"version": 1, "files": files})
            verify_model(stage)
    return {"model": dest.relative_to(root).as_posix()}


def main() -> int:
    try:
        raw = sys.stdin.buffer.readline(_MAX_REQUEST + 1)
        if len(raw) > _MAX_REQUEST or not raw.endswith(b"\n"):
            raise ValueError("expected one JSON request line of at most 1 MiB")
        result = merge(json.loads(raw, object_pairs_hook=_unique))
        print(json.dumps(result), flush=True)
        return 0
    except Exception as error:  # noqa: BLE001
        print(str(error)[:4096] or type(error).__name__, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
