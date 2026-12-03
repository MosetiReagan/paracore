"""One allowlisted request per Python process over NDJSON protocol v1."""

import importlib
import json
import os
import sys
from pathlib import Path

from .config import fields, integer

_OPERATIONS = {
    "prepare_dataset": ("data", "prepare"),
    "verify_dataset": ("data", "verify"),
    "create_model": ("model", "create_model"),
    "train": ("training", "train"),
    "merge_adapter": ("training", "merge_adapter"),
    "evaluate": ("operations", "evaluate"),
    "export_model": ("operations", "export"),
    "infer": ("operations", "infer"),
}
_MAX_REQUEST_BYTES = 1 << 20


def _emit(kind: str, data: dict) -> None:
    event = {"version": 1, "type": kind, "data": data}
    print(json.dumps(event, separators=(",", ":"), allow_nan=False), flush=True)


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON number: {value}")


def _dispatch() -> dict:
    encoded = sys.stdin.buffer.readline(_MAX_REQUEST_BYTES + 1)
    if not encoded.endswith(b"\n") or len(encoded) > _MAX_REQUEST_BYTES:
        raise ValueError("worker request must be one JSON line of at most 1 MiB")
    request = fields(
        json.loads(encoded, parse_constant=_reject_constant),
        {"version", "operation", "workspace", "threads", "spec"},
    )
    integer(request, "version", 1, 1)
    operation = request.get("operation")
    if not isinstance(operation, str) or operation not in _OPERATIONS:
        raise ValueError("unknown worker operation")
    raw_workspace = request.get("workspace")
    if not isinstance(raw_workspace, str) or not Path(raw_workspace).is_absolute():
        raise ValueError("workspace must be an absolute directory path")
    workspace = Path(raw_workspace).resolve(strict=True)
    if not workspace.is_dir():
        raise ValueError("workspace must be a directory")
    spec = request.get("spec")
    if not isinstance(spec, dict):
        raise TypeError("spec must be an object")
    threads = integer(request, "threads", 1, len(os.sched_getaffinity(0)))

    # Suppress GPU discovery and bound numerical libraries before import.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for variable in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "RAYON_NUM_THREADS",
    ):
        os.environ[variable] = str(threads)
    module_name, function_name = _OPERATIONS[operation]
    if module_name != "data":
        import torch

        torch.set_num_threads(threads)
        torch.set_num_interop_threads(1)
    module = importlib.import_module(f".{module_name}", package=__package__)
    return getattr(module, function_name)(
        workspace, spec, lambda update: _emit("progress", update)
    )


def main() -> int:
    try:
        _emit("result", _dispatch())
    # This is the error boundary of the worker protocol.
    except Exception as error:  # noqa: BLE001
        _emit("error", {"message": str(error)[:4096] or type(error).__name__})
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
