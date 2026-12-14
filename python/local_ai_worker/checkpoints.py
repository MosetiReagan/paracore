"""Durable training state without executable serialization."""

import fcntl
import os
import re
import shutil
import stat
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import torch
from safetensors import SafetensorError
from safetensors.torch import load_file, save_file
from torch import Tensor, nn, optim

from .paths import (
    atomic_directory,
    file_path,
    read_json,
    sha256_file,
    sync_directory,
    write_json,
)

_STEP_NAME = re.compile(r"step-[0-9]{8}\Z")
_CHECKPOINT_FILES = {"model.safetensors", "optimizer.safetensors", "state.json"}


@contextmanager
def lock_run(run: Path) -> Iterator[None]:
    flags = os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK
    fd = os.open(run / ".lock", flags, 0o600)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("run lock must be a regular file")
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("another worker already owns this training run") from error
        yield
    finally:
        os.close(fd)


def directories(checkpoints: Path) -> list[Path]:
    return sorted(
        (path for path in checkpoints.iterdir() if _STEP_NAME.fullmatch(path.name)),
        reverse=True,
    )


def clear_abandoned_staging(checkpoints: Path) -> None:
    for path in checkpoints.iterdir():
        if path.name.startswith(".step-") and path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)


def save(
    checkpoints: Path,
    model: nn.Module,
    optimizer: optim.Optimizer,
    scheduler: optim.lr_scheduler.LambdaLR,
    state: dict,
    keep: int | None,
    run_fingerprint: str,
    rng_states: tuple[Tensor, ...] | None = None,
) -> Path:
    path = checkpoints / f"step-{state['step']:08}"
    optimizer_state = optimizer.state_dict()
    tensors = {
        f"{parameter_id}.{key}": value
        for parameter_id, values in optimizer_state["state"].items()
        for key, value in values.items()
    }
    if rng_states is None:
        tensors["rng"] = torch.get_rng_state()
    else:
        tensors.update({f"rng.{rank}": tensor for rank, tensor in enumerate(rng_states)})
    with atomic_directory(path) as staged:
        save_file(model.state_dict(), staged / "model.safetensors")
        save_file(tensors, staged / "optimizer.safetensors")
        write_json(
            staged / "state.json",
            {
                "training": state,
                "optimizer_groups": optimizer_state["param_groups"],
                "scheduler": scheduler.state_dict(),
            },
        )
        checksums = {filename: sha256_file(staged / filename) for filename in _CHECKPOINT_FILES}
        write_json(
            staged / "manifest.json",
            {"version": 1, "run": run_fingerprint, "files": checksums},
        )
    if keep is not None:
        prune(checkpoints, keep)
    return path


def prune(checkpoints: Path, keep: int) -> None:
    """Prune only after the requested checkpoint has been durably published."""
    obsolete = directories(checkpoints)[keep:]
    for entry in obsolete:
        if entry.is_symlink() or not entry.is_dir():
            raise ValueError(f"checkpoint is not a directory: {entry.name}")
        shutil.rmtree(entry)
    if obsolete:
        sync_directory(checkpoints)


def _read(path: Path, run_fingerprint: str) -> tuple[dict, dict, dict]:
    if path.is_symlink() or not path.is_dir():
        raise ValueError("checkpoint must be a regular directory")
    metadata = read_json(file_path(path, "manifest.json"))
    if (
        not isinstance(metadata, dict)
        or type(metadata.get("version")) is not int
        or metadata["version"] != 1
        or metadata.get("run") != run_fingerprint
        or not isinstance(metadata.get("files"), dict)
        or metadata["files"].keys() != _CHECKPOINT_FILES
    ):
        raise ValueError("invalid checkpoint manifest")
    for name, expected in metadata["files"].items():
        if sha256_file(file_path(path, name)) != expected:
            raise ValueError(f"checkpoint integrity check failed: {name}")
    state = read_json(file_path(path, "state.json"))
    if not isinstance(state, dict) or state.keys() != {
        "training",
        "optimizer_groups",
        "scheduler",
    }:
        raise ValueError("invalid checkpoint state")
    return (
        state,
        load_file(file_path(path, "model.safetensors"), device="cpu"),
        load_file(file_path(path, "optimizer.safetensors"), device="cpu"),
    )


def _restore_optimizer_state(
    values: dict, tensors: dict, optimizer: optim.Optimizer, rng_keys: set[str]
) -> dict:
    optimizer_state = optimizer.state_dict()
    groups = values["optimizer_groups"]
    if not isinstance(groups, list) or len(groups) != len(optimizer_state["param_groups"]):
        raise ValueError("optimizer checkpoint has unexpected parameter groups")
    for expected, recorded in zip(optimizer_state["param_groups"], groups, strict=True):
        normalized = {
            key: list(value) if isinstance(value, tuple) else value
            for key, value in expected.items()
        }
        ignored = {"lr"}
        if not isinstance(recorded, dict) or (
            {key: value for key, value in recorded.items() if key not in ignored}
            != {key: value for key, value in normalized.items() if key not in ignored}
        ):
            raise ValueError("optimizer checkpoint parameters differ from the run configuration")
    params = {
        key: value
        for encoded_group, group in zip(
            optimizer_state["param_groups"], optimizer.param_groups, strict=True
        )
        for key, value in zip(encoded_group["params"], group["params"], strict=True)
    }
    expected_keys = {
        f"{parameter_id}.{key}"
        for parameter_id in params
        for key in ("exp_avg", "exp_avg_sq", "step")
    } | rng_keys
    if tensors.keys() != expected_keys:
        raise ValueError("checkpoint optimizer tensors do not match the model")
    state = {}
    for key, parameter in params.items():
        average = tensors[f"{key}.exp_avg"]
        variance = tensors[f"{key}.exp_avg_sq"]
        step = tensors[f"{key}.step"]
        if (
            average.shape != parameter.shape
            or variance.shape != parameter.shape
            or average.dtype != parameter.dtype
            or variance.dtype != parameter.dtype
            or step.shape != ()
            or step.dtype != torch.float32
            or int(step.item()) != values["training"]["step"]
        ):
            raise ValueError("invalid optimizer tensor in checkpoint")
        state[key] = {"exp_avg": average, "exp_avg_sq": variance, "step": step}
    return {"param_groups": groups, "state": state}


def _validate_scheduler(state: dict, scheduler: optim.lr_scheduler.LambdaLR) -> None:
    expected = scheduler.state_dict()
    steps = state["training"]["step"]
    schedule = state["scheduler"]
    expected_lrs = [
        base * factor(steps)
        for base, factor in zip(scheduler.base_lrs, scheduler.lr_lambdas, strict=True)
    ]
    if (
        not isinstance(schedule, dict)
        or schedule.keys() != expected.keys()
        or schedule["last_epoch"] != steps
        or schedule["_step_count"] != steps + 1
        or schedule["base_lrs"] != expected["base_lrs"]
        or schedule["lr_lambdas"] != expected["lr_lambdas"]
        or schedule["_last_lr"] != expected_lrs
        or schedule["_last_lr"] != [group["lr"] for group in state["optimizer_groups"]]
    ):
        raise ValueError("invalid learning-rate scheduler state in checkpoint")


INVALID_CHECKPOINT = (
    OSError,
    ValueError,
    TypeError,
    KeyError,
    RuntimeError,
    SafetensorError,
    OverflowError,
)


def load_validated(
    path: Path,
    model: nn.Module,
    optimizer: optim.Optimizer,
    scheduler: optim.lr_scheduler.LambdaLR,
    run_fingerprint: str,
    validate_state: Callable[[object, int], object],
    rng_keys: set[str],
) -> tuple[dict, dict, dict, dict]:
    """Read one candidate without mutating a live worker or its RNG stream."""
    values, weights, tensors = _read(path, run_fingerprint)
    validate_state(values["training"], int(path.name.removeprefix("step-")))
    params = model.state_dict()
    if params.keys() != weights.keys() or any(
        weight.shape != params[name].shape or weight.dtype != params[name].dtype
        for name, weight in weights.items()
    ):
        raise ValueError("checkpoint model tensors are incompatible")
    optimizer_state = _restore_optimizer_state(values, tensors, optimizer, rng_keys)
    _validate_scheduler(values, scheduler)
    validation_rng = torch.Generator(device="cpu")
    for key in rng_keys:
        validation_rng.set_state(tensors[key])
    return values, weights, optimizer_state, tensors


def restore(
    checkpoints: Path,
    model: nn.Module,
    optimizer: optim.Optimizer,
    scheduler: optim.lr_scheduler.LambdaLR,
    *,
    run_fingerprint: str,
    validate_state: Callable[[object, int], object],
    on_invalid: Callable[[Path, str], None],
    world_size: int = 1,
    rank: int = 0,
    selected_step: int | None = None,
) -> tuple[Path | None, dict | None]:
    if selected_step is None:
        clear_abandoned_staging(checkpoints)
        candidates = directories(checkpoints)
    else:
        candidates = [checkpoints / f"step-{selected_step:08}"]
    rng_keys = {"rng"} if world_size == 1 else {f"rng.{n}" for n in range(world_size)}
    rng_key = "rng" if world_size == 1 else f"rng.{rank}"
    rejected = []
    for path in candidates:
        try:
            values, weights, optimizer_state, tensors = load_validated(
                path, model, optimizer, scheduler, run_fingerprint, validate_state, rng_keys
            )
        except INVALID_CHECKPOINT as error:
            if selected_step is not None:
                raise ValueError("selected distributed checkpoint is invalid") from error
            rejected.append(path)
            on_invalid(path, str(error))
            continue
        for invalid in rejected:
            quarantine = checkpoints / f".corrupt-{invalid.name}-{uuid.uuid4().hex}"
            invalid.rename(quarantine)
            sync_directory(checkpoints)
        model.load_state_dict(weights, strict=True)
        optimizer.load_state_dict(optimizer_state)
        scheduler.load_state_dict(values["scheduler"])
        torch.set_rng_state(tensors[rng_key])
        return path, values["training"]
    if rejected:
        raise ValueError("no valid checkpoint exists for this training run")
    return None, None
