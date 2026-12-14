"""Resolve opt-in local CPU settings once, before creating a run."""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from .config import boolean, integer

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from .training import TrainingConfig


def physical_threads(limit: int) -> int:
    """Count distinct cores within this worker's affinity mask, respecting admission."""
    if limit == 1:
        return 1
    cores = set()
    try:
        for cpu in os.sched_getaffinity(0):
            path = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
            siblings = path.read_text().strip()
            if not siblings:
                return limit
            cores.add(siblings)
            if len(cores) >= limit:
                return limit
    except OSError:
        return limit
    return len(cores) or limit


def candidates(request: TrainingConfig, rows: int) -> Iterator[TrainingConfig]:
    # Each new batch must consist of whole old batches. Crossing the last short
    # batch must not shift the example cursor for subsequent optimizer updates.
    batch = request.batch_size
    per_epoch = (rows + batch - 1) // batch
    crosses_epoch = request.steps * request.grad_accum > per_epoch
    for checkpoint in [False, True] if request.activation_checkpointing else [False]:
        for factor in range(min(request.grad_accum, 4096 // batch), 0, -1):
            if request.grad_accum % factor or (crosses_epoch and per_epoch % factor):
                continue
            yield replace(
                request,
                batch_size=batch * factor,
                grad_accum=request.grad_accum // factor,
                activation_checkpointing=checkpoint,
            )


def resolve(
    request: TrainingConfig,
    rows: int,
    limit: int,
    available: int | None,
    estimate: Callable[[TrainingConfig], int],
    recorded: dict | None,
) -> tuple[TrainingConfig, int]:
    options = candidates(request, rows)
    if recorded is not None:
        # Replay the saved decision even if available memory or affinity changed.
        # Admission still applies to the actual settings on this host.
        threads = integer(recorded, "threads", 1, limit)
        config = recorded.get("config")
        if not isinstance(config, dict):
            raise ValueError("invalid recorded CPU configuration")
        selected = replace(
            request,
            batch_size=integer(config, "batch_size", 1, 4096),
            grad_accum=integer(config, "grad_accum", 1, 4096),
            activation_checkpointing=boolean(config, "activation_checkpointing"),
        )
        if selected not in options:
            raise ValueError("incompatible recorded CPU configuration")
        return selected, threads

    # Leave a quarter of currently available memory for allocator overhead,
    # transient tensors and IO. The normal admission check always runs next.
    threads = physical_threads(limit)
    if available is not None:
        for candidate in options:
            if estimate(candidate) <= available * 3 // 4:
                return candidate, threads
    return request, threads
