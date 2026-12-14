"""CPU Gloo rank transport for trusted training workers."""

import hashlib
import importlib
import ipaddress
import json
import os
import re
import socket
from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

import torch
from torch import Tensor, distributed, nn
from torch.nn.parallel import DistributedDataParallel

from .config import integer

_RANK_FIELDS = {"rank", "world_size", "master_addr", "master_port", "timeout_seconds", "interface"}
_DNS_LABEL = re.compile(r"[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?\Z")
_INTERFACE = re.compile(r"[a-zA-Z0-9_.:-]{1,15}\Z")


def _sum_bucket(
    state: dict[str, bool], bucket: distributed.GradBucket
) -> torch.futures.Future[Tensor]:
    if state["warming_up"]:
        # The preparation pass has zero rows on every rank. Its zero gradients
        # only teach DDP the graph's bucket order; no network transfer is needed.
        future = torch.futures.Future()
        future.set_result(bucket.buffer())
        return future
    # DDP's default reducer averages ranks. Our loss is a sum, normalized by
    # the global number of non-padding targets after the accumulation window.
    # Keep that objective while letting DDP overlap ready buckets with backward.
    work = distributed.all_reduce(bucket.buffer(), op=distributed.ReduceOp.SUM, async_op=True)
    return work.get_future().then(lambda future: future.value()[0])


def _tcp_endpoint(value: object, port: int) -> str:
    if not isinstance(value, str) or not value or len(value) > 253:
        raise ValueError("master_addr must be an IP address or DNS hostname")
    try:
        address = ipaddress.ip_address(value)
    except ValueError:
        if not all(_DNS_LABEL.fullmatch(label) for label in value.rstrip(".").split(".")):
            raise ValueError("master_addr must be an IP address or DNS hostname") from None
        host = value
    else:
        host = f"[{address}]" if address.version == 6 else str(address)
    return f"tcp://{host}:{port}"


@dataclass(frozen=True)
class GlooRank:
    rank: int
    world_size: int

    @property
    def leader(self) -> bool:
        return self.rank == 0

    def validate_run(self, metadata: dict) -> None:
        payload = json.dumps(metadata, sort_keys=True, allow_nan=False).encode("utf-8")
        self._validate_digest(
            hashlib.sha256(payload).digest(),
            "Gloo ranks disagree on the dataset, base model or run configuration",
        )

    def validate_checkpoint(self, manifest_sha256: str | None) -> None:
        fingerprint = (
            bytes(33) if manifest_sha256 is None else b"\x01" + bytes.fromhex(manifest_sha256)
        )
        self._validate_digest(
            fingerprint, "Gloo ranks disagree on the restored checkpoint manifest"
        )

    def _validate_digest(self, digest: bytes, error: str) -> None:
        local = torch.tensor(list(digest), dtype=torch.uint8)
        peers = [torch.empty_like(local) for _ in range(self.world_size)]
        distributed.all_gather(peers, local)
        if any(not torch.equal(peer, local) for peer in peers):
            raise ValueError(error)

    def wrap_model(self, model: nn.Module) -> DistributedDataParallel:
        # Construct before restoring a checkpoint and preserve each rank's RNG
        # for fresh runs as well. DDP also broadcasts the initial model state.
        with torch.random.fork_rng(devices=[]):
            from .qwen import QwenDecoder

            # All ranks verified identical frozen files and quantization. Only
            # adapter parameters need synchronization, never the packed buffers.
            if isinstance(model, QwenDecoder):
                for parameter in model.parameters():
                    distributed.broadcast(parameter.detach(), src=0)
                parallel = DistributedDataParallel(
                    model, gradient_as_bucket_view=True, init_sync=False, forward_sync_buffers=False
                )
            else:
                parallel = DistributedDataParallel(model, gradient_as_bucket_view=True)
            state = {"warming_up": True}
            parallel.register_comm_hook(state, _sum_bucket)
            # DDP normally rebuilds its initial single bucket after the first
            # backward. Establish a stable order before both fresh and resumed
            # training, so regrouping gradients cannot change Gloo rounding on
            # the first restored update. Zero rows avoid real model computation.
            parallel(torch.empty((0, 1), dtype=torch.int64)).sum().backward()
            model.zero_grad(set_to_none=True)
            state["warming_up"] = False
        return parallel

    def broadcast_step(self, step: int) -> int:
        value = torch.tensor([step], dtype=torch.int64)
        distributed.broadcast(value, src=0)
        return int(value.item())

    def batch(self, tokens: Tensor, batch_size: int) -> Tensor:
        start = self.rank * batch_size
        return tokens[start : start + batch_size]

    def reduce(self, loss_sum: float, target_count: int) -> tuple[float, int]:
        totals = torch.tensor([loss_sum, target_count], dtype=torch.float64)
        distributed.all_reduce(totals, op=distributed.ReduceOp.SUM)
        return float(totals[0].item()), int(totals[1].item())

    def rng_states(self) -> tuple[Tensor, ...]:
        state = torch.get_rng_state()
        states = [torch.empty_like(state) for _ in range(self.world_size)]
        distributed.all_gather(states, state)
        return tuple(states)

    @staticmethod
    def barrier() -> None:
        distributed.barrier()


def train_rank(workspace: Path, spec: dict, progress: Callable[[dict], None]) -> dict:
    from .training import _train

    if not distributed.is_available() or not distributed.is_gloo_available():
        raise RuntimeError("the installed PyTorch build does not contain Gloo")
    size = integer(spec, "world_size", 2, 64)
    rank = integer(spec, "rank", 0, size - 1)
    port = integer(spec, "master_port", 1024, 65535)
    endpoint = _tcp_endpoint(spec.get("master_addr"), port)
    timeout = integer(spec, "timeout_seconds", 10, 600, 60)
    interface = spec.get("interface")
    if interface is not None:
        if not isinstance(interface, str) or not _INTERFACE.fullmatch(interface):
            raise ValueError("invalid local Gloo network interface")
        socket.if_nametoindex(interface)
        os.environ["GLOO_SOCKET_IFNAME"] = interface
    # AdamW lazily imports this public module through TorchDynamo. In the
    # pinned PyTorch its function defaults capture WORLD at import time. Load
    # it before creating WORLD so those defaults cannot retain the live native
    # group and its threads beyond destroy_process_group into interpreter exit.
    importlib.import_module("torch.distributed.nn.functional")
    distributed.init_process_group(
        "gloo", init_method=endpoint, world_size=size, rank=rank, timeout=timedelta(seconds=timeout)
    )
    try:
        request = {key: value for key, value in spec.items() if key not in _RANK_FIELDS}
        return _train(workspace, request, progress, collective=GlooRank(rank, size))
    finally:
        distributed.destroy_process_group()
