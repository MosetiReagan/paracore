"""One CPU pipeline partition, driven by the Rust coordinator over private stdio."""

import json
import math
import os
import struct
import sys
import time
import uuid
from collections import deque
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from typing import BinaryIO

import torch
from torch import Tensor

from . import checkpoints
from .batches import open_dataset
from .config import boolean, fields, integer, number
from .paths import (
    atomic_directory,
    file_path,
    read_json,
    sha256_file,
    sync_directory,
    workspace_path,
    write_json,
)
from .pipeline_stage import Stage
from .resources import available_memory, rss_bytes
from .training import TrainingConfig, TrainingState, _model_config

_HEADER = struct.Struct("!I")
_MAX_HEADER = 1 << 20
_MAX_TENSOR = 64 << 20
_EXPORT_CHUNK = 4 << 20
_INIT = {
    "workspace",
    "threads",
    "spec",
    "rank",
    "world_size",
    "start",
    "end",
    "fingerprint",
    "estimated_bytes",
    "dataset_sha256",
}
_ARGUMENTS = {
    "init": _INIT,
    "restore": {"step"},
    "forward": set(),
    "terminal": set(),
    "backward": set(),
    "normalize": {"tokens"},
    "step": {"clip", "step", "examples", "tokens", "loss"},
    "save": set(),
    "commit": {"step"},
    "export": set(),
    "read": {"offset"},
    "close": set(),
}


def _read_exact(stream: BinaryIO, count: int) -> bytearray:
    # The isolated worker may run with -u. Both pipes and SSH can split one frame.
    data = bytearray(count)
    view = memoryview(data)
    while view:
        received = stream.readinto(view)
        if not received:
            raise EOFError("pipeline stream ended before a complete command")
        view = view[received:]
    return data


def _receive(stream: BinaryIO) -> tuple[str, dict, bytearray]:
    (length,) = _HEADER.unpack(_read_exact(stream, _HEADER.size))
    if not 0 < length <= _MAX_HEADER:
        raise ValueError("invalid pipeline header length")
    header = json.loads(_read_exact(stream, length).decode("utf-8"))
    if not isinstance(header, dict):
        raise TypeError("expected a pipeline command")
    integer(header, "version", 1, 1)
    op = header.get("op")
    if not isinstance(op, str) or op not in _ARGUMENTS:
        raise ValueError("unknown pipeline command")
    fields(header, _ARGUMENTS[op] | {"version", "op", "size"})
    size = integer(
        header, "size", 0, _MAX_TENSOR if op in ("forward", "backward", "terminal") else 0
    )
    return op, header, _read_exact(stream, size)


def _send(stream: BinaryIO, result: dict, data: bytes = b"") -> None:
    encoded = json.dumps({"version": 1, "size": len(data), **result}, allow_nan=False).encode()
    if len(encoded) > _MAX_HEADER or len(data) > _MAX_TENSOR:
        raise ValueError("pipeline response size exceeded")
    stream.write(_HEADER.pack(len(encoded)))
    stream.write(encoded)
    stream.write(data)
    stream.flush()


def _tensor(raw: bytearray, shape: tuple[int, ...]) -> Tensor:
    if len(raw) != math.prod(shape) * 4:
        raise ValueError("pipeline tensor size mismatch")
    tensor = torch.frombuffer(raw, dtype=torch.float32).view(shape)
    if not torch.isfinite(tensor).all():
        raise ValueError("non-finite pipeline tensor")
    return tensor


def _bytes(tensor: Tensor) -> bytes:
    if tensor.dtype != torch.float32 or not torch.isfinite(tensor).all():
        raise ValueError("expected a finite FP32 pipeline result")
    return tensor.detach().numpy().tobytes()


class Peer:
    def __init__(self, request: dict, stack: ExitStack):
        world = integer(request, "world_size", 2, 64)
        rank = integer(request, "rank", 0, world - 1)
        threads = integer(request, "threads", 1, len(os.sched_getaffinity(0)))
        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(True)
        raw_workspace = request.get("workspace")
        if not isinstance(raw_workspace, str) or not Path(raw_workspace).is_absolute():
            raise ValueError("pipeline workspace must be absolute")
        workspace = Path(raw_workspace).resolve(strict=True)
        if not workspace.is_dir():
            raise ValueError("expected a directory workspace")
        spec = fields(
            request.get("spec"),
            TrainingConfig.__dataclass_fields__.keys()
            | {"dataset", "config", "output", "resume", "mode"},
        )
        if spec.get("mode", "scratch") != "scratch":
            raise ValueError("pipeline requires scratch training")
        self.training = TrainingConfig.parse({"activation_checkpointing": True, **spec})
        resume = boolean(spec, "resume")
        self.dataset = open_dataset(workspace, spec.get("dataset"))
        digest = sha256_file(file_path(self.dataset.path, "manifest.json"))
        if request.get("dataset_sha256") != digest or not self.dataset.rows("train"):
            raise ValueError("pipeline dataset mismatch or empty training split")
        self.model_config = _model_config(spec, self.dataset)
        start = integer(request, "start", rank, self.model_config.n_layers - (world - rank))
        end = integer(request, "end", start + 1, self.model_config.n_layers - (world - rank - 1))
        self.first, self.last = rank == 0, rank == world - 1
        if self.first != (start == 0) or self.last != (end == self.model_config.n_layers):
            raise ValueError("pipeline partition disagrees with rank")
        self._admit(request, end - start)
        fingerprint = request.get("fingerprint")
        if not isinstance(fingerprint, str) or not 1 <= len(fingerprint) <= 256:
            raise ValueError("invalid pipeline fingerprint")
        metadata = {
            "version": 1,
            "rank": rank,
            "world_size": world,
            "start": start,
            "end": end,
            "fingerprint": fingerprint,
            "dataset_sha256": digest,
            "threads": threads,
            "torch_version": str(torch.__version__),
            "training": asdict(self.training),
            "model_config": asdict(self.model_config),
        }
        output = workspace_path(workspace, spec.get("output"), must_exist=False)
        stage_dir = workspace_path(output, f"stage-{rank}", must_exist=False)
        if not resume or not stage_dir.exists():
            with atomic_directory(stage_dir) as staged:
                write_json(staged / "run.json", metadata)
                (staged / "checkpoints").mkdir()
        stack.enter_context(checkpoints.lock_run(stage_dir))
        run = file_path(stage_dir, "run.json")
        if read_json(run) != metadata:
            raise ValueError("pipeline resume differs from the recorded partition")
        self.fingerprint = sha256_file(run)
        self.directory = workspace_path(stage_dir, "checkpoints")
        self.stage = Stage(self.model_config, self.training, start, end)
        self.state = TrainingState()
        self.batches = None
        self.pending: deque[tuple[int, ...]] = deque()
        self.examples = self.tokens = 0
        self.terminal_batches = 0
        self.saved = self.committed = 0
        self.export_path: Path | None = None
        self.started = time.process_time()

    def _admit(self, request: dict, layers: int) -> None:
        # Recheck the local allocation before constructing any model tensors.
        model = self.model_config
        width = model.d_model
        tokens = self.training.batch_size * self.dataset.block_size
        hidden = tokens * width * 4
        if hidden > _MAX_TENSOR:
            raise ValueError("pipeline tensor exceeds 64 MiB")
        parameters = layers * (4 * width**2 + 2 * width * model.d_ff + 9 * width + model.d_ff)
        if self.first:
            parameters += (model.vocab_size + model.block_size) * width
        if self.last:
            parameters += (model.vocab_size + 2) * width
        scratch = (
            4 * tokens * (10 * width + 3 * model.d_ff + 3 * self.dataset.block_size * model.n_heads)
        )
        retained = hidden if self.training.activation_checkpointing else scratch
        logits = 16 * tokens * model.vocab_size if self.last else 0
        minimum = (
            24 * parameters + scratch + self.training.grad_accum * (layers * retained + logits)
        )
        estimate = integer(request, "estimated_bytes", 1, 2**64 - 1)
        available = available_memory()
        # The coordinator's estimate already includes interpreter startup.
        if (
            estimate < minimum
            or available is None
            or max(minimum, estimate - rss_bytes()) > available
        ):
            raise ValueError("invalid or unaffordable pipeline memory estimate")

    def _validate(self, data: object, step: int) -> TrainingState:
        if step < 1 or (step % self.training.checkpoint_every and step != self.training.steps):
            raise ValueError("invalid pipeline checkpoint step")
        return TrainingState.parse(data, step, self.dataset, self.training)

    def inventory(self) -> dict:
        # Keep only step numbers. Each candidate's tensors go out of scope before
        # the next one is inspected. Selection requires all ranks to agree.
        checkpoints.clear_abandoned_staging(self.directory)
        candidates = checkpoints.directories(self.directory)
        valid = []
        for path in candidates:
            try:
                checkpoints.load_validated(
                    path,
                    self.stage.model,
                    self.stage.optimizer,
                    self.stage.scheduler,
                    self.fingerprint,
                    self._validate,
                    {"rng"},
                )
            except checkpoints.INVALID_CHECKPOINT:
                continue
            valid.append(int(path.name.removeprefix("step-")))
        if candidates and not valid:
            raise ValueError("no valid pipeline checkpoint for this partition")
        inventory = {
            "checkpoints": valid,
            "has_checkpoints": bool(candidates),
            "torch_version": str(torch.__version__),
        }

        # Old coordinators require the exact original inventory schema. A new
        # coordinator opts in on process launch without changing the init frame.
        if self.last and os.environ.get("PARACORE_PIPELINE_TERMINAL") == "1":
            inventory["terminal"] = True
        return inventory

    def restore(self, request: dict) -> dict:
        if self.batches is not None:
            raise ValueError("pipeline partition already restored")
        step = integer(request, "step", 0, self.training.steps)
        if step:
            _, state = checkpoints.restore(
                self.directory,
                self.stage.model,
                self.stage.optimizer,
                self.stage.scheduler,
                run_fingerprint=self.fingerprint,
                validate_state=self._validate,
                on_invalid=lambda *_: None,
                selected_step=step,
            )
            self.state = TrainingState(**state)
        # A peer can have a newer local step following interruption during the
        # collective save. Preserve it outside the namespace used for replay.
        for path in checkpoints.directories(self.directory):
            if int(path.name.removeprefix("step-")) > step:
                path.rename(self.directory / f".superseded-{path.name}-{uuid.uuid4().hex}")
                sync_directory(self.directory)
        self.saved = self.committed = step
        self.batches = self.dataset.batches(
            "train", self.training.batch_size, start=self.state.examples, cycle=True
        )
        return {
            "examples": self.state.examples,
            "tokens": self.state.tokens,
            "loss": self.state.loss,
        }

    def _forward(self, data: bytearray) -> tuple[dict, bytes]:
        if (
            self.state.step >= self.training.steps
            or self.saved != self.committed
            or (
                self.state.step % self.training.checkpoint_every == 0
                and self.saved != self.state.step
            )
        ):
            raise ValueError("cannot advance pipeline before commit or after completion")
        if self.first and data:
            raise ValueError("unexpected activation for first stage")
        batch = next(self.batches)
        labels = batch[:, 1:]
        pad = self.dataset.pad_token_id
        tokens = int(labels.ne(pad).sum().item())
        shape = (*labels.shape, self.model_config.d_model)
        x = batch[:, :-1] if self.first else _tensor(data, shape)
        output = self.stage.forward(x, labels if self.last else None, pad)
        self.pending.append(shape)
        self.examples += len(batch)
        self.tokens += tokens
        return {
            "examples": len(batch),
            "tokens": tokens,
            "loss": float(output) if self.last else 0.0,
        }, (b"" if self.last else _bytes(output))

    def _backward(self, data: bytearray) -> bytes:
        if not self.pending or (self.last and data):
            raise ValueError("unexpected pipeline gradient")
        shape = self.pending.popleft()
        gradient = self.stage.backward(None if self.last else _tensor(data, shape))
        return b"" if self.first else _bytes(gradient)

    def _terminal(self, data: bytearray) -> tuple[dict, bytes]:
        # The final partition differentiates its own scalar loss. No downstream
        # input is needed, so return its gradient in the same exchange.
        if not self.last or self.pending or (self.examples and not self.terminal_batches):
            raise ValueError("expected an unmixed terminal accumulation window")
        result, _ = self._forward(data)
        gradient = self._backward(bytearray())
        self.terminal_batches += 1
        result["squared_norm"] = (
            self.stage.normalize(self.tokens)
            if self.terminal_batches == self.training.grad_accum
            else None
        )
        return result, gradient

    def _step(self, request: dict) -> dict:
        state = self.state
        step = integer(request, "step", state.step + 1, state.step + 1)
        expected_examples = state.examples + self.examples
        expected_tokens = state.tokens + self.tokens
        integer(request, "examples", expected_examples, expected_examples)
        integer(request, "tokens", expected_tokens, expected_tokens)
        loss = number(request, "loss", 0, 1e30, math.nan)
        self.stage.step(number(request, "clip", 0, 1, math.nan))
        state.examples, state.tokens, state.step, state.loss = (
            expected_examples,
            expected_tokens,
            step,
            loss,
        )
        self.examples = self.tokens = self.terminal_batches = 0
        resident = rss_bytes()
        state.peak_rss_bytes = max(state.peak_rss_bytes, resident)
        state.cpu_seconds = time.process_time() - self.started
        return {"rss_bytes": resident, "cpu_seconds": state.cpu_seconds}

    def _save(self) -> None:
        step = self.state.step
        if (
            self.examples
            or step <= self.saved
            or (step % self.training.checkpoint_every and step != self.training.steps)
        ):
            raise ValueError("unexpected checkpoint publication")
        # A failed save on another rank must never prune the last common step.
        checkpoints.save(
            self.directory,
            self.stage.model,
            self.stage.optimizer,
            self.stage.scheduler,
            asdict(self.state),
            None,
            self.fingerprint,
        )
        self.saved = step

    def _export(self) -> dict:
        if self.committed != self.training.steps:
            raise ValueError("pipeline export requires final committed checkpoint")
        directory = workspace_path(self.directory, f"step-{self.committed:08}")
        self.export_path = file_path(directory, "model.safetensors")
        digest = sha256_file(self.export_path)
        if read_json(file_path(directory, "manifest.json"))["files"]["model.safetensors"] != digest:
            raise ValueError("pipeline export integrity check failed")
        return {"bytes": self.export_path.stat().st_size, "sha256": digest}

    def command(self, op: str, request: dict, data: bytearray) -> tuple[dict, bytes]:
        if op == "restore":
            return self.restore(request), b""
        if self.batches is None:
            raise ValueError("restore pipeline partition before training")
        if op == "terminal":
            return self._terminal(data)
        if self.terminal_batches and op in ("forward", "backward", "normalize"):
            raise ValueError("cannot mix terminal and separate pipeline commands")
        if op == "forward":
            return self._forward(data)
        if op == "backward":
            return {}, self._backward(data)
        if op == "normalize":
            tokens = integer(request, "tokens", self.tokens, self.tokens)
            return {"squared_norm": self.stage.normalize(tokens)}, b""
        if op == "step":
            return self._step(request), b""
        if op == "save":
            self._save()
            return {}, b""
        if op == "commit":
            integer(request, "step", max(self.saved, 1), self.saved)
            checkpoints.prune(self.directory, self.training.keep_checkpoints)
            self.committed = self.saved
            return {}, b""
        if op == "export":
            return self._export(), b""
        if op == "read" and self.export_path is not None:
            path = file_path(self.export_path.parent, self.export_path.name)
            offset = integer(request, "offset", 0, path.stat().st_size - 1)
            with path.open("rb") as stream:
                stream.seek(offset)
                return {}, stream.read(_EXPORT_CHUNK)
        raise ValueError("unexpected pipeline command")


def serve(source: BinaryIO, destination: BinaryIO) -> None:
    with ExitStack() as stack:
        op, request, _ = _receive(source)
        if op != "init":
            raise ValueError("expected pipeline init")
        peer = Peer(request, stack)
        _send(destination, peer.inventory())
        while True:
            op, request, data = _receive(source)
            if op == "close":
                _send(destination, {})
                return
            result, payload = peer.command(op, request, data)
            _send(destination, result, payload)
            del data, payload


def main() -> int:
    os.umask(0o077)
    # Reserve a descriptor for the binary protocol. Native-library diagnostics
    # must never be interleaved with tensors on stdout.
    with os.fdopen(os.dup(sys.stdout.fileno()), "wb") as protocol:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        try:
            if (
                sys.byteorder != "little"
                or torch.version.cuda is not None
                or torch.version.hip is not None
            ):
                raise ValueError("pipeline requires little-endian CPU PyTorch")
            torch.set_num_interop_threads(1)
            serve(sys.stdin.buffer, protocol)
            return 0
        except (EOFError, BrokenPipeError):
            return 1
        except Exception as error:  # noqa: BLE001 - protocol error boundary
            _send(protocol, {"error": str(error)[:4096] or type(error).__name__})
            return 1


if __name__ == "__main__":
    sys.exit(main())
