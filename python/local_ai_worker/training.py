"""Token-weighted causal language model optimization on CPU."""

import math
import shutil
import time
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import Tensor, optim
from torch.nn import functional as F

from . import checkpoints
from .batches import PackedDataset, open_dataset
from .config import boolean, fields, integer, number
from .model import (
    Decoder,
    ModelConfig,
    admit_model,
    load_model,
    save_model,
    verify_model,
)
from .paths import (
    atomic_directory,
    file_path,
    read_json,
    sha256_file,
    workspace_path,
    write_json,
)
from .resources import peak_rss_bytes, rss_bytes


@dataclass(frozen=True)
class TrainingConfig:
    steps: int
    batch_size: int
    grad_accum: int
    learning_rate: float
    warmup_steps: int
    weight_decay: float
    seed: int
    activation_checkpointing: bool
    checkpoint_every: int
    keep_checkpoints: int

    @classmethod
    def parse(cls, spec: dict) -> "TrainingConfig":
        steps = integer(spec, "steps", 1, 99_999_999)
        return cls(
            steps=steps,
            batch_size=integer(spec, "batch_size", 1, 4096, 1),
            grad_accum=integer(spec, "grad_accum", 1, 4096, 1),
            learning_rate=number(spec, "learning_rate", 1e-10, 1, 0.0003),
            warmup_steps=integer(spec, "warmup_steps", 0, steps, 0),
            weight_decay=number(spec, "weight_decay", 0, 1, 0.01),
            seed=integer(spec, "seed", 0, 2**63 - 1, 0),
            activation_checkpointing=boolean(spec, "activation_checkpointing"),
            checkpoint_every=integer(spec, "checkpoint_every", 1, 99_999_999, 1),
            keep_checkpoints=integer(spec, "keep_checkpoints", 1, 1000, 2),
        )


@dataclass
class TrainingState:
    step: int = 0
    examples: int = 0
    tokens: int = 0
    loss: float = 0.0
    seconds: float = 0.0
    cpu_seconds: float = 0.0
    rss_byte_seconds: float = 0.0
    peak_rss_bytes: int = 0

    @classmethod
    def parse(cls, raw: object, step: int, dataset: PackedDataset, config: TrainingConfig):
        state = fields(raw, cls.__dataclass_fields__.keys())
        if state.keys() != cls.__dataclass_fields__.keys():
            raise ValueError("incomplete training state")
        integer(state, "step", step, min(step, config.steps))
        maximum_examples = step * config.batch_size * config.grad_accum
        examples = integer(state, "examples", step * config.grad_accum, maximum_examples)
        integer(state, "tokens", step, examples * dataset.block_size)
        integer(state, "peak_rss_bytes", 1, 2**63 - 1)
        for field in ("loss", "seconds", "cpu_seconds", "rss_byte_seconds"):
            number(state, field, 0, 1e30, 0)
        return cls(**state)


def _model_config(spec: dict, dataset: PackedDataset) -> ModelConfig:
    requested = spec.get("config", {})
    if not isinstance(requested, dict):
        raise TypeError("config must be an object")
    config = ModelConfig.parse(
        {"vocab_size": dataset.vocab_size, "block_size": dataset.block_size} | requested
    )
    _compatible(config, dataset)
    return config


def _compatible(config: ModelConfig, dataset: PackedDataset) -> None:
    if config.vocab_size != dataset.vocab_size or config.block_size < dataset.block_size:
        raise ValueError("model vocabulary size or context is incompatible with dataset")


def _admit_training(model: ModelConfig, dataset: PackedDataset, config: TrainingConfig) -> None:
    tokens = config.batch_size * dataset.block_size
    layers = 1 if config.activation_checkpointing else model.n_layers
    logits_and_loss = 16 * tokens * model.vocab_size
    activations = 4 * tokens * (10 * model.d_model + 3 * model.d_ff) * layers
    attention = 4 * tokens * dataset.block_size * model.n_heads * layers
    admit_model(model, multiplier=5, extra_bytes=logits_and_loss + activations + attention)


def _schedule(optimizer: optim.Optimizer, config: TrainingConfig) -> optim.lr_scheduler.LambdaLR:
    def factor(step: int) -> float:
        if step < config.warmup_steps:
            return (step + 1) / config.warmup_steps
        decay_steps = max(1, config.steps - config.warmup_steps)
        return max(0.0, (config.steps - step) / decay_steps)

    return optim.lr_scheduler.LambdaLR(optimizer, factor)


def _update(
    model: Decoder,
    optimizer: optim.Optimizer,
    scheduler: optim.lr_scheduler.LambdaLR,
    batches: Iterator[Tensor],
    config: TrainingConfig,
    state: TrainingState,
    pad: int,
) -> None:
    started = time.monotonic()
    cpu_started = time.process_time()
    loss_sum, target_count = 0.0, 0
    optimizer.zero_grad(set_to_none=True)
    for _ in range(config.grad_accum):
        batch = next(batches)
        labels = batch[:, 1:].reshape(-1)
        non_padding = int(labels.ne(pad).sum().item())
        state.examples += len(batch)
        if not non_padding:
            continue
        logits = model(batch[:, :-1])
        loss = F.cross_entropy(
            logits.reshape(-1, model.config.vocab_size),
            labels,
            ignore_index=pad,
            reduction="sum",
        )
        loss.backward()
        loss_sum += float(loss.detach())
        target_count += non_padding
    if not target_count or not math.isfinite(loss_sum):
        raise ValueError("training update has no non-padding targets or has non-finite loss")
    for parameter in model.parameters():
        if parameter.grad is not None:
            parameter.grad.div_(target_count)
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, error_if_nonfinite=True)
    optimizer.step()
    scheduler.step()
    state.step += 1
    state.tokens += target_count
    state.loss = loss_sum / target_count
    elapsed = time.monotonic() - started
    state.seconds += elapsed
    state.rss_byte_seconds += rss_bytes() * elapsed
    state.cpu_seconds += time.process_time() - cpu_started
    state.peak_rss_bytes = max(peak_rss_bytes(), state.peak_rss_bytes)


def _metrics(state: TrainingState, steps: int) -> dict:
    return {
        **asdict(state),
        "steps": steps,
        "tokens_per_second": state.tokens / max(state.seconds, 1e-9),
        "steps_per_second": state.step / max(state.seconds, 1e-9),
        "peak_rss_bytes": max(state.peak_rss_bytes, peak_rss_bytes()),
        "average_rss_bytes": state.rss_byte_seconds / max(state.seconds, 1e-9),
    }


def train(workspace: Path, spec: dict, progress: Callable[[dict], None]) -> dict:
    fields(
        spec,
        TrainingConfig.__dataclass_fields__.keys()
        | {"dataset", "output", "config", "model", "mode", "resume"},
    )
    if spec.get("mode", "scratch") != "scratch":
        raise ValueError("this training operation requires scratch mode")
    config = TrainingConfig.parse(spec)
    resume = boolean(spec, "resume")
    dataset = open_dataset(workspace, spec.get("dataset"))
    if not dataset.rows("train"):
        raise ValueError("dataset has no training rows")
    output = workspace_path(workspace, spec.get("output"), must_exist=False)
    model_path = workspace_path(workspace, spec["model"]) if "model" in spec else None
    if model_path is not None and "config" in spec:
        raise ValueError("model and config are mutually exclusive")
    torch.manual_seed(config.seed)
    torch.use_deterministic_algorithms(True)
    model_config, base = (
        verify_model(model_path) if model_path is not None else (_model_config(spec, dataset), None)
    )
    _compatible(model_config, dataset)
    _admit_training(model_config, dataset, config)
    model = load_model(model_path) if model_path is not None else Decoder(model_config)
    model.train()
    model.activation_checkpointing = config.activation_checkpointing
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
        foreach=False,
    )
    scheduler = _schedule(optimizer, config)
    run_metadata = {
        "version": 1,
        "output": output.relative_to(workspace).as_posix(),
        "dataset": {
            "path": spec["dataset"],
            "manifest": sha256_file(file_path(dataset.path, "manifest.json")),
        },
        "base_model": {"path": spec.get("model"), "metadata": base},
        "config": asdict(config),
        "model_config": asdict(model_config),
        "mode": "scratch",
        "threads": torch.get_num_threads(),
        "torch_version": str(torch.__version__),
    }
    if not resume:
        with atomic_directory(output) as staged:
            write_json(staged / "run.json", run_metadata)
            (staged / "checkpoints").mkdir()
    with checkpoints.lock_run(output):
        if read_json(file_path(output, "run.json")) != run_metadata:
            raise ValueError("resume request differs from the recorded training run")
        return _run_training(
            workspace,
            output,
            model,
            optimizer,
            scheduler,
            dataset,
            config,
            resume,
            progress,
        )


def _run_training(
    workspace: Path,
    output: Path,
    model: Decoder,
    optimizer: optim.Optimizer,
    scheduler: optim.lr_scheduler.LambdaLR,
    dataset: PackedDataset,
    config: TrainingConfig,
    resume: bool,
    progress: Callable[[dict], None],
) -> dict:
    def relative(path: Path) -> str:
        return path.relative_to(workspace).as_posix()

    state = TrainingState()
    run_fingerprint = sha256_file(file_path(output, "run.json"))
    directory = workspace_path(output, "checkpoints")
    current = None
    if resume:
        current, restored = checkpoints.restore(
            directory,
            model,
            optimizer,
            scheduler,
            run_fingerprint=run_fingerprint,
            validate_state=lambda data, step: TrainingState.parse(data, step, dataset, config),
            on_invalid=lambda path, reason: progress(
                {"checkpoint_rejected": relative(path), "checkpoint_error": reason}
            ),
        )
        if restored is not None:
            state = TrainingState(**restored)
            progress(
                {
                    **_metrics(state, config.steps),
                    "checkpoint": relative(current),
                    "resumed": True,
                }
            )
    batches = dataset.batches("train", config.batch_size, cycle=True, start=state.examples)
    for _ in range(state.step, config.steps):
        _update(model, optimizer, scheduler, batches, config, state, dataset.pad_token_id)
        metrics = _metrics(state, config.steps)
        if state.step % config.checkpoint_every == 0 or state.step == config.steps:
            started = time.monotonic()
            current = checkpoints.save(
                directory,
                model,
                optimizer,
                scheduler,
                asdict(state),
                config.keep_checkpoints,
                run_fingerprint,
            )
            metrics["checkpoint"] = relative(current)
            metrics["checkpoint_seconds"] = time.monotonic() - started
        progress(metrics)
    if current is None:
        raise RuntimeError("training ended without a committed checkpoint")
    model_directory = workspace_path(output, "model", must_exist=False)
    for abandoned in output.glob(".model-*"):
        if abandoned.is_dir() and not abandoned.is_symlink():
            shutil.rmtree(abandoned)
    if model_directory.exists():
        _verify_published_model(model, model_directory, dataset)
    else:
        with atomic_directory(model_directory) as staged:
            save_model(model, staged, tokenizer=dataset.tokenizer)
    return {
        **_metrics(state, config.steps),
        "model": relative(model_directory),
        "checkpoint": relative(current),
    }


def _verify_published_model(model: Decoder, path: Path, dataset: PackedDataset) -> None:
    config, metadata = verify_model(path)
    actual = load_file(file_path(path, "model.safetensors"), device="cpu")
    expected = model.state_dict()
    if (
        config != model.config
        or metadata["files"].get("tokenizer.json") != sha256_file(dataset.tokenizer)
        or actual.keys() != expected.keys()
        or any(not torch.equal(tensor, expected[name]) for name, tensor in actual.items())
    ):
        raise ValueError("published model does not match the completed checkpoint")
