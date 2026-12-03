"""Token-weighted causal language model optimization on CPU."""

import math
import time
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import Tensor, optim
from torch.nn import functional as F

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
from .paths import atomic_directory, workspace_path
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
    if (
        config.vocab_size != dataset.vocab_size
        or config.block_size < dataset.block_size
    ):
        raise ValueError(
            "model vocabulary size or context is incompatible with dataset"
        )


def _admit_training(
    model: ModelConfig, dataset: PackedDataset, config: TrainingConfig
) -> None:
    tokens = config.batch_size * dataset.block_size
    layers = 1 if config.activation_checkpointing else model.n_layers
    logits_and_loss = 16 * tokens * model.vocab_size
    activations = 4 * tokens * (10 * model.d_model + 3 * model.d_ff) * layers
    attention = 4 * tokens * dataset.block_size * model.n_heads * layers
    admit_model(
        model, multiplier=5, extra_bytes=logits_and_loss + activations + attention
    )


def _schedule(
    optimizer: optim.Optimizer, config: TrainingConfig
) -> optim.lr_scheduler.LambdaLR:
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
        raise ValueError(
            "training update has no non-padding targets or has non-finite loss"
        )
    for parameter in model.parameters():
        if parameter.grad is not None:
            parameter.grad.div_(target_count)
    torch.nn.utils.clip_grad_norm_(
        model.parameters(), max_norm=1.0, error_if_nonfinite=True
    )
    optimizer.step()
    scheduler.step()
    state.step += 1
    state.tokens += target_count
    state.loss = loss_sum / target_count
    elapsed = time.monotonic() - started
    state.seconds += elapsed
    state.rss_byte_seconds += rss_bytes() * elapsed
    state.cpu_seconds += time.process_time() - cpu_started


def _metrics(state: TrainingState, steps: int) -> dict:
    return {
        **asdict(state),
        "steps": steps,
        "tokens_per_second": state.tokens / max(state.seconds, 1e-9),
        "steps_per_second": state.step / max(state.seconds, 1e-9),
        "peak_rss_bytes": peak_rss_bytes(),
        "average_rss_bytes": state.rss_byte_seconds / max(state.seconds, 1e-9),
    }


def train(workspace: Path, spec: dict, progress: Callable[[dict], None]) -> dict:
    fields(
        spec,
        TrainingConfig.__dataclass_fields__.keys()
        | {"dataset", "output", "config", "model", "mode"},
    )
    if spec.get("mode", "scratch") != "scratch":
        raise ValueError("this training operation requires scratch mode")
    config = TrainingConfig.parse(spec)
    dataset = open_dataset(workspace, spec.get("dataset"))
    if not dataset.rows("train"):
        raise ValueError("dataset has no training rows")
    output = workspace_path(workspace, spec.get("output"), must_exist=False)
    model_path = workspace_path(workspace, spec["model"]) if "model" in spec else None
    if model_path is not None and "config" in spec:
        raise ValueError("model and config are mutually exclusive")
    torch.manual_seed(config.seed)
    torch.use_deterministic_algorithms(True)
    model_config = (
        verify_model(model_path)[0]
        if model_path is not None
        else _model_config(spec, dataset)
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
    state = TrainingState()
    batches = dataset.batches("train", config.batch_size, cycle=True)
    with atomic_directory(output) as staged:
        for _ in range(config.steps):
            _update(
                model,
                optimizer,
                scheduler,
                batches,
                config,
                state,
                dataset.pad_token_id,
            )
            progress(_metrics(state, config.steps))
        model_directory = staged / "model"
        model_directory.mkdir()
        save_model(model, model_directory, tokenizer=dataset.tokenizer)
    return {
        **_metrics(state, config.steps),
        "model": f"{output.relative_to(workspace)}/model",
    }
