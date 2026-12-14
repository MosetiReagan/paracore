"""Token-weighted causal language model optimization on CPU."""

from __future__ import annotations

import math
import shutil
import time
from collections.abc import Callable, Iterator
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from safetensors.torch import load_file
from torch import Tensor, optim
from torch.nn import functional as F

from . import checkpoints, cpu_tuning, qlora
from .adapters import LoRAConfig, adapter_tensors, add_adapters, read_adapter, save_adapter
from .batches import PackedDataset, open_dataset
from .config import boolean, fields, integer, number
from .model import (
    Decoder,
    ModelConfig,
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
from .qwen import QwenConfig, QwenDecoder, load_qwen
from .resources import available_memory, peak_rss_bytes, rss_bytes

if TYPE_CHECKING:
    from torch.nn.parallel import DistributedDataParallel

    from .distributed import GlooRank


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
    def parse(cls, spec: dict) -> TrainingConfig:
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
    def parse(
        cls,
        raw: object,
        step: int,
        dataset: PackedDataset,
        config: TrainingConfig,
        world_size: int = 1,
    ) -> TrainingState:
        state = fields(raw, cls.__dataclass_fields__.keys())
        if state.keys() != cls.__dataclass_fields__.keys():
            raise ValueError("incomplete training state")
        integer(state, "step", step, min(step, config.steps))
        maximum_examples = step * config.batch_size * config.grad_accum * world_size
        examples = integer(state, "examples", step * config.grad_accum, maximum_examples)
        integer(state, "tokens", step, examples * dataset.block_size)
        integer(state, "peak_rss_bytes", 1, 2**63 - 1)
        for field in ("loss", "seconds", "cpu_seconds", "rss_byte_seconds"):
            number(state, field, 0, 1e30, 0)
        return cls(**state)


def _model_config(spec: dict, dataset: PackedDataset) -> ModelConfig:
    if "pretrained" in dataset.manifest:
        raise ValueError("pretrained datasets require qlora training mode")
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


def _training_bytes(
    model: ModelConfig,
    dataset: PackedDataset,
    config: TrainingConfig,
    lora: LoRAConfig | None,
    world_size: int,
) -> int:
    tokens = config.batch_size * dataset.block_size
    layers = 1 if config.activation_checkpointing else model.n_layers
    logits_and_loss = 16 * tokens * model.vocab_size
    activations = 4 * tokens * (10 * model.d_model + 3 * model.d_ff) * layers
    # Attention may hold scores, probabilities and their gradients. A checkpoint
    # retains block inputs across the full depth, even with one active block.
    attention = 3 * 4 * tokens * dataset.block_size * model.n_heads * layers
    retained = 4 * tokens * model.d_model * model.n_layers if config.activation_checkpointing else 0
    multiplier = 3 if lora else 5
    adapter_bytes = 6 * model.n_layers * model.d_model * lora.rank * 20 if lora else 0
    return (
        model.parameter_count() * 4 * multiplier
        + logits_and_loss
        + activations
        + attention
        + retained
        + adapter_bytes
        + tokens * 16 * world_size
    )


def _schedule(optimizer: optim.Optimizer, config: TrainingConfig) -> optim.lr_scheduler.LambdaLR:
    def factor(step: int) -> float:
        if step < config.warmup_steps:
            return (step + 1) / config.warmup_steps
        decay_steps = max(1, config.steps - config.warmup_steps)
        return max(0.0, (config.steps - step) / decay_steps)

    return optim.lr_scheduler.LambdaLR(optimizer, factor)


def _update(
    model: Decoder | QwenDecoder,
    optimizer: optim.Optimizer,
    scheduler: optim.lr_scheduler.LambdaLR,
    batches: Iterator[Tensor],
    config: TrainingConfig,
    state: TrainingState,
    pad: int,
    collective: GlooRank | None = None,
    parallel: DistributedDataParallel | None = None,
) -> None:
    started = time.monotonic()
    cpu_started = time.process_time()
    loss_sum, target_count = 0.0, 0
    optimizer.zero_grad(set_to_none=True)
    for microbatch in range(config.grad_accum):
        batch = next(batches)
        state.examples += len(batch)
        if collective is not None:
            batch = collective.batch(batch, config.batch_size)
        labels = batch[:, 1:].reshape(-1)
        non_padding = int(labels.ne(pad).sum().item())
        if not non_padding and parallel is None:
            continue
        # Forward must also run inside no_sync. Even an empty/all-padding rank
        # participates in backward so that the final microbatch reduces every
        # bucket on every rank. Its summed cross entropy and gradients are zero.
        accumulation = (
            parallel.no_sync()
            if parallel is not None and microbatch < config.grad_accum - 1
            else nullcontext()
        )
        with accumulation:
            inputs = batch[:, :-1]
            if pad < 0:
                # Right padding is never part of a real token's causal prefix.
                inputs = inputs.masked_fill(inputs == pad, 0)
            logits = (parallel if parallel is not None else model)(inputs)
            loss = F.cross_entropy(
                logits.reshape(-1, model.config.vocab_size),
                labels,
                ignore_index=pad,
                reduction="sum",
            )
            loss.backward()
        loss_sum += float(loss.detach())
        target_count += non_padding
    if collective is not None:
        loss_sum, target_count = collective.reduce(loss_sum, target_count)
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
    resident = rss_bytes()
    state.rss_byte_seconds += resident * elapsed
    state.cpu_seconds += time.process_time() - cpu_started
    state.peak_rss_bytes = max(peak_rss_bytes(), resident, state.peak_rss_bytes)


def _metrics(state: TrainingState, steps: int) -> dict:
    peak_rss = max(state.peak_rss_bytes, peak_rss_bytes())
    average_rss = state.rss_byte_seconds / max(state.seconds, 1e-9)
    # A weighted average cannot exceed its peak; float accumulation can exceed that bound slightly.
    average_rss = min(average_rss, float(peak_rss))
    return {
        **asdict(state),
        "steps": steps,
        "tokens_per_second": state.tokens / max(state.seconds, 1e-9),
        "steps_per_second": state.step / max(state.seconds, 1e-9),
        "peak_rss_bytes": peak_rss,
        "average_rss_bytes": average_rss,
    }


def train(workspace: Path, spec: dict, progress: Callable[[dict], None]) -> dict:
    original_threads = torch.get_num_threads()
    try:
        return _train(workspace, spec, progress)
    finally:
        if torch.get_num_threads() != original_threads:
            torch.set_num_threads(original_threads)


def _train(
    workspace: Path,
    spec: dict,
    progress: Callable[[dict], None],
    *,
    collective: GlooRank | None = None,
) -> dict:
    fields(
        spec,
        TrainingConfig.__dataclass_fields__.keys()
        | {"dataset", "output", "config", "model", "mode", "resume", "lora_rank", "lora_alpha"}
        | ({"optimize_cpu"} if collective is None else set()),
    )
    mode = spec.get("mode", "scratch")
    if mode not in ("scratch", "continued", "full", "lora", "qlora"):
        raise ValueError("training mode must be scratch, continued, full, lora or qlora")
    if mode not in ("lora", "qlora") and ({"lora_rank", "lora_alpha"} & spec.keys()):
        raise ValueError("adapter settings require lora or qlora training mode")
    config = TrainingConfig.parse(spec)
    resume = boolean(spec, "resume")
    dataset = open_dataset(workspace, spec.get("dataset"))
    if not dataset.rows("train"):
        raise ValueError("dataset has no training rows")
    output = workspace_path(workspace, spec.get("output"), must_exist=False)
    model_path = workspace_path(workspace, spec["model"]) if "model" in spec else None
    if mode != "scratch" and model_path is None:
        raise ValueError(f"{mode} training requires an initialized model")
    if model_path is not None and "config" in spec:
        raise ValueError("model and config are mutually exclusive")
    torch.manual_seed(config.seed)
    torch.use_deterministic_algorithms(True)
    if mode == "qlora":
        model_config, base, tokenizer = qlora.inspect_base(model_path, dataset, progress)
        del tokenizer
    else:
        if "pretrained" in dataset.manifest:
            raise ValueError("pretrained datasets require qlora training mode")
        model_config, base = (
            verify_model(model_path)
            if model_path is not None
            else (_model_config(spec, dataset), None)
        )
    _compatible(model_config, dataset)
    if (
        base is not None
        and "tokenizer.json" in base["files"]
        and base["files"]["tokenizer.json"] != sha256_file(dataset.tokenizer)
    ):
        raise ValueError("model tokenizer differs from the prepared dataset tokenizer")
    lora = LoRAConfig.parse(spec, model_config.d_model) if mode in ("lora", "qlora") else None
    world_size = collective.world_size if collective is not None else 1

    def estimate(candidate: TrainingConfig) -> int:
        if isinstance(model_config, QwenConfig):
            return qlora.estimate_bytes(
                model_config,
                lora,
                candidate.batch_size,
                dataset.block_size,
                training=True,
                checkpoint=candidate.activation_checkpointing,
            )
        return _training_bytes(model_config, dataset, candidate, lora, world_size)

    cpu_request = None
    cpu_plan = None
    if boolean(spec, "optimize_cpu"):
        limit = torch.get_num_threads()
        cpu_request = {"config": asdict(config), "threads": limit}
        recorded = read_json(file_path(output, "run.json")) if resume else None
        if resume and (
            not isinstance(recorded, dict) or recorded.get("cpu_request") != cpu_request
        ):
            raise ValueError("resume request differs from the recorded CPU training run")
        config, threads = cpu_tuning.resolve(
            config, dataset.rows("train"), limit, available_memory(), estimate, recorded
        )
        if threads != limit:
            torch.set_num_threads(threads)
        cpu_plan = {
            "threads": threads,
            "batch_size": config.batch_size,
            "grad_accum": config.grad_accum,
            "activation_checkpointing": config.activation_checkpointing,
            "estimated_bytes": estimate(config),
        }

    needed = estimate(config)
    if (available := available_memory()) is not None and needed > available:
        raise ValueError(
            f"estimated model allocation ({needed} bytes) exceeds available RAM ({available} bytes)"
        )
    if isinstance(model_config, QwenConfig):
        if not resume and output.exists():
            raise FileExistsError(f"artifact already exists: {output.name}")
        model = load_qwen(model_path, model_config, base, lora, progress)
    else:
        model = load_model(model_path) if model_path is not None else Decoder(model_config)
        if lora is not None:
            add_adapters(model, lora)
    model.train()
    model.activation_checkpointing = config.activation_checkpointing
    optimizer = optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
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
        "mode": mode,
        "lora": asdict(lora) if lora is not None else None,
        "threads": torch.get_num_threads(),
        "torch_version": str(torch.__version__),
    }

    if mode == "qlora":
        run_metadata["quantization"] = qlora.QUANTIZATION
    if cpu_request is not None:
        run_metadata["cpu_request"] = cpu_request

    def with_plan(data: dict) -> dict:
        return data if cpu_plan is None else data | {"cpu_plan": cpu_plan}

    def execute() -> dict:
        result = _run_training(
            workspace,
            output,
            model,
            optimizer,
            scheduler,
            dataset,
            config,
            resume,
            lambda event: progress(with_plan(event)),
            lambda: _publish_result(workspace, output, model, dataset, lora, base, model_path),
            collective,
        )
        return with_plan(result)

    if collective is not None:
        run_metadata["world_size"] = world_size
        # A resume/fresh disagreement would change the collective ordering.
        # Reducer identity is handshake-only: reject incompatible collectives
        # without changing existing run metadata or checkpoint fingerprints.
        collective.validate_run(
            run_metadata | {"resume": resume, "gradient_sync": "ddp-gloo-sum-v1"}
        )
        if not collective.leader:
            torch.manual_seed((config.seed + collective.rank) % (2**63))
            return execute()
    if not resume:
        with atomic_directory(output) as staged:
            write_json(staged / "run.json", run_metadata)
            (staged / "checkpoints").mkdir()
    with checkpoints.lock_run(output):
        if read_json(file_path(output, "run.json")) != run_metadata:
            raise ValueError("resume request differs from the recorded training run")
        return execute()


def _run_training(
    workspace: Path,
    output: Path,
    model: Decoder | QwenDecoder,
    optimizer: optim.Optimizer,
    scheduler: optim.lr_scheduler.LambdaLR,
    dataset: PackedDataset,
    config: TrainingConfig,
    resume: bool,
    progress: Callable[[dict], None],
    publish: Callable[[], dict],
    collective: GlooRank | None,
) -> dict:
    def relative(path: Path) -> str:
        return path.relative_to(workspace).as_posix()

    leader = collective is None or collective.leader
    world_size = collective.world_size if collective is not None else 1
    state = TrainingState()
    parallel = collective.wrap_model(model) if collective is not None else None
    if leader or resume:
        run_fingerprint = sha256_file(file_path(output, "run.json"))
        directory = workspace_path(output, "checkpoints")
    current = None
    if resume:

        def restore(selected_step: int | None = None) -> tuple[Path | None, dict | None]:
            return checkpoints.restore(
                directory,
                model,
                optimizer,
                scheduler,
                run_fingerprint=run_fingerprint,
                validate_state=lambda data, step: TrainingState.parse(
                    data,
                    step,
                    dataset,
                    config,
                    world_size,
                ),
                on_invalid=lambda path, reason: progress(
                    {"checkpoint_rejected": relative(path), "checkpoint_error": reason}
                ),
                world_size=world_size,
                rank=collective.rank if collective is not None else 0,
                selected_step=selected_step,
            )

        restored = None
        if leader:
            current, restored = restore()
        if collective is not None:
            selected_step = collective.broadcast_step(restored["step"] if restored else 0)
            if not leader and selected_step:
                current, restored = restore(selected_step)
            manifest_sha256 = (
                sha256_file(file_path(current, "manifest.json")) if current is not None else None
            )
            collective.validate_checkpoint(manifest_sha256)
        if restored is not None:
            state = TrainingState(**restored)
            if leader:
                progress(
                    {
                        **_metrics(state, config.steps),
                        "checkpoint": relative(current),
                        "resumed": True,
                    }
                )
        elif leader:
            progress(
                {
                    "step": 0,
                    "resumed": False,
                    "recovery": "original_initialization",
                    "recovery_reason": "No committed checkpoint exists; replaying the recorded initialization",
                }
            )
    batches = dataset.batches(
        "train",
        config.batch_size * world_size,
        cycle=True,
        start=state.examples,
    )
    for _ in range(state.step, config.steps):
        _update(
            model,
            optimizer,
            scheduler,
            batches,
            config,
            state,
            dataset.pad_token_id,
            collective,
            parallel,
        )
        metrics = _metrics(state, config.steps)
        if state.step % config.checkpoint_every == 0 or state.step == config.steps:
            started = time.monotonic()
            rng_states = collective.rng_states() if collective is not None else None
            if leader:
                current = checkpoints.save(
                    directory,
                    model,
                    optimizer,
                    scheduler,
                    asdict(state),
                    config.keep_checkpoints,
                    run_fingerprint,
                    rng_states,
                )
                metrics["checkpoint"] = relative(current)
                metrics["checkpoint_seconds"] = time.monotonic() - started
        # Every rank has its own supervisor deadlines. A follower must report
        # completed updates even though only rank 0 publishes artifacts.
        progress(metrics)
    result = _metrics(state, config.steps)
    if leader:
        if current is None:
            raise RuntimeError("training ended without a committed checkpoint")
        result.update(
            checkpoint=relative(current),
            trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
            **publish(),
        )
    if collective is not None:
        collective.barrier()
        result.update(rank=collective.rank, world_size=world_size)
    return result


def _publish_result(
    workspace: Path,
    output: Path,
    model: Decoder | QwenDecoder,
    dataset: PackedDataset,
    lora: LoRAConfig | None,
    base: dict | None,
    base_path: Path | None,
) -> dict:
    kind = "adapter" if lora is not None else "model"
    path = workspace_path(output, kind, must_exist=False)
    for abandoned in output.glob(f".{kind}-*"):
        if abandoned.is_dir() and not abandoned.is_symlink():
            shutil.rmtree(abandoned)
    reference = path.relative_to(workspace).as_posix()
    if lora is None:
        if path.exists():
            _verify_published_model(model, path, dataset)
        else:
            with atomic_directory(path) as staged:
                save_model(model, staged, tokenizer=dataset.tokenizer)
        return {"model": reference}

    if base is None or base_path is None:
        raise RuntimeError("adapter publication requires verified base model metadata")
    if isinstance(model, QwenDecoder):
        qlora.publish(path, model, base, lora)
        return {
            "model": base_path.relative_to(workspace).as_posix(),
            "adapter": reference,
            "quantization": qlora.QUANTIZATION,
            "packed_bytes": model.packed_bytes,
            "base_parameters": model.config.parameter_count(),
        }
    if path.exists():
        config, recorded = read_adapter(path, model, base)
        expected = adapter_tensors(model)
        if (
            config != lora
            or recorded.keys() != expected.keys()
            or any(not torch.equal(tensor, expected[name]) for name, tensor in recorded.items())
            or sha256_file(file_path(path, "tokenizer.json")) != sha256_file(dataset.tokenizer)
        ):
            raise ValueError("published adapter does not match the completed checkpoint")
    else:
        with atomic_directory(path) as staged:
            save_adapter(model, staged, lora, base, dataset.tokenizer)
    return {"model": base_path.relative_to(workspace).as_posix(), "adapter": reference}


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
