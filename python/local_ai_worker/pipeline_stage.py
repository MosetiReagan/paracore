"""One contiguous transformer partition and its local AdamW state."""

import math
from collections import deque

import torch
from torch import Tensor, nn, optim
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .model import Decoder, ModelConfig, TransformerBlock
from .training import TrainingConfig, _schedule


class _Partition(nn.Module):
    def __init__(self, config: ModelConfig, start: int, end: int, recompute: bool) -> None:
        super().__init__()
        self.config = config
        self.first = start == 0
        self.last = end == config.n_layers
        self.activation_checkpointing = recompute
        if self.first:
            self.tokens = nn.Embedding(config.vocab_size, config.d_model)
            self.positions = nn.Embedding(config.block_size, config.d_model)
        # Keep Decoder's global parameter names so independently saved shards can be merged.
        self.blocks = nn.ModuleDict({str(i): TransformerBlock(config) for i in range(start, end)})
        if self.last:
            self.norm = nn.LayerNorm(config.d_model)
            self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.apply(Decoder._initialize)

    def forward(self, x: Tensor) -> Tensor:
        if self.first:
            positions = torch.arange(x.shape[1], device=x.device)
            x = F.dropout(
                self.tokens(x) + self.positions(positions), self.config.dropout, self.training
            )
        for block in self.blocks.values():
            if self.activation_checkpointing and self.training:
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        if self.last:
            x = self.lm_head(self.norm(x))
        return x


class Stage:
    """Own layers [start, end) and match each returned gradient to its oldest forward."""

    def __init__(self, config: ModelConfig, training: TrainingConfig, start: int, end: int) -> None:
        if (
            type(start) is not int
            or type(end) is not int
            or not 0 <= start < end <= config.n_layers
        ):
            raise ValueError("invalid pipeline layer range")
        # One process per partition. Rebuilding the same partition reproduces its initial
        # weights and dropout stream, even when no complete checkpoint exists yet.
        torch.manual_seed(training.seed + start)
        self.model = _Partition(config, start, end, training.activation_checkpointing)
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=training.learning_rate,
            weight_decay=training.weight_decay,
            foreach=False,
        )
        self.scheduler = _schedule(self.optimizer, training)
        self._training = training
        self._pending: deque[tuple[Tensor, Tensor]] = deque()
        self._completed = 0
        self._normalized = False

    def forward(self, x: Tensor, labels: Tensor | None = None, pad: int = 0) -> Tensor:
        if self._completed + len(self._pending) >= self._training.grad_accum:
            raise ValueError("pipeline accumulation window is full")
        config = self.model.config
        if self.model.first:
            if x.ndim != 2 or x.dtype != torch.int64:
                raise ValueError("expected a matrix of token IDs")
        elif x.ndim != 3 or x.shape[2] != config.d_model or x.dtype != torch.float32:
            raise ValueError("invalid pipeline hidden state")
        if (
            not 1 <= x.shape[0] <= self._training.batch_size
            or not 1 <= x.shape[1] <= config.block_size
        ):
            raise ValueError("invalid pipeline batch dimensions")
        if self.model.last:
            if labels is None or labels.shape != x.shape[:2] or labels.dtype != torch.int64:
                raise ValueError("expected a matching matrix of target token IDs")
        elif labels is not None:
            raise ValueError("only the final stage accepts targets")

        # The boundary leaf retains the gradient to send upstream. Only detached
        # values cross a boundary, so each stage frees its own graph in backward.
        x = x.detach().requires_grad_(not self.model.first)
        output = self.model(x)
        if labels is not None:
            output = F.cross_entropy(
                output.reshape(-1, config.vocab_size),
                labels.reshape(-1),
                ignore_index=pad,
                reduction="sum",
            )
        self._pending.append((x, output))
        return output.detach()

    def backward(self, gradient: Tensor | None = None) -> Tensor | None:
        if not self._pending:
            raise ValueError("no matching pipeline forward")
        x, output = self._pending[0]
        if self.model.last:
            if gradient is not None:
                raise ValueError("the final stage differentiates its own loss")
        elif gradient is None or gradient.shape != output.shape or gradient.dtype != output.dtype:
            raise ValueError("invalid downstream gradient")
        output.backward(gradient)
        self._pending.popleft()
        self._completed += 1
        return x.grad

    def normalize(self, tokens: int) -> float:
        """Divide by global non-padding targets and return the local squared gradient norm."""
        if self._completed != self._training.grad_accum or self._normalized:
            raise ValueError("expected one complete unnormalized accumulation window")
        if type(tokens) is not int or tokens < 1:
            raise ValueError("training update requires non-padding targets")
        squared = 0.0
        for parameter in self.model.parameters():
            if parameter.grad is None:
                raise ValueError("missing pipeline parameter gradient")
            parameter.grad.div_(tokens)
            squared += float(torch.linalg.vector_norm(parameter.grad)) ** 2
        if not math.isfinite(squared):
            raise ValueError("non-finite gradient norm")
        self._normalized = True
        return squared

    def step(self, clip: float) -> None:
        """Apply the coordinator's global clipping coefficient before the local update."""
        if not self._normalized:
            raise ValueError("normalize gradients before stepping")
        if not 0 < clip <= 1:
            raise ValueError("invalid gradient clipping coefficient")
        for parameter in self.model.parameters():
            parameter.grad.mul_(clip)
        self.optimizer.step()
        self.scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)
        self._completed = 0
        self._normalized = False
