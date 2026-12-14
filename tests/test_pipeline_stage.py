"""Validate stage boundaries independently of the pipeline wire protocol."""

import math

import pytest
import torch
from local_ai_worker.model import Decoder, ModelConfig
from local_ai_worker.pipeline_stage import Stage
from local_ai_worker.training import TrainingConfig, _schedule
from torch.nn import functional as F

CONFIG = ModelConfig(
    vocab_size=32, block_size=5, d_model=16, n_heads=2, n_layers=4, d_ff=24, dropout=0.1
)


def test_only_assigned_parameters_are_allocated(monkeypatch):
    def reject_decoder(*args, **kwargs):
        pytest.fail("pipeline allocated a complete decoder")

    monkeypatch.setattr(Decoder, "__init__", reject_decoder)
    training = TrainingConfig.parse({"steps": 1, "seed": 91})
    middle = Stage(CONFIG, training, 1, 3)
    weights = middle.model.state_dict()
    assert all(name.startswith(("blocks.1.", "blocks.2.")) for name in weights)
    repeated = Stage(CONFIG, training, 1, 3)
    for name, tensor in repeated.model.state_dict().items():
        assert torch.equal(tensor, weights[name])
    other = Stage(CONFIG, training, 3, 4)
    assert not torch.equal(other.model.blocks["3"].qkv.weight, weights["blocks.1.qkv.weight"])


@pytest.mark.parametrize("recompute", [False, True])
def test_fifo_pipeline_matches_decoder_and_adamw(recompute):
    training = TrainingConfig.parse(
        {
            "steps": 3,
            "batch_size": 2,
            "grad_accum": 3,
            "warmup_steps": 1,
            "seed": 41,
            "activation_checkpointing": recompute,
        }
    )
    stages = [Stage(CONFIG, training, start, end) for start, end in [(0, 1), (1, 3), (3, 4)]]
    reference = Decoder(CONFIG)
    parameters = dict(reference.named_parameters())
    weights = {}
    for stage in stages:
        assert not weights.keys() & stage.model.state_dict().keys()
        weights.update(stage.model.state_dict())
    assert sum(tensor.numel() for tensor in weights.values()) == CONFIG.parameter_count()
    reference.load_state_dict(weights, strict=True)
    optimizer = torch.optim.AdamW(
        reference.parameters(),
        lr=training.learning_rate,
        weight_decay=training.weight_decay,
        foreach=False,
    )
    scheduler = _schedule(optimizer, training)
    batches = [
        torch.tensor([[1, 2, 3, 4, 5, 6], [7, 8, 9, 0, 0, 0]]),
        torch.tensor([[1, 0, 0, 0, 0, 0]]),
        torch.tensor([[3, 4, 5, 6, 0, 0]]),
    ]
    tokens = sum(int(batch[:, 1:].ne(0).sum()) for batch in batches)
    for _ in range(training.steps):
        # Use exactly the same dropout draws in the independent reference graph.
        rng = torch.get_rng_state()
        losses = []
        for batch in batches:
            hidden = stages[0].forward(batch[:, :-1])
            for stage in stages[1:-1]:
                hidden = stage.forward(hidden)
            assert not hidden.requires_grad
            loss = stages[-1].forward(hidden, batch[:, 1:])
            assert not loss.requires_grad
            losses.append(loss)
        for _ in batches:
            grad = None
            for stage in reversed(stages):
                grad = stage.backward(grad)
            assert grad is None
        final_rng = torch.get_rng_state()
        torch.set_rng_state(rng)
        optimizer.zero_grad(set_to_none=True)
        for batch, actual in zip(batches, losses, strict=True):
            logits = reference(batch[:, :-1])
            expected = F.cross_entropy(
                logits.flatten(0, 1), batch[:, 1:].reshape(-1), ignore_index=0, reduction="sum"
            )
            assert torch.equal(actual, expected.detach())
            expected.backward()
        assert torch.equal(torch.get_rng_state(), final_rng)
        for parameter in parameters.values():
            parameter.grad.div_(tokens)
        norm = math.sqrt(sum(stage.normalize(tokens) for stage in stages))
        for stage in stages:
            for name, parameter in stage.model.named_parameters():
                assert torch.equal(parameter.grad, parameters[name].grad)
        reference_norm = float(torch.nn.utils.get_total_norm([p.grad for p in parameters.values()]))
        assert norm == pytest.approx(reference_norm)
        assert norm > 1  # Exercise global clipping across stage boundaries.
        clip = 1.0 / (norm + 1e-6)
        for parameter in parameters.values():
            parameter.grad.mul_(clip)
        optimizer.step()
        scheduler.step()
        for stage in stages:
            stage.step(clip)
            assert stage.scheduler.get_last_lr() == scheduler.get_last_lr()
            assert set(stage.optimizer.state) == set(stage.model.parameters())
            for name, parameter in stage.model.named_parameters():
                assert parameter.grad is None
                ref = parameters[name]
                assert torch.equal(parameter, ref)
                for key in ("exp_avg", "exp_avg_sq", "step"):
                    assert torch.equal(
                        stage.optimizer.state[parameter][key], optimizer.state[ref][key]
                    )


def test_stage_rejects_malformed_or_out_of_order_operations():
    training = TrainingConfig.parse({"steps": 1})
    for start, end in ((-1, 1), (True, 2), (2, 2), (1, 5)):
        with pytest.raises(ValueError, match="layer range"):
            Stage(CONFIG, training, start, end)
    first = Stage(CONFIG, training, 0, 1)
    last = Stage(CONFIG, training, 1, 4)
    ids = torch.tensor([[1, 2]])
    with pytest.raises(ValueError, match="normalize"):
        first.step(1)
    with pytest.raises(ValueError, match="matching pipeline forward"):
        first.backward()
    with pytest.raises(ValueError, match="final stage"):
        first.forward(ids, ids)
    with pytest.raises(ValueError, match="batch dimensions"):
        first.forward(ids.repeat(2, 1))
    hidden = first.forward(ids)
    with pytest.raises(ValueError, match="window is full"):
        first.forward(ids)
    with pytest.raises(ValueError, match="target token"):
        last.forward(hidden)
    last.forward(hidden, ids)
    with pytest.raises(ValueError, match="downstream gradient"):
        first.backward(torch.zeros(1))
    first.backward(last.backward())
    with pytest.raises(ValueError, match="non-padding"):
        first.normalize(0)
    first.normalize(2)
    with pytest.raises(ValueError, match="unnormalized"):
        first.normalize(2)
    with pytest.raises(ValueError, match="coefficient"):
        first.step(float("nan"))
    next(last.model.parameters()).grad.fill_(float("inf"))
    with pytest.raises(ValueError, match="non-finite"):
        last.normalize(2)
