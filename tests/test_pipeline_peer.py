"""Partition protocol, independent optimizer state and collective recovery."""

import json
import math
import struct
from contextlib import ExitStack
from io import BytesIO

import pytest
import torch
from local_ai_worker import pipeline_peer as protocol
from local_ai_worker.paths import sha256_file
from safetensors.torch import load_file
from test_training import dataset


def _frame(op, payload=b"", **fields):
    header = json.dumps({"version": 1, "op": op, "size": len(payload), **fields}).encode()
    return struct.pack("!I", len(header)) + header + payload


class _SplitStream(BytesIO):
    def readinto(self, buffer):
        return super().readinto(buffer[:3])


def test_fragmented_frames_and_invalid_lengths():
    raw = _frame("forward", b"\x01\x02\x03\x04")
    op, _, data = protocol._receive(_SplitStream(raw))
    assert op == "forward" and data == raw[-4:]
    with pytest.raises(EOFError):
        protocol._receive(_SplitStream(raw[:-1]))
    for length in (0, (1 << 20) + 1):
        with pytest.raises(ValueError, match="length"):
            protocol._receive(BytesIO(struct.pack("!I", length)))
    for invalid in (
        _frame("init", version=True),
        _frame("init", version=2),
        _frame("unknown"),
        _frame("save", unexpected=True),
        _frame("save", b"invalid"),
        _frame("forward", size=(64 << 20) + 1),
        _frame("terminal", size=(64 << 20) + 1),
        _frame("terminal", b"data", ignored=False),
    ):
        with pytest.raises(ValueError):
            protocol._receive(BytesIO(invalid))


@pytest.fixture
def setup(tmp_path):
    prepared = dataset(tmp_path)
    threads = torch.get_num_threads()
    deterministic = torch.get_deterministic_debug_mode()
    with torch.random.fork_rng(devices=[]):
        yield {
            "workspace": str(tmp_path),
            "threads": 1,
            "spec": {
                "output": "run",
                "dataset": "packed",
                "config": {
                    "vocab_size": prepared.vocab_size,
                    "block_size": prepared.block_size,
                    "d_model": 16,
                    "n_heads": 2,
                    "d_ff": 24,
                    "n_layers": 2,
                    "dropout": 0.2,
                },
                "steps": 2,
                "batch_size": 3,
                "grad_accum": 2,
                "seed": 777,
                "keep_checkpoints": 1,
            },
            "world_size": 2,
            "rank": 0,
            "start": 0,
            "end": 1,
            "dataset_sha256": sha256_file(prepared.path / "manifest.json"),
            "estimated_bytes": 520 << 20,
            "fingerprint": "run-fingerprint",
        }
    torch.set_deterministic_debug_mode(deterministic)
    torch.set_num_threads(threads)


def test_protocol_lifecycle(setup):
    commands = _frame("init", **setup) + _frame("restore", step=0) + _frame("close")
    destination = BytesIO()
    protocol.serve(_SplitStream(commands), destination)
    destination.seek(0)
    responses = []
    while length := destination.read(4):
        response = json.loads(destination.read(int.from_bytes(length, "big")))
        assert response.pop("version") == 1 and response.pop("size") == 0
        responses.append(response)
    assert responses == [
        {"checkpoints": [], "has_checkpoints": False, "torch_version": str(torch.__version__)},
        {"examples": 0, "tokens": 0, "loss": 0.0},
        {},
    ]


def test_admission_checks_dataset_paths_partition_and_memory(setup, monkeypatch, tmp_path):
    with ExitStack() as stack:
        for patch, reason in (
            ({"workspace": "."}, "absolute"),
            ({"spec": setup["spec"] | {"output": "../outside"}}, "traversal"),
            ({"dataset_sha256": "different"}, "dataset mismatch"),
            ({"start": 1}, "start"),
            ({"estimated_bytes": 1}, "memory estimate"),
        ):
            with pytest.raises(ValueError, match=reason):
                protocol.Peer(setup | patch, stack)
        monkeypatch.setattr(protocol, "available_memory", lambda: 0)
        with pytest.raises(ValueError, match="memory estimate"):
            protocol.Peer(setup, stack)
    assert not (tmp_path / "run").exists()


def test_stage_lock_resume_identity_and_command_order(setup):
    resume = setup | {"spec": setup["spec"] | {"resume": True}}
    with ExitStack() as stack:
        first = protocol.Peer(setup, stack)
        assert first.training.activation_checkpointing
        with pytest.raises(ValueError, match="already owns"):
            protocol.Peer(resume, stack)
        with pytest.raises(ValueError, match="restore"):
            first.command("forward", {}, bytearray())
        first.restore({"step": 0})
        for op in ("backward", "save", "export", "read"):
            with pytest.raises(ValueError):
                first.command(op, {}, bytearray())
        last = protocol.Peer(setup | {"rank": 1, "start": 1, "end": 2}, stack)
        last.restore({"step": 0})
        with pytest.raises(ValueError, match="tensor size"):
            last.command("forward", {}, bytearray(4))
        with pytest.raises(ValueError, match="non-finite"):
            last.command("forward", {}, bytearray(struct.pack("<f", math.nan) * (3 * 6 * 16)))
    with ExitStack() as stack, pytest.raises(ValueError, match="differs"):
        protocol.Peer(resume | {"fingerprint": "changed"}, stack)


class _Rank:
    """Keep independent per-process torch RNG streams for two peers in one test process."""

    def __init__(self, setup, stack, rank):
        self.peer = protocol.Peer(setup | {"rank": rank, "start": rank, "end": rank + 1}, stack)
        self.rng = torch.get_rng_state()
        self.steps = self.peer.inventory()["checkpoints"]

    def __call__(self, op, data=b"", **request):
        torch.set_rng_state(self.rng)
        output = self.peer.command(op, request, bytearray(data))
        self.rng = torch.get_rng_state()
        return output


def _advance(pair, step, *, combined=False):
    first, last = pair
    tokens = examples = loss = 0
    lengths = []
    previous = None
    batches = first.peer.training.grad_accum
    for index in range(batches):
        counts, x = first("forward")
        if combined:
            result, gradient = last("terminal", x)
            assert len(gradient) == len(x)
            if previous is not None:
                assert first("backward", previous) == ({}, b"")
            previous = gradient
            assert (result["squared_norm"] is None) == (index + 1 < batches)
        else:
            lengths.append(len(x))
            result, payload = last("forward", x)
            assert not payload
        assert result["tokens"] == counts["tokens"] and result["examples"] == counts["examples"]
        tokens += result["tokens"]
        examples += result["examples"]
        loss += result["loss"]
    if combined:
        assert first("backward", previous) == ({}, b"")
        terminal_norm = result["squared_norm"]
    else:
        for length in lengths:
            _, gradient = last("backward")
            assert len(gradient) == length
            assert first("backward", gradient) == ({}, b"")
        terminal_norm = last("normalize", tokens=tokens)[0]["squared_norm"]
    norm = math.sqrt(first("normalize", tokens=tokens)[0]["squared_norm"] + terminal_norm)
    for rank in pair:
        state = rank.peer.state
        result, _ = rank(
            "step",
            step=step,
            examples=state.examples + examples,
            tokens=state.tokens + tokens,
            loss=loss / tokens,
            clip=min(1.0, 1.0 / (norm + 1e-6)),
        )
        assert result["rss_bytes"] > 0 and result["cpu_seconds"] >= 0


def _publish(pair, step):
    for rank in pair:
        rank("save")
    for rank in pair:
        rank("commit", step=step)


@pytest.mark.parametrize("interruption", ["first_save", "second_save", "corruption"])
def test_collective_replay_matches_weights_adam_and_rng(setup, tmp_path, interruption):
    if interruption == "corruption":
        setup["spec"]["keep_checkpoints"] = 2
        setup["spec"]["batch_size"] = 48  # Exercise a short final microbatch.
    with ExitStack() as stack:
        peers = [_Rank(setup, stack, rank) for rank in range(2)]
        for peer in peers:
            peer("restore", step=0)
        _advance(peers, 1)
        if interruption == "first_save":
            peers[0]("save")
        else:
            _publish(peers, 1)
            _advance(peers, 2)
            if interruption == "second_save":
                peers[0]("save")
            else:
                _publish(peers, 2)
                (peers[1].peer.directory / "step-00000002/optimizer.safetensors").write_bytes(
                    b"bad"
                )
    expected_step = 0 if interruption == "first_save" else 1
    for run in ("run", "reference"):
        spec = setup["spec"] | {"resume": run == "run", "output": run}
        with ExitStack() as stack:
            pair = [_Rank(setup | {"spec": spec}, stack, rank) for rank in range(2)]
            step = max(set(pair[0].steps).intersection(pair[1].steps), default=0)
            assert step == (expected_step if run == "run" else 0)
            assert pair[0]("restore", step=step) == pair[1]("restore", step=step)
            for next_step in range(step + 1, 3):
                _advance(pair, next_step)
                _publish(pair, next_step)
            for peer in pair:
                directory = peer.peer.directory
                assert len(list(directory.glob("step-*"))) == spec["keep_checkpoints"]
                saved = directory / "step-00000002/model.safetensors"
                metadata, _ = peer("export")
                assert metadata == {"bytes": saved.stat().st_size, "sha256": sha256_file(saved)}
                assert peer("read", offset=0)[1] == saved.read_bytes()
                assert peer("read", offset=37)[1] == saved.read_bytes()[37:]
    for rank in range(2):
        for name in ("model", "optimizer"):
            path = f"stage-{rank}/checkpoints/step-00000002/{name}.safetensors"
            actual = load_file(tmp_path / "run" / path)
            expected = load_file(tmp_path / "reference" / path)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    if interruption == "second_save":
        (tmp_path / "run/stage-0/checkpoints/step-00000002/state.json").write_bytes(b"bad")
        setup["spec"]["resume"] = True
        with ExitStack() as stack, pytest.raises(ValueError, match="no valid pipeline checkpoint"):
            _Rank(setup, stack, 0)


@pytest.mark.parametrize(("batches", "recompute"), [(1, False), (2, True), (5, False), (5, True)])
def test_terminal_exchange_matches_legacy_gradients_weights_and_rng(
    setup, tmp_path, batches, recompute
):
    for combined, output in [(False, "legacy"), (True, "paired")]:
        spec = setup["spec"] | {
            "output": output,
            "activation_checkpointing": recompute,
            "batch_size": 48,
            "grad_accum": batches,
        }
        with ExitStack() as stack:
            pair = [_Rank(setup | {"spec": spec}, stack, rank) for rank in range(2)]
            for peer in pair:
                peer("restore", step=0)
            for step in (1, 2):
                _advance(pair, step, combined=combined)
                _publish(pair, step)
    for rank in (0, 1):
        for name in ("model", "optimizer"):
            path = f"stage-{rank}/checkpoints/step-00000002/{name}.safetensors"
            legacy = load_file(tmp_path / "legacy" / path)
            paired = load_file(tmp_path / "paired" / path)
            torch.testing.assert_close(legacy, paired, rtol=0, atol=0)


def test_terminal_exchange_negotiation_and_order(setup, monkeypatch):
    monkeypatch.delenv("PARACORE_PIPELINE_TERMINAL", raising=False)
    with ExitStack() as stack:
        first, last = [_Rank(setup, stack, rank) for rank in (0, 1)]
        assert "terminal" not in last.peer.inventory()
        monkeypatch.setenv("PARACORE_PIPELINE_TERMINAL", "1")
        assert last.peer.inventory()["terminal"] is True
        assert "terminal" not in first.peer.inventory()
        first("restore", step=0)
        last("restore", step=0)
        with pytest.raises(ValueError, match="unmixed"):
            first("terminal")
        _, data = first("forward")
        last("terminal", data)
        for op in ("forward", "backward", "normalize"):
            with pytest.raises(ValueError, match="cannot mix"):
                last(op)
