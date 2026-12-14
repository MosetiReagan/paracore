"""Exercise CPU pipeline placement, numerical correctness and recovery via the Rust CLI."""

import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pyarrow.parquet as pq
import torch
import verify_qlora
from local_ai_worker.model import Decoder, ModelConfig
from safetensors.torch import load_file
from verify_cli import TIMEOUT, Cli, assert_equal_weights, model_weights
from verify_distributed import kill_one_worker


def command(clis, action, spec):
    root = clis[0].workspace.parent
    inventory = root / "pipeline.json"
    inventory.write_text(
        json.dumps(
            {
                "version": 1,
                "workers": [
                    {
                        "kind": "local",
                        "workspace": str(cli.workspace),
                        "python": str(cli.python),
                        "threads": 1,
                    }
                    for cli in clis
                ],
                "spec": spec,
                "status_file": str(root / "status.json"),
            }
        ),
        encoding="utf-8",
    )
    return [clis[0].binary, "pipeline", action, "--config", inventory]


def status(clis, expected):
    path = clis[0].workspace.parent / "status.json"
    raw = path.read_text(encoding="utf-8")
    assert str(path.parent) not in raw, "published local workspace paths"
    snapshot = json.loads(raw)
    assert snapshot["state"] == expected and snapshot["version"] == 1, snapshot
    assert len(snapshot["workers"]) == len(clis)
    assert len({worker["host"] for worker in snapshot["workers"]}) == 1
    return snapshot


def invoke(clis, action, spec, *, reject=False, restored=0):
    result = subprocess.run(
        command(clis, action, spec), capture_output=True, text=True, timeout=TIMEOUT, check=False
    )
    if reject:
        assert result.returncode > 0 and result.stderr.strip(), result
        return
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    planning = action == "plan"
    snapshot = status(clis, "planned" if planning else "completed")
    assert snapshot["step"] == payload["step"] == (0 if planning else spec["steps"])
    assert snapshot["steps"] == spec["steps"]
    assert snapshot["workers"] == payload["workers"]
    assert sum(w["estimated_bytes"] for w in snapshot["workers"]) <= min(
        w["memory_available_bytes"] for w in snapshot["workers"]
    )
    end = 0
    for rank, worker in enumerate(snapshot["workers"]):
        assert worker["rank"] == rank and worker["transport"] == "local"
        assert worker["start"] == end < worker["end"]
        end = worker["end"]
        assert worker["effective_threads"] >= len(clis) and worker["threads"] == 1
        assert 0 < worker["estimated_bytes"] <= worker["memory_available_bytes"]
        if not planning:
            assert worker["rss_bytes"] > 0 and worker["cpu_percent"] >= 0
    assert end == spec["config"]["n_layers"]
    if not planning:
        progress = []
        for line in result.stderr.splitlines():
            if line.startswith("{"):
                event = json.loads(line)
                if event.get("type") == "progress":
                    progress.append(event["data"]["step"])
        assert progress == list(range(restored + 1, spec["steps"] + 1)), result.stderr
        assert 0 < snapshot["loss"] < math.inf
        assert payload["model"] == spec["output"] + "/model"
        for cli in clis[1:]:
            assert not (cli.workspace / payload["model"]).exists()
    return snapshot


def verify_pretrained_rejection(clis, spec):
    leader = clis[0]
    verify_qlora.create_qwen(leader.workspace / verify_qlora.MODEL, hybrid=True)
    verify_qlora.prepare(leader, "qwen3_5")
    request = {**spec, "dataset": verify_qlora.DATASET, "output": "unsupported"}
    for action in ("plan", "run"):
        result = subprocess.run(
            command(clis, action, request),
            capture_output=True,
            text=True,
            timeout=TIMEOUT,
            check=False,
        )
        assert result.returncode > 0, result
        assert "pretrained datasets require qlora" in result.stderr, result.stderr
        assert not any((cli.workspace / request["output"]).exists() for cli in clis)
        assert not (leader.workspace.parent / "status.json").exists()
    print("PASS pretrained data rejected before pipeline planning or output creation", flush=True)


def checkpoint(cli, output, rank, step):
    return cli.workspace / output / f"stage-{rank}" / "checkpoints" / f"step-{step:08d}"


def common_checkpoints(clis, spec):
    return set.intersection(
        *(
            {int(p.name[5:]) for p in checkpoint(cli, spec["output"], i, 1).parent.glob("step-*")}
            for i, cli in enumerate(clis)
        )
    )


def interrupt(clis, spec):
    with subprocess.Popen(
        command(clis, "run", spec), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True
    ) as process:
        try:
            deadline = time.monotonic() + TIMEOUT
            while not common_checkpoints(clis, spec):
                if process.poll() is not None:
                    raise AssertionError(process.communicate()[1])
                assert time.monotonic() < deadline, "waiting for first pipeline checkpoint"
                time.sleep(0.005)
            kill_one_worker(process)
            _, error = process.communicate(timeout=30)
            assert process.returncode > 0 and error.strip(), error
        finally:
            if process.poll() is None:
                process.kill()
    status(clis, "failed")
    assert not (clis[0].workspace / spec["output"] / "model").exists()
    restored = max(common_checkpoints(clis, spec))
    assert 0 < restored < spec["steps"]
    return restored


def shards(clis, spec, snapshot, step):
    weights = {}
    optimizers = []
    for rank, (cli, worker) in enumerate(zip(clis, snapshot["workers"], strict=True)):
        directory = checkpoint(cli, spec["output"], rank, step)
        part = load_file(directory / "model.safetensors")
        assert not weights.keys() & part.keys(), "duplicated stage weights"
        assert sum(t.numel() for t in part.values()) == worker["parameters"]
        assert {int(k.split(".")[1]) for k in part if k.startswith("blocks.")} == set(
            range(worker["start"], worker["end"])
        )
        assert ("tokens.weight" in part) == (rank == 0)
        assert ("lm_head.weight" in part) == (rank == len(clis) - 1)
        weights.update(part)
        optimizer = load_file(directory / "optimizer.safetensors")
        assert "rng" in optimizer
        for moment in ("exp_avg", "exp_avg_sq"):
            tensors = [v for k, v in optimizer.items() if k.endswith("." + moment)]
            assert len(tensors) == len(part)
            assert sum(t.numel() for t in tensors) == worker["parameters"]
            assert any(torch.count_nonzero(t) for t in tensors)
        assert all(optimizer[f"{i}.step"].item() == step for i in range(len(part)))
        optimizers.append((part, optimizer))
    if step == spec["steps"]:
        assert_equal_weights(weights, model_weights(clis[0], spec["output"] + "/model"))
    return weights, optimizers


def verify_update(clis, spec, manifest):
    """Recompute the entire second optimizer update on an ordinary unsplit decoder."""
    snapshot = invoke(clis, "run", spec)
    weights, shards_before = shards(clis, spec, snapshot, 1)
    actual, shards_after = shards(clis, spec, snapshot, 2)
    model = Decoder(ModelConfig(**spec["config"], vocab_size=manifest["vocab_size"], block_size=16))
    model.load_state_dict(weights, strict=True)
    # The second of two steps uses the decayed learning rate. Load each parameter's
    # first-step moments by name, independently of the recovery implementation.
    optimizer = torch.optim.AdamW(model.parameters(), lr=spec["learning_rate"] / 2, foreach=False)
    moments = ("step", "exp_avg", "exp_avg_sq")
    expected = {}
    for (part, previous), (_, after) in zip(shards_before, shards_after, strict=True):
        params = [p for name, p in model.named_parameters() if name in part]
        for index, param in enumerate(params):
            optimizer.state[param] = {k: previous[f"{index}.{k}"].clone() for k in moments}
            expected[param] = {k: after[f"{index}.{k}"] for k in moments}
    path = clis[0].workspace / spec["dataset"] / "train.parquet"
    rows = torch.tensor(pq.read_table(path)["input_ids"].to_pylist())
    assert len(rows) == 5
    # The first step consumed two pairs. The next crosses the epoch boundary,
    # first a padded singleton and then a pair from the start of the dataset.
    tokens = 0
    loss = 0.0
    for batch in (rows[4:], rows[:2]):
        labels = batch[:, 1:].reshape(-1)
        pad = manifest["pad_token_id"]
        tokens += int(labels.ne(pad).sum())
        summed = torch.nn.functional.cross_entropy(
            model(batch[:, :-1]).flatten(0, 1), labels, reduction="sum", ignore_index=pad
        )
        loss += float(summed.detach())
        summed.backward()
    assert 0 < tokens < 3 * manifest["block_size"]
    assert math.isclose(snapshot["loss"], loss / tokens, rel_tol=1e-6)
    for parameter in model.parameters():
        parameter.grad.div_(tokens)
    assert torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0) > 1.0
    optimizer.step()
    for name, parameter in model.named_parameters():
        torch.testing.assert_close(parameter, actual[name], atol=2e-6, rtol=2e-5)
        for key in moments:
            torch.testing.assert_close(
                optimizer.state[parameter][key], expected[parameter][key], atol=1e-8, rtol=2e-5
            )
    print("PASS partitioned pipeline matches unsplit loss, clipped gradients and AdamW", flush=True)


def verify_recovery(clis, spec):
    baseline = invoke(clis, "run", spec)
    expected, moments = shards(clis, spec, baseline, spec["steps"])
    assert common_checkpoints(clis, spec) == {spec["steps"] - 1, spec["steps"]}
    spec = {**spec, "output": "recovery"}
    leader = clis[0]
    restored_step = interrupt(clis, spec)
    resume = {**spec, "resume": True}
    invoke(clis, "run", {**resume, "seed": spec["seed"] + 1}, reject=True)
    for corrupt in (False, True):
        if corrupt:
            # Damage only the last stage. The leader must also fall back one step.
            shutil.rmtree(leader.workspace / "recovery/model")
            final = checkpoint(clis[1], spec["output"], 1, spec["steps"])
            (final / "optimizer.safetensors").write_bytes(b"truncated")
            restored_step = spec["steps"] - 1
        snapshot = invoke(clis, "run", resume, restored=restored_step)
        assert snapshot["loss"] == baseline["loss"]
        actual, restored = shards(clis, spec, snapshot, spec["steps"])
        assert_equal_weights(expected, actual)
        for (_, reference), (_, observed) in zip(moments, restored, strict=True):
            assert_equal_weights(reference, observed)
    # A resume without a common checkpoint must leave surviving shards in place.
    final = spec["steps"]
    left = checkpoint(clis[0], spec["output"], 0, final)
    right = checkpoint(clis[1], spec["output"], 1, final - 1)
    left.rename(left.with_name(".last"))
    right.rename(right.with_name(".previous"))
    assert not common_checkpoints(clis, spec)
    invoke(clis, "run", resume, reject=True)
    assert not left.exists() and not right.exists()
    assert left.with_name(f"step-{final - 1:08d}").is_dir()
    assert right.with_name(f"step-{final:08d}").is_dir()
    print("PASS disjoint checkpoints rejected without resetting or pruning peers", flush=True)
    inferred = leader.run(
        "infer", {"model": "recovery/model", "prompt": "Document", "max_new_tokens": 3}
    )
    assert 1 <= inferred["tokens"] == len(inferred["token_ids"]) <= 3
    print(
        "PASS peer loss, corrupt shard fallback, exact AdamW/RNG recovery and inference", flush=True
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--python", default=Path(sys.executable), type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(prefix="paracore-pipeline-") as directory:
        clis = [
            Cli(args.binary.absolute(), args.python.absolute(), Path(directory) / f"worker-{rank}")
            for rank in range(3)
        ]
        leader = clis[0]
        leader.workspace.mkdir()
        (leader.workspace / "test.txt").write_text(
            "".join(f"Document {n}. Tiny Paracore corpus.\n" for n in range(7)), encoding="utf-8"
        )
        manifest = leader.run(
            "prepare_dataset",
            {
                "sources": ["test.txt"],
                "output": "data",
                "vocab_size": 288,
                "validation_fraction": 0.0,
                "seed": 7,
                "block_size": 16,
            },
        )["manifest"]
        for peer in clis[1:]:
            shutil.copytree(leader.workspace / "data", peer.workspace / "data")
        spec = {
            "config": {"n_layers": 4, "d_model": 16, "n_heads": 2, "d_ff": 32},
            "dataset": "data",
            "output": "baseline",
            "steps": 12,
            "seed": 41,
            "batch_size": 2,
            "grad_accum": 2,
            "learning_rate": 0.002,
            "activation_checkpointing": True,
            "checkpoint_every": 1,
            "keep_checkpoints": 2,
        }
        verify_pretrained_rejection(clis[:2], spec)
        plan = invoke(clis[:2], "plan", spec)
        for change in (
            {"output": "../escape"},
            {"config": {"n_layers": 1}},
            {"config": {"d_model": 32768, "n_layers": 1024, "d_ff": 131072}},
            {"grad_accum": 0},
        ):
            invoke(clis[:2], "plan", {**spec, **change}, reject=True)
        assert not any((cli.workspace / "baseline").exists() for cli in clis)
        print("PASS placement, resource admission and invalid configuration rejection", flush=True)
        verify_update(clis[:2], {**spec, "output": "reference", "steps": 2}, manifest)
        spec["config"]["dropout"] = 0.15
        verify_recovery(clis[:2], spec)
        if plan["workers"][0]["effective_threads"] >= 3:
            triple = {**spec, "output": "three", "steps": 2}
            snapshot = invoke(clis, "run", triple)
            shards(clis, triple, snapshot, triple["steps"])
            print("PASS three-stage run with a middle worker", flush=True)
        else:
            print("SKIP three-stage local run requires three effective CPUs", flush=True)
        with (clis[1].workspace / "data/manifest.json").open("ab") as stream:
            stream.write(b"\n")
        invoke(clis[:2], "run", {**spec, "output": "mismatch"}, reject=True)
        assert not (leader.workspace / "mismatch/model").exists()
        print("PASS mismatched dataset fingerprints rejected", flush=True)


if __name__ == "__main__":
    main()
