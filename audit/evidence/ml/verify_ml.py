"""Independent numerical probes for Local AI 37e31c3 using the real CLI."""
import argparse
import hashlib
import json
import math
import os
import shlex
import signal
import subprocess
from pathlib import Path

import gguf
import numpy as np
import pyarrow.parquet as pq
import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer
from torch.nn import functional as F


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def record(command, request=None):
    print("$ " + shlex.join(map(str, command)), flush=True)
    if request is not None:
        print("request=" + json.dumps(request, sort_keys=True), flush=True)


class Probe:
    def __init__(self, args):
        self.root = args.workspace
        self.binary = args.binary
        self.python = args.python
        self.counter = 0
        self.root.mkdir(parents=True)
        self.requests = self.root / "requests"
        self.requests.mkdir()

    def command(self, operation, request, threads=1, memory_limit=None):
        self.counter += 1
        spec = self.requests / f"{self.counter:02d}-{operation}.json"
        spec.write_text(json.dumps(request) + "\n", encoding="utf-8")
        command = [
            self.binary, "run", operation, "--workspace", self.root,
            "--spec", spec, "--python", self.python, "--threads", str(threads),
        ]
        if memory_limit is not None:
            command += ["--memory-limit-bytes", str(memory_limit)]
        command = [str(arg) for arg in command]
        record(command, request)
        return command

    def run(self, operation, request, *, expected_error=None, threads=1, memory_limit=None):
        command = self.command(operation, request, threads, memory_limit)
        completed = subprocess.run(command, text=True, capture_output=True, timeout=90)
        print("exit_code=" + str(completed.returncode), flush=True)
        print(completed.stdout, end="", flush=True)
        print(completed.stderr, end="", flush=True)
        if expected_error is not None:
            assert completed.returncode != 0 and expected_error in completed.stderr
            return completed.stderr
        assert completed.returncode == 0, completed.stderr
        events = [
            json.loads(line)["data"] for line in completed.stderr.splitlines()
            if line.startswith('{"data"')
        ]
        return json.loads(completed.stdout), events

    def interrupt(self, spec):
        command = self.command("train", spec)
        with subprocess.Popen(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as run:
            stage = None
            for line in run.stderr:
                print(line, end="", flush=True)
                if not line.startswith('{"data"'):
                    continue
                data = json.loads(line)["data"]
                if data.get("checkpoint") and data["step"] == 2:
                    stage = data["checkpoint"]
                    assert (self.root / stage / "manifest.json").is_file()
                    run.send_signal(signal.SIGTERM)
                    break
            try:
                out, diagnostic = run.communicate(timeout=30)
            except subprocess.TimeoutExpired:
                run.kill()
                out, diagnostic = run.communicate(timeout=10)
                raise
            print(out, end="")
            print(diagnostic, end="")
            print("interrupt_exit_code=" + str(run.returncode), flush=True)
            assert stage and run.returncode != 0
        return self.root / stage


def independent_decoder(weights, cfg, inputs):
    """Explicit reference attention contracts and tensor layout."""
    width = cfg["d_model"]
    heads = cfg["n_heads"]
    head_size = width // heads
    pos = torch.arange(inputs.shape[1])
    causal = torch.tril(torch.ones((len(pos), len(pos)), dtype=torch.bool))
    hidden = weights["tokens.weight"][inputs] + weights["positions.weight"][pos]

    def norm(x, name):
        return F.layer_norm(
            x, (width,), weights[name + ".weight"], weights[name + ".bias"], 1e-5,
        )

    def linear(x, name):
        return F.linear(x, weights[name + ".weight"], weights.get(name + ".bias"))

    for layer in range(cfg["n_layers"]):
        prefix = f"blocks.{layer}."
        conditioned = norm(hidden, prefix + "attention_norm")
        parts = torch.chunk(linear(conditioned, prefix + "qkv"), 3, dim=-1)
        q, k, v = [x.reshape(len(inputs), len(pos), heads, head_size).transpose(1, 2) for x in parts]
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(head_size)
        attention = (torch.softmax(scores.masked_fill(~causal, -torch.inf), dim=-1) @ v)
        hidden = hidden + linear(attention.transpose(1, 2).reshape(hidden.shape), prefix + "attention_output")
        ff = linear(norm(hidden, prefix + "ffn_norm"), prefix + "ffn_in")
        hidden = hidden + linear(F.gelu(ff, approximate="tanh"), prefix + "ffn_out")
    return linear(norm(hidden, "norm"), "lm_head")


def token_loss(logits, batch, pad):
    target = batch[:, 1:]
    valid = target != pad
    expected = -logits.log_softmax(-1).gather(-1, target.unsqueeze(-1)).squeeze(-1)
    return expected[valid].mean(), int(valid.sum())


def inspect_checkpoint(path):
    state = read_json(path / "state.json")
    manifest = read_json(path / "manifest.json")
    for name, value in manifest["files"].items():
        assert digest(path / name) == value
    optimizer = load_file(path / "optimizer.safetensors")
    assert optimizer["rng"].dtype == torch.uint8 and len(optimizer["rng"]) > 100
    assert all(float(tensor) == state["training"]["step"] for key, tensor in optimizer.items() if key.endswith(".step"))
    assert any(key.endswith(".exp_avg_sq") for key in optimizer)
    print(f"checkpoint={path.name} state={json.dumps(state, sort_keys=True)} optimizer_tensors={len(optimizer)}")
    return state


def assert_weights(first, second):
    a, b = load_file(first), load_file(second)
    assert set(a) == set(b)
    assert all(torch.equal(a[name], b[name]) for name in a)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    probe = Probe(args)
    root = probe.root
    sentences = [
        "Proof audit window {}. The museum opens after dawn and displays bronze clocks.",
        "Proof audit line {}. A careful reader compared token weighted estimates.",
        "Proof audit entry {}. A quiet café opened at a crossing near the library.",
    ]
    (root / "corpus.txt").write_text(
        "\n".join(sentences[n % len(sentences)].format(n) for n in range(39)) + "\n",
        encoding="utf-8",
    )
    corpus, _ = probe.run("prepare_dataset", {
        "sources": ["corpus.txt"], "output": "packed", "vocab_size": 300,
        "block_size": 8, "validation_fraction": 0.25, "seed": 1337,
    })
    manifest = corpus["manifest"]
    cfg = {"vocab_size": manifest["vocab_size"], "block_size": 8, "d_model": 12,
           "n_heads": 3, "n_layers": 2, "d_ff": 21}
    original, _ = probe.run("create_model", {"output": "base", "config": cfg, "seed": 92})
    probe.run("create_model", {"output": "base-same", "config": cfg, "seed": 92})
    probe.run("create_model", {"output": "bad-model", "config": cfg | {"n_heads": 5}},
              expected_error="divisible")
    assert not (root / "bad-model").exists()
    a = root / "base/model.safetensors"
    assert_weights(a, root / "base-same/model.safetensors")
    baseline = load_file(a)
    assert sum(t.numel() for t in baseline.values()) == original["parameters"]
    for name, value in baseline.items():
        if name.endswith(".bias"):
            assert torch.count_nonzero(value) == 0
        elif value.ndim == 1:
            assert torch.all(value == 1)
        else:
            assert torch.isfinite(value).all() and 0.012 < value.std() < 0.028
    print(f"MODEL parameter_elements={original['parameters']} tensors={len(baseline)} sha256={digest(a)}")

    pad = manifest["pad_token_id"]
    train = torch.tensor(pq.read_table(root / "packed/train.parquet")["input_ids"].to_pylist())
    validation = torch.tensor(pq.read_table(root / "packed/validation.parquet")["input_ids"].to_pylist())
    assert len(train) > 10 and len(validation) > 10
    reference = {name: value.clone().requires_grad_() for name, value in baseline.items()}
    optimizer = torch.optim.AdamW(reference.values(), lr=0.003, weight_decay=0.05, foreach=False)
    ref_loss, tokens = token_loss(independent_decoder(reference, cfg, train[:6, :-1]), train[:6], pad)
    ref_loss.backward()
    torch.nn.utils.clip_grad_norm_(list(reference.values()), 1.0, error_if_nonfinite=True)
    optimizer.step()

    common = {"dataset": "packed", "model": "base", "seed": 77, "batch_size": 2,
              "grad_accum": 3, "learning_rate": .006, "weight_decay": .05,
              "checkpoint_every": 1, "activation_checkpointing": True}
    full, progress = probe.run("train", common | {
        "mode": "full", "output": "full", "steps": 3, "warmup_steps": 2,
    }, threads=2)
    step_one = root / "full/checkpoints/step-00000001"
    # This training explicitly retains the fixture's first three states through a second run.
    assert not step_one.exists()
    diagnostic, progress = probe.run("train", common | {
        "mode": "full", "output": "numeric", "steps": 3, "warmup_steps": 2, "keep_checkpoints": 3,
    }, threads=2)
    step_one = root / "numeric/checkpoints/step-00000001"
    achieved = load_file(step_one / "model.safetensors")
    max_delta = max(float((reference[n].detach() - achieved[n]).abs().max()) for n in achieved)
    assert max_delta < 8e-5, max_delta
    assert progress and progress[0]["tokens"] == tokens and abs(progress[0]["loss"] - float(ref_loss)) < 4e-6
    assert read_json(root / "numeric/run.json")["threads"] == 2
    assert diagnostic["average_rss_bytes"] > 0 and diagnostic["steps_per_second"] > 0
    assert full["trainable_parameters"] == original["parameters"]
    for step, expected_lr in [(1, .006), (2, .006), (3, 0.0)]:
        state = inspect_checkpoint(root / f"numeric/checkpoints/step-{step:08}")
        assert state["training"]["examples"] == 6 * step
        assert state["scheduler"]["_last_lr"] == [expected_lr]
    print(f"ADAMW ref_loss={float(ref_loss):.9f} target_tokens={tokens} max_parameter_delta={max_delta:.3g}")

    cool = common | {"mode": "continued", "output": "continued", "steps": 3, "warmup_steps": 2}
    continued, _ = probe.run("train", cool, threads=2)
    assert_weights(root / full["model"] / "model.safetensors",
                   root / continued["model"] / "model.safetensors")
    assert digest(a) == digest(root / "base-same/model.safetensors")
    scratch, _ = probe.run("train", {
        "dataset": "packed", "output": "scratch", "config": cfg, "steps": 1, "seed": 92,
    })
    assert any(not torch.equal(value, load_file(root / scratch["model"] / "model.safetensors")[name])
               for name, value in baseline.items())
    adapter, _ = probe.run("train", common | {
        "mode": "lora", "output": "lora", "steps": 3, "lora_rank": 2, "lora_alpha": 3.0,
    })
    assert adapter["trainable_parameters"] < original["parameters"]
    merged, _ = probe.run("merge_adapter", {"model": "base", "adapter": "lora/adapter", "output": "merged"})
    merged_weights = load_file(root / merged["model"] / "model.safetensors")
    delta_names = {name for name, value in baseline.items() if not torch.equal(value, merged_weights[name])}
    assert delta_names == {f"blocks.{n}.{layer}.weight" for n in [0, 1]
                           for layer in ["qkv", "attention_output"]}
    print(f"MODES continuation_full_equal=true lora_trainable={adapter['trainable_parameters']} merged_delta={sorted(delta_names)}")

    # Genuine cancellation and bitwise replay with dropout and non-aligned microbatches.
    long_spec = {"dataset": "packed", "config": cfg | {"dropout": 0.22}, "steps": 9, "seed": 424,
                 "batch_size": 3, "grad_accum": 2, "checkpoint_every": 1, "keep_checkpoints": 2,
                 "activation_checkpointing": True}
    replay, _ = probe.run("train", long_spec | {"output": "uninterrupted"})
    prior = probe.interrupt(long_spec | {"output": "interrupted"})
    inspect_checkpoint(prior)
    resumed, resumed_events = probe.run("train", long_spec | {"output": "interrupted", "resume": True})
    assert resumed_events and resumed_events[0]["resumed"]
    assert resumed["loss"] == replay["loss"]
    assert_weights(root / replay["model"] / "model.safetensors", root / resumed["model"] / "model.safetensors")
    assert len(list((root / "interrupted/checkpoints").glob("step-*"))) == 2
    # The final checkpoint and model exist. Force fallback with a single-byte digest mismatch.
    latest = root / resumed["checkpoint"] / "state.json"
    latest.write_bytes(latest.read_bytes() + b" ")
    repaired, events = probe.run("train", long_spec | {"output": "interrupted", "resume": True})
    assert any(ev.get("checkpoint_rejected") for ev in events)
    assert repaired["loss"] == replay["loss"]
    assert_weights(root / replay["model"] / "model.safetensors",
                   root / repaired["model"] / "model.safetensors")
    print("RECOVERY state_digests_verified=true bitwise_tensor_equality=true corrupt_latest_fallback=true",
          flush=True)

    model = resumed["model"]
    model_weights = load_file(root / model / "model.safetensors")
    expected_loss, expected_count = token_loss(
        independent_decoder(model_weights, cfg, validation[:, :-1]), validation, pad,
    )
    eval_req = {"model": model, "dataset": "packed", "batch_size": 3}
    observed, _ = probe.run("evaluate", eval_req)
    assert observed["tokens"] == expected_count and abs(observed["loss"] - float(expected_loss)) < 2e-6
    assert math.exp(observed["loss"]) == observed["perplexity"]
    observed_again, _ = probe.run("evaluate", eval_req)
    assert observed_again["loss"] == observed["loss"] and observed["peak_rss_bytes"] > 0
    probe.run("evaluate", eval_req | {"baseline": model, "max_loss_increase": 0.05},
              expected_error="unknown fields")
    print(f"EVALUATION independent_loss={float(expected_loss):.9f} tokens={expected_count}")

    native, _ = probe.run("export_model", {"model": model, "output": "safetensors", "format": "safetensors"})
    assert_weights(root / model / "model.safetensors", root / native["artifact"] / "model.safetensors")
    quant, _ = probe.run("export_model", {"model": model, "output": "q8", "format": "int8"})
    q8 = root / quant["artifact"] / "model.int8.safetensors"
    stored = load_file(q8)
    maximum = 0.0
    for name, weights in model_weights.items():
        if weights.ndim == 2:
            assert stored[name].dtype == torch.int8
            scale = stored[name + ".scale"]
            assert scale.shape == (weights.shape[0], 1) and (scale > 0).all()
            error = (stored[name].float() * scale - weights).abs()
            assert (error <= scale / 2 + 1e-7).all()
            maximum = max(maximum, float(error.max()))
        else:
            assert torch.equal(stored[name], weights)
    assert q8.stat().st_size < (root / model / "model.safetensors").stat().st_size
    quant_eval, _ = probe.run("evaluate", eval_req | {"model": "q8"})
    assert quant_eval["tokens"] == observed["tokens"]
    assert abs(quant_eval["loss"] - observed["loss"]) < .02
    request = {"prompt": "The", "max_new_tokens": 4}
    tokenizer = Tokenizer.from_file(str(root / model / "tokenizer.json"))
    native_run, _ = probe.run("infer", request | {"model": "safetensors"})
    q8_run, _ = probe.run("infer", request | {"model": "q8"})
    prefix = [tokenizer.token_to_id("<bos>")] + tokenizer.encode("The", add_special_tokens=False).ids
    logits = independent_decoder(model_weights, cfg, torch.tensor([prefix]))[0, -1]
    logits[tokenizer.token_to_id("<bos>")] = -torch.inf
    logits[pad] = -torch.inf
    assert native_run["token_ids"][0] == int(logits.argmax()) and q8_run["tokens"] > 0
    print(f"INT8 max_absolute_reconstruction_error={maximum:.9f} float_loss={observed['loss']:.9f} int8_loss={quant_eval['loss']:.9f}")

    gguf_result, _ = probe.run("export_model", {"model": model, "output": "gguf", "format": "gguf"})
    file = root / gguf_result["file"]
    print(f"GGUF sha256={digest(file)} bytes={file.stat().st_size}")
    tensors = {tensor.name: tensor.data for tensor in gguf.GGUFReader(file).tensors}
    np.testing.assert_array_equal(tensors["token_embd.weight"], model_weights["tokens.weight"].numpy())
    np.testing.assert_array_equal(tensors["blk.0.attn_qkv.weight"], model_weights["blocks.0.qkv.weight"].numpy())
    assert len(tensors) == len(model_weights)
    assert (root / "numeric/checkpoints/step-00000001/state.json").is_file()
    print("INDEPENDENT ML WORKFLOW PASS", flush=True)


if __name__ == "__main__":
    main()
