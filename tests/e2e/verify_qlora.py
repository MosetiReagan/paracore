"""Exercise offline Qwen3 and Qwen3.5 checkpoints through Paracore's QLoRA CLI."""

import argparse
import hashlib
import itertools
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

import pyarrow.parquet as pq
import torch
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from verify_cli import Cli, assert_equal_weights, model_weights
from verify_distributed import complete

MODEL = "models/qwen"
DATASET = "datasets/qwen"


def create_qwen(path: Path, *, hybrid: bool = False) -> None:
    """Create a tiny tied-embedding checkpoint independent of the worker's schema code."""
    path.mkdir(parents=True)
    vocab = {symbol: i for i, symbol in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    vocab.update({"<|endoftext|>": 256, "<|im_start|>": 257, "<|im_end|>": 258})
    vocab.update({f"<extra_{i}>": 259 + i for i in range(27)})
    vocab.update({"<pad>": 286, "<unk>": 287})
    tokenizer = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token="<unk>"))
    tokenizer.add_special_tokens(["<|endoftext|>", "<|im_end|>", "<pad>", "<unk>"])
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.save(str(path / "tokenizer.json"))
    text = {
        "vocab_size": 288,
        "eos_token_id": 258,
        "pad_token_id": 286,
        "unk_token_id": 287,
        "hidden_size": 32,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "intermediate_size": 64,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 128,
        "hidden_act": "silu",
        "tie_word_embeddings": True,
        "attention_bias": False,
        "attention_dropout": 0,
        "torch_dtype": "bfloat16",
    }
    if hybrid:
        config = {
            "model_type": "qwen3_5",
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "tie_word_embeddings": True,
            "vision_config": {"model_type": "qwen3_5", "hidden_size": 8},
            "text_config": {
                **text,
                "model_type": "qwen3_5_text",
                "layer_types": ["linear_attention", "full_attention"],
                "full_attention_interval": 2,
                "attn_output_gate": True,
                "linear_conv_kernel_dim": 4,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 4,
                "linear_key_head_dim": 8,
                "linear_value_head_dim": 8,
                "mtp_num_hidden_layers": 1,
                "rope_parameters": {
                    "rope_type": "default",
                    "rope_theta": 10_000_000,
                    "partial_rotary_factor": 0.75,
                    "mrope_interleaved": True,
                    "mrope_section": [1, 1, 1],
                },
            },
        }
    else:
        config = {
            **text,
            "model_type": "qwen3",
            "architectures": ["Qwen3ForCausalLM"],
            "bos_token_id": 256,
            "rope_theta": 1_000_000.0,
        }
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    generator = torch.Generator().manual_seed(37)

    def matrix(rows, cols):
        return (0.05 * torch.randn((rows, cols), generator=generator)).bfloat16()

    norm = torch.zeros if hybrid else torch.ones
    prefix = "model.language_model." if hybrid else "model."
    weights = {
        prefix + "embed_tokens.weight": matrix(288, 32),
        prefix + "norm.weight": norm(32, dtype=torch.bfloat16),
    }
    for index in range(text["num_hidden_layers"]):
        layer = f"{prefix}layers.{index}."
        block = {
            "input_layernorm": norm(32, dtype=torch.bfloat16),
            "post_attention_layernorm": norm(32, dtype=torch.bfloat16),
        }
        if hybrid and index == 0:
            # Fused Q/K/V has 16 + 16 + 32 channels, each with its own causal filter.
            block.update(
                {
                    "linear_attn.in_proj_qkv": matrix(64, 32),
                    "linear_attn.in_proj_z": matrix(32, 32),
                    "linear_attn.in_proj_a": matrix(4, 32),
                    "linear_attn.in_proj_b": matrix(4, 32),
                    "linear_attn.conv1d": matrix(64, 4).unsqueeze(1),
                    "linear_attn.norm": torch.ones(8, dtype=torch.bfloat16),
                    "linear_attn.out_proj": matrix(32, 32),
                }
            )
            weights[layer + "linear_attn.A_log"] = torch.linspace(-1, 1, 4)
            weights[layer + "linear_attn.dt_bias"] = torch.linspace(-2, -1, 4)
        else:
            block.update(
                {
                    "self_attn.q_norm": norm(8, dtype=torch.bfloat16),
                    "self_attn.k_norm": norm(8, dtype=torch.bfloat16),
                    "self_attn.q_proj": matrix(64 if hybrid else 32, 32),
                    "self_attn.k_proj": matrix(16, 32),
                    "self_attn.v_proj": matrix(16, 32),
                    "self_attn.o_proj": matrix(32, 32),
                }
            )
        block.update(
            {
                "mlp.gate_proj": matrix(64, 32),
                "mlp.up_proj": matrix(64, 32),
                "mlp.down_proj": matrix(32, 64),
            }
        )
        weights.update({f"{layer}{key}.weight": val for key, val in block.items()})
    if not hybrid:
        save_file(weights, path / "model.safetensors", metadata={"format": "pt"})
        return
    # Mix ignored visual and multi-token prediction tensors into the indexed shards.
    weights["model.visual.patch_embed.proj.bias"] = torch.ones(8)
    weights["mtp.norm.weight"] = torch.ones(32)
    mapping = {}
    for index in range(2):
        filename = f"model.safetensors-{index + 1:05d}-of-00002.safetensors"
        shard = dict(list(weights.items())[index::2])
        save_file(shard, path / filename, metadata={"format": "pt"})
        mapping.update(dict.fromkeys(shard, filename))
    (path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": mapping}), encoding="utf-8"
    )


def prepare(cli: Cli, model_type: str) -> dict:
    documents = [f"Paracore example {index:02}." for index in range(20)]
    (cli.workspace / "corpus.txt").write_text("\n".join(documents), encoding="utf-8")
    request = {
        "sources": ["corpus.txt"],
        "output": DATASET,
        "pretrained": MODEL,
        "block_size": 32,
        "validation_fraction": 0.2,
    }
    prepared = cli.run("prepare_dataset", request)
    assert cli.run("verify_dataset", {"dataset": DATASET}) == prepared
    dataset = cli.workspace / DATASET
    assert (dataset / "tokenizer.json").read_bytes() == (
        cli.workspace / MODEL / "tokenizer.json"
    ).read_bytes()
    manifest = prepared["manifest"]
    assert manifest["vocab_size"] == 288 and manifest["pretrained"]["model_type"] == model_type
    # Each byte produces one content token. End every record with EOS, even on partial rows.
    for split in ("train", "validation"):
        rows = pq.read_table(dataset / f"{split}.parquet")["input_ids"].to_pylist()
        summary = manifest["splits"][split]
        assert len(rows) == summary["rows"] > 0
        assert all(len(row) == 33 for row in rows)
        assert all(a[-1] == b[0] for a, b in itertools.pairwise(rows))
        stream = [rows[0][0], *(token for row in rows for token in row[1:])]
        length = summary["documents"] * (len(documents[0]) + 1)
        assert stream[length:] == [-100] * (len(stream) - length)
        assert stream[:length].count(258) == summary["documents"]
        assert 256 not in stream and stream[length - 1] == 258
        assert summary["target_tokens"] == length - 1
    return manifest


def train_and_recover(cli: Cli, manifest: dict) -> str:
    train = manifest["splits"]["train"]
    spec = {
        "dataset": DATASET,
        "model": MODEL,
        "output": "runs/qwen",
        "mode": "qlora",
        "steps": train["rows"],
        "learning_rate": 0.005,
        "seed": 19,
        "activation_checkpointing": True,
        "checkpoint_every": 1,
        "keep_checkpoints": 2,
        "lora_rank": 2,
        "lora_alpha": 4,
    }
    trained = cli.run("train", spec)
    assert trained["step"] == spec["steps"] and math.isfinite(trained["loss"])
    assert trained["tokens"] == train["target_tokens"]
    assert trained["quantization"]["format"] == "int4-symmetric"
    assert trained["quantization"]["group_size"] == 64
    targets = ["q_proj", "v_proj"]
    if manifest["pretrained"]["model_type"] == "qwen3_5":
        # Only text weights count. Linear QKV and output join gated Q and V.
        assert trained["base_parameters"] == 30_400 and trained["packed_bytes"] == 20_256
        targets.extend(["in_proj_qkv", "out_proj"])
        widths = (32 + 64 + 32 + 32) + (32 + 64 + 32 + 16)
    else:
        assert trained["base_parameters"] == 27_840 and trained["packed_bytes"] == 17_792
        widths = 2 * (32 + 32 + 32 + 16)
    assert trained["trainable_parameters"] == spec["lora_rank"] * widths
    adapter = cli.workspace / trained["adapter"]
    assert not (adapter / "model.safetensors").exists()
    metadata = json.loads((adapter / "qlora.json").read_text(encoding="utf-8"))
    assert metadata["quantization"] == trained["quantization"]
    assert metadata["rank"] == spec["lora_rank"] and metadata["alpha"] == spec["lora_alpha"]
    assert metadata["targets"] == targets
    assert metadata["base_files"] == {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (cli.workspace / MODEL).iterdir()
    }
    expected = load_file(adapter / "adapter.safetensors")
    assert len(expected) == 8
    assert {key.split(".")[-2] for key in expected} == set(targets)
    assert sum(value.numel() for value in expected.values()) == trained["trainable_parameters"]
    for key, value in expected.items():
        assert key.endswith((".lora_a", ".lora_b")), key
        assert torch.isfinite(value).all() and torch.count_nonzero(value) > 0
    assert_equal_weights(expected, model_weights(cli, trained["checkpoint"]))
    checkpoint = cli.workspace / trained["checkpoint"]
    optimizer = load_file(checkpoint / "optimizer.safetensors")
    assert len(list(checkpoint.parent.glob("step-*"))) == 2
    # Invalid newest checkpoint requires one real update from the previous saved optimizer.
    (checkpoint / "model.safetensors").write_bytes(b"bad")
    recovered = cli.run("train", {**spec, "resume": True})
    assert recovered["tokens"] == trained["tokens"] and recovered["loss"] == trained["loss"]
    assert_equal_weights(expected, model_weights(cli, recovered["checkpoint"]))
    assert_equal_weights(optimizer, load_file(checkpoint / "optimizer.safetensors"))
    assert_equal_weights(expected, load_file(adapter / "adapter.safetensors"))
    assert any(checkpoint.parent.glob(".corrupt-step-*"))
    return trained["adapter"]


def evaluate(cli: Cli, adapter: str, manifest: dict) -> None:
    request = {"model": MODEL, "dataset": DATASET}
    base = cli.run("evaluate", request)
    adapted = cli.run("evaluate", {**request, "adapter": adapter})
    assert adapted["tokens"] == base["tokens"] == manifest["splits"]["validation"]["target_tokens"]
    assert adapted["loss"] != base["loss"]
    assert math.isclose(adapted["perplexity"], math.exp(adapted["loss"]), rel_tol=1e-6)
    assert adapted["provenance"]["model"]["id"] != base["provenance"]["model"]["id"]
    prompt = {"model": MODEL, "prompt": "Paracore", "max_new_tokens": 3}
    for opts in (prompt, {**prompt, "adapter": adapter}):
        inferred = cli.run("infer", opts)
        assert 1 <= inferred["tokens"] == len(inferred["token_ids"]) <= 3
        assert isinstance(inferred["text"], str)


def check_rejections(cli: Cli, adapter: str) -> None:
    base = cli.workspace / MODEL
    inference = {"model": MODEL, "adapter": adapter, "prompt": "Paracore", "max_new_tokens": 1}
    request = {
        "dataset": DATASET,
        "model": MODEL,
        "output": "runs/wrong-tokenizer",
        "mode": "qlora",
        "steps": 1,
    }
    # Preserve token count and shape while changing the source tokenizer's meaning.
    tokenizer = base / "tokenizer.json"
    original = tokenizer.read_bytes()
    altered = json.loads(original)
    vocab = altered["model"]["vocab"]
    vocab["e"], vocab["a"] = vocab["a"], vocab["e"]
    tokenizer.write_text(json.dumps(altered), encoding="utf-8")
    diagnostic = cli.run("train", request, fail=True)
    assert "tokenizer" in diagnostic.lower(), diagnostic
    assert not (cli.workspace / request["output"]).exists()
    tokenizer.write_bytes(original)
    # Even a structurally valid replacement base must be rejected by an existing adapter.
    weights = base / "model.safetensors"
    original = weights.read_bytes()
    tensors = {k: t.clone() for k, t in load_file(weights).items()}
    tensors["model.norm.weight"][0] = 0.5
    save_file(tensors, weights, metadata={"format": "pt"})
    diagnostic = cli.run("infer", inference, fail=True)
    assert "adapter" in diagnostic.lower() or "base" in diagnostic.lower(), diagnostic
    weights.write_bytes(original)
    (cli.workspace / adapter / "adapter.safetensors").write_bytes(b"bad")
    diagnostic = cli.run("infer", inference, fail=True)
    assert "adapter" in diagnostic.lower() or "integrity" in diagnostic.lower(), diagnostic


def verify_distributed(cli: Cli, manifest: dict) -> None:
    peer = Cli(cli.binary, cli.python, cli.workspace / "peer")
    for artifact in (DATASET, MODEL):
        shutil.copytree(cli.workspace / artifact, peer.workspace / artifact)
    # An odd number of packed rows leaves the second rank empty on the final update.
    train = manifest["splits"]["train"]
    assert train["rows"] % 2 == 1
    spec = {
        "model": MODEL,
        "dataset": DATASET,
        "mode": "qlora",
        "steps": (train["rows"] + 1) // 2,
        "seed": 83,
        "checkpoint_every": 2,
        "activation_checkpointing": True,
    }
    control = cli.run("train", {**spec, "output": "runs/control", "batch_size": 2})
    parallel = {**spec, "output": "runs/parallel", "batch_size": 1}
    observed, _ = complete((cli, peer), parallel)
    assert observed["tokens"] == control["tokens"] == train["target_tokens"]
    assert math.isclose(observed["loss"], control["loss"], rel_tol=1e-5)
    expected = load_file(cli.workspace / control["adapter"] / "adapter.safetensors")
    actual = load_file(cli.workspace / observed["adapter"] / "adapter.safetensors")
    assert expected.keys() == actual.keys()
    for name, tensor in actual.items():
        torch.testing.assert_close(tensor, expected[name], atol=2e-5, rtol=5e-4)
    assert_equal_weights(actual, model_weights(cli, observed["checkpoint"]))
    assert not (peer.workspace / parallel["output"]).exists()
    print("PASS two local QLoRA ranks match global batch including an empty rank", flush=True)


def verify(cli: Cli, distributed: bool, *, hybrid: bool) -> None:
    model = cli.workspace / MODEL
    create_qwen(model, hybrid=hybrid)

    def identity():
        return {path.name: hashlib.sha256(path.read_bytes()).digest() for path in model.iterdir()}

    initial = identity()
    manifest = prepare(cli, "qwen3_5" if hybrid else "qwen3")
    name = "Qwen3.5" if hybrid else "Qwen3"
    print(f"PASS {name} tokenizer, packing, validation and integrity", flush=True)
    adapter = train_and_recover(cli, manifest)
    print("PASS CPU QLoRA updates and exact adapter-only recovery", flush=True)
    evaluate(cli, adapter, manifest)
    assert identity() == initial
    print("PASS base and adapted evaluation, inference and frozen checkpoint", flush=True)
    if distributed:
        verify_distributed(cli, manifest)
    if not hybrid:
        check_rejections(cli, adapter)
        print("PASS tokenizer mismatch, changed base and damaged adapter rejection", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--distributed", action="store_true", help="Also run two local Gloo ranks")
    args = parser.parse_args()
    torch.set_num_threads(1)
    for hybrid in (False, True):
        with tempfile.TemporaryDirectory(prefix="paracore-qlora-") as directory:
            cli = Cli(args.binary.absolute(), args.python.absolute(), Path(directory))
            verify(cli, args.distributed, hybrid=hybrid)


if __name__ == "__main__":
    main()
