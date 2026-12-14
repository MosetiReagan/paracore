"""Pretrained Qwen token IDs, corpus boundaries and model identity."""

import hashlib
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from local_ai_worker.batches import open_dataset
from local_ai_worker.data import load_manifest, prepare, read_pretrained_tokenizer, verify
from tokenizers import Tokenizer, decoders, models, pre_tokenizers


@pytest.fixture
def model(tmp_path):
    directory = tmp_path / "model"
    directory.mkdir()
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    tokenizer = Tokenizer(models.BPE({token: i for i, token in enumerate(alphabet)}, []))
    tokenizer.add_special_tokens(["<|endoftext|>", "<|im_start|>", "<|im_end|>"])
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.save(str(directory / "tokenizer.json"))
    config = {
        "model_type": "qwen3",
        "vocab_size": 151936,
        "bos_token_id": 256,
        "eos_token_id": 258,
        "pad_token_id": 258,
    }
    (directory / "config.json").write_text(json.dumps(config))
    (tmp_path / "raw.txt").write_text("café <|im_end|>\ntrain\n", encoding="utf-8")
    return directory


def pack(root, **changes):
    return prepare(
        root,
        {
            "pretrained": "model",
            "sources": ["raw.txt"],
            "output": "packed",
            "validation_fraction": 0,
            "block_size": 8,
            **changes,
        },
        lambda _: None,
    )


def rewrite_config(model, **changes):
    path = model / "config.json"
    config = json.loads(path.read_text()) | changes
    path.write_text(json.dumps(config))


def rewrite_manifest(path, manifest):
    manifest.pop("id")
    manifest["id"] = hashlib.sha256(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    (path / "manifest.json").write_text(json.dumps(manifest))


@pytest.mark.parametrize(
    "model_type,bos,eos",
    [
        ("qwen2", 256, 256),
        ("qwen3", 256, 258),
        ("qwen2", None, 258),
        ("qwen3_5_text", None, 256),
    ],
)
def test_pretrained_preserves_ids_and_only_masks_padding(tmp_path, model, model_type, bos, eos):
    rewrite_config(model, model_type=model_type, bos_token_id=bos, eos_token_id=eos)
    tokenizer, metadata = read_pretrained_tokenizer(model)
    encoded = (model / "tokenizer.json").read_bytes()
    digest = hashlib.sha256(encoded).hexdigest()
    prepared = pack(tmp_path, tokenizer_sha256=digest)
    assert verify(tmp_path, {"dataset": "packed"}, lambda _: None) == prepared
    dataset = open_dataset(tmp_path, "packed")
    assert dataset.tokenizer.read_bytes() == encoded
    assert dataset.vocab_size == 151936
    assert dataset.manifest["tokenizer_identity"]["vocab_size"] == 259
    assert (
        dataset.manifest["pretrained"]
        == metadata
        == {
            "model_type": model_type,
            "bos_token_id": bos,
            "eos_token_id": eos,
            "vocab_size": 151936,
            "config_sha256": hashlib.sha256((model / "config.json").read_bytes()).hexdigest(),
            "tokenizer_sha256": digest,
        }
    )
    assert dataset.pad_token_id == -100
    assert dataset.manifest["unk_token_id"] is None
    rows = next(dataset.batches("train", 32)).tolist()
    tokens = rows[0] + [token for row in rows[1:] for token in row[1:]]
    expected = []
    for document in (tmp_path / "raw.txt").read_text().splitlines():
        ordinary = tokenizer.encode(document, add_special_tokens=False).ids
        assert eos not in ordinary
        assert tokenizer.decode(ordinary) == document
        expected.extend([*ordinary, eos])
    assert tokens == expected + [-100] * (len(tokens) - len(expected))
    assert tokens[-1] == -100
    assert dataset.manifest["splits"]["train"]["target_tokens"] == len(expected) - 1
    assert next(dataset.batches("train", 2, start=len(rows) - 1)).tolist() == [rows[-1]]


def test_qwen35_uses_text_tokens_and_binds_complete_config(tmp_path, model):
    config = {
        "model_type": "qwen3_5",
        "text_config": {"model_type": "qwen3_5_text", "vocab_size": 248320, "eos_token_id": 256},
        "vision_config": {"hidden_size": 1024},
    }
    path = model / "config.json"
    path.write_text(json.dumps(config))
    prepared = pack(tmp_path)
    assert verify(tmp_path, {"dataset": "packed"}, lambda _: None) == prepared
    dataset = open_dataset(tmp_path, "packed")
    assert dataset.vocab_size == 248320
    identity = dataset.manifest["pretrained"]
    assert identity == read_pretrained_tokenizer(model)[1]
    assert identity["model_type"] == "qwen3_5"
    assert identity["config_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert identity["bos_token_id"] is None
    assert identity["eos_token_id"] == 256
    config["vision_config"]["hidden_size"] = 512
    path.write_text(json.dumps(config))
    assert read_pretrained_tokenizer(model)[1]["config_sha256"] != identity["config_sha256"]


@pytest.mark.parametrize(
    "nested, message",
    [
        (None, "text_config"),
        ([], "text_config"),
        ({"model_type": "qwen3"}, "text_config"),
        ({"model_type": "qwen3_5_text"}, "vocab_size"),
        ({"model_type": "qwen3_5_text", "vocab_size": 248320}, "eos_token_id"),
    ],
)
def test_qwen35_rejects_invalid_text_config_without_outer_fallback(
    tmp_path, model, nested, message
):
    rewrite_config(model, model_type="qwen3_5", text_config=nested)
    with pytest.raises(ValueError, match=message):
        pack(tmp_path)
    assert not (tmp_path / "packed").exists()


@pytest.mark.parametrize(
    "config, message",
    [
        ({"model_type": "alien"}, "Qwen"),
        ({"vocab_size": 258}, "vocab_size"),
        ({"eos_token_id": 259}, "eos_token_id"),
        ({"eos_token_id": True}, "eos_token_id"),
        ({"bos_token_id": 42}, "special tokenizer tokens"),
        ({"eos_token_id": 12}, "special tokenizer tokens"),
        ({"unk_token_id": 2}, "unknown token"),
    ],
)
def test_reject_mismatched_config(tmp_path, model, config, message):
    rewrite_config(model, **config)
    with pytest.raises(ValueError, match=message):
        pack(tmp_path)
    assert not (tmp_path / "packed").exists()


@pytest.mark.parametrize("policy", ["padding", "truncation", "dropout"])
def test_pretrained_rejects_unsafe_encoding(tmp_path, model, policy):
    path = model / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(path))
    if policy == "truncation":
        tokenizer.enable_truncation(max_length=3)
    elif policy == "padding":
        tokenizer.enable_padding()
    else:
        tokenizer.model.dropout = 0.2
    tokenizer.save(str(path))
    with pytest.raises(ValueError, match=policy):
        pack(tmp_path)


def test_pretrained_options_and_boundaries(tmp_path, model):
    with pytest.raises(ValueError, match="mutually exclusive"):
        pack(tmp_path, tokenizer="model/tokenizer.json")
    with pytest.raises(ValueError, match="tokenizer_sha256"):
        pack(tmp_path, tokenizer_sha256="0" * 64)
    with pytest.raises(ValueError, match="traversal"):
        pack(tmp_path, pretrained="../model")
    (tmp_path / "alias").symlink_to(model)
    with pytest.raises(ValueError, match="symbolic links"):
        pack(tmp_path, pretrained="alias")
    (model / "tokenizer.json").rename(tmp_path / "moved")
    (model / "tokenizer.json").symlink_to(tmp_path / "moved")
    with pytest.raises(ValueError, match="symbolic links"):
        pack(tmp_path)


@pytest.mark.parametrize(
    "field,value", [("tokenizer_sha256", "0" * 64), ("vocab_size", 260), ("eos_token_id", 256)]
)
def test_reject_resigned_pretrained_metadata(tmp_path, model, field, value):
    manifest = pack(tmp_path)["manifest"]
    manifest["pretrained"][field] = value
    rewrite_manifest(tmp_path / "packed", manifest)
    with pytest.raises(ValueError, match="pretrained tokenizer"):
        load_manifest(tmp_path / "packed")


@pytest.mark.parametrize("position,value", [(1, 259), (0, -100), (5, -1), (-1, 42)])
def test_reject_unused_vocab_or_misplaced_padding(tmp_path, model, position, value):
    manifest = pack(tmp_path)["manifest"]
    directory = tmp_path / "packed"
    train = directory / "train.parquet"
    table = pq.read_table(train)
    rows = table.to_pylist()
    rows[-1 if position == -1 else 0]["input_ids"][position] = value
    pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), train)
    manifest["files"][train.name] = {
        "sha256": hashlib.sha256(train.read_bytes()).hexdigest(),
        "bytes": train.stat().st_size,
    }
    rewrite_manifest(directory, manifest)
    dataset = open_dataset(tmp_path, "packed")
    with pytest.raises(ValueError, match="range|padding"):
        list(dataset.batches("train", 2))
    with pytest.raises(ValueError, match="range|padding|boundary|document"):
        verify(tmp_path, {"dataset": "packed"}, lambda _: None)


def test_native_export_rejects_pretrained_dataset_of_same_width(tmp_path, model):
    from local_ai_worker.model import create_model
    from local_ai_worker.operations import export

    rewrite_config(model, vocab_size=288)
    pack(tmp_path)
    create_model(
        tmp_path,
        {"output": "native", "config": {"vocab_size": 288, "block_size": 8}},
        lambda _: None,
    )
    with pytest.raises(ValueError, match="pretrained datasets"):
        export(
            tmp_path,
            {"model": "native", "dataset": "packed", "output": "export"},
            lambda _: None,
        )
    assert not (tmp_path / "export").exists()
