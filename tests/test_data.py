import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from local_ai_worker.data import prepare, verify
from tokenizers import Tokenizer


def ignore(_event: dict) -> None:
    pass


def spec(*paths: str, **changes) -> dict:
    return {
        "sources": list(paths),
        "output": "datasets/example",
        "vocab_size": 280,
        "block_size": 8,
        "validation_fraction": 0.25,
        "seed": 871,
        **changes,
    }


def packed_documents(dataset: Path, split: str, manifest: dict) -> list[str]:
    tokenizer = Tokenizer.from_file(str(dataset / "tokenizer.json"))
    blocks = pq.read_table(dataset / f"{split}.parquet")["input_ids"].to_pylist()
    tokens = []
    for row, block in enumerate(blocks):
        assert len(block) == manifest["block_size"] + 1
        if row:
            assert tokens[-1] == block[0]
        tokens.extend(block[int(row > 0) :])
    documents = []
    document = None
    for token in tokens:
        if token == manifest["bos_token_id"]:
            assert document is None
            document = []
        elif token == manifest["eos_token_id"]:
            assert document is not None
            documents.append(tokenizer.decode(document))
            document = None
        elif token == manifest["pad_token_id"]:
            assert document is None
        else:
            assert document is not None
            document.append(token)
    assert document is None
    return documents


def test_stream_formats_split_pack_and_reproduce(tmp_path):
    (tmp_path / "one.jsonl").write_text(
        '{"content":" café "}\n\n{"content":"an example"}\n{"content":"x"}\n',
        encoding="utf-8",
    )
    (tmp_path / "two.CSV").write_text(
        'id,content\r\n1,"first line\r\nsecond line"\r\n2,cafe\u0301\r\n',
        encoding="utf-8",
    )
    (tmp_path / "three.txt").write_text("literal <pad>\nan example\n", encoding="utf-8")
    pq.write_table(
        pa.table({"id": [1, 2], "content": ["こんにちは", "catalog entry"]}),
        tmp_path / "four.parquet",
        row_group_size=1,
    )
    options = spec(
        "one.jsonl", "two.CSV", "three.txt", "four.parquet", text_column="content", min_chars=2
    )
    events = []
    initial = prepare(tmp_path, options, events.append)
    result = prepare(tmp_path, {**options, "output": "datasets/repeat"}, ignore)
    assert initial["manifest"] == result["manifest"]
    first = tmp_path / initial["dataset"]
    second = tmp_path / result["dataset"]
    assert sorted(file.name for file in first.iterdir()) == sorted(
        [
            "manifest.json",
            "tokenizer.json",
            "train.parquet",
            "validation.parquet",
            "provenance.parquet",
        ]
    )
    for file in first.iterdir():
        assert file.read_bytes() == (second / file.name).read_bytes()
    manifest = initial["manifest"]
    assert manifest["counts"] == {"seen": 9, "filtered": 1, "duplicates": 2, "retained": 6}
    assert [source["records"] for source in manifest["sources"]] == [3, 2, 2, 2]
    assert manifest["splits"]["train"]["documents"] == 4
    assert manifest["splits"]["validation"]["documents"] == 2
    assert {"ingest", "tokenizer", "pack"} == {event["phase"] for event in events}
    assert verify(tmp_path, {"dataset": initial["dataset"]}, ignore) == initial

    corpus = [
        "café",
        "an example",
        "first line\nsecond line",
        "literal <pad>",
        "こんにちは",
        "catalog entry",
    ]
    ranked = sorted(
        corpus,
        key=lambda text: hashlib.sha256(
            options["seed"].to_bytes(8, "big") + hashlib.sha256(text.encode()).digest()
        ).digest(),
    )
    validation = set(ranked[:2])
    assert packed_documents(first, "validation", manifest) == [
        text for text in corpus if text in validation
    ]
    assert packed_documents(first, "train", manifest) == [
        text for text in corpus if text not in validation
    ]


def test_reuse_tokenizer_and_allow_empty_validation(tmp_path):
    (tmp_path / "old.txt").write_text("initial text\nmore material\n", encoding="utf-8")
    (tmp_path / "new.txt").write_text("domain text\n", encoding="utf-8")
    initial = prepare(tmp_path, spec("old.txt"), ignore)
    supplied = Path(initial["dataset"]) / "tokenizer.json"
    result = prepare(
        tmp_path,
        spec(
            "new.txt",
            tokenizer=str(supplied),
            output="datasets/new",
            validation_fraction=0,
            block_size=1,
        ),
        ignore,
    )
    output = tmp_path / result["dataset"]
    assert (output / "tokenizer.json").read_bytes() == (tmp_path / supplied).read_bytes()
    assert result["manifest"]["splits"]["validation"] == {
        "documents": 0,
        "rows": 0,
        "target_tokens": 0,
    }
    assert packed_documents(output, "train", result["manifest"]) == ["domain text"]
    assert verify(tmp_path, {"dataset": result["dataset"]}, ignore) == result


@pytest.mark.parametrize(
    ("filename", "contents", "message"),
    [
        ("bad.jsonl", b'{"title":"missing text"}\n', "must include"),
        ("bad.jsonl", b'{"text":17}\n', "must be a string"),
        ("bad.csv", b'text,other\n"unclosed\n', "unexpected end of data"),
        ("bad.csv", b"text,text\nvalue,other", "exactly one"),
        ("bad.txt", b"a" * ((1 << 20) + 1), "record limit"),
        ("bad.txt", b"\xff\n", "can't decode"),
        ("bad.xml", b"<xml/>", "unsupported dataset format"),
    ],
)
def test_malformed_inputs_leave_no_published_or_staged_dataset(
    tmp_path, filename, contents, message
):
    (tmp_path / filename).write_bytes(contents)
    with pytest.raises(ValueError, match=message):
        prepare(tmp_path, spec(filename), ignore)
    assert not list((tmp_path / "datasets").iterdir())


def test_filtered_corpus_and_parquet_type(tmp_path):
    (tmp_path / "empty.txt").write_text(" \n\x00\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no documents"):
        prepare(tmp_path, spec("empty.txt"), ignore)
    pq.write_table(pa.table({"text": [1, 2]}), tmp_path / "number.parquet")
    with pytest.raises(ValueError, match="must contain strings"):
        prepare(tmp_path, spec("number.parquet"), ignore)
    (tmp_path / "single.txt").write_text("same\nsame\n", encoding="utf-8")
    with pytest.raises(ValueError, match="two distinct"):
        prepare(tmp_path, spec("single.txt"), ignore)


def test_traversal_symlinks_and_no_overwrite(tmp_path):
    workspace = tmp_path / "project"
    workspace.mkdir()
    (workspace / "source.txt").write_text("apple\npear\n", encoding="utf-8")
    (tmp_path / "external.txt").write_text("external\n", encoding="utf-8")
    (workspace / "link.txt").symlink_to(tmp_path / "external.txt")
    (workspace / "link").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="traversal"):
        prepare(workspace, spec("../external.txt"), ignore)
    with pytest.raises(ValueError, match="symbolic links"):
        prepare(workspace, spec("link.txt"), ignore)
    with pytest.raises(ValueError, match="symbolic links"):
        prepare(workspace, spec("source.txt", output="link/escape"), ignore)
    original = prepare(workspace, spec("source.txt"), ignore)
    with pytest.raises(FileExistsError):
        prepare(workspace, spec("source.txt", seed=10), ignore)
    assert verify(workspace, {"dataset": original["dataset"]}, ignore) == original
    assert not (tmp_path / "escape").exists()


def test_concurrent_prepare_publishes_once(tmp_path):
    (tmp_path / "source.txt").write_text("apple\npear\n", encoding="utf-8")
    barrier = Barrier(2)

    def operation(seed: int) -> dict | None:
        def progress(event: dict) -> None:
            if event.get("split") == "validation":
                barrier.wait(timeout=10)

        try:
            return prepare(tmp_path, spec("source.txt", seed=seed), progress)
        except FileExistsError:
            return None

    with ThreadPoolExecutor(max_workers=2) as workers:
        results = list(workers.map(operation, (7, 8)))
    (winner,) = [result for result in results if result is not None]
    assert verify(tmp_path, {"dataset": winner["dataset"]}, ignore) == winner
    assert list((tmp_path / "datasets").iterdir()) == [tmp_path / winner["dataset"]]


def test_artifact_checksum_and_semantic_verification(tmp_path):
    (tmp_path / "source.txt").write_text(
        "a lengthy document\nanother long document\n", encoding="utf-8"
    )
    result = prepare(tmp_path, spec("source.txt", block_size=2), ignore)
    directory = tmp_path / result["dataset"]
    packed = directory / "train.parquet"
    table = pq.read_table(packed)
    rows = table["input_ids"].to_pylist()
    manifest = result["manifest"]
    rows[1][0] = manifest["vocab_size"]
    pq.write_table(
        pa.Table.from_arrays([pa.array(rows, type=table.schema[0].type)], schema=table.schema),
        packed,
    )
    with pytest.raises(ValueError, match="integrity check failed"):
        verify(tmp_path, {"dataset": result["dataset"]}, ignore)

    raw = packed.read_bytes()
    manifest["files"]["train.parquet"] = {
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }
    manifest.pop("id")
    manifest["id"] = hashlib.sha256(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="packed token out of range"):
        verify(tmp_path, {"dataset": result["dataset"]}, ignore)


@pytest.mark.parametrize("vocab_size", [16, 260])
def test_vocabulary_respects_requested_limit(tmp_path, vocab_size):
    (tmp_path / "vocab.txt").write_text(
        "many French words: café, répare, garçon\n한국어 그리고 English\n",
        encoding="utf-8",
    )
    result = prepare(tmp_path, spec("vocab.txt", vocab_size=vocab_size), ignore)
    assert 4 < result["manifest"]["vocab_size"] <= vocab_size
    assert verify(tmp_path, {"dataset": result["dataset"]}, ignore) == result
