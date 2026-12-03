"""Regression cases for independently audited data integrity and spool defects."""

import hashlib
import json
import os
import select
import signal
import struct
import subprocess
import sys
import time

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from local_ai_worker import data as dataset_data
from local_ai_worker.data import cleanup, prepare, validate_source, verify
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers


def ignore(_event):
    pass


def options(output="dataset", **changes):
    return {
        "sources": ["source.txt"],
        "output": output,
        "validation_fraction": 0,
        "block_size": 8,
        "vocab_size": 260,
        **changes,
    }


def seed(root):
    (root / "source.txt").write_text("initial text\nmore material\n", encoding="utf-8")
    return prepare(root, options(), ignore)


def rewrite_manifest(directory, manifest):
    manifest.pop("id")
    manifest["id"] = hashlib.sha256(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def flattened_tokens(directory, split, manifest):
    output = []
    for index, row in enumerate(
        pq.read_table(directory / f"{split}.parquet")["input_ids"].to_pylist()
    ):
        output.extend(row[int(index > 0) :])
    return [token for token in output if token != manifest["pad_token_id"]]


def test_original_95_token_document_cannot_be_silently_truncated(tmp_path):
    # Train with a byte-complete vocabulary so every original byte is represented.
    seed(tmp_path)
    text = "This long record intentionally contains more than three tokenizer tokens, with preserved words."
    (tmp_path / "long.txt").write_text(text + "\n", encoding="utf-8")
    tokenizer = Tokenizer.from_file(str(tmp_path / "dataset/tokenizer.json"))
    untruncated = tokenizer.encode(text, add_special_tokens=False).ids
    assert len(untruncated) == 95
    tokenizer.enable_truncation(max_length=3)
    assert len(tokenizer.encode(text).ids) == 3
    tokenizer.save(str(tmp_path / "bounded.json"))
    request = options("truncated", sources=["long.txt"], tokenizer="bounded.json", vocab_size=16)
    with pytest.raises(ValueError, match="embedded truncation"):
        prepare(tmp_path, request, ignore)
    assert not (tmp_path / "truncated").exists()
    assert not list(tmp_path.glob(".truncated-*"))

    # Explicit migration creates a different identity and preserves all 95 IDs.
    tokenizer.no_truncation()
    tokenizer.save(str(tmp_path / "full.json"))
    expected_hash = hashlib.sha256((tmp_path / "full.json").read_bytes()).hexdigest()
    result = prepare(
        tmp_path,
        {**request, "output": "full", "tokenizer": "full.json", "tokenizer_sha256": expected_hash},
        ignore,
    )
    manifest = result["manifest"]
    assert flattened_tokens(tmp_path / "full", "train", manifest) == [
        manifest["bos_token_id"],
        *untruncated,
        manifest["eos_token_id"],
    ]
    assert manifest["tokenization"]["train"]["content_tokens"] == 95
    assert manifest["tokenization"]["train"]["discarded_tokens"] == 0
    assert verify(tmp_path, {"dataset": "full"}, ignore) == result


@pytest.mark.parametrize("block_size", [1, 2, 8, 128])
def test_full_documents_both_splits_boundaries_specials_and_reprocessing(tmp_path, block_size):
    seed(tmp_path)
    documents = [
        "a",
        ("a record much longer than one packed sequence " * 7).strip(),
        "literal <pad> <bos> <eos>",
        "café 韓国語",
    ]
    # Empty and duplicate records are accounted for before tokenization.
    (tmp_path / "long.txt").write_text(
        "\n".join(["", *documents, documents[0], ""]) + "\n", encoding="utf-8"
    )
    request = options(
        "full",
        sources=["long.txt"],
        tokenizer="dataset/tokenizer.json",
        vocab_size=16,
        validation_fraction=0.5,
        block_size=block_size,
    )
    first = prepare(tmp_path, request, ignore)
    again = prepare(tmp_path, {**request, "output": "again"}, ignore)
    assert first["manifest"] == again["manifest"]
    manifest = first["manifest"]
    assert manifest["counts"] == {"seen": 7, "retained": 4, "duplicates": 1, "filtered": 2}
    tokenizer = Tokenizer.from_file(str(tmp_path / "full/tokenizer.json"))
    tokenizer.encode_special_tokens = True
    provenance = pq.read_table(tmp_path / "full/provenance.parquet").to_pylist()
    assert len(provenance) == 4
    by_digest = {hashlib.sha256(text.encode()).digest(): text for text in documents}
    for split in ("train", "validation"):
        expected_tokens = []
        entries = [row for row in provenance if row["validation"] == (split == "validation")]
        assert len(entries) == 2
        for row in entries:
            text = by_digest[row["cleaned_sha256"]]
            tokens = tokenizer.encode(text, add_special_tokens=False).ids
            assert row["content_tokens"] == len(tokens)
            assert (
                row["tokens_sha256"]
                == hashlib.sha256(struct.pack(f"<{len(tokens)}I", *tokens)).digest()
            )
            assert row["source_index"] == 0 and row["source_record"] == documents.index(text) + 2
            expected_tokens.extend([manifest["bos_token_id"], *tokens, manifest["eos_token_id"]])
        assert flattened_tokens(tmp_path / "full", split, manifest) == expected_tokens
    assert verify(tmp_path, {"dataset": "full"}, ignore) == first
    # Reprocessing under a new path leaves every artifact byte identical.
    for path in (tmp_path / "full").iterdir():
        assert path.read_bytes() == (tmp_path / "again" / path.name).read_bytes()


@pytest.mark.parametrize(
    "configuration", ["padding", "dropout", "missing_special", "different_vocab"]
)
def test_incompatible_reused_tokenizer_is_explicitly_rejected(tmp_path, configuration):
    initial = seed(tmp_path)
    original = tmp_path / "dataset/tokenizer.json"
    expected_hash = initial["manifest"]["tokenizer_identity"]["sha256"]
    tokenizer = Tokenizer.from_file(str(original))
    if configuration == "padding":
        tokenizer.enable_padding(pad_id=0, pad_token="<pad>")
    elif configuration == "dropout":
        tokenizer.model.dropout = 0.2
    elif configuration == "missing_special":
        tokenizer = Tokenizer(models.WordLevel({"word": 0, "<unk>": 1}, unk_token="<unk>"))
    else:
        tokenizer.add_tokens(["different vocabulary"])
    tokenizer.save(str(tmp_path / "changed.json"))
    with pytest.raises(ValueError, match="incompatible|between 5"):
        prepare(
            tmp_path,
            options("new", tokenizer="changed.json", tokenizer_sha256=expected_hash),
            ignore,
        )
    assert not (tmp_path / "new").exists()


def test_unknown_tokens_are_counted_and_tokenizer_cannot_discard_text(tmp_path):
    tokenizer = Tokenizer(
        models.WordLevel(
            {"<pad>": 0, "<bos>": 1, "<eos>": 2, "<unk>": 3, "known": 4}, unk_token="<unk>"
        )
    )
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.save(str(tmp_path / "words.json"))
    (tmp_path / "source.txt").write_text("known mystery\n", encoding="utf-8")
    result = prepare(tmp_path, options(tokenizer="words.json"), ignore)
    assert result["manifest"]["tokenization"]["train"]["unknown_tokens"] == 1
    assert result["manifest"]["tokenization"]["train"]["content_tokens"] == 2
    assert verify(tmp_path, {"dataset": "dataset"}, ignore) == result
    tokenizer.normalizer = normalizers.Replace(" mystery", "")
    tokenizer.save(str(tmp_path / "dropping.json"))
    with pytest.raises(ValueError, match="uncovered source content"):
        prepare(tmp_path, options("dropped", tokenizer="dropping.json"), ignore)
    assert not (tmp_path / "dropped").exists()


@pytest.mark.parametrize(
    "field", ["retained", "seen", "records", "documents", "content", "identity"]
)
def test_forged_derivable_manifest_metadata_is_rejected(tmp_path, field):
    result = seed(tmp_path)
    directory = tmp_path / "dataset"
    manifest = result["manifest"]
    if field in {"retained", "seen"}:
        manifest["counts"][field] += 1
    elif field == "records":
        manifest["sources"][0]["records"] += 1
    elif field == "documents":
        # Maintain all algebraic counts, but lie about the physical BOS/EOS pairs.
        manifest["counts"]["retained"] += 1
        manifest["counts"]["seen"] += 1
        manifest["sources"][0]["records"] += 1
        manifest["splits"]["train"]["documents"] += 1
        manifest["tokenization"]["train"]["content_tokens"] -= 2
    elif field == "content":
        manifest["tokenization"]["train"]["content_tokens"] -= 1
    else:
        manifest["tokenizer_identity"]["vocabulary_sha256"] = "0" * 64
    rewrite_manifest(directory, manifest)
    with pytest.raises(ValueError, match="inconsistent|provenance|count|identity"):
        verify(tmp_path, {"dataset": "dataset"}, ignore)


def test_legacy_manifests_remain_compatible_with_stricter_document_validation(tmp_path):
    result = seed(tmp_path)
    directory = tmp_path / "dataset"
    manifest = result["manifest"]
    for key in ("preprocessing", "tokenization", "tokenizer_identity"):
        manifest.pop(key)
    manifest["files"].pop("provenance.parquet")
    (directory / "provenance.parquet").unlink()
    rewrite_manifest(directory, manifest)
    assert verify(tmp_path, {"dataset": "dataset"}, ignore)["manifest"] == manifest
    manifest["counts"]["seen"] += 1
    manifest["counts"]["retained"] += 1
    manifest["sources"][0]["records"] += 1
    manifest["splits"]["train"]["documents"] += 1
    rewrite_manifest(directory, manifest)
    with pytest.raises(ValueError, match="packed document count mismatch"):
        verify(tmp_path, {"dataset": "dataset"}, ignore)


_HOLD_PREPARE = r"""
import json, sys, time
from pathlib import Path
from local_ai_worker.data import prepare
root, phase, retention = sys.argv[1:]
def event(update):
    if update["phase"] == phase:
        print(json.dumps(update), flush=True)
        time.sleep(300)
prepare(Path(root), {"sources":["source.txt"],"output":"dataset", "vocab_size":260,
    "validation_fraction":0, "spool_retention_seconds":int(retention)}, event)
"""


def hold_prepare(root, phase="ingest", retention=0):
    (root / "source.txt").write_text("real source record\nanother source\n", encoding="utf-8")
    process = subprocess.Popen(
        [sys.executable, "-I", "-u", "-c", _HOLD_PREPARE, str(root), phase, str(retention)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert select.select([process.stdout], [], [], 15)[0], "worker did not reach preparation stage"
    line = process.stdout.readline()
    if not line:
        raise AssertionError(process.stderr.read())
    assert json.loads(line)["phase"] == phase
    return process


@pytest.mark.parametrize("phase", ["ingest", "tokenizer", "pack"])
@pytest.mark.parametrize("termination", [signal.SIGTERM, signal.SIGKILL])
def test_real_worker_termination_reaps_raw_spool_and_preserves_active(tmp_path, phase, termination):
    active = tmp_path / "active"
    crashed = tmp_path / "crashed"
    active.mkdir()
    crashed.mkdir()
    running = hold_prepare(active)
    dying = hold_prepare(crashed, phase)
    events = []
    try:
        # A sibling worker's open lock prevents a sweep from deleting its inputs.
        result = cleanup(tmp_path, {}, events.append)
        assert result["active"]["count"] == 0  # markers are scoped to their exact project root
        assert next(active.glob(".dataset-*/.scratch/documents.sqlite3")).exists()
        result = cleanup(active, {}, events.append)
        assert result["active"]["count"] == 1 and result["removed"]["count"] == 0
        dying.send_signal(termination)
        dying.wait(timeout=10)
        assert not (crashed / "dataset").exists()
        assert next(crashed.glob(".dataset-*/.scratch/documents.sqlite3")).stat().st_size > 0
        result = cleanup(crashed, {}, events.append)
        assert result["removed"]["count"] == 1 and result["removed"]["bytes"] > 0
        assert not list(crashed.glob(".dataset-*"))
        assert next(active.glob(".dataset-*/.scratch/documents.sqlite3")).exists()
        assert all(set(event) == {"phase", "path", "outcome", "bytes"} for event in events)
    finally:
        for process in (running, dying):
            if process.poll() is None:
                process.kill()
            process.wait(timeout=10)
            process.stdout.close()
            process.stderr.close()
        cleanup(active, {}, ignore)
        cleanup(crashed, {}, ignore)


def test_retention_budget_cleanup_on_reprocessing_and_symlink_safety(tmp_path):
    process = hold_prepare(tmp_path, retention=3600)
    process.kill()
    process.wait(timeout=10)
    process.stdout.close()
    process.stderr.close()
    stage = next(tmp_path.glob(".dataset-*"))
    marker = stage / ".prepare-owner.json"
    assert cleanup(tmp_path, {}, ignore)["retained"]["count"] == 1
    old = time.time() - 3601
    os.utime(marker, (old, old))
    # A normal subsequent preparation performs crash reconciliation first.
    prepared = prepare(tmp_path, options("new"), ignore)
    assert not stage.exists()
    assert verify(tmp_path, {"dataset": "new"}, ignore) == prepared
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.txt").write_text("keep", encoding="utf-8")
    (tmp_path / ".foreign-link").symlink_to(outside, target_is_directory=True)
    cleanup(tmp_path, {"retention_seconds": 0}, ignore)
    assert (outside / "keep.txt").read_text() == "keep"
    assert (tmp_path / "new").is_dir()


def test_spool_capacity_is_bounded_and_failure_cleans_scratch(tmp_path):
    (tmp_path / "source.txt").write_text(
        "".join(f"Record {index}: " + "abcdefghij" * 1200 + "\n" for index in range(300)),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="max_spool_bytes"):
        prepare(tmp_path, options(max_spool_bytes=1 << 20), ignore)
    assert not (tmp_path / "dataset").exists()
    assert not list(tmp_path.glob(".dataset-*"))


@pytest.mark.parametrize("extension", ["txt", "csv", "jsonl", "parquet"])
def test_upload_validation_reads_complete_source_and_preserves_custom_columns(tmp_path, extension):
    stage = tmp_path / ".upload-stage"
    if extension == "txt":
        stage.write_text("example\n", encoding="utf-8")
    elif extension == "csv":
        stage.write_text('id,content\n1,"example"\n', encoding="utf-8")
    elif extension == "jsonl":
        stage.write_text('{"content":"example"}\n', encoding="utf-8")
    else:
        pq.write_table(pa.table({"id": [1], "content": ["example"]}), stage)
    result = validate_source(tmp_path, {"source": stage.name, "format": extension}, ignore)
    assert result["records"] == 1 and result["bytes"] == stage.stat().st_size
    assert result["sha256"] == hashlib.sha256(stage.read_bytes()).hexdigest()
    stage.write_bytes(stage.read_bytes()[:4] + b"\xffbroken")
    with pytest.raises((ValueError, pa.ArrowException)):
        validate_source(tmp_path, {"source": stage.name, "format": extension}, ignore)


@pytest.mark.parametrize(
    "field",
    [
        "cleaning",
        "deduplication",
        "split",
        "packing",
        "tokenizers_version",
        "pyarrow_version",
        "spool_retention_seconds",
        "max_spool_bytes",
    ],
)
def test_missing_or_unknown_reproducibility_configuration_is_rejected(tmp_path, field):
    result = seed(tmp_path)
    manifest = result["manifest"]
    original = manifest["preprocessing"].pop(field)
    rewrite_manifest(tmp_path / "dataset", manifest)
    with pytest.raises(ValueError, match="preprocessing"):
        verify(tmp_path, {"dataset": "dataset"}, ignore)
    manifest["preprocessing"][field] = "unknown" if isinstance(original, str) else -1
    rewrite_manifest(tmp_path / "dataset", manifest)
    with pytest.raises(ValueError, match="preprocessing|spool"):
        verify(tmp_path, {"dataset": "dataset"}, ignore)


def test_legacy_spools_are_inventoried_without_deleting_unowned_data(tmp_path):
    legacy = tmp_path / ".legacy-abandoned"
    scratch = legacy / ".scratch"
    scratch.mkdir(parents=True)
    (scratch / "documents.sqlite3").write_bytes(b"unowned original spool")
    result = cleanup(tmp_path, {}, ignore)
    assert result["unowned"]["count"] == 1
    assert result["unowned"]["bytes"] == len(b"unowned original spool")
    assert result["removed"]["count"] == 0
    assert (scratch / "documents.sqlite3").exists()


def test_sqlite_dirty_pages_are_bounded_before_a_large_source_finishes(tmp_path):
    import sqlite3
    from contextlib import closing

    from local_ai_worker.data import Preparation, _spool

    # Dirty cached SQLite pages used to hide from a stat-only disk meter.
    # This direct real-database probe checks the allocation even on failure.
    budget = 1 << 20
    (tmp_path / "source.txt").write_text(
        "".join(f"unique record {index}: " + "abcdefghij" * 1200 + "\n" for index in range(300)),
        encoding="utf-8",
    )
    scratch = tmp_path / ".scratch"
    scratch.mkdir()
    with closing(sqlite3.connect(scratch / "documents.sqlite3")) as database:
        with pytest.raises(ValueError, match="max_spool_bytes"):
            _spool(
                database, tmp_path, Preparation.from_spec(options(max_spool_bytes=budget)), ignore
            )
        assert 0 < database.total_changes < 256
        assert sum(file.stat().st_size for file in scratch.iterdir()) <= budget
        # The storage-engine limit protects cached dirty pages as well as files.
        pages = database.execute("PRAGMA max_page_count").fetchone()[0]
        page_size = database.execute("PRAGMA page_size").fetchone()[0]
        assert pages * page_size <= budget


def test_reused_model_unknown_token_must_match_reserved_unknown_id(tmp_path):
    tokenizer = Tokenizer(
        models.WordLevel(
            {"<pad>": 0, "<bos>": 1, "<eos>": 2, "<unk>": 3, "other_unknown": 4, "word": 5},
            unk_token="other_unknown",
        )
    )
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.save(str(tmp_path / "wrong-unknown.json"))
    (tmp_path / "source.txt").write_text("unseen content\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown token differs"):
        prepare(tmp_path, options(tokenizer="wrong-unknown.json"), ignore)
    assert not (tmp_path / "dataset").exists()


_HOLD_FINALIZATION = r"""
import json, os, sys, time
from pathlib import Path
from local_ai_worker.data import prepare
root = Path(sys.argv[1])
real_fsync = os.fsync
def suspend_before_final_sync(fd):
    target = Path(os.readlink(f"/proc/self/fd/{fd}"))
    stage = target if target.is_dir() else target.parent
    if stage.name.startswith(".dataset-") and (stage / "manifest.json").exists() and not (stage / ".scratch").exists():
        print("finalization", flush=True)
        time.sleep(300)
    real_fsync(fd)
os.fsync = suspend_before_final_sync
prepare(root, {"sources":["source.txt"], "output":"dataset", "vocab_size":260,
    "validation_fraction":0}, lambda _:None)
"""


def test_crash_after_raw_removal_before_publication_keeps_stage_identifiable(tmp_path):
    (tmp_path / "source.txt").write_text("real source record\n", encoding="utf-8")
    with subprocess.Popen(
        [sys.executable, "-I", "-u", "-c", _HOLD_FINALIZATION, str(tmp_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    ) as process:
        try:
            assert select.select([process.stdout], [], [], 15)[0]
            assert process.stdout.readline().strip() == "finalization"
            stage = next(tmp_path.glob(".dataset-*"))
            assert not (stage / ".scratch").exists()
            assert (stage / ".prepare-owner.json").exists()
            with pytest.raises(ValueError, match="not been atomically published"):
                verify(tmp_path, {"dataset": stage.name}, ignore)
            assert cleanup(tmp_path, {}, ignore)["active"]["count"] == 1
            process.kill()
            process.wait(timeout=10)
            assert cleanup(tmp_path, {}, ignore)["removed"]["count"] == 1
            assert not stage.exists() and not (tmp_path / "dataset").exists()
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=10)


def test_unicode_project_paths_are_supported_or_rejected_before_spooling(tmp_path):
    root = tmp_path
    for index in range(9):
        root = root / ("研" * 74 + str(index))
    root.mkdir(parents=True)
    # SQLite VFS builds can have a smaller pathname limit than Linux PATH_MAX.
    # Probe that external capability independently, then require precise failure
    # without retaining a stage, or full owner/cleanup behavior if supported.
    import sqlite3

    probe_path = root / "sqlite-probe"
    try:
        probe = sqlite3.connect(probe_path)
    except sqlite3.OperationalError:
        (root / "source.txt").write_text("real source record\n", encoding="utf-8")
        with pytest.raises(ValueError, match="SQLite VFS path limits"):
            prepare(root, options(), ignore)
        assert not list(root.glob(".dataset-*"))
        assert (root / "source.txt").read_text() == "real source record\n"
        return
    else:
        probe.close()
        probe_path.unlink()
    process = hold_prepare(root)
    try:
        assert cleanup(root, {}, ignore)["active"]["count"] == 1
        process.kill()
        process.wait(timeout=10)
        assert cleanup(root, {}, ignore)["removed"]["count"] == 1
        assert not list(root.glob(".dataset-*"))
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=10)
        process.stdout.close()
        process.stderr.close()


_CONCURRENT_PREPARATION = r"""
import json, sys, time
from pathlib import Path
import local_ai_worker.data as data
root, number = Path(sys.argv[1]), sys.argv[2]
inventory = data.cleanup_spools
inventory_calls = 0
def wait_for(path):
    deadline = time.monotonic() + 30
    while not path.exists():
        if time.monotonic() > deadline:
            raise TimeoutError(path.name)
        time.sleep(.01)
def initial_inventory(*args, **kwargs):
    global inventory_calls
    result = inventory(*args, **kwargs)
    inventory_calls += 1
    if inventory_calls == 1:
        (root / ('ready_' + number)).touch()
        wait_for(root / 'begin')
    return result
data.cleanup_spools = initial_inventory
def status(value):
    path = root / ('status_' + number)
    path.with_suffix('.tmp').write_text(json.dumps(value))
    path.with_suffix('.tmp').replace(path)
def progress(event):
    if event.get('phase') == 'pack' and event.get('split') == 'train':
        status({'state': 'packed'})
        wait_for(root / 'finish')
try:
    data.prepare(root, {'sources': ['source.txt'], 'output': 'data_' + number,
        'vocab_size': 260, 'validation_fraction': 0, 'max_spool_bytes': 1 << 20}, progress)
except ValueError as error:
    if 'max_spool_bytes' not in str(error):
        raise
    status({'state': 'rejected', 'error': str(error)})
"""


def test_concurrent_preparations_cannot_overrun_aggregate_raw_spool_capacity(tmp_path):
    # All five processes take the same initial empty snapshot. While successful
    # packers hold their real, read-only SQLite inputs, subsequent writers must
    # refresh capacity under admission, reject overload and preserve the inputs.
    budget = 1 << 20
    (tmp_path / "source.txt").write_text(
        "".join(f"unique record {index}: " + "abcdefghij" * 76 + "\n" for index in range(240)),
        encoding="utf-8",
    )
    processes = [
        subprocess.Popen(
            [sys.executable, "-I", "-c", _CONCURRENT_PREPARATION, str(tmp_path), str(index)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for index in range(5)
    ]

    def wait_for(prefix):
        deadline = time.monotonic() + 30
        while not all((tmp_path / f"{prefix}_{index}").exists() for index in range(5)):
            for process in processes:
                if process.poll() not in (None, 0):
                    raise AssertionError(process.communicate(timeout=10)[1])
            assert time.monotonic() < deadline, f"concurrent workers did not reach {prefix}"
            time.sleep(0.01)

    try:
        wait_for("ready")
        (tmp_path / "begin").touch()
        wait_for("status")
        statuses = [json.loads((tmp_path / f"status_{index}").read_text()) for index in range(5)]
        packed = [index for index, status in enumerate(statuses) if status["state"] == "packed"]
        rejected = [index for index, status in enumerate(statuses) if status["state"] == "rejected"]
        physical_raw_bytes = sum(
            path.stat().st_size for path in tmp_path.glob(".data_*/.scratch/*") if path.is_file()
        )
        assert physical_raw_bytes <= budget
        assert packed and rejected and len(packed) + len(rejected) == 5
        report = cleanup(tmp_path, {"max_bytes": budget}, ignore)
        assert report["active"]["count"] == len(packed)
        assert report["active"]["spool_bytes"] == physical_raw_bytes
        assert not report["over_limit"]
        (tmp_path / "finish").touch()
        for process in processes:
            _, stderr = process.communicate(timeout=30)
            assert process.returncode == 0, stderr
        for index in packed:
            assert (
                verify(tmp_path, {"dataset": f"data_{index}"}, ignore)["manifest"]["counts"][
                    "retained"
                ]
                == 240
            )
        for index in rejected:
            assert not (tmp_path / f"data_{index}").exists()
        assert not list(tmp_path.glob(".data_*-*"))
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
            process.communicate(timeout=10)


def test_spool_writer_wait_is_bounded_and_worker_death_releases_admission(tmp_path, monkeypatch):
    active = hold_prepare(tmp_path)
    try:
        monkeypatch.setattr(dataset_data, "_SPOOL_WRITER_WAIT_SECONDS", 0.05)
        with pytest.raises(ValueError, match="timed out waiting.*spool writer"):
            prepare(tmp_path, options("waiting"), ignore)
        assert cleanup(tmp_path, {}, ignore)["active"]["count"] == 1
        assert not list(tmp_path.glob(".waiting-*"))
        active.kill()
        active.wait(timeout=10)
        recovered = prepare(tmp_path, options("recovered"), ignore)
        assert verify(tmp_path, {"dataset": "recovered"}, ignore) == recovered
        assert not list(tmp_path.glob(".dataset-*"))
        lock = tmp_path / ".prepare-writer.lock"
        assert lock.stat().st_size == 0
        assert lock.stat().st_mode & 0o077 == 0
    finally:
        if active.poll() is None:
            active.kill()
            active.wait(timeout=10)
        active.stdout.close()
        active.stderr.close()


@pytest.mark.parametrize("unsafe", ["symlink", "directory"])
def test_spool_writer_admission_rejects_unsafe_coordination_paths(tmp_path, unsafe):
    (tmp_path / "source.txt").write_text("source record\n", encoding="utf-8")
    lock = tmp_path / ".prepare-writer.lock"
    unrelated = tmp_path / "preserve.txt"
    unrelated.write_text("preserve this file", encoding="utf-8")
    if unsafe == "symlink":
        lock.symlink_to(unrelated)
    else:
        lock.mkdir()
    with pytest.raises(ValueError, match="spool writer admission file"):
        prepare(tmp_path, options(), ignore)
    assert unrelated.read_text() == "preserve this file"
    assert not (tmp_path / "dataset").exists() and not list(tmp_path.glob(".dataset-*"))


def test_nearly_exhausted_retained_spool_budget_reports_actionable_rejection(tmp_path):
    process = hold_prepare(tmp_path, retention=3600)
    process.kill()
    process.wait(timeout=10)
    process.stdout.close()
    process.stderr.close()
    spool = next(tmp_path.glob(".dataset-*/.scratch/documents.sqlite3"))
    retained_bytes = (1 << 20) - 4096
    with spool.open("r+b") as output:
        output.truncate(retained_bytes)
    with pytest.raises(ValueError, match="max_spool_bytes"):
        prepare(tmp_path, options("new", max_spool_bytes=1 << 20), ignore)
    assert not (tmp_path / "new").exists() and not list(tmp_path.glob(".new-*"))
    assert spool.stat().st_size == retained_bytes
    assert cleanup(tmp_path, {}, ignore)["retained"]["count"] == 1
