"""Reproducible preparation and verification of local training datasets."""

import csv
import hashlib
import json
import math
import os
import shutil
import sqlite3
import stat
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from .paths import (
    atomic_directory,
    file_path,
    read_json,
    sha256_file,
    workspace_path,
    write_json,
)

_SPLITS = ("train", "validation")
_ARTIFACTS = ("tokenizer.json", "train.parquet", "validation.parquet")
_SPECIAL = ("<pad>", "<bos>", "<eos>", "<unk>")
_SPECIAL_KEYS = ("pad_token_id", "bos_token_id", "eos_token_id", "unk_token_id")
_MAX_RECORD_BYTES = 1 << 20
_MAX_SAMPLE_BYTES = 8 << 20
_MAX_ROW_GROUP_BYTES = 256 << 20
_MAX_TOKENIZER_BYTES = 128 << 20
_MAX_SOURCE_PATH_JSON_BYTES = 768 << 10
_PROGRESS_RECORDS = 10_000


@dataclass(frozen=True)
class Preparation:
    sources: tuple[str, ...]
    output: str
    vocab_size: int
    block_size: int
    validation_fraction: float
    seed: int
    text_column: str
    min_chars: int
    tokenizer: str | None

    @classmethod
    def from_spec(cls, spec: dict) -> "Preparation":
        extra = spec.keys() - cls.__dataclass_fields__.keys()
        if extra:
            raise ValueError(f"unsupported dataset options: {', '.join(sorted(extra))}")
        sources = spec.get("sources")
        if (
            not isinstance(sources, list)
            or not 1 <= len(sources) <= 256
            or any(not isinstance(path, str) or not path for path in sources)
        ):
            raise ValueError("sources must contain between 1 and 256 project-relative filenames")
        # The manifest is returned within a 1 MiB worker event.
        if sum(len(json.dumps(path)) for path in sources) > _MAX_SOURCE_PATH_JSON_BYTES:
            raise ValueError("combined source filenames exceed the manifest size budget")
        output = spec.get("output")
        if not isinstance(output, str) or not output:
            raise ValueError("output must be a project-relative directory")
        fraction = spec.get("validation_fraction", 0.1)
        if (
            type(fraction) not in (float, int)
            or not 0 <= fraction < 1
            or not math.isfinite(fraction)
        ):
            raise ValueError("validation_fraction must be in [0, 1)")
        text_column = spec.get("text_column", "text")
        if not isinstance(text_column, str) or not 1 <= len(text_column) <= 256:
            raise ValueError("text_column must be a nonempty string of at most 256 characters")
        tokenizer = spec.get("tokenizer")
        if tokenizer is not None and (not isinstance(tokenizer, str) or not tokenizer):
            raise ValueError("tokenizer must be a project-relative tokenizer filename")
        return cls(
            tuple(sources),
            output,
            _integer(spec.get("vocab_size", 4096), "vocab_size", 16, 100_000),
            _integer(spec.get("block_size", 128), "block_size", 1, 4096),
            float(fraction),
            _integer(spec.get("seed", 0), "seed", 0, (1 << 64) - 1),
            text_column,
            _integer(spec.get("min_chars", 1), "min_chars", 1, _MAX_RECORD_BYTES),
            tokenizer,
        )


def _integer(value: object, field: str, minimum: int, maximum: int) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{field} must be an integer between {minimum} and {maximum}")
    return value


def _lines(stream: BinaryIO) -> Iterator[tuple[str, int]]:
    line_number = 0
    while raw := stream.readline(_MAX_RECORD_BYTES + 1):
        line_number += 1
        if len(raw) > _MAX_RECORD_BYTES:
            raise ValueError(f"line {line_number} exceeds the 1 MiB record limit")
        yield raw.decode("utf-8-sig" if line_number == 1 else "utf-8"), len(raw)


class _CsvLines:
    def __init__(self, stream: BinaryIO) -> None:
        self.lines = _lines(stream)
        self.record_bytes = 0

    def __iter__(self) -> "_CsvLines":
        return self

    def __next__(self) -> str:
        line, length = next(self.lines)
        self.record_bytes += length
        if self.record_bytes > _MAX_RECORD_BYTES:
            raise ValueError("CSV record exceeds the 1 MiB limit")
        return line


def _csv_records(stream: BinaryIO, column: str) -> Iterator[str]:
    source = _CsvLines(stream)
    reader = csv.reader(source, strict=True)
    previous_limit = csv.field_size_limit(_MAX_RECORD_BYTES)
    try:
        header = next(reader, [])
        if header.count(column) != 1:
            raise ValueError(f"CSV header must contain exactly one {column!r} field")
        index = header.index(column)
        source.record_bytes = 0
        for row in reader:
            if row:
                if len(row) != len(header):
                    raise ValueError(f"CSV record ending at line {reader.line_num} has wrong width")
                yield row[index]
            source.record_bytes = 0
    finally:
        csv.field_size_limit(previous_limit)


def _parquet_file(source: BinaryIO | Path) -> pq.ParquetFile:
    return pq.ParquetFile(
        source,
        thrift_string_size_limit=1 << 20,
        thrift_container_size_limit=1_000_000,
    )


def _check_row_groups(parquet: pq.ParquetFile) -> None:
    for index in range(parquet.num_row_groups):
        group = parquet.metadata.row_group(index)
        if group.total_byte_size > _MAX_ROW_GROUP_BYTES:
            raise ValueError("Parquet row group exceeds 256 MiB; rewrite with smaller row groups")


def _parquet_records(stream: BinaryIO, column: str) -> Iterator[object]:
    parquet = _parquet_file(stream)
    try:
        if parquet.schema_arrow.names.count(column) != 1:
            raise ValueError(f"Parquet schema must contain exactly one {column!r} column")
        dtype = parquet.schema_arrow.field(column).type
        if pa.types.is_dictionary(dtype):
            dtype = dtype.value_type
        if not (pa.types.is_string(dtype) or pa.types.is_large_string(dtype)):
            raise ValueError(f"Parquet column {column!r} must contain strings")
        _check_row_groups(parquet)
        for batch in parquet.iter_batches(batch_size=128, columns=[column], use_threads=False):
            for scalar in batch.column(0):
                yield scalar.as_py()
    finally:
        parquet.close()


def _records(stream: BinaryIO, suffix: str, column: str) -> Iterator[object]:
    match suffix:
        case ".csv":
            yield from _csv_records(stream, column)
        case ".parquet":
            yield from _parquet_records(stream, column)
        case ".txt":
            for line, _ in _lines(stream):
                yield line
        case ".jsonl":
            for line_number, (line, _) in enumerate(_lines(stream), start=1):
                if not line.strip():
                    continue
                value = json.loads(line)
                if not isinstance(value, dict) or column not in value:
                    raise ValueError(f"JSONL line {line_number} must include {column!r}")
                yield value[column]
        case _:
            raise ValueError(f"unsupported dataset format {suffix!r}")


def _clean(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError("dataset text must be a string")
    if len(value) > _MAX_RECORD_BYTES or len(value.encode("utf-8")) > _MAX_RECORD_BYTES:
        raise ValueError("dataset text exceeds the 1 MiB limit")
    return unicodedata.normalize(
        "NFC", value.replace("\r\n", "\n").replace("\r", "\n").replace("\0", "").strip()
    )


def _file_identity(file: os.stat_result) -> tuple[int, int, int, int, int]:
    return file.st_dev, file.st_ino, file.st_size, file.st_mtime_ns, file.st_ctime_ns


def _spool(
    database: sqlite3.Connection,
    workspace: Path,
    options: Preparation,
    progress: Callable[[dict], None],
) -> tuple[list[dict], dict]:
    database.execute("PRAGMA temp_store = FILE")
    database.execute("PRAGMA cache_size = -16384")
    database.execute(
        """CREATE TABLE document (
            ordinal INTEGER PRIMARY KEY,
            digest BLOB NOT NULL UNIQUE,
            split_key BLOB NOT NULL,
            validation INTEGER NOT NULL DEFAULT 0,
            text TEXT NOT NULL
        )"""
    )
    sources = []
    totals = {"seen": 0, "filtered": 0, "duplicates": 0, "retained": 0}
    seed = options.seed.to_bytes(8, "big")
    for source_name in options.sources:
        path = file_path(workspace, source_name)
        source_seen = 0
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            with os.fdopen(fd, "rb") as stream:
                before = os.fstat(stream.fileno())
                if not stat.S_ISREG(before.st_mode):
                    raise ValueError("dataset source is not a regular file")
                source_digest = hashlib.file_digest(stream, "sha256").hexdigest()
                stream.seek(0)
                for incoming in _records(stream, path.suffix.lower(), options.text_column):
                    source_seen += 1
                    totals["seen"] += 1
                    cleaned = _clean(incoming)
                    if len(cleaned) < options.min_chars:
                        totals["filtered"] += 1
                    else:
                        digest = hashlib.sha256(cleaned.encode("utf-8")).digest()
                        split_key = hashlib.sha256(seed + digest).digest()
                        result = database.execute(
                            """INSERT INTO document (digest, split_key, text) VALUES (?, ?, ?)
                               ON CONFLICT(digest) DO NOTHING""",
                            (digest, split_key, cleaned),
                        )
                        totals["retained"] += result.rowcount
                        totals["duplicates"] += 1 - result.rowcount
                    if totals["seen"] % _PROGRESS_RECORDS == 0:
                        database.commit()
                        progress({"phase": "ingest", **totals})
                if _file_identity(os.fstat(stream.fileno())) != _file_identity(before):
                    raise ValueError("source file changed during preparation")
        except (OSError, ValueError, TypeError, csv.Error, RecursionError) as error:
            raise ValueError(f"cannot ingest {source_name!r}: {error}") from error
        sources.append(
            {
                "path": source_name,
                "bytes": before.st_size,
                "sha256": source_digest,
                "records": source_seen,
            }
        )
        database.commit()
        progress({"phase": "ingest", **totals})
    if totals["retained"] == 0:
        raise ValueError("no documents remain after filtering and deduplication")
    return sources, totals


def _assign_validation(database: sqlite3.Connection, total: int, fraction: float) -> int:
    if fraction == 0:
        return 0
    if total < 2:
        raise ValueError("validation requires at least two distinct retained documents")
    count = min(total - 1, max(1, math.floor(total * fraction + 0.5)))
    database.execute(
        """UPDATE document SET validation = 1 WHERE ordinal IN (
            SELECT ordinal FROM document ORDER BY split_key, ordinal LIMIT ?
        )""",
        (count,),
    )
    database.commit()
    return count


def _texts(database: sqlite3.Connection, validation: bool) -> Iterator[str]:
    for (value,) in database.execute(
        "SELECT text FROM document WHERE validation = ? ORDER BY ordinal",
        (int(validation),),
    ):
        yield value


def _sample(database: sqlite3.Connection) -> list[str]:
    texts = []
    total_bytes = 0
    for value in _texts(database, False):
        byte_count = len(value.encode("utf-8"))
        if total_bytes + byte_count > _MAX_SAMPLE_BYTES:
            break
        total_bytes += byte_count
        texts.append(value)
        if len(texts) == 10_000:
            break
    return texts


def _read_tokenizer(path: Path) -> tuple[Tokenizer, bytes]:
    with path.open("rb") as stream:
        encoded = stream.read(_MAX_TOKENIZER_BYTES + 1)
    if len(encoded) > _MAX_TOKENIZER_BYTES:
        raise ValueError("dataset tokenizer exceeds 128 MiB")
    try:
        tokenizer = Tokenizer.from_buffer(encoded)
    except Exception as error:
        raise ValueError("invalid dataset tokenizer") from error
    vocab_size = tokenizer.get_vocab_size()
    if not len(_SPECIAL) < vocab_size <= 100_000:
        raise ValueError("tokenizer vocabulary must have between 5 and 100000 tokens")
    if set(tokenizer.get_vocab().values()) != set(range(vocab_size)):
        raise ValueError("tokenizer vocabulary must have contiguous IDs")
    reserved = {tokenizer.token_to_id(token) for token in _SPECIAL}
    if len(reserved) != len(_SPECIAL) or None in reserved:
        raise ValueError("tokenizer must define distinct <pad>, <bos>, <eos>, and <unk> tokens")
    tokenizer.encode_special_tokens = True
    return tokenizer, encoded


def _train_tokenizer(database: sqlite3.Connection, vocab_size: int) -> Tokenizer:
    sample = _sample(database)
    byte_level = pre_tokenizers.ByteLevel(add_prefix_space=False)
    alphabet = sorted(byte_level.alphabet())
    alphabet_limit = vocab_size - len(_SPECIAL)
    if alphabet_limit < len(alphabet):
        frequencies = Counter(
            char
            for value in sample
            for token, _ in byte_level.pre_tokenize_str(value)
            for char in token
        )
        alphabet = [
            char for char, _ in sorted(frequencies.items(), key=lambda entry: (-entry[1], entry[0]))
        ][:alphabet_limit]
    tokenizer = Tokenizer(models.BPE(unk_token=_SPECIAL[-1]))
    tokenizer.pre_tokenizer = byte_level
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.train_from_iterator(
        sample,
        trainer=trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=2,
            special_tokens=list(_SPECIAL),
            initial_alphabet=alphabet,
            limit_alphabet=alphabet_limit,
            max_token_length=64,
            show_progress=False,
        ),
        length=len(sample),
    )
    tokenizer.encode_special_tokens = True
    return tokenizer


def _schema(width: int) -> pa.Schema:
    return pa.schema(
        [
            pa.field(
                "input_ids",
                pa.list_(pa.field("element", pa.int32(), nullable=False), width),
                nullable=False,
            )
        ]
    )


def _write_split(path: Path, texts: Iterator[str], tokenizer: Tokenizer, block_size: int) -> dict:
    width = block_size + 1
    schema = _schema(width)
    rows_per_group = min(256, 65_536 // width)
    buffer: list[int] = []
    rows: list[list[int]] = []
    row_count = token_count = documents = 0
    pad, bos, eos, _ = (tokenizer.token_to_id(token) for token in _SPECIAL)
    reserved = {pad, bos, eos}
    with pq.ParquetWriter(path, schema, compression="zstd", use_dictionary=False) as writer:

        def flush() -> None:
            writer.write_table(
                pa.Table.from_arrays([pa.array(rows, type=schema[0].type)], schema=schema)
            )
            rows.clear()

        for value in texts:
            tokens = tokenizer.encode(value, add_special_tokens=False).ids
            if not reserved.isdisjoint(tokens):
                raise ValueError("tokenizer yielded a reserved boundary or padding token for text")
            buffer.append(bos)
            buffer.extend(tokens)
            buffer.append(eos)
            documents += 1
            token_count += len(tokens) + 2
            start = 0
            for offset in range(0, len(buffer) - block_size, block_size):
                rows.append(buffer[offset : offset + width])
                row_count += 1
                if len(rows) == rows_per_group:
                    flush()
                start = offset + block_size
            buffer = buffer[start:]
        if len(buffer) >= 2:
            rows.append(buffer + [pad] * (width - len(buffer)))
            row_count += 1
        if rows:
            flush()
    return {
        "documents": documents,
        "rows": row_count,
        "target_tokens": max(0, token_count - 1),
    }


def _canonical_hash(data: dict) -> str:
    return hashlib.sha256(
        json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def prepare(workspace: Path, spec: dict, progress: Callable[[dict], None]) -> dict:
    """Ingest, clean, split, tokenize, pack, and publish a new prepared dataset."""
    options = Preparation.from_spec(spec)
    output = workspace_path(workspace, options.output, must_exist=False)
    with atomic_directory(output) as stage:
        scratch = stage / ".scratch"
        scratch.mkdir()
        with closing(sqlite3.connect(scratch / "documents.sqlite3")) as database:
            sources, totals = _spool(database, workspace, options, progress)
            validation = _assign_validation(
                database, totals["retained"], options.validation_fraction
            )
            progress(
                {
                    "phase": "tokenizer",
                    "training_documents": totals["retained"] - validation,
                }
            )
            target_tokenizer = stage / "tokenizer.json"
            if options.tokenizer is None:
                tokenizer = _train_tokenizer(database, options.vocab_size)
                tokenizer.save(str(target_tokenizer))
            else:
                tokenizer, encoded = _read_tokenizer(file_path(workspace, options.tokenizer))
                target_tokenizer.write_bytes(encoded)
            splits = {}
            for split in _SPLITS:
                splits[split] = _write_split(
                    stage / f"{split}.parquet",
                    _texts(database, split == "validation"),
                    tokenizer,
                    options.block_size,
                )
                progress({"phase": "pack", "split": split, **splits[split]})
        shutil.rmtree(scratch)
        manifest = {
            "version": 1,
            "block_size": options.block_size,
            "vocab_size": tokenizer.get_vocab_size(),
            **{
                key: tokenizer.token_to_id(token)
                for key, token in zip(_SPECIAL_KEYS, _SPECIAL, strict=True)
            },
            "text_column": options.text_column,
            "min_chars": options.min_chars,
            "requested_vocab_size": options.vocab_size if options.tokenizer is None else None,
            "source_tokenizer": options.tokenizer,
            "validation_fraction": options.validation_fraction,
            "seed": options.seed,
            "sources": sources,
            "counts": totals,
            "splits": splits,
            "files": {
                name: {
                    "sha256": sha256_file(stage / name),
                    "bytes": (stage / name).stat().st_size,
                }
                for name in _ARTIFACTS
            },
        }
        manifest["id"] = _canonical_hash(manifest)
        write_json(stage / "manifest.json", manifest)
    return {"dataset": options.output, "manifest": manifest}


def _verify_manifest(data: object) -> dict:
    if not isinstance(data, dict) or type(data.get("version")) is not int or data["version"] != 1:
        raise ValueError("unsupported dataset manifest version")
    expected_id = _canonical_hash({key: value for key, value in data.items() if key != "id"})
    if data.get("id") != expected_id:
        raise ValueError("dataset manifest fingerprint mismatch")
    block_size = _integer(data.get("block_size"), "block_size", 1, 4096)
    vocab_size = _integer(data.get("vocab_size"), "vocab_size", len(_SPECIAL) + 1, 100_000)
    ids = [_integer(data.get(key), key, 0, vocab_size - 1) for key in _SPECIAL_KEYS]
    if len(set(ids)) != len(ids):
        raise ValueError("dataset tokenizer special IDs must be distinct")
    splits = data.get("splits")
    if not isinstance(splits, dict) or splits.keys() != set(_SPLITS):
        raise ValueError("invalid dataset manifest splits")
    for split, stats in splits.items():
        if not isinstance(stats, dict):
            raise TypeError(f"invalid dataset split: {split}")
        rows = _integer(stats.get("rows"), "rows", int(split == "train"), (1 << 63) - 1)
        targets = _integer(stats.get("target_tokens"), "target_tokens", rows, rows * block_size)
        docs = _integer(stats.get("documents"), "documents", int(rows > 0), 1 << 63)
        if (rows == 0 and docs != 0) or (rows > 0 and targets < docs):
            raise ValueError(f"inconsistent dataset split: {split}")
    files = data.get("files")
    if not isinstance(files, dict) or files.keys() != set(_ARTIFACTS):
        raise ValueError("invalid dataset manifest files")
    for name, digest in files.items():
        checksum = digest.get("sha256") if isinstance(digest, dict) else None
        if (
            not isinstance(checksum, str)
            or len(checksum) != 64
            or any(char not in "0123456789abcdef" for char in checksum)
        ):
            raise ValueError(f"invalid artifact SHA-256: {name}")
        _integer(digest.get("bytes"), "artifact bytes", 1, (1 << 63) - 1)
    return data


def load_manifest(dataset: Path, *, verify_files: bool = True) -> dict:
    """Read a prepared manifest and optionally verify the named artifact bytes."""
    if not stat.S_ISDIR(dataset.lstat().st_mode):
        raise ValueError("prepared dataset must be a directory")
    manifest = _verify_manifest(read_json(file_path(dataset, "manifest.json")))
    if verify_files:
        for name in _ARTIFACTS:
            path = file_path(dataset, name)
            expected = manifest["files"][name]
            if path.stat().st_size != expected["bytes"] or sha256_file(path) != expected["sha256"]:
                raise ValueError(f"dataset artifact integrity check failed: {name}")
    return manifest


def _verify_split(path: Path, split: str, manifest: dict) -> None:
    width = manifest["block_size"] + 1
    parquet = _parquet_file(path)
    try:
        _check_row_groups(parquet)
        if not parquet.schema_arrow.equals(_schema(width)):
            raise ValueError(f"invalid packed schema: {path.name}")
        expected = manifest["splits"][split]
        if parquet.metadata.num_rows != expected["rows"]:
            raise ValueError(f"packed row count mismatch: {path.name}")
        targets = rows = 0
        previous_last = None
        pad = manifest["pad_token_id"]
        for batch in parquet.iter_batches(batch_size=min(256, 65_536 // width), use_threads=False):
            array = batch.column(0)
            tokens = array.flatten()
            if array.null_count or tokens.null_count:
                raise ValueError(f"null packed token: {path.name}")
            limits = pc.min_max(tokens).as_py()
            if limits["min"] < 0 or limits["max"] >= manifest["vocab_size"]:
                raise ValueError(f"packed token out of range: {path.name}")
            starts = pc.list_element(array, 0)
            ends = pc.list_element(array, width - 1)
            if (previous_last is not None and starts[0].as_py() != previous_last) or pc.any(
                pc.not_equal(starts.slice(1), ends.slice(0, len(ends) - 1))
            ).as_py():
                raise ValueError(f"packed windows do not overlap: {path.name}")
            previous_last = ends[-1].as_py()
            target_count = len(array) * (width - 1)
            if pc.any(pc.equal(tokens, pad)).as_py():
                for row_index, packed in enumerate(array.to_pylist(), start=rows):
                    if pad in packed:
                        first = packed.index(pad)
                        padding = len(packed) - first
                        if (
                            first < 2
                            or row_index != expected["rows"] - 1
                            or packed[first:] != [pad] * padding
                        ):
                            raise ValueError(f"invalid packed padding: {path.name}")
                        target_count -= padding
            targets += target_count
            rows += len(array)
        if targets != expected["target_tokens"] or rows != expected["rows"]:
            raise ValueError(f"packed token or row count mismatch: {path.name}")
    finally:
        parquet.close()


def verify(workspace: Path, spec: dict, progress: Callable[[dict], None]) -> dict:
    """Verify file integrity, tokenizer consistency, and every packed token row."""
    if spec.keys() != {"dataset"}:
        raise ValueError("verify_dataset accepts a dataset directory")
    dataset = workspace_path(workspace, spec["dataset"])
    manifest = load_manifest(dataset)
    tokenizer, _ = _read_tokenizer(file_path(dataset, "tokenizer.json"))
    if tokenizer.get_vocab_size() != manifest["vocab_size"] or any(
        tokenizer.token_to_id(token) != manifest[key]
        for key, token in zip(_SPECIAL_KEYS, _SPECIAL, strict=True)
    ):
        raise ValueError("dataset tokenizer does not match its manifest")
    for split in _SPLITS:
        _verify_split(file_path(dataset, f"{split}.parquet"), split, manifest)
        progress({"phase": "verify", "split": split, **manifest["splits"][split]})
    return {"dataset": spec["dataset"], "manifest": manifest}
