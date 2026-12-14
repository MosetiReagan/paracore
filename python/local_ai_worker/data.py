"""Reproducible preparation and verification of local training datasets."""

import csv
import fcntl
import hashlib
import json
import math
import os
import re
import shutil
import sqlite3
import stat
import struct
import time
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import tokenizers as tokenizers_library
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from .paths import (
    atomic_directory,
    file_path,
    read_json,
    sha256_file,
    sync_directory,
    workspace_path,
    write_json,
)

_SPLITS = ("train", "validation")
_LEGACY_ARTIFACTS = ("tokenizer.json", "train.parquet", "validation.parquet")
_ARTIFACTS = (*_LEGACY_ARTIFACTS, "provenance.parquet")
_SPECIAL = ("<pad>", "<bos>", "<eos>", "<unk>")
_SPECIAL_KEYS = ("pad_token_id", "bos_token_id", "eos_token_id", "unk_token_id")
_PRETRAINED_PAD = -100
_PRETRAINED_VOCAB_LIMIT = 1_048_576
_MAX_RECORD_BYTES = 1 << 20
_MAX_SAMPLE_BYTES = 8 << 20
_MAX_ROW_GROUP_BYTES = 256 << 20
_MAX_TOKENIZER_BYTES = 128 << 20
_MAX_SOURCE_PATH_JSON_BYTES = 768 << 10
_PROGRESS_RECORDS = 10_000
_SPOOL_MARKER = ".prepare-owner.json"
_SPOOL_TYPE = "local-ai-dataset-spool"
_SPOOL_WRITER_LOCK = ".prepare-writer.lock"
_SPOOL_WRITER_WAIT_SECONDS = 30.0
_DEFAULT_SPOOL_BYTES = 4 << 30
_MAX_OWNER_BYTES = 16 << 10
_PREPROCESSING_ALGORITHMS = {
    "cleaning": "utf8-nfc-newlines-remove-nul-strip-v1",
    "deduplication": "first-cleaned-sha256-v1",
    "split": "seed-sha256-ranked-v1",
    "packing": "bos-eos-stride-block-size-v1",
    "truncation": "reject",
}
_PRETRAINED_ALGORITHMS = {
    **_PREPROCESSING_ALGORITHMS,
    "packing": "eos-only-stride-block-size-v1",
}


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
    pretrained: str | None
    tokenizer_sha256: str | None
    spool_retention_seconds: int
    max_spool_bytes: int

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
        pretrained = spec.get("pretrained")
        if "pretrained" in spec:
            if not isinstance(pretrained, str) or not pretrained:
                raise ValueError("pretrained must be a project-relative model directory")
            if "tokenizer" in spec:
                raise ValueError("pretrained and tokenizer are mutually exclusive")
        tokenizer_sha256 = spec.get("tokenizer_sha256")
        if tokenizer_sha256 is not None:
            _checksum(tokenizer_sha256, "tokenizer_sha256")
            if tokenizer is None and pretrained is None:
                raise ValueError("tokenizer_sha256 requires an external tokenizer")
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
            pretrained,
            tokenizer_sha256,
            _integer(spec.get("spool_retention_seconds", 0), "spool_retention_seconds", 0, 604800),
            _integer(
                spec.get("max_spool_bytes", _DEFAULT_SPOOL_BYTES),
                "max_spool_bytes",
                1 << 20,
                1 << 40,
            ),
        )


def _integer(value: object, field: str, minimum: int, maximum: int) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{field} must be an integer between {minimum} and {maximum}")
    return value


def _checksum(value: object, field: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(char not in "0123456789abcdef" for char in value)
    ):
        raise ValueError(f"invalid SHA-256: {field}")
    return value


def _directory_bytes(directory: Path) -> int:
    total = 0
    for parent, directories, filenames in os.walk(directory, followlinks=False):
        directories[:] = [name for name in directories if not (Path(parent) / name).is_symlink()]
        for filename in filenames:
            try:
                info = (Path(parent) / filename).lstat()
            except FileNotFoundError:
                continue
            if stat.S_ISREG(info.st_mode):
                total += info.st_size
    return total


def _raw_spool_bytes(stage: Path) -> int:
    scratch = stage / ".scratch"
    return 0 if scratch.is_symlink() else _directory_bytes(scratch)


def cleanup_spools(
    workspace: Path,
    progress: Callable[[dict], None],
    *,
    retention_seconds: int | None = None,
    max_bytes: int = _DEFAULT_SPOOL_BYTES,
) -> dict:
    """Reap only identified, unlocked preparation stages; never follow links.

    A worker holds the marker's flock until its atomic directory has either
    published or been removed. The lock, rather than a reusable PID or elapsed
    heartbeat, proves that an input is still owned by a live preparation.
    """
    report = {
        name: {"count": 0, "bytes": 0, "spool_bytes": 0}
        for name in ("removed", "active", "retained", "unowned")
    }
    for parent, directories, _ in os.walk(workspace, followlinks=False):
        for name in tuple(directories):
            stage = Path(parent) / name
            if stage.is_symlink():
                directories.remove(name)
                continue
            if not name.startswith("."):
                continue
            marker = stage / _SPOOL_MARKER
            try:
                fd = os.open(marker, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            except (FileNotFoundError, NotADirectoryError):
                # Baseline releases had no ownership lock. Inventory their
                # characteristic spool without guessing whether it is active.
                scratch = stage / ".scratch"
                spool = scratch / "documents.sqlite3"
                if (
                    not scratch.is_symlink()
                    and not spool.is_symlink()
                    and scratch.is_dir()
                    and spool.is_file()
                ):
                    size = _directory_bytes(stage)
                    directories.remove(name)
                    report["unowned"]["count"] += 1
                    report["unowned"]["bytes"] += size
                    report["unowned"]["spool_bytes"] += _raw_spool_bytes(stage)
                    progress(
                        {
                            "phase": "spool_cleanup",
                            "path": str(stage.relative_to(workspace)),
                            "outcome": "unowned",
                            "bytes": size,
                        }
                    )
                continue
            except OSError:
                # A link or unreadable file is not proof of cleanup ownership.
                directories.remove(name)
                continue
            with os.fdopen(fd, "rb") as stream:
                info = os.fstat(fd)
                if not stat.S_ISREG(info.st_mode) or info.st_size > _MAX_OWNER_BYTES:
                    continue
                try:
                    owner = json.loads(stream.read(_MAX_OWNER_BYTES + 1))
                    if (
                        not isinstance(owner, dict)
                        or owner.keys()
                        != {"version", "type", "workspace", "output", "retention_seconds"}
                        or type(owner.get("version")) is not int
                        or owner["version"] != 1
                        or owner.get("type") != _SPOOL_TYPE
                        or owner.get("workspace") != str(workspace.resolve())
                    ):
                        continue
                    destination = workspace_path(workspace, owner["output"], must_exist=False)
                    if destination.parent != stage.parent or not stage.name.startswith(
                        f".{destination.name}-"
                    ):
                        continue
                    keep = _integer(owner["retention_seconds"], "retention_seconds", 0, 604800)
                except (ValueError, TypeError, KeyError, OSError):
                    continue
                directories.remove(name)
                size = _directory_bytes(stage)
                spool_bytes = _raw_spool_bytes(stage)
                outcome = "active"
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    pass
                else:
                    keep = keep if retention_seconds is None else retention_seconds
                    if time.time() - info.st_mtime >= keep:
                        try:
                            shutil.rmtree(stage)
                        except FileNotFoundError:
                            # A concurrent sweeper already removed this exact stage.
                            continue
                        outcome = "removed"
                    else:
                        outcome = "retained"
                report[outcome]["count"] += 1
                report[outcome]["bytes"] += size
                report[outcome]["spool_bytes"] += spool_bytes
                progress(
                    {
                        "phase": "spool_cleanup",
                        "path": str(stage.relative_to(workspace)),
                        "outcome": outcome,
                        "bytes": size,
                    }
                )
    report["max_bytes"] = max_bytes
    report["over_limit"] = (
        sum(report[name]["spool_bytes"] for name in ("active", "retained", "unowned")) > max_bytes
    )
    return report


def cleanup(workspace: Path, spec: dict, progress: Callable[[dict], None]) -> dict:
    """Allowlisted lifecycle hook used after reaping workers and on restart."""
    if spec.keys() - {"retention_seconds", "max_bytes"}:
        raise ValueError("cleanup_dataset_spools accepts retention_seconds and max_bytes")
    retention = spec.get("retention_seconds")
    if retention is not None:
        retention = _integer(retention, "retention_seconds", 0, 604800)
    maximum = _integer(spec.get("max_bytes", _DEFAULT_SPOOL_BYTES), "max_bytes", 1 << 20, 1 << 40)
    return cleanup_spools(workspace, progress, retention_seconds=retention, max_bytes=maximum)


@contextmanager
def _spool_admission(
    workspace: Path, stage: Path, maximum: int, progress: Callable[[dict], None]
) -> Iterator[int]:
    """Serialize raw-spool mutation and refresh capacity before allocating it.

    Other preparations can tokenize and pack their read-only spools concurrently.
    Keep the coordination inode: unlinking it would allow two distinct locks.
    """
    try:
        fd = os.open(
            workspace / _SPOOL_WRITER_LOCK,
            os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC,
            0o600,
        )
    except OSError as error:
        raise ValueError("cannot open raw-text spool writer admission file") from error
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("raw-text spool writer admission file must be a regular file")
        deadline = time.monotonic() + _SPOOL_WRITER_WAIT_SECONDS
        waiting = False
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise ValueError(
                        "timed out waiting for the project's raw-text spool writer; "
                        "retry after the active ingestion finishes"
                    ) from None
                if not waiting:
                    progress({"phase": "spool_admission", "status": "waiting"})
                    waiting = True
                time.sleep(min(0.05, remaining))
        own_path = str(stage.relative_to(workspace))

        def report_cleanup(event: dict) -> None:
            if event["path"] != own_path:
                progress(event)

        report = cleanup_spools(workspace, report_cleanup, max_bytes=maximum)
        used = sum(report[name]["spool_bytes"] for name in ("active", "retained", "unowned"))
        other_bytes = max(0, used - _raw_spool_bytes(stage))
        if other_bytes >= maximum:
            raise ValueError("active or retained raw-text spools exhaust max_spool_bytes")
        yield other_bytes
    finally:
        os.close(fd)


@contextmanager
def _preparation_directory(workspace: Path, output: Path, options: Preparation) -> Iterator[Path]:
    owner_fd = None
    try:
        with atomic_directory(output) as stage:
            marker = stage / _SPOOL_MARKER
            owner_fd = os.open(marker, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
            fcntl.flock(owner_fd, fcntl.LOCK_EX)
            owner = {
                "version": 1,
                "type": _SPOOL_TYPE,
                "workspace": str(workspace.resolve()),
                "output": options.output,
                "retention_seconds": options.spool_retention_seconds,
            }
            os.write(owner_fd, json.dumps(owner, ensure_ascii=False).encode())
            os.fsync(owner_fd)
            sync_directory(stage)
            yield stage
            # Retain the marker through fsync/rename. A crash before publication
            # leaves an identifiable stage even after its raw spool was removed.
        (output / _SPOOL_MARKER).unlink()
        sync_directory(output)
    finally:
        if owner_fd is not None:
            os.close(owner_fd)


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


def _upload_records(stream: BinaryIO, suffix: str, column: str | None) -> Iterator[object]:
    if column is not None or suffix == ".txt":
        yield from _records(stream, suffix, column or "text")
    elif suffix == ".csv":
        source = _CsvLines(stream)
        reader = csv.reader(source, strict=True)
        previous_limit = csv.field_size_limit(_MAX_RECORD_BYTES)
        try:
            header = next(reader, [])
            if not header or any(not value for value in header) or len(header) != len(set(header)):
                raise ValueError("CSV requires a nonempty header with distinct fields")
            source.record_bytes = 0
            for row in reader:
                if row:
                    if len(row) != len(header):
                        raise ValueError("CSV record has wrong width")
                    for value in row:
                        _clean(value)
                    yield " ".join(row)
                source.record_bytes = 0
        finally:
            csv.field_size_limit(previous_limit)
    elif suffix == ".jsonl":
        for line, _ in _lines(stream):
            if line.strip():
                record = json.loads(line)
                if not isinstance(record, dict) or not any(
                    isinstance(value, str) for value in record.values()
                ):
                    raise ValueError("JSONL requires objects with at least one string field")
                for value in record.values():
                    if isinstance(value, str):
                        _clean(value)
                yield line
    elif suffix == ".parquet":
        with closing(_parquet_file(stream)) as parquet:
            _check_row_groups(parquet)
            names = parquet.schema_arrow.names
            if len(names) != len(set(names)):
                raise ValueError("Parquet requires distinct column names")
            columns = []
            for field in parquet.schema_arrow:
                dtype = field.type.value_type if pa.types.is_dictionary(field.type) else field.type
                if pa.types.is_string(dtype) or pa.types.is_large_string(dtype):
                    columns.append(field.name)
            if not columns:
                raise ValueError("Parquet requires at least one string column")
            # Read every column to detect an incomplete/corrupted payload, even
            # if preparation will later select only one text field.
            for batch in parquet.iter_batches(batch_size=128, use_threads=False):
                for row in batch.to_pylist():
                    strings = [row[name] for name in columns if isinstance(row[name], str)]
                    if not strings:
                        raise ValueError("Parquet record has no string text")
                    for value in strings:
                        _clean(value)
                    yield " ".join(strings)
    else:
        raise ValueError(f"unsupported dataset format {suffix!r}")


def validate_source(workspace: Path, spec: dict, progress: Callable[[dict], None]) -> dict:
    """Validate an unpublished upload without requiring a chosen text column."""
    if spec.keys() - {"source", "format", "text_column"} or not {"source", "format"} <= spec.keys():
        raise ValueError("validate_source requires source and format; text_column is optional")
    suffix = spec["format"]
    if not isinstance(suffix, str):
        raise TypeError("source format must be txt, csv, jsonl, or parquet")
    suffix = "." + suffix.lower().lstrip(".")
    if suffix not in {".txt", ".csv", ".jsonl", ".parquet"}:
        raise ValueError("source format must be txt, csv, jsonl, or parquet")
    column = spec.get("text_column")
    if column is not None and (not isinstance(column, str) or not 1 <= len(column) <= 256):
        raise ValueError("text_column must be a nonempty string of at most 256 characters")
    path = file_path(workspace, spec["source"])
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("uploaded source must be a regular file")
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        count = nonempty = 0
        for value in _upload_records(stream, suffix, column):
            nonempty += int(bool(_clean(value)))
            count += 1
            if count % _PROGRESS_RECORDS == 0:
                progress({"phase": "validate_source", "records": count})
        if not nonempty:
            raise ValueError("uploaded source contains no nonempty text records")
        if _file_identity(os.fstat(fd)) != _file_identity(before):
            raise ValueError("uploaded source changed during validation")
    return {"bytes": before.st_size, "sha256": digest, "records": count, "format": suffix[1:]}


def _file_identity(file: os.stat_result) -> tuple[int, int, int, int, int]:
    return file.st_dev, file.st_ino, file.st_size, file.st_mtime_ns, file.st_ctime_ns


def _spool_bytes(database: sqlite3.Connection, scratch: Path) -> int:
    # A stat-only check misses SQLite's dirty pages, which can remain cached
    # until commit. Account for the logical DB allocation plus on-disk journals.
    logical = (
        database.execute("PRAGMA page_count").fetchone()[0]
        * database.execute("PRAGMA page_size").fetchone()[0]
    )
    main = scratch / "documents.sqlite3"
    return _directory_bytes(scratch) + max(0, logical - main.stat().st_size)


def _spool(
    database: sqlite3.Connection,
    workspace: Path,
    options: Preparation,
    progress: Callable[[dict], None],
    *,
    other_spool_bytes: int = 0,
) -> tuple[list[dict], dict]:
    database.execute("PRAGMA temp_store = FILE")
    database.execute("PRAGMA cache_size = -16384")
    page_size = database.execute("PRAGMA page_size").fetchone()[0]
    # Reserve space for the rollback journal and page/marker overhead as well
    # as the database. This also limits dirty pages
    # before SQLite has flushed them, independently of the periodic measurement.
    maximum_pages = max(2, (options.max_spool_bytes - other_spool_bytes) // (3 * page_size))
    database.execute(f"PRAGMA max_page_count = {maximum_pages}")
    database.execute(
        """CREATE TABLE document (
            ordinal INTEGER PRIMARY KEY,
            digest BLOB NOT NULL UNIQUE,
            split_key BLOB NOT NULL,
            validation INTEGER NOT NULL DEFAULT 0,
            source_index INTEGER NOT NULL,
            source_record INTEGER NOT NULL,
            text TEXT NOT NULL
        )"""
    )
    sources = []
    totals = {"seen": 0, "filtered": 0, "duplicates": 0, "retained": 0}
    seed = options.seed.to_bytes(8, "big")
    scratch = Path(database.execute("PRAGMA database_list").fetchone()[2]).parent
    bytes_since_check = 0
    for source_index, source_name in enumerate(options.sources):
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
                    bytes_since_check += len(cleaned.encode("utf-8"))
                    if len(cleaned) < options.min_chars:
                        totals["filtered"] += 1
                    else:
                        digest = hashlib.sha256(cleaned.encode("utf-8")).digest()
                        split_key = hashlib.sha256(seed + digest).digest()
                        try:
                            result = database.execute(
                                """INSERT INTO document
                                   (digest, split_key, text, source_index, source_record)
                                   VALUES (?, ?, ?, ?, ?)
                                   ON CONFLICT(digest) DO NOTHING""",
                                (digest, split_key, cleaned, source_index, source_seen),
                            )
                        except sqlite3.OperationalError as error:
                            if error.sqlite_errorcode == sqlite3.SQLITE_FULL:
                                raise ValueError(
                                    f"raw-text spool reached max_spool_bytes={options.max_spool_bytes} "
                                    "or exhausted storage; no dataset was published"
                                ) from error
                            raise
                        totals["retained"] += result.rowcount
                        totals["duplicates"] += 1 - result.rowcount
                    if bytes_since_check >= 65_536 or totals["seen"] % 256 == 0:
                        used = other_spool_bytes + _spool_bytes(database, scratch)
                        bytes_since_check = 0
                        if used > options.max_spool_bytes:
                            raise ValueError(
                                f"raw-text spool uses {used} bytes, exceeds "
                                f"max_spool_bytes={options.max_spool_bytes}; "
                                "reduce the input or explicitly raise the spool budget"
                            )
                    if totals["seen"] % _PROGRESS_RECORDS == 0:
                        database.commit()
                        progress(
                            {
                                "phase": "ingest",
                                **totals,
                                "spool_bytes": _spool_bytes(database, scratch),
                            }
                        )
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
        used = other_spool_bytes + _spool_bytes(database, scratch)
        if used > options.max_spool_bytes:
            raise ValueError(f"raw-text spool exceeds max_spool_bytes={options.max_spool_bytes}")
        progress({"phase": "ingest", **totals, "spool_bytes": _spool_bytes(database, scratch)})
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


def _read_tokenizer(path: Path, *, pretrained: bool = False) -> tuple[Tokenizer, bytes]:
    with path.open("rb") as stream:
        encoded = stream.read(_MAX_TOKENIZER_BYTES + 1)
    if len(encoded) > _MAX_TOKENIZER_BYTES:
        raise ValueError("dataset tokenizer exceeds 128 MiB")
    try:
        tokenizer = Tokenizer.from_buffer(encoded)
    except Exception as error:
        raise ValueError("invalid dataset tokenizer") from error
    if tokenizer.truncation is not None:
        raise ValueError(
            "incompatible tokenizer: embedded truncation can discard document content; "
            "explicitly migrate the tokenizer with no_truncation() and save a new identity"
        )
    if tokenizer.padding is not None:
        raise ValueError(
            "incompatible tokenizer: embedded padding conflicts with sequence packing; "
            "explicitly migrate the tokenizer with no_padding() and save a new identity"
        )
    configuration = json.loads(encoded)
    if configuration.get("model", {}).get("dropout") not in (None, 0, 0.0):
        raise ValueError("incompatible tokenizer: stochastic BPE dropout prevents reproducibility")
    vocab_size = tokenizer.get_vocab_size()
    if pretrained:
        _integer(vocab_size, "tokenizer vocabulary size", 2, _PRETRAINED_VOCAB_LIMIT)
    elif not len(_SPECIAL) < vocab_size <= 100_000:
        raise ValueError("tokenizer vocabulary must have between 5 and 100000 tokens")
    if set(tokenizer.get_vocab().values()) != set(range(vocab_size)):
        raise ValueError("tokenizer vocabulary must have contiguous IDs")
    tokenizer.encode_special_tokens = True
    if pretrained:
        if not isinstance(tokenizer.model, models.BPE):
            raise ValueError("pretrained Qwen requires a BPE tokenizer")
        # Tokenizers can assign new IDs when deserializing inconsistent added tokens.
        for token in configuration.get("added_tokens", []):
            if tokenizer.token_to_id(token["content"]) != token["id"]:
                raise ValueError("pretrained tokenizer added-token ID mismatch")
        return tokenizer, encoded
    reserved = {tokenizer.token_to_id(token) for token in _SPECIAL}
    if len(reserved) != len(_SPECIAL) or None in reserved:
        raise ValueError("tokenizer must define distinct <pad>, <bos>, <eos>, and <unk> tokens")
    model = configuration.get("model", {})
    if model.get("unk_token") not in (None, "<unk>") or model.get("unk_id") not in (
        None,
        tokenizer.token_to_id("<unk>"),
    ):
        raise ValueError("incompatible tokenizer: model unknown token differs from reserved <unk>")
    return tokenizer, encoded


def _check_pretrained(metadata: dict, size: int) -> None:
    if not isinstance(metadata, dict) or metadata.keys() != {
        "model_type",
        "vocab_size",
        "bos_token_id",
        "eos_token_id",
        "config_sha256",
        "tokenizer_sha256",
    }:
        raise ValueError("invalid pretrained tokenizer metadata")
    if metadata["model_type"] not in ("qwen2", "qwen3", "qwen3_5", "qwen3_5_text"):
        raise ValueError("pretrained tokenizer requires a Qwen2, Qwen3 or Qwen3.5 model")
    _integer(metadata["vocab_size"], "pretrained vocab_size", size, _PRETRAINED_VOCAB_LIMIT)
    _integer(metadata["eos_token_id"], "eos_token_id", 0, size - 1)
    if metadata["bos_token_id"] is not None:
        _integer(metadata["bos_token_id"], "bos_token_id", 0, size - 1)
    _checksum(metadata["config_sha256"], "pretrained config")
    _checksum(metadata["tokenizer_sha256"], "pretrained tokenizer")


def _special_ids(tokenizer: Tokenizer, pretrained: dict | None) -> dict:
    if pretrained is None:
        return {
            key: tokenizer.token_to_id(token)
            for key, token in zip(_SPECIAL_KEYS, _SPECIAL, strict=True)
        }
    _check_pretrained(pretrained, tokenizer.get_vocab_size())
    special = tokenizer.get_added_tokens_decoder()
    bos, eos = pretrained["bos_token_id"], pretrained["eos_token_id"]
    for boundary in (bos, eos):
        if boundary is not None and (boundary not in special or not special[boundary].special):
            raise ValueError("pretrained BOS/EOS must identify special tokenizer tokens")
    unk = tokenizer.model.unk_token
    unknown = tokenizer.token_to_id(unk) if unk is not None else None
    if unk is not None and unknown in (None, bos, eos):
        raise ValueError("pretrained tokenizer unknown token is missing or conflicts with BOS/EOS")
    # Never mask real Qwen IDs, including when the model aliases PAD to EOS.
    return {
        "pad_token_id": _PRETRAINED_PAD,
        "bos_token_id": bos,
        "eos_token_id": eos,
        "unk_token_id": unknown,
    }


def _pretrained_files(directory: Path) -> tuple[Tokenizer, bytes, dict]:
    if not stat.S_ISDIR(directory.lstat().st_mode):
        raise ValueError("pretrained model must be a directory")
    config_path = file_path(directory, "config.json")
    if config_path.stat().st_size > 1 << 20:
        raise ValueError("pretrained configuration exceeds 1 MiB")
    config_sha256 = sha256_file(config_path)
    config = read_json(config_path)
    if not isinstance(config, dict):
        raise TypeError("invalid pretrained model configuration")
    if sha256_file(config_path) != config_sha256:
        raise ValueError("pretrained model configuration changed while reading")
    # Qwen3.5 wraps the text decoder in a multimodal config. Bind the dataset
    # to the complete file while reading token IDs only from the text decoder.
    model_type = config.get("model_type")
    if model_type == "qwen3_5":
        config = config.get("text_config")
        if not isinstance(config, dict) or config.get("model_type") != "qwen3_5_text":
            raise ValueError("Qwen3.5 requires a qwen3_5_text text_config")
    tokenizer, encoded = _read_tokenizer(file_path(directory, "tokenizer.json"), pretrained=True)
    metadata = {
        "model_type": model_type,
        "vocab_size": config.get("vocab_size"),
        "bos_token_id": config.get("bos_token_id"),
        "eos_token_id": config.get("eos_token_id"),
        "config_sha256": config_sha256,
        "tokenizer_sha256": hashlib.sha256(encoded).hexdigest(),
    }
    special = _special_ids(tokenizer, metadata)
    if config.get("unk_token_id") is not None and (
        type(config["unk_token_id"]) is not int or config["unk_token_id"] != special["unk_token_id"]
    ):
        raise ValueError("pretrained tokenizer and model unknown token differ")
    return tokenizer, encoded, metadata


def read_pretrained_tokenizer(directory: Path) -> tuple[Tokenizer, dict]:
    """Read a workspace-validated local Qwen directory without loading executable code."""
    tokenizer, _, metadata = _pretrained_files(directory)
    return tokenizer, metadata


def _tokenizer_identity(tokenizer: Tokenizer, encoded: bytes, pretrained: dict | None) -> dict:
    return {
        "sha256": hashlib.sha256(encoded).hexdigest(),
        "configuration_sha256": _canonical_hash(json.loads(encoded)),
        "vocabulary_sha256": _canonical_hash(tokenizer.get_vocab()),
        "vocab_size": tokenizer.get_vocab_size(),
        "special_tokens": _special_ids(tokenizer, pretrained),
        "encoding": {
            "add_special_tokens": False,
            "encode_special_tokens": True,
            "truncation": None,
            "padding": None,
        },
    }


def _full_encoding(tokenizer: Tokenizer, value: str) -> list[int]:
    encoded = tokenizer.encode(value, add_special_tokens=False)
    if not encoded.ids or encoded.overflowing:
        raise ValueError("tokenizer failed full-document integrity: empty or overflowing encoding")
    # Offsets refer to the original Unicode text, including normalizer mappings.
    # Every non-whitespace code point must be represented. This independently
    # rejects a normalizer/pre-tokenizer that silently discards part of a record.
    covered = 0
    for start, end in encoded.offsets:
        if start > covered and value[covered:start].strip():
            raise ValueError("tokenizer failed full-document integrity: uncovered source content")
        covered = max(covered, end)
    if value[covered:].strip():
        raise ValueError("tokenizer failed full-document integrity: uncovered source content")
    return encoded.ids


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


def _provenance_schema() -> pa.Schema:
    return pa.schema(
        [
            pa.field(name, dtype, nullable=False)
            for name, dtype in (
                ("ordinal", pa.int64()),
                ("source_index", pa.int32()),
                ("source_record", pa.int64()),
                ("cleaned_sha256", pa.binary(32)),
                ("validation", pa.bool_()),
                ("content_tokens", pa.int64()),
                ("unknown_tokens", pa.int64()),
                ("tokens_sha256", pa.binary(32)),
            )
        ]
    )


def _documents(database: sqlite3.Connection, validation: bool) -> Iterator[tuple]:
    yield from database.execute(
        """SELECT ordinal, source_index, source_record, digest, text FROM document
           WHERE validation = ? ORDER BY ordinal""",
        (int(validation),),
    )


def _write_split(
    path: Path,
    documents_stream: Iterator[tuple],
    tokenizer: Tokenizer,
    block_size: int,
    provenance: pq.ParquetWriter,
    validation: bool,
    special: dict,
    *,
    add_bos: bool,
) -> tuple[dict, dict]:
    width = block_size + 1
    schema = _schema(width)
    rows_per_group = min(256, 65_536 // width)
    buffer: list[int] = []
    rows: list[list[int]] = []
    row_count = token_count = documents = 0
    pad, bos, eos, unk = (special[key] for key in _SPECIAL_KEYS)
    reserved = {pad, bos, eos}
    provenance_rows = []
    content_tokens = unknown_tokens = 0
    with pq.ParquetWriter(path, schema, compression="zstd", use_dictionary=False) as writer:

        def flush() -> None:
            writer.write_table(
                pa.Table.from_arrays([pa.array(rows, type=schema[0].type)], schema=schema)
            )
            rows.clear()

        for ordinal, source_index, source_record, digest, value in documents_stream:
            tokens = _full_encoding(tokenizer, value)
            if not reserved.isdisjoint(tokens):
                raise ValueError("tokenizer yielded a reserved boundary or padding token for text")
            if add_bos:
                buffer.append(bos)
            buffer.extend(tokens)
            buffer.append(eos)
            documents += 1
            token_count += len(tokens) + 1 + int(add_bos)
            unknown = tokens.count(unk)
            content_tokens += len(tokens)
            unknown_tokens += unknown
            provenance_rows.append(
                {
                    "ordinal": ordinal,
                    "source_index": source_index,
                    "source_record": source_record,
                    "cleaned_sha256": digest,
                    "validation": validation,
                    "content_tokens": len(tokens),
                    "unknown_tokens": unknown,
                    "tokens_sha256": hashlib.sha256(
                        struct.pack(f"<{len(tokens)}I", *tokens)
                    ).digest(),
                }
            )
            if len(provenance_rows) == 256:
                provenance.write_table(pa.Table.from_pylist(provenance_rows, _provenance_schema()))
                provenance_rows.clear()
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
        if provenance_rows:
            provenance.write_table(pa.Table.from_pylist(provenance_rows, _provenance_schema()))
    return (
        {"documents": documents, "rows": row_count, "target_tokens": max(0, token_count - 1)},
        {
            "content_tokens": content_tokens,
            "unknown_tokens": unknown_tokens,
            "truncated_documents": 0,
            "discarded_tokens": 0,
        },
    )


def _canonical_hash(data: dict) -> str:
    return hashlib.sha256(
        json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def prepare(workspace: Path, spec: dict, progress: Callable[[dict], None]) -> dict:
    """Ingest, clean, split, tokenize, pack, and publish a new prepared dataset."""
    options = Preparation.from_spec(spec)
    output = workspace_path(workspace, options.output, must_exist=False)
    supplied = None
    pretrained = None
    source_tokenizer = options.tokenizer
    if options.pretrained is not None:
        directory = workspace_path(workspace, options.pretrained)
        tokenizer, encoded, pretrained = _pretrained_files(directory)
        supplied = tokenizer, encoded
        source_tokenizer = f"{options.pretrained}/tokenizer.json"
    elif options.tokenizer is not None:
        supplied = _read_tokenizer(file_path(workspace, options.tokenizer))
    if (
        supplied is not None
        and options.tokenizer_sha256 is not None
        and hashlib.sha256(supplied[1]).hexdigest() != options.tokenizer_sha256
    ):
        raise ValueError("incompatible tokenizer identity: tokenizer_sha256 does not match")
    cleanup_report = cleanup_spools(workspace, progress, max_bytes=options.max_spool_bytes)
    if cleanup_report["over_limit"]:
        raise ValueError("active or retained raw-text spools exhaust max_spool_bytes")
    with _preparation_directory(workspace, output, options) as stage:
        scratch = stage / ".scratch"
        scratch.mkdir()
        try:
            connection = sqlite3.connect(scratch / "documents.sqlite3")
        except sqlite3.OperationalError as error:
            raise ValueError(
                "cannot create raw-text spool: check storage space/permissions and SQLite VFS "
                "path limits; choose a shorter workspace/output path if the filesystem permits "
                "this path but the linked SQLite build does not"
            ) from error
        with closing(connection) as database:
            with _spool_admission(
                workspace, stage, options.max_spool_bytes, progress
            ) as other_bytes:
                try:
                    sources, totals = _spool(
                        database, workspace, options, progress, other_spool_bytes=other_bytes
                    )
                    validation = _assign_validation(
                        database, totals["retained"], options.validation_fraction
                    )
                except sqlite3.OperationalError as error:
                    if error.sqlite_errorcode == sqlite3.SQLITE_FULL:
                        raise ValueError(
                            "raw-text spool exhausted storage or the remaining "
                            f"max_spool_bytes={options.max_spool_bytes}; no dataset was published"
                        ) from error
                    raise
            progress(
                {
                    "phase": "tokenizer",
                    "training_documents": totals["retained"] - validation,
                }
            )
            target_tokenizer = stage / "tokenizer.json"
            if supplied is None:
                tokenizer = _train_tokenizer(database, options.vocab_size)
                tokenizer.save(str(target_tokenizer))
                tokenizer, encoded = _read_tokenizer(target_tokenizer)
            else:
                tokenizer, encoded = supplied
                target_tokenizer.write_bytes(encoded)
            identity = _tokenizer_identity(tokenizer, encoded, pretrained)
            splits = {}
            tokenization = {}
            with pq.ParquetWriter(
                stage / "provenance.parquet",
                _provenance_schema(),
                compression="zstd",
                use_dictionary=False,
            ) as provenance:
                for split in _SPLITS:
                    with closing(_documents(database, split == "validation")) as documents:
                        splits[split], tokenization[split] = _write_split(
                            stage / f"{split}.parquet",
                            documents,
                            tokenizer,
                            options.block_size,
                            provenance,
                            split == "validation",
                            identity["special_tokens"],
                            add_bos=pretrained is None,
                        )
                    progress(
                        {"phase": "pack", "split": split, **splits[split], **tokenization[split]}
                    )
        shutil.rmtree(scratch)
        manifest = {
            "version": 1,
            "block_size": options.block_size,
            "vocab_size": pretrained["vocab_size"] if pretrained else tokenizer.get_vocab_size(),
            **identity["special_tokens"],
            "text_column": options.text_column,
            "min_chars": options.min_chars,
            "requested_vocab_size": options.vocab_size if supplied is None else None,
            "source_tokenizer": source_tokenizer,
            "validation_fraction": options.validation_fraction,
            "seed": options.seed,
            "sources": sources,
            "counts": totals,
            "splits": splits,
            "tokenizer_identity": identity,
            "preprocessing": {
                "version": 1,
                **(_PRETRAINED_ALGORITHMS if pretrained else _PREPROCESSING_ALGORITHMS),
                "tokenizers_version": tokenizers_library.__version__,
                "pyarrow_version": pa.__version__,
                "spool_retention_seconds": options.spool_retention_seconds,
                "max_spool_bytes": options.max_spool_bytes,
            },
            "tokenization": tokenization,
            "files": {
                name: {
                    "sha256": sha256_file(stage / name),
                    "bytes": (stage / name).stat().st_size,
                }
                for name in _ARTIFACTS
            },
        }
        if pretrained:
            manifest["pretrained"] = pretrained
        manifest["id"] = _canonical_hash(manifest)
        write_json(stage / "manifest.json", manifest)
    return {"dataset": options.output, "manifest": manifest}


def _verify_manifest(data: object) -> dict:
    if not isinstance(data, dict) or type(data.get("version")) is not int or data["version"] != 1:
        raise ValueError("unsupported dataset manifest version")
    if (
        not {
            "id",
            "block_size",
            "vocab_size",
            *_SPECIAL_KEYS,
            "text_column",
            "min_chars",
            "requested_vocab_size",
            "source_tokenizer",
            "validation_fraction",
            "seed",
            "sources",
            "counts",
            "splits",
            "files",
        }
        <= data.keys()
    ):
        raise ValueError("missing dataset manifest configuration")
    expected_id = _canonical_hash({key: value for key, value in data.items() if key != "id"})
    if data.get("id") != expected_id:
        raise ValueError("dataset manifest fingerprint mismatch")
    block_size = _integer(data.get("block_size"), "block_size", 1, 4096)
    pretrained = "pretrained" in data
    if pretrained:
        if "preprocessing" not in data or data["source_tokenizer"] is None:
            raise ValueError("missing pretrained tokenizer provenance")
        vocab_size = _integer(data["vocab_size"], "vocab_size", 2, _PRETRAINED_VOCAB_LIMIT)
        _integer(data["pad_token_id"], "pad_token_id", _PRETRAINED_PAD, _PRETRAINED_PAD)
    else:
        vocab_size = _integer(data["vocab_size"], "vocab_size", len(_SPECIAL) + 1, 100_000)
        ids = [_integer(data.get(key), key, 0, vocab_size - 1) for key in _SPECIAL_KEYS]
        if len(set(ids)) != len(ids):
            raise ValueError("dataset tokenizer special IDs must be distinct")
    _integer(data["seed"], "seed", 0, (1 << 64) - 1)
    _integer(data["min_chars"], "min_chars", 1, _MAX_RECORD_BYTES)
    if not isinstance(data["text_column"], str) or not 1 <= len(data["text_column"]) <= 256:
        raise ValueError("invalid dataset text_column")
    if data["source_tokenizer"] is None:
        _integer(data["requested_vocab_size"], "requested_vocab_size", 16, 100_000)
    elif not isinstance(data["source_tokenizer"], str) or not data["source_tokenizer"]:
        raise ValueError("invalid dataset source_tokenizer")
    elif data["requested_vocab_size"] is not None:
        raise ValueError("reused tokenizer cannot have a requested training vocabulary")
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
        if rows != (targets + block_size - 1) // block_size:
            raise ValueError(f"inconsistent dataset row/target counts: {split}")
    counts = data.get("counts")
    if not isinstance(counts, dict) or counts.keys() != {
        "seen",
        "retained",
        "filtered",
        "duplicates",
    }:
        raise ValueError("invalid dataset cleaning counts")
    for name, count in counts.items():
        _integer(count, name, int(name in {"seen", "retained"}), (1 << 63) - 1)
    if counts["seen"] != counts["retained"] + counts["filtered"] + counts["duplicates"]:
        raise ValueError("inconsistent dataset cleaning counts")
    if counts["retained"] != sum(stats["documents"] for stats in splits.values()):
        raise ValueError("inconsistent retained document count")
    sources = data.get("sources")
    if not isinstance(sources, list) or not 1 <= len(sources) <= 256:
        raise ValueError("invalid dataset sources")
    for source in sources:
        if not isinstance(source, dict) or source.keys() != {"path", "bytes", "sha256", "records"}:
            raise ValueError("invalid dataset source metadata")
        if not isinstance(source["path"], str) or not source["path"]:
            raise ValueError("invalid dataset source path")
        _integer(source["bytes"], "source bytes", 0, (1 << 63) - 1)
        _integer(source["records"], "source records", 0, (1 << 63) - 1)
        _checksum(source["sha256"], "source")
    if counts["seen"] != sum(source["records"] for source in sources):
        raise ValueError("inconsistent source record count")
    fraction = data.get("validation_fraction")
    if type(fraction) not in {int, float} or not math.isfinite(fraction) or not 0 <= fraction < 1:
        raise ValueError("invalid validation_fraction")
    total = counts["retained"]
    if fraction and total < 2:
        raise ValueError("validation requires at least two distinct retained documents")
    validation = min(total - 1, max(1, math.floor(total * fraction + 0.5))) if fraction else 0
    if splits["validation"]["documents"] != validation:
        raise ValueError("inconsistent validation document count")
    if "preprocessing" in data:
        preprocessing = data["preprocessing"]
        if (
            not isinstance(preprocessing, dict)
            or preprocessing.keys()
            != {
                "version",
                *_PREPROCESSING_ALGORITHMS,
                "tokenizers_version",
                "pyarrow_version",
                "spool_retention_seconds",
                "max_spool_bytes",
            }
            or type(preprocessing.get("version")) is not int
            or preprocessing["version"] != 1
        ):
            raise ValueError("unsupported preprocessing configuration")
        algorithms = _PRETRAINED_ALGORITHMS if pretrained else _PREPROCESSING_ALGORITHMS
        if any(preprocessing[name] != value for name, value in algorithms.items()):
            raise ValueError("unsupported preprocessing algorithm or truncation policy")
        for name in ("tokenizers_version", "pyarrow_version"):
            value = preprocessing[name]
            if (
                not isinstance(value, str)
                or not 1 <= len(value) <= 128
                or re.fullmatch(r"\d+\.\d+(?:\.\d+)*(?:[a-zA-Z0-9.+-]*)?", value) is None
            ):
                raise ValueError(f"invalid preprocessing dependency version: {name}")
        _integer(preprocessing["spool_retention_seconds"], "spool_retention_seconds", 0, 604800)
        _integer(preprocessing["max_spool_bytes"], "max_spool_bytes", 1 << 20, 1 << 40)
        identity = data.get("tokenizer_identity")
        if not isinstance(identity, dict) or identity.keys() != {
            "sha256",
            "configuration_sha256",
            "vocabulary_sha256",
            "vocab_size",
            "special_tokens",
            "encoding",
        }:
            raise ValueError("missing dataset tokenizer identity")
        for name in ("sha256", "configuration_sha256", "vocabulary_sha256"):
            _checksum(identity.get(name), f"tokenizer {name}")
        if pretrained:
            size = _integer(identity["vocab_size"], "tokenizer vocab_size", 2, vocab_size)
            metadata = data["pretrained"]
            _check_pretrained(metadata, size)
            for name in ("vocab_size", "bos_token_id", "eos_token_id"):
                if type(data[name]) is not type(metadata[name]) or data[name] != metadata[name]:
                    raise ValueError("inconsistent pretrained tokenizer metadata")
            if metadata["tokenizer_sha256"] != identity["sha256"]:
                raise ValueError("inconsistent pretrained tokenizer digest")
            if data["unk_token_id"] is not None:
                unk = _integer(data["unk_token_id"], "unk_token_id", 0, size - 1)
                if unk in (data["bos_token_id"], data["eos_token_id"]):
                    raise ValueError("pretrained unknown token conflicts with BOS/EOS")
        elif _integer(identity["vocab_size"], "tokenizer vocab_size", 5, 100_000) != vocab_size:
            raise ValueError("inconsistent tokenizer vocabulary identity")
        special = identity["special_tokens"]
        if not isinstance(special, dict) or special.keys() != set(_SPECIAL_KEYS):
            raise ValueError("invalid tokenizer special-token identity")
        if any(
            type(special[key]) is not type(data[key]) or special[key] != data[key]
            for key in _SPECIAL_KEYS
        ):
            raise ValueError("inconsistent tokenizer special-token identity")
        encoding = identity["encoding"]
        if (
            not isinstance(encoding, dict)
            or encoding.keys()
            != {"add_special_tokens", "encode_special_tokens", "truncation", "padding"}
            or encoding["add_special_tokens"] is not False
            or encoding["encode_special_tokens"] is not True
            or encoding["truncation"] is not None
            or encoding["padding"] is not None
        ):
            raise ValueError("incompatible tokenizer encoding identity")
        tokenization = data.get("tokenization")
        if not isinstance(tokenization, dict) or tokenization.keys() != set(_SPLITS):
            raise ValueError("invalid dataset tokenization counts")
        for split, stats in tokenization.items():
            if not isinstance(stats, dict) or stats.keys() != {
                "content_tokens",
                "unknown_tokens",
                "truncated_documents",
                "discarded_tokens",
            }:
                raise ValueError("invalid dataset tokenization counts")
            content = _integer(stats["content_tokens"], "content_tokens", 0, (1 << 63) - 1)
            _integer(stats["unknown_tokens"], "unknown_tokens", 0, content)
            _integer(stats["truncated_documents"], "truncated_documents", 0, 0)
            _integer(stats["discarded_tokens"], "discarded_tokens", 0, 0)
            docs = splits[split]["documents"]
            boundaries = 1 if pretrained else 2
            if splits[split]["target_tokens"] != max(0, content + boundaries * docs - 1):
                raise ValueError("inconsistent full-document token counts")
    files = data.get("files")
    artifacts = _ARTIFACTS if "preprocessing" in data else _LEGACY_ARTIFACTS
    if not isinstance(files, dict) or files.keys() != set(artifacts):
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
    if pretrained and files["tokenizer.json"]["sha256"] != data["pretrained"]["tokenizer_sha256"]:
        raise ValueError("pretrained tokenizer file digest mismatch")
    return data


def load_manifest(dataset: Path, *, verify_files: bool = True) -> dict:
    """Read a prepared manifest and optionally verify the named artifact bytes."""
    if not stat.S_ISDIR(dataset.lstat().st_mode):
        raise ValueError("prepared dataset must be a directory")
    if os.path.lexists(dataset / _SPOOL_MARKER):
        owner = read_json(file_path(dataset, _SPOOL_MARKER))
        if (
            not isinstance(owner, dict)
            or owner.get("type") != _SPOOL_TYPE
            or not isinstance(owner.get("output"), str)
            or dataset.name != owner["output"].split("/")[-1]
        ):
            # Never let a training reader turn a recoverable private stage into
            # an active dataset: a lifecycle sweep can still remove that stage.
            raise ValueError("dataset preparation has not been atomically published")
    manifest = _verify_manifest(read_json(file_path(dataset, "manifest.json")))
    if verify_files:
        for name in manifest["files"]:
            path = file_path(dataset, name)
            expected = manifest["files"][name]
            if path.stat().st_size != expected["bytes"] or sha256_file(path) != expected["sha256"]:
                raise ValueError(f"dataset artifact integrity check failed: {name}")
    return manifest


def _provenance_rows(path: Path) -> Iterator[dict]:
    with closing(_parquet_file(path)) as parquet:
        _check_row_groups(parquet)
        if not parquet.schema_arrow.equals(_provenance_schema()):
            raise ValueError("invalid document provenance schema")
        for batch in parquet.iter_batches(batch_size=256, use_threads=False):
            if any(column.null_count for column in batch.columns):
                raise ValueError("null document provenance value")
            yield from batch.to_pylist()


def _verify_document_provenance(
    row: dict | None,
    split: str,
    manifest: dict,
    document: dict,
    previous_ordinal: int,
    index: sqlite3.Connection,
) -> int:
    if row is None or row["validation"] != (split == "validation"):
        raise ValueError("missing or out-of-order document provenance")
    ordinal = row["ordinal"]
    source = row["source_index"]
    if (
        not previous_ordinal < ordinal <= manifest["counts"]["retained"]
        or not 0 <= source < len(manifest["sources"])
        or not 1 <= row["source_record"] <= manifest["sources"][source]["records"]
        or row["content_tokens"] != document["content_tokens"]
        or row["unknown_tokens"] != document["unknown_tokens"]
        or row["tokens_sha256"] != document["digest"].digest()
    ):
        raise ValueError("document provenance or full-token integrity mismatch")
    try:
        index.execute(
            "INSERT INTO seen VALUES (?, ?, ?, ?)",
            (ordinal, source, row["source_record"], row["cleaned_sha256"]),
        )
    except sqlite3.IntegrityError as error:
        raise ValueError("duplicate document provenance") from error
    return ordinal


def _verify_split(
    path: Path,
    split: str,
    manifest: dict,
    provenance: Iterator[dict] | None = None,
    provenance_index: sqlite3.Connection | None = None,
) -> None:
    width = manifest["block_size"] + 1
    pretrained = "pretrained" in manifest
    vocab_size = (
        manifest["tokenizer_identity"]["vocab_size"] if pretrained else manifest["vocab_size"]
    )
    parquet = _parquet_file(path)
    try:
        _check_row_groups(parquet)
        if not parquet.schema_arrow.equals(_schema(width)):
            raise ValueError(f"invalid packed schema: {path.name}")
        expected = manifest["splits"][split]
        if parquet.metadata.num_rows != expected["rows"]:
            raise ValueError(f"packed row count mismatch: {path.name}")
        targets = rows = documents = content = unknown = 0
        previous_last = None
        pad, bos, eos, unk = (manifest[key] for key in _SPECIAL_KEYS)
        document = None
        previous_ordinal = 0
        for batch in parquet.iter_batches(batch_size=min(256, 65_536 // width), use_threads=False):
            array = batch.column(0)
            tokens = array.flatten()
            if array.null_count or tokens.null_count:
                raise ValueError(f"null packed token: {path.name}")
            limits = pc.min_max(tokens).as_py()
            if limits["min"] < min(pad, 0) or limits["max"] >= vocab_size:
                raise ValueError(f"packed token out of range: {path.name}")
            for packed in array.to_pylist():
                if previous_last is not None and packed[0] != previous_last:
                    raise ValueError(f"packed windows do not overlap: {path.name}")
                if pad in packed:
                    first = packed.index(pad)
                    if (
                        first < 2
                        or rows != expected["rows"] - 1
                        or packed[first:] != [pad] * (width - first)
                    ):
                        raise ValueError(f"invalid packed padding: {path.name}")
                targets += sum(token != pad for token in packed[1:])
                unique_tokens = packed[int(rows > 0) :]
                previous_last = packed[-1]
                for token in unique_tokens:
                    if token == pad:
                        if document is not None:
                            raise ValueError(f"padding inside document: {path.name}")
                    elif token < 0:
                        raise ValueError(f"packed token out of range: {path.name}")
                    elif token == bos and not pretrained:
                        if document is not None:
                            raise ValueError(f"nested document boundary: {path.name}")
                        document = {
                            "content_tokens": 0,
                            "unknown_tokens": 0,
                            "digest": hashlib.sha256(),
                        }
                    elif token == eos:
                        if document is None or document["content_tokens"] == 0:
                            raise ValueError(f"empty or unmatched document boundary: {path.name}")
                        if provenance is not None:
                            previous_ordinal = _verify_document_provenance(
                                next(provenance, None),
                                split,
                                manifest,
                                document,
                                previous_ordinal,
                                provenance_index,
                            )
                        content += document["content_tokens"]
                        unknown += document["unknown_tokens"]
                        documents += 1
                        document = None
                    else:
                        if pretrained and token == bos:
                            raise ValueError(f"unexpected BOS in pretrained document: {path.name}")
                        if pretrained and document is None:
                            document = {
                                "content_tokens": 0,
                                "unknown_tokens": 0,
                                "digest": hashlib.sha256(),
                            }
                        if document is None:
                            raise ValueError(f"token outside document boundary: {path.name}")
                        document["content_tokens"] += 1
                        document["unknown_tokens"] += int(token == unk)
                        document["digest"].update(struct.pack("<I", token))
                rows += 1
        if document is not None:
            raise ValueError(f"unterminated document boundary: {path.name}")
        if targets != expected["target_tokens"] or rows != expected["rows"]:
            raise ValueError(f"packed token or row count mismatch: {path.name}")
        if documents != expected["documents"]:
            raise ValueError(f"packed document count mismatch: {path.name}")
        if "tokenization" in manifest and (
            content != manifest["tokenization"][split]["content_tokens"]
            or unknown != manifest["tokenization"][split]["unknown_tokens"]
        ):
            raise ValueError(f"packed full-document token count mismatch: {path.name}")
    finally:
        parquet.close()


def verify(workspace: Path, spec: dict, progress: Callable[[dict], None]) -> dict:
    """Verify file integrity, tokenizer consistency, and every packed token row."""
    if spec.keys() != {"dataset"}:
        raise ValueError("verify_dataset accepts a dataset directory")
    dataset = workspace_path(workspace, spec["dataset"])
    manifest = load_manifest(dataset)
    pretrained = manifest.get("pretrained")
    tokenizer, encoded = _read_tokenizer(
        file_path(dataset, "tokenizer.json"), pretrained=pretrained is not None
    )
    special = _special_ids(tokenizer, pretrained)
    if (pretrained is None and tokenizer.get_vocab_size() != manifest["vocab_size"]) or any(
        special[key] != manifest[key] for key in _SPECIAL_KEYS
    ):
        raise ValueError("dataset tokenizer does not match its manifest")
    if "tokenizer_identity" in manifest and manifest["tokenizer_identity"] != _tokenizer_identity(
        tokenizer, encoded, pretrained
    ):
        raise ValueError("dataset tokenizer identity does not match its manifest")
    provenance = (
        _provenance_rows(file_path(dataset, "provenance.parquet"))
        if "preprocessing" in manifest
        else None
    )
    with closing(sqlite3.connect("")) as index:
        index.execute("PRAGMA cache_size = -2048")
        index.execute(
            """CREATE TABLE seen (ordinal INTEGER PRIMARY KEY, source INTEGER, record INTEGER,
               digest BLOB UNIQUE, UNIQUE(source, record))"""
        )
        try:
            for split in _SPLITS:
                _verify_split(
                    file_path(dataset, f"{split}.parquet"), split, manifest, provenance, index
                )
                progress({"phase": "verify", "split": split, **manifest["splits"][split]})
            if provenance is not None and next(provenance, None) is not None:
                raise ValueError("unexpected extra document provenance")
        finally:
            if provenance is not None:
                provenance.close()
    return {"dataset": spec["dataset"], "manifest": manifest}
