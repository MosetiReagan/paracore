"""Retest the original audited fixtures against the remediated CLI.

Derived from audit/evidence/data/audit_data_cli.py without changing its inputs.
Expected outcomes now require rejection of D06/D05 and automatic D07 cleanup.
The additive provenance file is required in the new artifact inventory.
"""

import argparse
import concurrent.futures
import csv
import hashlib
import json
import math
import resource
import shlex
import signal
import subprocess
import tempfile
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer


def digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


class Cli:
    def __init__(self, binary: Path, interpreter: Path, workspace: Path):
        self.binary = binary.absolute()
        # Preserve venv entry point rather than dereferencing its symlink.
        self.interpreter = interpreter.absolute()
        self.workspace = workspace

    def command(self, operation: str) -> list[str]:
        return [
            str(self.binary),
            "run",
            operation,
            "--workspace",
            str(self.workspace),
            "--spec",
            "-",
            "--python",
            str(self.interpreter),
            "--threads",
            "1",
        ]

    def run(self, operation: str, payload: dict, *, expected_error: str | None = None):
        command = self.command(operation)
        encoded = json.dumps(payload, separators=(",", ":"))
        print("$", shlex.join(command), flush=True)
        print("stdin:", encoded, flush=True)
        completed = subprocess.run(
            command, input=encoded, capture_output=True, text=True, timeout=60, check=False
        )
        print(
            "exit:", completed.returncode, "stdout:", completed.stdout, "stderr:", completed.stderr
        )
        if expected_error is not None:
            assert completed.returncode != 0 and expected_error in completed.stderr, (
                completed.stderr
            )
            return None
        completed.check_returncode()
        return json.loads(completed.stdout)


def read_split(artifact: Path, split: str, manifest: dict) -> tuple[list[str], list[int]]:
    tokenizer = Tokenizer.from_file(str(artifact / "tokenizer.json"))
    table = pq.read_table(artifact / f"{split}.parquet")
    field = table.schema.field("input_ids")
    assert not field.nullable and not field.type.value_field.nullable
    assert field.type.list_size == manifest["block_size"] + 1
    assert field.type.value_type == pa.int32()
    rows = table.column(0).to_pylist()
    flattened = []
    targets = 0
    pad = manifest["pad_token_id"]
    for index, row in enumerate(rows):
        if index:
            assert row[0] == flattened[-1]
        assert all(0 <= item < manifest["vocab_size"] for item in row)
        if pad in row:
            offset = row.index(pad)
            assert index == len(rows) - 1 and row[offset:] == [pad] * (len(row) - offset)
        flattened.extend(row[index > 0 :])
        targets += sum(token != pad for token in row[1:])
    documents = []
    lengths = []
    document = None
    for token in flattened:
        if token == manifest["bos_token_id"]:
            assert document is None
            document = []
        elif token == manifest["eos_token_id"]:
            assert document is not None
            lengths.append(len(document))
            documents.append(tokenizer.decode(document, skip_special_tokens=False))
            document = None
        elif token == pad:
            assert document is None
        else:
            assert document is not None
            document.append(token)
    assert document is None
    assert manifest["splits"][split] == {
        "documents": len(documents),
        "rows": len(rows),
        "target_tokens": targets,
    }
    return documents, lengths


def mixed_formats(cli: Cli):
    root = cli.workspace
    (root / "records.jsonl").write_text(
        '{"body":"  Répertoire  "}\n\n{"body":"Omega corpus"}\n{"body":"q"}\n',
        encoding="utf-8-sig",
    )
    with (root / "catalog.csv").open("w", encoding="utf-8", newline="") as stream:
        csv.writer(stream, lineterminator="\r\n").writerows(
            [["id", "body"], [1, "first β line\r\nnext line"], [2, "Re\u0301pertoire"]]
        )
    (root / "notes.txt").write_bytes("Omega corpus\r\nEs\0tilo español\r\n".encode())
    pq.write_table(
        pa.table(
            {"id": [1, 2], "body": pa.array(["記録", "Library shelf"], type=pa.large_string())}
        ),
        root / "archive.parquet",
        row_group_size=1,
    )
    request = {
        "sources": ["records.jsonl", "catalog.csv", "notes.txt", "archive.parquet"],
        "output": "sets/mixed",
        "text_column": "body",
        "seed": 139,
        "min_chars": 2,
        "block_size": 9,
        "vocab_size": 384,
        "validation_fraction": 0.34,
    }
    first = cli.run("prepare_dataset", request)
    replay = cli.run("prepare_dataset", {**request, "output": "sets/replay"})
    manifest = first["manifest"]
    assert manifest["counts"] == {"seen": 9, "filtered": 1, "duplicates": 2, "retained": 6}
    assert manifest == replay["manifest"]
    artifact = root / first["dataset"]
    counterpart = root / replay["dataset"]
    files = {
        "manifest.json",
        "tokenizer.json",
        "train.parquet",
        "validation.parquet",
        "provenance.parquet",
    }
    assert {file.name for file in artifact.iterdir()} == files
    for file in files:
        payload = (artifact / file).read_bytes()
        assert payload == (counterpart / file).read_bytes()
        if file != "manifest.json":
            assert manifest["files"][file] == {"sha256": digest(payload), "bytes": len(payload)}
    source_records = [3, 2, 2, 2]
    for named, source, count in zip(
        request["sources"], manifest["sources"], source_records, strict=True
    ):
        payload = (root / named).read_bytes()
        assert source == {
            "path": named,
            "records": count,
            "sha256": digest(payload),
            "bytes": len(payload),
        }
    fixture = [
        "Répertoire",
        "Omega corpus",
        "first β line\nnext line",
        "Estilo español",
        "記録",
        "Library shelf",
    ]
    ranked = sorted(
        fixture,
        key=lambda text: hashlib.sha256(
            request["seed"].to_bytes(8, "big") + hashlib.sha256(text.encode()).digest()
        ).digest(),
    )
    fraction = request["validation_fraction"]
    split_at = math.floor(len(fixture) * fraction + 0.5)
    holdout = set(ranked[:split_at])
    for split in ("train", "validation"):
        actual, _ = read_split(artifact, split, manifest)
        expected = [line for line in fixture if (line in holdout) == (split == "validation")]
        assert actual == expected, (actual, expected)
        print("verified decoded", split, repr(actual))
    sealed = {key: value for key, value in manifest.items() if key != "id"}
    assert (
        digest(json.dumps(sealed, sort_keys=True, separators=(",", ":")).encode()) == manifest["id"]
    )
    assert cli.run("verify_dataset", {"dataset": first["dataset"]}) == first
    cli.run("prepare_dataset", request, expected_error="already exists")
    assert (artifact / "manifest.json").read_bytes() == (counterpart / "manifest.json").read_bytes()
    print(
        "PASS four real formats, valid BOM and CRLF, NFC and NUL cleaning, exact global dedup/filter, seeded split, fixed windows, checksums, separate-worker reproducibility, and no overwrite"
    )
    return artifact


def reuse(cli: Cli, original: Path):
    root = cli.workspace
    full_text = "This long record intentionally contains more than three tokenizer tokens, with preserved words."
    (root / "reuse.txt").write_text(full_text + "\n", encoding="utf-8")
    request = {
        "sources": ["reuse.txt"],
        "output": "sets/reused",
        "tokenizer": "sets/mixed/tokenizer.json",
        "block_size": 8,
        "validation_fraction": 0.0,
        "vocab_size": 16,
    }
    natural = cli.run("prepare_dataset", request)
    path = root / natural["dataset"]
    assert (path / "tokenizer.json").read_bytes() == (original / "tokenizer.json").read_bytes()
    documents, lengths = read_split(path, "train", natural["manifest"])
    assert documents == [full_text] and lengths[0] > 3
    assert read_split(path, "validation", natural["manifest"]) == ([], [])
    assert cli.run("verify_dataset", {"dataset": natural["dataset"]}) == natural
    print("PASS supplied tokenizer bytes and vocabulary kept, empty validation remains valid")

    tokenizer = Tokenizer.from_file(str(original / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=3)
    tokenizer.save(str(root / "bounded-tokenizer.json"))
    cli.run(
        "prepare_dataset",
        {**request, "output": "sets/trimmed", "tokenizer": "bounded-tokenizer.json"},
        expected_error="embedded truncation",
    )
    assert not (root / "sets/trimmed").exists()
    assert not list((root / "sets").glob(".trimmed-*"))
    assert lengths == [95], lengths
    print(
        "PASS D06 original full95 control preserved; embedded truncation rejected before publication"
    )


def negative(cli: Cli, original: Path):
    root = cli.workspace
    (root / "wrong.jsonl").write_text('{"wrong":"description"}\n')
    (root / "oversized.txt").write_bytes(b"x" * ((1 << 20) + 1))
    pq.write_table(pa.table({"text": [1, 2]}), root / "wrong.parquet")
    trials = [
        ({"sources": ["wrong.jsonl"]}, "must include"),
        ({"sources": ["oversized.txt"]}, "record limit"),
        ({"sources": ["wrong.parquet"]}, "must contain strings"),
        ({"sources": ["notes.txt"], "block_size": True}, "block_size must be an integer"),
        ({"sources": ["notes.txt"], "validation_fraction": 1}, "validation_fraction must be"),
        ({"sources": ["notes.txt"], "bogus": 7}, "unsupported dataset options"),
    ]
    for index, (changes, error) in enumerate(trials):
        output = f"negative/test-{index}"
        cli.run("prepare_dataset", {"output": output, **changes}, expected_error=error)
        assert not (root / output).exists()
    (root / "fake-link.txt").symlink_to(root / "notes.txt")
    cli.run(
        "prepare_dataset",
        {"output": "negative/link", "sources": ["fake-link.txt"]},
        expected_error="symbolic links",
    )
    cli.run(
        "prepare_dataset",
        {"output": "negative/traversal", "sources": ["../not-a-source.txt"]},
        expected_error="traversal",
    )
    assert not list((root / "negative").iterdir())
    print(
        "PASS invalid formats, input bounds and options are rejected with no published or staged files"
    )

    tampered = root / "sets" / "integrity"
    tampered.mkdir()
    for file in original.iterdir():
        (tampered / file.name).write_bytes(file.read_bytes())
    binary = tampered / "validation.parquet"
    binary.write_bytes(binary.read_bytes() + b"integrity audit marker")
    cli.run(
        "verify_dataset",
        {"dataset": "sets/integrity"},
        expected_error="artifact integrity check failed",
    )
    binary.write_bytes((original / binary.name).read_bytes())
    manifest_file = tampered / "manifest.json"
    manifest = json.loads(manifest_file.read_text())
    manifest["counts"]["retained"] += 1
    manifest["splits"]["train"]["documents"] += 1
    manifest_file.write_text(json.dumps(manifest))
    cli.run("verify_dataset", {"dataset": "sets/integrity"}, expected_error="fingerprint mismatch")
    manifest.pop("id")
    manifest["id"] = digest(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode())
    manifest_file.write_text(json.dumps(manifest))
    cli.run(
        "verify_dataset",
        {"dataset": "sets/integrity"},
        expected_error="inconsistent dataset cleaning counts",
    )
    print("PASS D05 original forged counts rejected after fingerprint refresh")


def prepared_races(cli: Cli):
    specs = [
        {"sources": ["notes.txt"], "output": "sets/contest", "seed": number} for number in (32, 33)
    ]
    command = cli.command("prepare_dataset")
    print("$ simultaneous", shlex.join(command), "stdin:", json.dumps(specs), flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        operations = [
            pool.submit(
                subprocess.run,
                command,
                input=json.dumps(item),
                text=True,
                capture_output=True,
                timeout=45,
            )
            for item in specs
        ]
        outcomes = [item.result() for item in operations]
    for outcome in outcomes:
        print("race exit:", outcome.returncode, outcome.stderr)
    (success,) = [item for item in outcomes if item.returncode == 0]
    (rejected,) = [item for item in outcomes if item.returncode != 0]
    assert "already exists" in rejected.stderr or "File exists" in rejected.stderr, rejected.stderr
    assert cli.run("verify_dataset", {"dataset": "sets/contest"}) == json.loads(success.stdout)
    assert list((cli.workspace / "sets").glob(".contest-*")) == []
    print(
        "PASS two workers publishing the same output leave one valid artifact and no staged loser"
    )


def stream_and_cancel(cli: Cli):
    root = cli.workspace
    source = root / "stream.txt"
    with source.open("w", encoding="utf-8") as stream:
        for index in range(82_000):
            stream.write(
                f"Record {index:08} is synthetic streaming input with latin café. "
                "One input item fits independently inside the worker record limit. "
                "The content includes a reproducible identifier and no private text.\n"
            )
    request = {
        "sources": [source.name],
        "output": "sets/stream",
        "vocab_size": 320,
        "block_size": 64,
        "validation_fraction": 0.01,
    }
    started = time.monotonic()
    result = cli.run("prepare_dataset", request)
    elapsed = time.monotonic() - started
    rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    assert result["manifest"]["counts"]["retained"] == 82_000
    assert result["manifest"]["splits"]["validation"]["documents"] == 820
    assert cli.run("verify_dataset", {"dataset": "sets/stream"}) == result
    print(
        "PASS bounded-path run with",
        source.stat().st_size,
        "input bytes; seconds=",
        round(elapsed, 2),
        "child_peak_RSS_KiB",
        rss,
        "(maximum seen by this harness, not an isolated benchmark)",
    )

    command = cli.command("prepare_dataset")
    request["output"] = "sets/interrupted"
    print(
        "$",
        shlex.join(command),
        "stdin:",
        json.dumps(request),
        "then SIGINT on 10,000-record progress",
        flush=True,
    )
    with subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    ) as process:
        assert process.stdin is not None and process.stderr is not None
        process.stdin.write(json.dumps(request))
        process.stdin.close()
        process.stdin = None
        observed = ""
        while line := process.stderr.readline():
            observed += line
            if '"phase":"ingest"' in line and '"seen":10000' in line:
                process.send_signal(signal.SIGINT)
                break
        stdout, stderr = process.communicate(timeout=30)
    print("exit:", process.returncode, "stdout:", stdout, "stderr:", observed + stderr)
    assert process.returncode != 0 and '"seen":10000' in observed
    assert not (root / "sets" / "interrupted").exists()
    stages = list((root / "sets").glob(".interrupted-*"))
    assert stages == [], stages
    assert not list((root / "sets").glob(".*/.scratch/documents.sqlite3*"))
    assert '"stage":"spool_cleanup"' in observed + stderr
    print("PASS D07 original cancellation at10000 records removed its raw SQLite spool and journal")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    print("binary_sha256", digest(args.binary.read_bytes()), flush=True)
    with tempfile.TemporaryDirectory(dir=args.scratch, prefix="data-audit-") as temporary:
        cli = Cli(args.binary, args.python, Path(temporary))
        artifact = mixed_formats(cli)
        reuse(cli, artifact)
        negative(cli, artifact)
        prepared_races(cli)
        stream_and_cancel(cli)
    print("PASS original audited data scenarios closed in the real remediated CLI")


if __name__ == "__main__":
    main()
