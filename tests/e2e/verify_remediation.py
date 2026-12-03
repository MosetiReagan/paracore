"""Independent release regressions through the real Rust CLI, HTTP API and PostgreSQL.

All input, database and model fixtures are disposable. No implementation functions
are imported. The caller supplies the release binary and its installed worker.
"""

import argparse
import concurrent.futures
import csv
import hashlib
import http.client
import json
import os
import secrets
import select
import shutil
import signal
import socket
import subprocess
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer


def sha256(value):
    return hashlib.sha256(value).hexdigest()


def check(condition, message):
    if not condition:
        raise AssertionError(message)
    print("PASS", message, flush=True)


def wait_until(function, predicate, seconds=30):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        last = function()
        if predicate(last):
            return last
        time.sleep(0.05)
    raise AssertionError(f"bounded wait exhausted: {last!r}")


class Cli:
    def __init__(self, args, workspace):
        self.args, self.workspace = args, workspace

    def execute(self, operation, spec, *, success=True):
        command = [
            str(self.args.binary),
            "run",
            operation,
            "--workspace",
            str(self.workspace),
            "--python",
            str(self.args.python),
            "--threads",
            "1",
            "--spec",
            "-",
        ]
        process = subprocess.run(
            command, input=json.dumps(spec), text=True, capture_output=True, timeout=90, check=False
        )
        print(
            json.dumps({"operation": operation, "spec": spec, "exit": process.returncode}),
            flush=True,
        )
        if success:
            if process.returncode:
                raise AssertionError(process.stderr[-4000:])
            return json.loads(process.stdout)
        check(process.returncode != 0, f"{operation} rejects incompatible input")
        return process.stderr


def unpack(directory, split, manifest):
    """Reconstruct the stream independently of the worker packer/verifier."""
    rows = pq.read_table(directory / f"{split}.parquet")["input_ids"].to_pylist()
    flattened = []
    for index, row in enumerate(rows):
        assert len(row) == manifest["block_size"] + 1
        if index:
            assert row[0] == flattened[-1], "adjacent packing overlap differs"
        flattened.extend(row[bool(index) :])
    pad, bos, eos = [manifest[f"{token}_token_id"] for token in ("pad", "bos", "eos")]
    documents, current = [], None
    for token in flattened:
        if token == bos:
            assert current is None
            current = []
        elif token == eos:
            assert current is not None
            documents.append(current)
            current = None
        elif token == pad:
            assert current is None
        else:
            assert current is not None
            current.append(token)
    assert current is None
    assert len(documents) == manifest["splits"][split]["documents"]
    return documents


def dataset_regressions(cli):
    root = cli.workspace
    # Preserve the audit's exact tokenizer-training fixture and 95-token input.
    (root / "records.jsonl").write_text(
        '{"body":"  Répertoire  "}\n\n{"body":"Omega corpus"}\n{"body":"q"}\n',
        encoding="utf-8-sig",
    )
    with (root / "catalog.csv").open("w", encoding="utf-8", newline="") as stream:
        csv.writer(stream, lineterminator="\r\n").writerows(
            [["id", "body"], [1, "first β line\r\nnext line"], [2, "Re\u0301pertoire"]]
        )
    (root / "notes.txt").write_bytes("Omega corpus\r\nEs\0tilo español\r\n".encode())
    pq.write_table(pa.table({"body": ["記録", "Library shelf"]}), root / "archive.parquet")
    spec = {
        "sources": ["records.jsonl", "catalog.csv", "notes.txt", "archive.parquet"],
        "output": "sets/reference",
        "text_column": "body",
        "seed": 139,
        "min_chars": 2,
        "block_size": 9,
        "vocab_size": 384,
        "validation_fraction": 0.34,
    }
    prepared = cli.execute("prepare_dataset", spec)
    check(
        prepared["manifest"]["counts"]
        == {"seen": 9, "filtered": 1, "duplicates": 2, "retained": 6},
        "original mixed-source cleaning and source counts remain exact",
    )
    tokenizer_file = root / "sets/reference/tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    text = (
        "This long record intentionally contains more than three tokenizer tokens, "
        "with preserved words."
    )
    full_ids = tokenizer.encode(text, add_special_tokens=False).ids
    check(len(full_ids) == 95, "original failing document independently encodes to 95 tokens")
    (root / "reuse.txt").write_text(text + "\n", encoding="utf-8")
    reuse = {
        "sources": ["reuse.txt"],
        "output": "sets/full",
        "validation_fraction": 0.0,
        "tokenizer": "sets/reference/tokenizer.json",
        "block_size": 8,
        "vocab_size": 16,
    }
    retained = cli.execute("prepare_dataset", reuse)
    full_path = root / retained["dataset"]
    check(
        unpack(full_path, "train", retained["manifest"]) == [full_ids],
        "95 content tokens survive every sequence boundary without truncation",
    )
    check(
        (full_path / "tokenizer.json").read_bytes() == tokenizer_file.read_bytes(),
        "compatible reuse preserves exact tokenizer bytes",
    )
    check(
        cli.execute("verify_dataset", {"dataset": retained["dataset"]}) == retained,
        "dataset reload independently revalidates the full-content artifact",
    )
    tokenizer.enable_truncation(max_length=3)
    tokenizer.save(str(root / "truncated.json"))
    error = cli.execute(
        "prepare_dataset",
        {**reuse, "output": "sets/trimmed", "tokenizer": "truncated.json"},
        success=False,
    )
    check(
        "truncat" in error.lower() and not (root / "sets/trimmed").exists(),
        "embedded truncation is rejected explicitly before publication",
    )
    tokenizer.no_truncation()
    tokenizer.enable_padding(length=128)
    tokenizer.save(str(root / "padded.json"))
    error = cli.execute(
        "prepare_dataset",
        {**reuse, "output": "sets/padded", "tokenizer": "padded.json"},
        success=False,
    )
    check(
        "padd" in error.lower() and not (root / "sets/padded").exists(),
        "embedded padding cannot silently change the document stream",
    )

    clean = Tokenizer.from_file(str(tokenizer_file))
    clean.encode_special_tokens = True
    boundary_documents = ["A", text, text * 3, "literal <bos> and <eos> tags", "☃ café 世界"]
    (root / "boundaries.txt").write_text("\n".join(boundary_documents + ["", "A"]) + "\n")
    boundary = cli.execute(
        "prepare_dataset",
        {
            **reuse,
            "sources": ["boundaries.txt"],
            "output": "sets/boundaries",
            "validation_fraction": 0.4,
        },
    )
    actual = []
    for split in ("train", "validation"):
        actual += unpack(root / boundary["dataset"], split, boundary["manifest"])
    expected = [clean.encode(value, add_special_tokens=False).ids for value in boundary_documents]
    check(
        sorted(actual) == sorted(expected),
        "short, long, special-token and Unicode content is conserved across both splits",
    )
    check(
        boundary["manifest"]["counts"]
        == {"seen": 7, "filtered": 1, "duplicates": 1, "retained": 5},
        "empty and duplicate documents have explicit accounting",
    )
    replay = cli.execute(
        "prepare_dataset",
        {
            **reuse,
            "sources": ["boundaries.txt"],
            "output": "sets/reprocessed",
            "validation_fraction": 0.4,
        },
    )
    check(
        boundary["manifest"] == replay["manifest"],
        "dataset reprocessing preserves tokenizer identity and manifest fingerprint",
    )
    forged = root / "sets/forged"
    shutil.copytree(full_path, forged)
    manifest = json.loads((forged / "manifest.json").read_text())
    manifest["counts"]["retained"] += 1
    manifest["splits"]["train"]["documents"] += 1
    manifest.pop("id")
    manifest["id"] = sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode())
    (forged / "manifest.json").write_text(json.dumps(manifest))
    cli.execute("verify_dataset", {"dataset": "sets/forged"}, success=False)
    check(True, "fresh fingerprints cannot conceal inconsistent derivable document counts")
    return prepared, retained


def child_workers(parent):
    children = set()
    for item in Path(f"/proc/{parent}/task").glob("*/children"):
        try:
            children.update(map(int, item.read_text().split()))
        except FileNotFoundError:
            pass
    found = []
    for child in children:
        try:
            if b"local_ai_worker" in Path(f"/proc/{child}/cmdline").read_bytes():
                found.append(child)
        except FileNotFoundError:
            pass
    return found


def spool_regressions(cli):
    source = cli.workspace / "crash-input.txt"
    with source.open("w") as output:
        for index in range(100_000):
            output.write(
                f"Independent crash fixture record {index:08d} with enough text to spool.\n"
            )
    for mode in ("cancel", "worker-kill", "supervisor-kill", "active-cleanup"):
        target = f"spools/{mode}"
        spec = {
            "sources": [source.name],
            "output": target,
            "vocab_size": 280,
            "block_size": 16,
            "validation_fraction": 0.1,
        }
        command = [
            str(cli.args.binary),
            "run",
            "prepare_dataset",
            "--workspace",
            str(cli.workspace),
            "--python",
            str(cli.args.python),
            "--threads",
            "1",
            "--spec",
            "-",
        ]
        process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            process.stdin.write(json.dumps(spec))
            process.stdin.close()
            process.stdin = None
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                ready, _, _ = select.select([process.stderr], [], [], 0.25)
                if ready:
                    line = process.stderr.readline()
                    if '"phase":"ingest"' in line and '"seen":10000' in line:
                        break
                if process.poll() is not None:
                    raise AssertionError("prepare exited before observed ingestion boundary")
            else:
                raise AssertionError("real worker failed to reach ingestion boundary")
            workers = child_workers(process.pid)
            assert len(workers) == 1, workers
            worker = workers[0]
            if mode == "active-cleanup":
                os.kill(worker, signal.SIGSTOP)
                try:
                    report = cli.execute("cleanup_dataset_spools", {})
                    check(report["active"]["count"] >= 1, "cleanup observes active spool ownership")
                    check(
                        bool(list((cli.workspace / "spools").glob(f".{mode}-*"))),
                        "cleanup preserves the active training-input spool",
                    )
                finally:
                    os.kill(worker, signal.SIGCONT)
            if mode in {"cancel", "active-cleanup"}:
                process.send_signal(signal.SIGINT)
            elif mode == "worker-kill":
                os.kill(worker, signal.SIGKILL)
            else:
                process.kill()
            process.communicate(timeout=45)
            check(process.returncode != 0, f"{mode} reports actual interrupted preparation")
            wait_until(
                lambda worker=worker: Path(f"/proc/{worker}").exists(),
                lambda exists: not exists,
                seconds=10,
            )
            check(
                not (cli.workspace / target).exists(), f"{mode} never publishes incomplete dataset"
            )
            if mode == "supervisor-kill":
                report = cli.execute("cleanup_dataset_spools", {})
                check(
                    report["removed"]["count"] >= 1,
                    "post-crash cleanup removes abandoned raw-text spool",
                )
            check(
                not list((cli.workspace / "spools").glob(f".{mode}-*")),
                f"{mode} leaves no raw text or SQLite journal after recovery",
            )
        finally:
            if process.poll() is None:
                process.kill()
                process.communicate(timeout=10)


@contextmanager
def postgres(binary_directory, root):
    database = root / "postgres"
    port = 55501
    user = os.environ.get("USER", "boxd")

    def run(name, *args):
        return subprocess.run(
            [str(binary_directory / name), *map(str, args)],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )

    run("initdb", "-D", database, "-A", "trust", "-U", user)

    def start():
        run(
            "pg_ctl",
            "-D",
            database,
            "-l",
            root / "postgres.log",
            "-o",
            f"-h '' -k {root} -p {port}",
            "-w",
            "start",
        )

    def stop():
        run("pg_ctl", "-D", database, "-m", "fast", "-w", "stop")

    def sql(statement):
        return run(
            "psql", "-XAt", "-h", root, "-p", port, "-U", user, "-d", "postgres", "-c", statement
        ).stdout.strip()

    start()
    try:
        yield f"postgresql://{user}@localhost/postgres?host={root}&port={port}", sql, start, stop
    finally:
        if (database / "postmaster.pid").exists():
            stop()


class Api:
    def __init__(self, args, root, database_url):
        self.root = root
        self.workspace = root / "workspace"
        self.token = secrets.token_hex(32)
        self.token_file = root / "token"
        self.token_file.touch(mode=0o600)
        self.token_file.write_text(self.token + "\n")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        self.environment = os.environ | {"DATABASE_URL": database_url}
        self.command = [
            str(args.binary),
            "serve",
            "--workspace",
            str(self.workspace),
            "--python",
            str(args.python),
            "--token-file",
            str(self.token_file),
            "--bind",
            f"127.0.0.1:{self.port}",
            "--max-threads-per-job",
            "2",
            "--max-queued-jobs",
            "1",
        ]
        self.process = None

    def start(self):
        with (self.root / "service.log").open("ab") as logfile:
            self.process = subprocess.Popen(
                self.command, stdout=logfile, stderr=logfile, env=self.environment
            )

        def healthy():
            if self.process.poll() is not None:
                raise AssertionError((self.root / "service.log").read_text())
            try:
                return self.request("GET", "/healthz")[0]
            except (OSError, http.client.HTTPException):
                return None

        wait_until(healthy, lambda status: status == 200)

    def stop(self, abrupt=False):
        if self.process is None or self.process.poll() is not None:
            return
        self.process.kill() if abrupt else self.process.terminate()
        self.process.wait(timeout=15)
        if not abrupt:
            assert self.process.returncode == 0

    def request(self, method, path, data=None, *, token=None, headers=None):
        headers = {} if headers is None else headers.copy()
        if token != "":
            headers["Authorization"] = "Bearer " + (self.token if token is None else token)
        if isinstance(data, dict):
            headers["Content-Type"] = "application/json"
            data = json.dumps(data).encode()
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=15)
        try:
            connection.request(method, path, data, headers)
            response = connection.getresponse()
            contents = response.read()
            if response.headers.get_content_type() == "application/json":
                contents = json.loads(contents)
            return response.status, contents
        finally:
            connection.close()

    def expect(self, status, method, path, data=None, **kwargs):
        actual, content = self.request(method, path, data, **kwargs)
        assert actual == status, (method, path, actual, content)
        return content


def api_regressions(args, root):
    with postgres(args.postgres_bin, root) as (url, sql, start_pg, stop_pg):
        api = Api(args, root, url)
        api.start()
        try:
            api.expect(401, "GET", "/api/v1/projects", token="")
            api.expect(401, "GET", "/api/v1/projects", token="invalid")
            denied = int(
                sql(
                    "SELECT count(*) FROM audit_log WHERE action IN "
                    "('auth.fail','auth.failure','auth.denied')"
                )
            )
            check(denied >= 2, "authentication denials have durable credential-free audit events")
            project = api.expect(
                201, "POST", "/api/v1/projects", {"name": "Independent regression"}
            )
            prefix = f"/api/v1/projects/{project['id']}"
            endpoint = f"{prefix}/sources/audit-fault.txt"
            download = f"{prefix}/artifacts/sources/audit-fault.txt"
            body = b"Ordinary independent upload fault fixture.\n"
            sql(
                "ALTER TABLE audit_log ADD CONSTRAINT qa_reject_upload "
                "CHECK (action <> 'source.upload') NOT VALID"
            )
            api.expect(500, "PUT", endpoint, body)
            api.expect(404, "GET", download)
            not_ready = api.expect(
                400,
                "POST",
                f"{prefix}/jobs",
                {
                    "operation": "prepare_dataset",
                    "threads": 1,
                    "spec": {
                        "sources": ["sources/audit-fault.txt"],
                        "output": "datasets/unregistered",
                    },
                },
            )
            check(
                "ready" in not_ready["error"].lower(),
                "dataset preparation cannot bypass staged-upload registration",
            )
            for index, alias in enumerate(
                ("./sources/audit-fault.txt", "sources/../sources/audit-fault.txt")
            ):
                output = f"datasets/alias-{index}"
                status, alias_job = api.request(
                    "POST",
                    f"{prefix}/jobs",
                    {
                        "operation": "prepare_dataset",
                        "threads": 1,
                        "spec": {"sources": [alias], "output": output},
                    },
                )
                if status == 202:
                    rejected = wait_until(
                        lambda alias_job=alias_job: api.expect(
                            200, "GET", f"/api/v1/jobs/{alias_job['id']}"
                        ),
                        lambda current: current["state"] in {"succeeded", "failed"},
                    )
                    check(
                        rejected["state"] == "failed" and bool(rejected["error"]),
                        f"noncanonical source alias {alias!r} cannot execute ingestion",
                    )
                else:
                    check(
                        status in {400, 404, 409},
                        f"noncanonical source alias {alias!r} is rejected before execution",
                    )
                check(
                    not (api.workspace / "projects" / project["id"] / output).exists(),
                    "source alias cannot publish a dataset from an unregistered upload",
                )
            listing = api.expect(200, "GET", f"{prefix}/artifacts")
            check(
                not any(item["path"] == "sources/audit-fault.txt" for item in listing),
                "audit persistence fault cannot expose a published source",
            )
            check(
                int(sql("SELECT count(*) FROM audit_log WHERE action='source.upload'")) == 0,
                "failed finalization cannot create a false success audit event",
            )
            # Actual abrupt exit between durable upload staging and successful audit.
            api.stop(abrupt=True)
            sql("ALTER TABLE audit_log DROP CONSTRAINT qa_reject_upload")
            api.start()
            wait_until(
                lambda: api.request("GET", download), lambda response: response == (200, body)
            )
            check(
                int(sql("SELECT count(*) FROM audit_log WHERE action='source.upload'")) == 1,
                "restart reconciles staged bytes and one accurate success event",
            )
            details = json.loads(sql("SELECT details FROM audit_log WHERE action='source.upload'"))
            check(
                details["filename"] == "audit-fault.txt"
                and details["state"] == "ready"
                and details["bytes"] == len(body)
                and details["sha256"] == sha256(body)
                and bool(details["upload_id"]),
                "upload audit event identifies exact finalized content and lifecycle state",
            )
            api.expect(409, "PUT", endpoint, b"different contents\n")

            managed_file = api.workspace / "projects" / project["id"] / "sources/audit-fault.txt"
            managed_file.write_bytes(b"X" * len(body))
            try:
                api.expect(409, "GET", download)
                api.expect(
                    409,
                    "POST",
                    f"{prefix}/jobs",
                    {
                        "operation": "prepare_dataset",
                        "threads": 1,
                        "spec": {
                            "sources": ["sources/audit-fault.txt"],
                            "output": "datasets/corrupt",
                        },
                    },
                )
                check(True, "same-size source corruption cannot bypass content integrity")
            finally:
                managed_file.write_bytes(body)

            idempotent = f"{prefix}/sources/idempotent.txt"
            headers = {"Idempotency-Key": "independent-operation-identity"}
            api.expect(201, "PUT", idempotent, body, headers=headers)
            api.expect(200, "PUT", idempotent, body, headers=headers)
            api.expect(409, "PUT", idempotent, b"different contents\n", headers=headers)
            check(True, "explicit idempotent retries preserve completed source contents")

            concurrent_upload = f"{prefix}/sources/concurrent.txt"
            payloads = (b"First complete content.\n", b"Second complete content.\n")
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                results = list(
                    pool.map(
                        lambda payload: api.request("PUT", concurrent_upload, payload), payloads
                    )
                )
            check(
                sorted(status for status, _ in results) == [201, 409],
                "concurrent uploads publish one complete source without overwrite",
            )
            actual = api.expect(200, "GET", f"{prefix}/artifacts/sources/concurrent.txt")
            check(actual in payloads, "concurrent winner preserves exact complete input bytes")

            for filename, payload in [
                ("invalid.txt", b"\xff\xfe"),
                ("invalid.jsonl", b'{"text":\n'),
                ("invalid.parquet", b"PAR1invalidPAR1"),
            ]:
                status, _ = api.request("PUT", f"{prefix}/sources/{filename}", payload)
                check(status == 400, f"invalid {filename} content is rejected before registration")
                api.expect(404, "GET", f"{prefix}/artifacts/sources/{filename}")

            partial = socket.create_connection(("127.0.0.1", api.port), timeout=5)
            partial.sendall(
                (
                    f"PUT {prefix}/sources/partial.txt HTTP/1.1\r\n"
                    f"Host: 127.0.0.1\r\nAuthorization: Bearer {api.token}\r\n"
                    "Content-Length: 10000\r\n\r\npartial"
                ).encode()
            )
            partial.close()
            time.sleep(0.5)
            api.expect(404, "GET", f"{prefix}/artifacts/sources/partial.txt")
            check(True, "interrupted HTTP body never appears as a registered artifact")

            def job(current_id):
                return api.expect(200, "GET", f"/api/v1/jobs/{current_id}")

            def submit(operation, spec, threads=1):
                return api.expect(
                    202,
                    "POST",
                    f"{prefix}/jobs",
                    {"operation": operation, "threads": threads, "spec": spec},
                )

            corpus = "".join(
                f"Queue recovery example {index:04d} has reproducible tokens.\n"
                for index in range(256)
            ).encode()
            api.expect(201, "PUT", f"{prefix}/sources/queue.txt", corpus)
            preparation = submit(
                "prepare_dataset",
                {
                    "sources": ["sources/queue.txt"],
                    "output": "datasets/queue",
                    "vocab_size": 280,
                    "block_size": 16,
                    "validation_fraction": 0.2,
                },
            )
            prepared = wait_until(
                lambda: job(preparation["id"]),
                lambda current: current["state"] in {"succeeded", "failed"},
            )
            assert prepared["state"] == "succeeded", prepared
            training_spec = {
                "dataset": "datasets/queue",
                "output": "runs/recovery",
                "steps": 2000,
                "batch_size": 4,
                "checkpoint_every": 1,
                "config": {"d_model": 32, "n_heads": 4, "n_layers": 1, "d_ff": 64},
            }
            training = submit("train", training_spec, threads=2)
            wait_until(
                lambda: job(training["id"]),
                lambda current: (
                    current["state"] == "running"
                    and bool((current.get("progress") or {}).get("checkpoint"))
                ),
            )
            queued = submit("verify_dataset", {"dataset": "datasets/queue"})
            status, overflow = api.request(
                "POST",
                f"{prefix}/jobs",
                {
                    "operation": "verify_dataset",
                    "threads": 1,
                    "spec": {"dataset": "datasets/queue"},
                },
            )
            check(
                status == 429 and bool(overflow.get("error")),
                "queue saturation applies explicit backpressure without accepting excess work",
            )
            queue = api.expect(200, "GET", "/api/v1/queue")
            check(
                queue["queued"] == 1 and queue["running"] == 1,
                "queue metrics reflect actual durable and active jobs",
            )
            api.expect(200, "POST", f"/api/v1/jobs/{queued['id']}/cancel")
            api.expect(200, "POST", f"/api/v1/jobs/{training['id']}/cancel")
            wait_until(lambda: job(training["id"]), lambda current: current["state"] == "canceled")
            resume_url = f"/api/v1/jobs/{training['id']}/resume"
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                responses = list(pool.map(lambda _: api.request("POST", resume_url), range(2)))
            check(
                all(
                    code == 200 and response["id"] == training["id"] for code, response in responses
                ),
                "duplicate concurrent resume requests identify one durable execution",
            )
            wait_until(
                lambda: job(training["id"]),
                lambda current: (
                    current["state"] == "running"
                    and bool((current.get("progress") or {}).get("checkpoint"))
                ),
            )
            check(
                int(
                    sql(
                        f"SELECT count(*) FROM audit_log WHERE action='job.resume' "
                        f"AND job_id='{training['id']}'"
                    )
                )
                == 1,
                "duplicate resume is idempotent in the audit trail",
            )
            api.expect(200, "POST", f"/api/v1/jobs/{training['id']}/cancel")
            wait_until(lambda: job(training["id"]), lambda current: current["state"] == "canceled")
            api.stop()
            api.command[api.command.index("--max-threads-per-job") + 1] = "1"
            api.start()
            rejected = api.expect(400, "POST", resume_url)
            check(
                bool(rejected.get("error")), "reduced CPU limit rejects original two-thread resume"
            )
            api.stop()
            # Seed an authentic historical queued record while the owner is stopped.
            sql(
                f"UPDATE jobs SET state='queued', error=NULL, cancel_requested=false "
                f"WHERE id='{training['id']}'"
            )
            api.start()
            historical = wait_until(
                lambda: job(training["id"]), lambda current: current["state"] != "queued"
            )
            check(
                historical["state"] in {"failed", "interrupted"} and historical["error"],
                "restart makes incompatible historical queue entries actionable",
            )
            api.stop()
            api.command[api.command.index("--max-threads-per-job") + 1] = "2"
            api.start()
            database_job = submit(
                "train", {**training_spec, "output": "runs/database-loss", "steps": 120}, 2
            )
            wait_until(
                lambda: job(database_job["id"]),
                lambda current: (
                    current["state"] == "running"
                    and bool((current.get("progress") or {}).get("checkpoint"))
                ),
            )
            workers = child_workers(api.process.pid)
            assert len(workers) == 1, workers
            stop_pg()
            wait_until(lambda: api.process.poll(), lambda status: status is not None, seconds=15)
            wait_until(
                lambda: Path(f"/proc/{workers[0]}").exists(), lambda exists: not exists, seconds=10
            )
            check(True, "database lease loss exits observably and reaps the actual worker")
            start_pg()
            api.start()
            recovered = wait_until(
                lambda: job(database_job["id"]),
                lambda current: current["state"] in {"succeeded", "failed", "interrupted"},
                seconds=60,
            )
            check(
                recovered["state"] == "succeeded" and recovered["result"]["steps"] == 120,
                "database restart restores checkpointed training to successful completion",
            )
            api.stop()
            log = (root / "service.log").read_text()
            check(
                api.token not in log and "Bearer invalid" not in log,
                "server diagnostics contain neither accepted nor rejected bearer values",
            )
        finally:
            api.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--postgres-bin", type=Path)
    parser.add_argument("--only", choices=("data", "api", "all"), default="all")
    args = parser.parse_args()
    args.binary, args.python = args.binary.absolute(), args.python.absolute()
    print(
        json.dumps(
            {
                "binary_sha256": sha256(args.binary.read_bytes()),
                "python": str(args.python),
                "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
        ),
        flush=True,
    )
    with tempfile.TemporaryDirectory(prefix="la-independent-remediation-") as temporary:
        root = Path(temporary)
        if args.only in {"data", "all"}:
            workspace = root / "cli"
            workspace.mkdir()
            dataset_regressions(Cli(args, workspace))
            spool_regressions(Cli(args, workspace))
        if args.only in {"api", "all"}:
            if args.postgres_bin is None:
                parser.error("--postgres-bin is required for real API regressions")
            api_root = root / "api"
            api_root.mkdir()
            api_regressions(args, api_root)
    print("PASS independent remediation acceptance checks", flush=True)


if __name__ == "__main__":
    main()
