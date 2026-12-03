"""Real PostgreSQL/CPU-worker fault tests for runtime remediation.

Uses disposable databases and generated documents. No protocol/test workers are
substituted for numerical workers. Optional audited binary proves schema rollback
with the matching database backup rather than a binary-only rollback.
"""

import argparse
import concurrent.futures
import hashlib
import http.client
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
from pathlib import Path

from verify_api import Service, port


class Database:
    def __init__(self, root, pg):
        self.root, self.pg, self.port = root, pg, port()
        self.data = root / "db"
        self.command("initdb", "-D", self.data, "-A", "trust", "--no-instructions")
        self.start()
        self.command("createdb", "-h", root, "-p", self.port, "runtime_faults")
        self.url = f"postgresql:///runtime_faults?host={root}&port={self.port}&user={self.command('whoami', external=True).strip()}"

    def command(self, binary, *parts, external=False):
        args = [str(binary if external else self.pg / binary), *map(str, parts)]
        result = subprocess.run(args, text=True, capture_output=True, check=False, timeout=30)
        if result.returncode:
            raise AssertionError((args, result.returncode, result.stderr))
        return result.stdout

    def start(self):
        self.command(
            "pg_ctl",
            "-D",
            self.data,
            "-l",
            self.root / "postgres.log",
            "-o",
            f"-h '' -k {self.root} -p {self.port}",
            "-w",
            "start",
        )

    def stop(self):
        if (self.data / "postmaster.pid").exists():
            self.command("pg_ctl", "-D", self.data, "-m", "immediate", "-w", "stop")

    def sql(self, query):
        return self.command(
            "psql",
            "-XAt",
            "-v",
            "ON_ERROR_STOP=1",
            "-h",
            self.root,
            "-p",
            self.port,
            "-d",
            "runtime_faults",
            "-c",
            query,
        ).strip()

    def dump(self, path):
        self.command(
            "pg_dump", "-h", self.root, "-p", self.port, "-d", "runtime_faults", "-Fc", "-f", path
        )

    def restore(self, path):
        self.sql("DROP SCHEMA public CASCADE; CREATE SCHEMA public")
        self.command(
            "pg_restore",
            "-h",
            self.root,
            "-p",
            self.port,
            "-d",
            "runtime_faults",
            "--no-owner",
            path,
        )


def wait_until(predicate, description, seconds=25):
    deadline = time.monotonic() + seconds
    observed = None
    while time.monotonic() < deadline:
        observed = predicate()
        if observed:
            return observed
        time.sleep(0.035)
    raise AssertionError(f"Timed out: {description}; last={observed}")


def python_child(service):
    pids = set()
    try:
        for path in Path(f"/proc/{service.process.pid}/task").glob("*/children"):
            try:
                pids.update(int(pid) for pid in path.read_text().split())
            except FileNotFoundError:
                continue
        for pid in pids:
            try:
                if b"local_ai_worker" in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0"):
                    return pid
            except FileNotFoundError:
                continue
    except ProcessLookupError:
        pass
    return None


def upgrade_restore(service, db, baseline):
    final_binary = service.command[0]
    service.command[0] = str(baseline)
    service.start()
    project = service.request(
        "/api/v1/projects", method="POST", payload={"name": "Pre-upgrade source"}, expected=201
    )
    prefix = f"/api/v1/projects/{project['id']}"
    content = b"Original operator data survives schema upgrade and backup restore.\n"
    service.request(f"{prefix}/sources/preserved.txt", method="PUT", payload=content, expected=201)
    service.stop()
    assert (
        db.sql("SELECT string_agg(version::text,',' ORDER BY version) FROM _sqlx_migrations")
        == "1,2,3"
    )
    backup = db.root / "before-upgrade.dump"
    db.dump(backup)
    service.command[0] = final_binary
    service.start()
    assert (
        db.sql("SELECT string_agg(version::text,',' ORDER BY version) FROM _sqlx_migrations")
        == "1,2,3,4"
    )
    assert service.request(f"{prefix}/artifacts/sources/preserved.txt") == content
    assert db.sql("SELECT count(*) FROM audit_log WHERE action='source.import'") == "1"
    service.stop()
    db.restore(backup)
    service.command[0] = str(baseline)
    service.start()
    assert service.request(f"{prefix}/artifacts/sources/preserved.txt") == content
    assert (
        db.sql("SELECT string_agg(version::text,',' ORDER BY version) FROM _sqlx_migrations")
        == "1,2,3"
    )
    service.stop()
    service.command[0] = final_binary
    print(
        f"PASS schema3→4 legacy-source import and database-backed rollback; source_sha256={hashlib.sha256(content).hexdigest()}",
        flush=True,
    )


def execute(args, root, db):
    service = Service(args.binary, args.python, root)
    service.command += ["--max-threads-per-job", "2"]
    if args.baseline_binary:
        upgrade_restore(service, db, args.baseline_binary)
    service.command += ["--max-queued-jobs", "1"]
    service.start()
    try:
        api = "/api/v1"
        project = service.request(
            f"{api}/projects", method="POST", payload={"name": "Runtime fault matrix"}, expected=201
        )
        prefix = f"{api}/projects/{project['id']}"
        disk = service.workspace / "projects" / project["id"]
        source = b"".join(
            f"Record {n}: independent recovery test with repeated CPU gradient updates.\n".encode()
            for n in range(128)
        )
        service.request(f"{prefix}/sources/corpus.txt", method="PUT", payload=source, expected=201)

        def get(job):
            return service.request(f"{api}/jobs/{job['id']}")

        def submit(operation, spec, threads=1, expected=202):
            return service.request(
                f"{prefix}/jobs",
                method="POST",
                payload={"operation": operation, "threads": threads, "spec": spec},
                expected=expected,
            )

        def state(job, target, seconds=25):
            def poll():
                current = get(job)
                return current if current["state"] in target else None

            return wait_until(poll, f"{job['id']} → {target}", seconds)

        def checkpoint(job):
            def poll():
                current = get(job)
                if current["state"] == "failed":
                    raise AssertionError(current)
                return current if (current.get("progress") or {}).get("checkpoint") else None

            return wait_until(poll, f"{job['id']} durable checkpoint")

        prepared = state(
            submit(
                "prepare_dataset",
                {
                    "sources": ["sources/corpus.txt"],
                    "output": "datasets/recovery",
                    "vocab_size": 280,
                    "block_size": 16,
                    "validation_fraction": 0.2,
                },
            ),
            {"succeeded", "failed"},
        )
        assert prepared["state"] == "succeeded", prepared
        for internal in ("validate_source", "cleanup_dataset_spools", "train_distributed_rank"):
            assert "error" in submit(internal, {}, expected=400)

        def training(name):
            job = submit(
                "train",
                {
                    "dataset": "datasets/recovery",
                    "output": f"runs/{name}",
                    "steps": 10000,
                    "batch_size": 4,
                    "checkpoint_every": 2,
                    "keep_checkpoints": 2,
                    "config": {"d_model": 32, "n_layers": 1, "n_heads": 4, "d_ff": 64},
                },
                threads=2,
            )
            checkpoint(job)
            return job

        def cancel(job):
            service.request(f"{api}/jobs/{job['id']}/cancel", method="POST")
            return state(job, {"canceled"})

        def resume(job, expected=200):
            return service.request(
                f"{api}/jobs/{job['id']}/resume", method="POST", expected=expected
            )

        # Re-exercise the original real PostgreSQL audit-insert constraint.
        db.sql(
            "ALTER TABLE audit_log ADD CONSTRAINT reject_source_success CHECK(action<>'source.upload') NOT VALID"
        )
        fault_path = f"{prefix}/sources/audit-fault.txt"
        plain = b"Original audit-fault reproduction with complete source bytes.\n"
        service.request(fault_path, method="PUT", payload=plain, expected=500)
        service.request(f"{prefix}/artifacts/sources/audit-fault.txt", expected=404)
        assert all(
            item["path"] != "sources/audit-fault.txt"
            for item in service.request(f"{prefix}/artifacts")
        )
        assert (
            db.sql(
                "SELECT count(*) FROM audit_log WHERE action='source.upload' AND details->>'filename'='audit-fault.txt'"
            )
            == "0"
        )
        assert (
            "ready"
            in submit(
                "prepare_dataset",
                {"sources": ["sources/audit-fault.txt"], "output": "datasets/unregistered"},
                expected=400,
            )["error"].lower()
        )
        for index, alias in enumerate(
            (
                "./sources/audit-fault.txt",
                "sources/../sources/audit-fault.txt",
                "sources//audit-fault.txt",
            )
        ):
            specification = {
                "sources": [alias],
                "output": f"datasets/unregistered-alias-{index}",
            }
            if alias.startswith("sources/"):
                assert "ready" in submit("prepare_dataset", specification, expected=400)["error"]
            else:
                rejected = state(submit("prepare_dataset", specification), {"failed", "succeeded"})
                assert rejected["state"] == "failed" and "traversal" in rejected["error"], rejected
            assert not (disk / specification["output"]).exists()
        print("PASS noncanonical source aliases cannot consume an unregistered upload", flush=True)

        # An overlapping retry may complete while another still streams its
        # independent private file. Reconciliation may publish only the already
        # validated original; it must never remove the active stream's bytes.
        sources_dir = disk / "sources"
        existing_stages = set(sources_dir.glob(".upload-*"))
        stream = socket.create_connection(("127.0.0.1", service.port), timeout=10)
        try:
            stream.sendall(
                (
                    f"PUT {fault_path} HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {service.token}\r\n"
                    f"Content-Length: {len(plain)}\r\nConnection: close\r\n\r\n"
                ).encode()
                + plain[:9]
            )

            def active_stage():
                for path in set(sources_dir.glob(".upload-*")) - existing_stages:
                    if path.read_bytes() == plain[:9]:
                        return path
                return None

            streaming_stage = wait_until(active_stage, "overlapping staged retry is streaming")
            service.request(fault_path, method="PUT", payload=plain, expected=500)
            assert streaming_stage.read_bytes() == plain[:9]
            db.sql("ALTER TABLE audit_log DROP CONSTRAINT reject_source_success")
            time.sleep(5.3)
            assert streaming_stage.read_bytes() == plain[:9]
            observed = db.sql("SELECT state FROM source_uploads WHERE filename='audit-fault.txt'")
            assert observed in {"staged", "ready"}, observed
            if observed == "staged":
                service.request(f"{prefix}/artifacts/sources/audit-fault.txt", expected=404)
            else:
                assert service.request(f"{prefix}/artifacts/sources/audit-fault.txt") == plain
            stream.sendall(plain[9:])
            response = http.client.HTTPResponse(stream)
            response.begin()
            response.read()
            assert response.status == 201, response.status
        finally:
            stream.close()
        wait_until(
            lambda: (
                db.sql("SELECT state FROM source_uploads WHERE filename='audit-fault.txt'")
                == "ready"
            ),
            "staged audit-fault reconciliation",
            seconds=12,
        )
        assert service.request(f"{prefix}/artifacts/sources/audit-fault.txt") == plain
        assert (
            db.sql(
                "SELECT count(*) FROM audit_log WHERE action='source.upload' AND details->>'filename'='audit-fault.txt'"
            )
            == "1"
        )
        print(
            "PASS original audit-insert fault yields500/hidden404/retry500; no data-preparation bypass; restoration commits one exact source audit",
            flush=True,
        )
        assert not list(sources_dir.glob(".upload-*"))
        print(
            "PASS overlapping staged retries preserve active private bytes across sweep and publish exactly one original source",
            flush=True,
        )

        # Actual filesystem write denial leaves no partially registered file.
        sources_dir = disk / "sources"
        sources_dir.chmod(0o500)
        try:
            service.request(
                f"{prefix}/sources/storage-failure.txt",
                method="PUT",
                payload=b"Complete source.\n",
                expected=500,
            )
        finally:
            sources_dir.chmod(0o700)
        service.request(f"{prefix}/artifacts/sources/storage-failure.txt", expected=404)
        service.request(
            f"{prefix}/sources/storage-failure.txt",
            method="PUT",
            payload=b"Complete source.\n",
            expected=201,
        )
        print(
            "PASS real storage permission fault leaves no registration; corrected storage permits clean retry",
            flush=True,
        )

        # Two slow active streams are protected during orphan recovery; the
        # third is rejected before creating a file or numerical worker.
        streams = []
        try:
            for index in range(2):
                stream = socket.create_connection(("127.0.0.1", service.port), timeout=10)
                stream.sendall(
                    (
                        f"PUT {prefix}/sources/concurrent-{index}.txt HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {service.token}\r\nContent-Length: 10000\r\n\r\n"
                    ).encode()
                    + b"partial"
                )
                streams.append(stream)
            wait_until(
                lambda: (
                    db.sql(
                        "SELECT count(*) FROM source_uploads WHERE filename LIKE 'concurrent-%' AND state='receiving'"
                    )
                    == "2"
                ),
                "two active source streams",
            )
            service.request(
                f"{prefix}/sources/concurrent-third.txt",
                method="PUT",
                payload=b"Complete source.\n",
                expected=429,
            )
            time.sleep(5.3)
            assert (
                db.sql(
                    "SELECT count(*) FROM source_uploads WHERE filename LIKE 'concurrent-%' AND state='receiving'"
                )
                == "2"
            )
        finally:
            for stream in streams:
                stream.close()
        wait_until(
            lambda: (
                db.sql(
                    "SELECT count(*) FROM source_uploads WHERE filename LIKE 'concurrent-%' AND state='failed'"
                )
                == "2"
            ),
            "interrupted active streams marked failed",
        )
        print(
            "PASS concurrent streams bounded429; periodic cleanup preserves both active inputs; disconnection becomes failed",
            flush=True,
        )

        # A partial stream is never registered, and hard-kill recovery removes
        # only the private incomplete bytes while preserving a ready source.
        stream = socket.create_connection(("127.0.0.1", service.port), timeout=10)
        stream.sendall(
            (
                f"PUT {prefix}/sources/interrupted.txt HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {service.token}\r\nContent-Length: 10000\r\n\r\n"
            ).encode()
            + b"partial"
        )
        wait_until(
            lambda: (
                db.sql(
                    "SELECT count(*) FROM source_uploads WHERE filename='interrupted.txt' AND state='receiving'"
                )
                == "1"
            ),
            "receiving upload row",
        )
        service.stop(abrupt=True)
        stream.close()
        service.start()
        assert (
            db.sql("SELECT state FROM source_uploads WHERE filename='interrupted.txt'") == "failed"
        )
        service.request(f"{prefix}/artifacts/sources/interrupted.txt", expected=404)
        assert service.request(f"{prefix}/artifacts/sources/corpus.txt") == source
        assert not list((disk / "sources").glob(".upload-*"))
        service.request(
            f"{prefix}/sources/interrupted.txt",
            method="PUT",
            payload=b"Recovered complete source.\n",
            expected=201,
        )
        print(
            "PASS SIGKILL during partial upload leaves failed state, private bytes cleaned, valid source preserved, retry succeeds",
            flush=True,
        )

        # Kill the service inside the final audit transaction after filesystem
        # publication. No success event/registration can escape the rollback.
        db.sql(
            "CREATE FUNCTION slow_source_publication() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN IF NEW.action='source.upload' AND NEW.details->>'filename'='killed-finalize.txt' THEN PERFORM pg_sleep(4); END IF; RETURN NEW; END $$; CREATE TRIGGER runtime_slow_source BEFORE INSERT ON audit_log FOR EACH ROW EXECUTE FUNCTION slow_source_publication()"
        )
        body = b"Complete bytes must remain hidden until the audit transaction commits.\n"
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(
                service.request,
                f"{prefix}/sources/killed-finalize.txt",
                method="PUT",
                payload=body,
                expected=201,
            )
            wait_until(
                lambda: (
                    db.sql(
                        "SELECT count(*) FROM source_uploads WHERE filename='killed-finalize.txt' AND state='staged'"
                    )
                    == "1"
                    and (disk / "sources/killed-finalize.txt").exists()
                ),
                "published path awaiting final audit commit",
            )
            service.request(f"{prefix}/artifacts/sources/killed-finalize.txt", expected=404)
            service.stop(abrupt=True)
            try:
                pending.result(timeout=10)
            except (urllib.error.URLError, ConnectionError, OSError):
                pass
            else:
                raise AssertionError("Interrupted publication unexpectedly returned success")
        db.sql(
            "DROP TRIGGER runtime_slow_source ON audit_log; DROP FUNCTION slow_source_publication()"
        )
        service.start()
        assert service.request(f"{prefix}/artifacts/sources/killed-finalize.txt") == body
        assert (
            db.sql(
                "SELECT count(*) FROM audit_log WHERE action='source.upload' AND details->>'filename'='killed-finalize.txt'"
            )
            == "1"
        )
        assert (
            db.sql(
                "SELECT details->>'sha256' FROM audit_log WHERE action='source.upload' AND details->>'filename'='killed-finalize.txt'"
            )
            == hashlib.sha256(body).hexdigest()
        )
        print(
            "PASS SIGKILL during filesystem→DB finalization hides uncommitted bytes; restart completes exactly one checksummed success audit",
            flush=True,
        )

        # Real overload and bounded rejection, not timing-only queue inspection.
        active = training("queue-capacity")
        service.request(
            f"{prefix}/sources/worker-busy.txt",
            method="PUT",
            payload=b"Complete bytes wait for validation capacity.\n",
            expected=429,
        )
        assert (
            db.sql("SELECT state FROM source_uploads WHERE filename='worker-busy.txt'") == "failed"
        )
        queued = submit("verify_dataset", {"dataset": "datasets/recovery"})
        assert queued["state"] == "queued"
        assert (
            "queue"
            in submit("verify_dataset", {"dataset": "datasets/recovery"}, expected=429)[
                "error"
            ].lower()
        )
        cancel(queued)
        queued_again = submit("verify_dataset", {"dataset": "datasets/recovery"})
        cancel(queued_again)
        cancel(active)
        print(
            "PASS queue overflow429; queued cancellation frees capacity; active worker retained",
            flush=True,
        )

        # Duplicate resume claims are serialized, with one additional start.
        before = int(db.sql(f"SELECT attempts FROM jobs WHERE id='{active['id']}'"))
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(lambda _: resume(active), range(4)))
        assert all(result["id"] == active["id"] for result in results)
        checkpoint(active)
        assert int(db.sql(f"SELECT attempts FROM jobs WHERE id='{active['id']}'")) == before + 1
        cancel(active)
        print(
            "PASS four concurrent resume requests start once; cancellation during resume reaps",
            flush=True,
        )

        # The exact original reduced-quota resume is now rejected without mutation.
        service.stop()
        service.command[service.command.index("--max-threads-per-job") + 1] = "1"
        service.start()
        rejected = resume(active, expected=400)
        assert "threads" in rejected["error"].lower() and get(active)["state"] == "canceled"
        # Historical queued work from an older unrestricted configuration is observable.
        db.sql(
            f"UPDATE jobs SET state='queued',cancel_requested=false,error=NULL WHERE id='{active['id']}'"
        )
        historical = state(active, {"failed"})
        assert "limit" in historical["error"].lower()
        assert (
            state(
                submit("verify_dataset", {"dataset": "datasets/recovery"}), {"succeeded", "failed"}
            )["state"]
            == "succeeded"
        )
        service.stop()
        service.command[service.command.index("--max-threads-per-job") + 1] = "2"
        service.start()
        resume(active)
        checkpoint(active)
        cancel(active)
        print(
            "PASS original thread2→1 restart/resume rejected400; historical queue fails actionably; restoring capacity resumes checkpoint",
            flush=True,
        )

        missing = training("missing")
        cancel(missing)
        checkpoints = disk / "runs/missing/checkpoints"
        saved = checkpoints.with_name("checkpoints.saved")
        checkpoints.rename(saved)
        checkpoints.mkdir()
        assert "checkpoint" in resume(missing, expected=400)["error"].lower()
        assert get(missing)["state"] == "canceled"
        checkpoints.rmdir()
        saved.rename(checkpoints)
        print("PASS missing checkpoint rejects resume without discarding run state", flush=True)

        corrupt = training("corrupt")
        cancel(corrupt)
        for path in (disk / "runs/corrupt/checkpoints").glob("step-*/state.json"):
            with path.open("ab") as stream:
                stream.write(b" ")
        resume(corrupt)
        failure = state(corrupt, {"failed"})
        assert "checkpoint" in failure["error"].lower(), failure
        print(
            "PASS all-checkpoint corruption becomes failed with integrity explanation", flush=True
        )

        killed = training("killed-resume")
        cancel(killed)
        resume(killed)
        pid = wait_until(lambda: python_child(service), "Python worker during resumed startup")
        os.kill(pid, signal.SIGKILL)
        failure = state(killed, {"failed"})
        assert failure["error"]
        wait_until(lambda: not Path(f"/proc/{pid}").exists(), "resumed worker reaped")
        print(
            "PASS SIGKILL immediately after resumed worker creation is visible failed and reaped",
            flush=True,
        )

        early = submit(
            "train",
            {"dataset": "datasets/recovery", "output": "runs/killed-early", "steps": 10000},
            threads=2,
        )
        pid = wait_until(lambda: python_child(service), "worker immediately after registration")
        os.kill(pid, signal.SIGKILL)
        assert state(early, {"failed"})["error"]
        wait_until(lambda: not Path(f"/proc/{pid}").exists(), "early worker reaped")
        print("PASS SIGKILL before initial progress becomes visible failed and reaped", flush=True)

        interrupted = training("database-interruption")
        pid = python_child(service)
        # Terminate only the scheduler's dedicated advisory-lock backend.
        lock_key = 0x4C4F43414C414931
        lease = db.sql(
            f"SELECT pid FROM pg_locks WHERE locktype='advisory' AND classid={lock_key >> 32} AND objid={lock_key & 0xFFFFFFFF} AND objsubid=1 AND granted"
        )
        assert lease.isdecimal(), lease
        assert db.sql(f"SELECT pg_terminate_backend({lease})") == "t"
        service.process.wait(timeout=25)
        assert service.process.returncode != 0
        wait_until(lambda: not Path(f"/proc/{pid}").exists(), "lease-loss worker reaped")
        service.start()
        resume(interrupted)
        checkpoint(interrupted)
        cancel(interrupted)
        print(
            "PASS DB lease termination fail-stops, reaps all workers, and recovers checkpoint after restart",
            flush=True,
        )

        # An actual server outage, independent of just killing its leased backend.
        outage = training("database-outage")
        pid = python_child(service)
        db.stop()
        service.process.wait(timeout=30)
        assert service.process.returncode != 0
        wait_until(lambda: not Path(f"/proc/{pid}").exists(), "outage worker reaped")
        db.start()
        service.start()
        resume(outage)
        checkpoint(outage)
        cancel(outage)
        print(
            "PASS complete PostgreSQL outage bounds shutdown and restores observable checkpoint recovery",
            flush=True,
        )

        service.stop()
        service.command += ["--worker-timeout-seconds", "1"]
        service.start()
        timed = submit(
            "train",
            {"dataset": "datasets/recovery", "output": "runs/timeout", "steps": 10000},
            threads=2,
        )
        failure = state(timed, {"failed"})
        assert "deadline" in failure["error"].lower() or "timed out" in failure["error"].lower(), (
            failure
        )
        print(
            "PASS total worker deadline terminates numerical worker and persists failed state",
            flush=True,
        )

        service.stop()
        unrestricted = subprocess.run(
            [
                str(args.binary),
                "serve",
                "--workspace",
                str(root / "unsafe-workspace"),
                "--token-file",
                str(service.token_file),
                "--max-jobs",
                "2",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        assert (
            unrestricted.returncode != 0
            and "require --worker-memory-limit-bytes" in unrestricted.stderr
        )
        print("PASS concurrent workers require an enforced memory bound before startup", flush=True)
    finally:
        service.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--postgres-bin", type=Path, default=Path("/usr/lib/postgresql/16/bin"))
    parser.add_argument("--baseline-binary", type=Path)
    args = parser.parse_args()
    args.binary = args.binary.resolve()
    if args.baseline_binary:
        args.baseline_binary = args.baseline_binary.resolve()
    if shutil.which("whoami") is None:
        raise RuntimeError("whoami required to identify the disposable database role")
    with tempfile.TemporaryDirectory(prefix="runtime-hardening-") as directory:
        root = Path(directory)
        db = Database(root, args.postgres_bin)
        previous = os.environ.get("DATABASE_URL")
        os.environ["DATABASE_URL"] = db.url
        try:
            execute(args, root, db)
        finally:
            db.stop()
            if previous is None:
                os.environ.pop("DATABASE_URL", None)
            else:
                os.environ["DATABASE_URL"] = previous


if __name__ == "__main__":
    main()
