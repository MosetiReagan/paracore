"""Real paused-PostgreSQL backend checks, with genuine CPU workers and uploads.

Only backends of a disposable cluster are signaled. Every stopped backend is
resumed in finally before cluster cleanup, including failed assertions.
"""

import argparse
import concurrent.futures
import http.client
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from verify_api import Service
from verify_runtime_hardening import Database, python_child, wait_until


def execute(args, root, db):
    service = Service(args.binary, args.python, root)
    service.command += ["--max-threads-per-job", "1"]
    stopped = set()

    def backend(prefix, *, sleep=True):
        quoted = prefix.replace("'", "''")
        condition = "wait_event='PgSleep'" if sleep else "wait_event_type='Lock'"
        value = wait_until(
            lambda: db.sql(
                f"SELECT pid FROM pg_stat_activity WHERE state='active' AND {condition} "
                f"AND query LIKE '{quoted}%' LIMIT 1"
            ),
            f"actual PostgreSQL backend for {prefix}",
        )
        pid = int(value)
        assert pid > 1
        os.kill(pid, signal.SIGSTOP)
        stopped.add(pid)
        return pid

    def restore(pid):
        try:
            os.kill(pid, signal.SIGCONT)
        except ProcessLookupError:
            pass
        stopped.discard(pid)

    def trigger(table, name, condition):
        db.sql(
            f"CREATE FUNCTION {name}() RETURNS trigger LANGUAGE plpgsql AS $$ "
            "BEGIN PERFORM pg_sleep(4); RETURN NEW; END $$; "
            f"CREATE TRIGGER {name} BEFORE {'INSERT' if table != 'jobs' else 'UPDATE'} ON {table} "
            f"FOR EACH ROW {f'WHEN ({condition})' if condition else ''} "
            f"EXECUTE FUNCTION {name}()"
        )

    def remove_trigger(table, name):
        db.sql(f"DROP TRIGGER {name} ON {table}; DROP FUNCTION {name}()")

    try:
        service.start()
        assert service.request("/api/v1/settings")["database_timeout_seconds"] == 10
        project = service.request(
            "/api/v1/projects", method="POST", payload={"name": "Database deadlines"}, expected=201
        )
        prefix = f"/api/v1/projects/{project['id']}"
        disk = service.workspace / "projects" / project["id"]
        source = b"".join(
            f"Record {n}: genuine CPU updates survive bounded database failures.\n".encode()
            for n in range(64)
        )
        service.request(f"{prefix}/sources/corpus.txt", method="PUT", payload=source, expected=201)

        def submit(operation, spec):
            return service.request(
                f"{prefix}/jobs",
                method="POST",
                payload={"operation": operation, "threads": 1, "spec": spec},
                expected=202,
            )

        def current(job):
            return service.request(f"/api/v1/jobs/{job['id']}")

        def state(job, states):
            return wait_until(
                lambda: value if (value := current(job))["state"] in states else None,
                f"job state {states}",
            )

        prepared = submit(
            "prepare_dataset",
            {
                "sources": ["sources/corpus.txt"],
                "output": "datasets/test",
                "vocab_size": 280,
                "block_size": 16,
                "validation_fraction": 0.2,
            },
        )
        assert state(prepared, {"succeeded", "failed"})["state"] == "succeeded"

        def training(name):
            return submit(
                "train",
                {
                    "dataset": "datasets/test",
                    "output": f"runs/{name}",
                    "steps": 100000,
                    "batch_size": 1,
                    "checkpoint_every": 32,
                    "keep_checkpoints": 2,
                    "config": {"d_model": 8, "n_layers": 1, "n_heads": 2, "d_ff": 16},
                },
            )

        def checkpoint(job):
            path = disk / job["spec"]["output"] / "checkpoints"
            wait_until(
                lambda: any(int(entry.name[5:]) >= 32 for entry in path.glob("step-????????")),
                "genuine durable checkpoint",
            )

        def cancel(job):
            service.request(f"/api/v1/jobs/{job['id']}/cancel", method="POST")
            assert state(job, {"canceled", "failed"})["state"] == "canceled"

        def resumed(job):
            wait_until(lambda: current(job)["spec"].get("resume") is True, "restart reconciliation")
            service.request(f"/api/v1/jobs/{job['id']}/resume", method="POST")
            wait_until(
                lambda: (
                    db.sql(
                        f"SELECT count(*) FROM job_events WHERE job_id='{job['id']}' AND data->>'resumed'='true'"
                    )
                    != "0"
                ),
                "actual checkpoint restoration event",
            )
            cancel(job)

        # The original independently demonstrated failure, using the default
        # ten-second DB policy and unchanged twelve-second shutdown assertion.
        trigger("job_events", "pause_progress", "")
        job = training("graceful-stall")
        pid = backend("INSERT INTO job_events")
        worker = python_child(service)
        assert worker is not None
        checkpoint(job)
        started = time.monotonic()
        service.process.terminate()
        try:
            service.process.wait(timeout=12)
            assert service.process.returncode == 0
            assert not Path(f"/proc/{worker}").exists(), "worker not reaped before exit"
            assert "Final job persistence" in service.log.read_text()
        finally:
            restore(pid)
        print(
            f"PASS paused progress backend + SIGTERM reaps and exits in {time.monotonic() - started:.3f}s",
            flush=True,
        )
        remove_trigger("job_events", "pause_progress")
        service.command += ["--database-timeout-seconds", "2"]
        service.start()
        assert service.request("/api/v1/settings")["database_timeout_seconds"] == 2
        resumed(job)

        trigger("job_events", "pause_progress", "")
        job = training("automatic-stall")
        pid = backend("INSERT INTO job_events")
        worker = python_child(service)
        assert worker is not None
        checkpoint(job)
        assert db.sql("SELECT 1") == "1"  # Other database sessions remain healthy.
        service.request("/healthz", token="")
        started = time.monotonic()
        try:
            service.process.wait(timeout=9)
            assert service.process.returncode != 0
            assert not Path(f"/proc/{worker}").exists()
            assert "Database progress persistence exceeded" in service.log.read_text()
        finally:
            restore(pid)
        print(
            f"PASS paused progress backend automatically fail-stops in {time.monotonic() - started:.3f}s and reaps",
            flush=True,
        )
        remove_trigger("job_events", "pause_progress")
        service.start()
        resumed(job)

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            # Hold a relation lock, pause only the API SELECT backend, then
            # remove the original lock. Other connections are usable throughout.
            lock = subprocess.Popen(
                [
                    str(db.pg / "psql"),
                    "-XAt",
                    "-h",
                    str(root),
                    "-p",
                    str(db.port),
                    "-d",
                    "runtime_faults",
                    "-c",
                    (
                        "BEGIN; LOCK TABLE projects IN ACCESS EXCLUSIVE MODE; "
                        "SELECT pg_sleep(30) /*api_deadline_lock*/"
                    ),
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            lock_pid = wait_until(
                lambda: db.sql(
                    "SELECT pid FROM pg_stat_activity WHERE wait_event='PgSleep' AND query LIKE 'BEGIN;%api_deadline_lock%'"
                ),
                "controlled relation lock",
            )
            request = pool.submit(service.request, "/api/v1/projects", expected=503)
            pid = backend("SELECT id, name, created_at FROM projects ORDER BY", sleep=False)
            try:
                assert db.sql(f"SELECT pg_terminate_backend({int(lock_pid)})") == "t"
                assert "timed out" in request.result(timeout=6)["error"]
            finally:
                restore(pid)
                if lock.poll() is None:
                    db.sql(f"SELECT pg_terminate_backend({int(lock_pid)})")
                lock.wait(timeout=5)
            assert service.request("/api/v1/projects")
            print("PASS paused ordinary HTTP SELECT returns actionable503 and recovers", flush=True)

            trigger("audit_log", "pause_auth", "NEW.action='auth.failure'")
            marker = "invalid-test-credential-never-log"
            request = pool.submit(service.request, "/api/v1/projects", token=marker, expected=401)
            pid = backend("INSERT INTO audit_log (action) VALUES ('auth.failure')")
            try:
                assert request.result(timeout=6)["error"]
                assert marker not in service.log.read_text()
                assert (
                    "Security audit persistence unavailable: auth.failure"
                    in service.log.read_text()
                )
            finally:
                restore(pid)
            remove_trigger("audit_log", "pause_auth")
            print(
                "PASS paused denial-audit backend still returns401 without logging credentials",
                flush=True,
            )

            plain = b"Complete source bytes after a deliberately slow upload.\n"
            stream = socket.create_connection(("127.0.0.1", service.port), timeout=10)
            try:
                stream.sendall(
                    (
                        f"PUT {prefix}/sources/slow-valid.txt HTTP/1.1\r\nHost: localhost\r\n"
                        f"Authorization: Bearer {service.token}\r\nContent-Length: {len(plain)}\r\n"
                        "Connection: close\r\n\r\n"
                    ).encode()
                    + plain[:9]
                )
                wait_until(
                    lambda: (
                        db.sql("SELECT state FROM source_uploads WHERE filename='slow-valid.txt'")
                        == "receiving"
                    ),
                    "slow upload registration",
                )
                time.sleep(2.4)  # Longer than the deliberately configured DB timeout.
                stream.sendall(plain[9:])
                response = http.client.HTTPResponse(stream)
                response.begin()
                response.read()
                assert response.status == 201, response.status
            finally:
                stream.close()
            assert service.request(f"{prefix}/artifacts/sources/slow-valid.txt") == plain
            print(
                "PASS valid upload exceeding DB deadline retains independent300s stream/validation policy",
                flush=True,
            )

            trigger("source_uploads", "pause_registration", "NEW.filename='registration-stall.txt'")
            request = pool.submit(
                service.request,
                f"{prefix}/sources/registration-stall.txt",
                method="PUT",
                payload=plain,
                expected=503,
            )
            pid = backend(
                "INSERT INTO source_uploads (id,project_id,filename,staging_name,state,idempotency_digest)"
            )
            try:
                assert "timed out" in request.result(timeout=6)["error"]
                service.request(f"{prefix}/artifacts/sources/registration-stall.txt", expected=404)
            finally:
                restore(pid)
            remove_trigger("source_uploads", "pause_registration")
            service.request(
                f"{prefix}/sources/registration-stall.txt",
                method="PUT",
                payload=plain,
                expected=201,
            )
            print(
                "PASS paused upload registration returns503 without publication and permits a clean retry",
                flush=True,
            )

            trigger("audit_log", "pause_finalization", "NEW.action='source.upload'")
            request = pool.submit(
                service.request,
                f"{prefix}/sources/finalization-stall.txt",
                method="PUT",
                payload=plain,
                expected=503,
            )
            pid = backend("INSERT INTO audit_log(action,project_id,details)")
            try:
                assert "timed out" in request.result(timeout=6)["error"]
                assert (disk / "sources/finalization-stall.txt").is_file()
                service.request(f"{prefix}/artifacts/sources/finalization-stall.txt", expected=404)
                assert (
                    db.sql(
                        "SELECT state FROM source_uploads WHERE filename='finalization-stall.txt'"
                    )
                    == "staged"
                )
            finally:
                restore(pid)
            remove_trigger("audit_log", "pause_finalization")
            wait_until(
                lambda: (
                    db.sql(
                        "SELECT state FROM source_uploads WHERE filename='finalization-stall.txt'"
                    )
                    == "ready"
                ),
                "recover timed-out finalization",
                seconds=12,
            )
            assert service.request(f"{prefix}/artifacts/sources/finalization-stall.txt") == plain
            assert (
                db.sql(
                    "SELECT count(*) FROM audit_log WHERE action='source.upload' AND details->>'filename'='finalization-stall.txt'"
                )
                == "1"
            )
            print(
                "PASS paused final audit stays hidden, then reconciles exact bytes with one success event",
                flush=True,
            )

        trigger("jobs", "pause_admission", "OLD.state='queued' AND NEW.state='running'")
        job = training("admission-stall")
        pid = backend("UPDATE jobs SET state = 'running'")
        try:
            assert python_child(service) is None
            service.process.wait(timeout=9)
            assert service.process.returncode != 0
        finally:
            restore(pid)
        remove_trigger("jobs", "pause_admission")
        service.start()
        checkpoint(job)
        assert db.sql(f"SELECT attempts FROM jobs WHERE id='{job['id']}'") == "1"
        cancel(job)
        print(
            "PASS paused admission fail-stops; restart executes accepted work exactly once",
            flush=True,
        )

        job = training("healthy-shutdown")
        checkpoint(job)
        worker = python_child(service)
        assert worker is not None
        service.stop()
        assert not Path(f"/proc/{worker}").exists()
        assert db.sql(f"SELECT state FROM jobs WHERE id='{job['id']}'") == "interrupted"
        print(
            "PASS healthy graceful shutdown persists interrupted state and reaps normally",
            flush=True,
        )

        # Represent a crash's durable running row with its real checkpoint.
        db.sql(
            f"UPDATE jobs SET state='running',cancel_requested=false,attempts=1 WHERE id='{job['id']}'"
        )
        trigger("jobs", "pause_recovery", "OLD.state='running' AND NEW.state='queued'")
        service.start()
        pid = backend("UPDATE jobs SET state = $2, error = $3, spec = $4")
        try:
            assert python_child(service) is None
            service.process.wait(timeout=9)
            assert service.process.returncode != 0
        finally:
            restore(pid)
        remove_trigger("jobs", "pause_recovery")
        service.start()
        resumed(job)
        print(
            "PASS paused startup recovery is bounded; restored database resumes real checkpoint",
            flush=True,
        )
    finally:
        for pid in tuple(stopped):
            restore(pid)
        if service.process is not None and service.process.poll() is None:
            service.process.terminate()
            try:
                service.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                service.process.kill()
                service.process.wait(timeout=5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--postgres-bin", type=Path, default=Path("/usr/lib/postgresql/16/bin"))
    args = parser.parse_args()
    args.binary = args.binary.resolve()
    with tempfile.TemporaryDirectory(prefix="runtime-db-deadlines-") as directory:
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
