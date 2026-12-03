"""Bound real PostgreSQL outage recovery with buffered CPU-training progress."""

import argparse
import os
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
    service.start()
    try:
        project = service.request(
            "/api/v1/projects", method="POST", payload={"name": "Buffered outage"}, expected=201
        )
        prefix = f"/api/v1/projects/{project['id']}"
        disk = service.workspace / "projects" / project["id"]
        service.request(
            f"{prefix}/sources/corpus.txt",
            method="PUT",
            payload=b"".join(
                f"Record {n}: bounded fault recovery and real CPU parameter updates.\n".encode()
                for n in range(64)
            ),
            expected=201,
        )

        def submit(operation, spec):
            return service.request(
                f"{prefix}/jobs",
                method="POST",
                payload={"operation": operation, "threads": 1, "spec": spec},
                expected=202,
            )

        def job_state(job):
            return service.request(f"/api/v1/jobs/{job['id']}")

        prepared = submit(
            "prepare_dataset",
            {
                "sources": ["sources/corpus.txt"],
                "output": "datasets/recovery",
                "vocab_size": 280,
                "block_size": 16,
                "validation_fraction": 0.2,
            },
        )
        result = wait_until(
            lambda: (
                current
                if (current := job_state(prepared))["state"] in {"succeeded", "failed"}
                else None
            ),
            "prepared data",
        )
        assert result["state"] == "succeeded", result
        training = submit(
            "train",
            {
                "dataset": "datasets/recovery",
                "output": "runs/buffered",
                "steps": 100000,
                "batch_size": 1,
                "checkpoint_every": 128,
                "keep_checkpoints": 1,
                "config": {"d_model": 8, "n_layers": 1, "n_heads": 2, "d_ff": 16},
            },
        )
        checkpoints = disk / "runs/buffered/checkpoints"

        def latest_step():
            return max(
                (int(path.name[5:]) for path in checkpoints.glob("step-????????")),
                default=0,
            )

        wait_until(lambda: latest_step() >= 128, "first genuine training checkpoint")
        pid = python_child(service)
        assert pid is not None
        # Block one real progress INSERT while the numerical worker continues.
        # >256 subsequent updates exceed the channel's fixed capacity, ensuring
        # this tests backlog handling rather than only a quiet service outage.
        db.sql(
            "CREATE FUNCTION delay_progress() RETURNS trigger LANGUAGE plpgsql AS $$ "
            "BEGIN PERFORM pg_sleep(4); RETURN NEW; END $$; "
            "CREATE TRIGGER delay_progress BEFORE INSERT ON job_events "
            "FOR EACH ROW EXECUTE FUNCTION delay_progress()"
        )
        wait_until(
            lambda: (
                db.sql(
                    "SELECT count(*) FROM pg_stat_activity WHERE wait_event='PgSleep' "
                    "AND query LIKE 'INSERT INTO job_events%'"
                )
                == "1"
            ),
            "real progress persistence delayed by PostgreSQL",
        )
        first = latest_step()
        wait_until(
            lambda: latest_step() >= first + 384, "more than 256 buffered updates", seconds=3
        )
        last = latest_step()
        print(
            f"Observed genuine checkpoint updates while PG blocked: {first} -> {last}", flush=True
        )
        started = time.monotonic()
        db.stop()
        try:
            service.process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            elapsed = time.monotonic() - started
            reaped = not Path(f"/proc/{pid}").exists()
            errors = service.log.read_text().count("Progress persistence deferred")
            print(
                f"FAIL outage shutdown still pending after {elapsed:.3f}s; worker_reaped={reaped}; repeated_progress_write_failures={errors}",
                flush=True,
            )
            service.process.kill()
            service.process.wait(timeout=5)
            raise AssertionError("Buffered progress multiplies DB failure deadlines") from None
        elapsed = time.monotonic() - started
        assert service.process.returncode != 0
        assert not Path(f"/proc/{pid}").exists(), "numerical worker was not reaped"
        print(
            f"PASS full progress backlog has bounded PostgreSQL-outage shutdown; elapsed={elapsed:.3f}s; worker reaped",
            flush=True,
        )
        db.start()
        db.sql("DROP TRIGGER delay_progress ON job_events; DROP FUNCTION delay_progress()")
        service.start()
        wait_until(
            lambda: job_state(training)["spec"].get("resume") is True,
            "restart reconciles the checkpointed training record",
        )
        resumed = service.request(f"/api/v1/jobs/{training['id']}/resume", method="POST")
        assert resumed["state"] in {"queued", "running"}, resumed
        wait_until(
            lambda: (
                db.sql(
                    "SELECT count(*) FROM job_events "
                    f"WHERE job_id='{training['id']}' AND data->>'resumed'='true'"
                )
                != "0"
            ),
            "checkpoint resume after backlogged outage",
        )
        service.request(f"/api/v1/jobs/{training['id']}/cancel", method="POST")
        wait_until(lambda: job_state(training)["state"] == "canceled", "resumed worker canceled")
        print(
            "PASS backlogged outage retains resumable checkpoint and observable cancellation",
            flush=True,
        )
    finally:
        service.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--postgres-bin", type=Path, default=Path("/usr/lib/postgresql/16/bin"))
    args = parser.parse_args()
    args.binary = args.binary.resolve()
    with tempfile.TemporaryDirectory(prefix="runtime-backlog-") as directory:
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
