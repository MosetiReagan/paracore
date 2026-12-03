"""Bound shutdown when a real PostgreSQL progress backend stops responding.

The supplied source contains test helpers, not imported product functions.
The deliberately stopped backend belongs to a disposable local cluster and is
always resumed before shutdown of that cluster.
"""

import argparse
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--postgres-bin", type=Path, default=Path("/usr/lib/postgresql/16/bin"))
    args = parser.parse_args()
    sys.path.insert(0, str(args.source.resolve() / "tests/e2e"))
    from verify_api import Service
    from verify_runtime_hardening import Database, python_child, wait_until

    with tempfile.TemporaryDirectory(prefix="la-stalled-pg-") as temporary:
        root = Path(temporary)
        database = Database(root, args.postgres_bin)
        previous = os.environ.get("DATABASE_URL")
        os.environ["DATABASE_URL"] = database.url
        service = Service(args.binary.resolve(), args.python.absolute(), root)
        service.command += ["--worker-timeout-seconds", "30"]
        stopped_backend = None
        stalled = False
        try:
            service.start()
            project = service.request(
                "/api/v1/projects",
                method="POST",
                payload={"name": "Stopped PG backend"},
                expected=201,
            )
            prefix = f"/api/v1/projects/{project['id']}"
            service.request(
                f"{prefix}/sources/corpus.txt",
                method="PUT",
                payload=b"".join(
                    f"Source {index}: real numerical updates during a database stall.\n".encode()
                    for index in range(64)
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

            prepared = submit(
                "prepare_dataset",
                {
                    "sources": ["sources/corpus.txt"],
                    "output": "datasets/stall",
                    "block_size": 16,
                    "vocab_size": 280,
                    "validation_fraction": 0.2,
                },
            )

            def prepared_state():
                result = service.request(f"/api/v1/jobs/{prepared['id']}")
                return result if result["state"] in {"failed", "succeeded"} else None

            assert wait_until(prepared_state, "prepared data")["state"] == "succeeded"
            database.sql(
                "CREATE FUNCTION pause_progress() RETURNS trigger LANGUAGE plpgsql AS $$ "
                "BEGIN PERFORM pg_sleep(4); RETURN NEW; END $$; "
                "CREATE TRIGGER pause_progress BEFORE INSERT ON job_events "
                "FOR EACH ROW EXECUTE FUNCTION pause_progress()"
            )
            submit(
                "train",
                {
                    "dataset": "datasets/stall",
                    "output": "runs/stall",
                    "steps": 100000,
                    "batch_size": 1,
                    "checkpoint_every": 128,
                    "keep_checkpoints": 2,
                    "config": {"d_model": 8, "n_heads": 2, "n_layers": 1, "d_ff": 16},
                },
            )
            stopped_backend = int(
                wait_until(
                    lambda: database.sql(
                        "SELECT pid FROM pg_stat_activity WHERE wait_event='PgSleep' "
                        "AND query LIKE 'INSERT INTO job_events%' LIMIT 1"
                    ),
                    "actual PostgreSQL progress INSERT",
                )
            )
            worker = python_child(service)
            assert worker is not None
            os.kill(stopped_backend, signal.SIGSTOP)
            checkpoints = service.workspace / "projects" / project["id"] / "runs/stall/checkpoints"
            wait_until(lambda: bool(list(checkpoints.glob("step-????????"))), "real checkpoint")
            print(
                f"Stopped real PG progress backend; service_pid={service.process.pid}; "
                f"backend_pid={stopped_backend}; worker_pid={worker}; checkpoint_published=true",
                flush=True,
            )
            started = time.monotonic()
            service.process.terminate()
            try:
                service.process.wait(timeout=12)
            except subprocess.TimeoutExpired:
                stalled = True
                print(
                    f"FAIL service still waits after {time.monotonic() - started:.3f}s; "
                    f"worker_alive={Path(f'/proc/{worker}').exists()}; "
                    "server-side statement_timeout cannot fire while its backend is stopped",
                    flush=True,
                )
            else:
                assert not Path(f"/proc/{worker}").exists(), "actual worker was not reaped"
                print(
                    f"PASS stopped-backend shutdown/reaping within {time.monotonic() - started:.3f}s; "
                    f"exit={service.process.returncode}",
                    flush=True,
                )
        finally:
            if stopped_backend is not None:
                try:
                    os.kill(stopped_backend, signal.SIGCONT)
                except ProcessLookupError:
                    pass
            if service.process is not None and service.process.poll() is None:
                service.process.terminate()
                try:
                    service.process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    service.process.kill()
                    service.process.wait(timeout=5)
            database.stop()
            if previous is None:
                os.environ.pop("DATABASE_URL", None)
            else:
                os.environ["DATABASE_URL"] = previous
        assert not stalled, "scheduler/shutdown lacks a client deadline for a stalled PG backend"


if __name__ == "__main__":
    main()
