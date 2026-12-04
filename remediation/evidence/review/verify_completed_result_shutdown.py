"""Preserve a genuine completed publication across interrupted DB acknowledgement.

This independent black-box probe pauses only a backend in its disposable cluster.
It imports test setup helpers, never numerical or runtime implementation functions.
"""

import argparse
import hashlib
import os
import signal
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

    with tempfile.TemporaryDirectory(prefix="la-completed-pg-") as temporary:
        root = Path(temporary)
        database = Database(root, args.postgres_bin)
        previous = os.environ.get("DATABASE_URL")
        os.environ["DATABASE_URL"] = database.url
        service = Service(args.binary.resolve(), args.python.absolute(), root)
        stopped_backend = None
        try:
            service.start()
            project = service.request(
                "/api/v1/projects",
                method="POST",
                payload={"name": "Completed publication acknowledgement"},
                expected=201,
            )
            database.sql(
                "CREATE FUNCTION pause_success() RETURNS trigger LANGUAGE plpgsql AS $$ "
                "BEGIN PERFORM pg_sleep(1); RETURN NEW; END $$; "
                "CREATE TRIGGER pause_success BEFORE UPDATE ON jobs FOR EACH ROW "
                "WHEN (NEW.state = 'succeeded') EXECUTE FUNCTION pause_success()"
            )
            job = service.request(
                f"/api/v1/projects/{project['id']}/jobs",
                method="POST",
                payload={
                    "operation": "create_model",
                    "threads": 1,
                    "spec": {
                        "output": "models/completed",
                        "seed": 19,
                        "config": {
                            "vocab_size": 32,
                            "block_size": 8,
                            "d_model": 8,
                            "n_heads": 2,
                            "n_layers": 1,
                            "d_ff": 16,
                            "dropout": 0,
                        },
                    },
                },
                expected=202,
            )
            stopped_backend = int(
                wait_until(
                    lambda: database.sql(
                        "SELECT pid FROM pg_stat_activity WHERE wait_event='PgSleep' "
                        "AND query LIKE 'UPDATE jobs SET%' LIMIT 1"
                    ),
                    "actual final-state update after genuine worker completion",
                )
            )
            os.kill(stopped_backend, signal.SIGSTOP)
            assert python_child(service) is None, "completed worker must already be reaped"
            model = (
                service.workspace
                / "projects"
                / project["id"]
                / "models/completed/model.safetensors"
            )
            assert model.is_file(), "genuine model publication missing"
            original_hash = hashlib.sha256(model.read_bytes()).hexdigest()
            started = time.monotonic()
            service.process.terminate()
            time.sleep(0.15)
            os.kill(stopped_backend, signal.SIGCONT)
            stopped_backend = None
            service.process.wait(timeout=12)
            assert service.process.returncode == 0, service.log.read_text()
            assert database.sql(f"SELECT state FROM jobs WHERE id='{job['id']}'") == "succeeded"
            assert (
                database.sql(
                    f"SELECT count(*) FROM audit_log WHERE job_id='{job['id']}' AND action='job.succeeded'"
                )
                == "1"
            )
            database.sql("DROP TRIGGER pause_success ON jobs; DROP FUNCTION pause_success()")
            service.start()
            final = service.request(f"/api/v1/jobs/{job['id']}")
            assert final["state"] == "succeeded" and final["result"]
            assert database.sql(f"SELECT attempts FROM jobs WHERE id='{job['id']}'") == "1"
            assert hashlib.sha256(model.read_bytes()).hexdigest() == original_hash
            assert (
                database.sql(
                    f"SELECT count(*) FROM audit_log WHERE job_id='{job['id']}' AND action='job.succeeded'"
                )
                == "1"
            )
            assert service.token not in service.log.read_text()
            print(
                f"PASS completed real model survives stopped terminal DB acknowledgement and SIGTERM; "
                f"elapsed_with_restart={time.monotonic() - started:.3f}s; "
                f"one_attempt=true; one_success_audit=true; weights_sha256={original_hash}",
                flush=True,
            )
        finally:
            if stopped_backend is not None:
                try:
                    os.kill(stopped_backend, signal.SIGCONT)
                except ProcessLookupError:
                    pass
            try:
                service.stop()
            finally:
                try:
                    database.stop()
                finally:
                    if previous is None:
                        os.environ.pop("DATABASE_URL", None)
                    else:
                        os.environ["DATABASE_URL"] = previous


if __name__ == "__main__":
    main()
