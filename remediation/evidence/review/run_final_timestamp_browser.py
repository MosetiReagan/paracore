"""Run the native timestamp browser check in an independently owned test cluster."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--postgres-bin", type=Path, default=Path("/usr/lib/postgresql/16/bin"))
    args = parser.parse_args()
    source = args.source.resolve()
    args.evidence.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(source / "tests/e2e"))
    from verify_api import Service
    from verify_runtime_hardening import Database

    session = subprocess.check_output(
        ["agent-browser", "session", "id", "--scope", "worktree", "--prefix", "review-final"],
        text=True,
    ).strip()
    environment = {
        "source": str(source),
        "binary_sha256": hashlib.sha256(args.binary.read_bytes()).hexdigest(),
        "source_files": {},
        "built_assets": {},
        "session": session,
    }
    for path in (source / "dashboard/src").rglob("*"):
        if path.is_file():
            environment["source_files"][str(path.relative_to(source))] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
    for path in (source / "dashboard/dist").rglob("*"):
        if path.is_file():
            environment["built_assets"][str(path.relative_to(source))] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
    (args.evidence / "environment.json").write_text(json.dumps(environment, indent=2) + "\n")
    with tempfile.TemporaryDirectory(prefix="la-review-browser-") as temporary:
        root = Path(temporary)
        database = Database(root, args.postgres_bin)
        previous = os.environ.get("DATABASE_URL")
        os.environ["DATABASE_URL"] = database.url
        service = Service(args.binary.resolve(), args.python.absolute(), root)
        service.command += ["--dashboard", str(source / "dashboard/dist")]
        try:
            service.start()
            subprocess.run(
                [
                    str(args.python.absolute()),
                    str(source / "tests/e2e/verify_dashboard_timestamps.py"),
                    "--url",
                    f"http://127.0.0.1:{service.port}",
                    "--token-file",
                    str(service.token_file),
                    "--evidence",
                    str(args.evidence.resolve()),
                    "--session",
                    session,
                ],
                check=True,
                timeout=240,
            )
        finally:
            try:
                service.stop()
            finally:
                try:
                    database.stop()
                finally:
                    (args.evidence / "service.log").write_text(service.log.read_text())
                    if previous is None:
                        os.environ.pop("DATABASE_URL", None)
                    else:
                        os.environ["DATABASE_URL"] = previous


if __name__ == "__main__":
    main()
