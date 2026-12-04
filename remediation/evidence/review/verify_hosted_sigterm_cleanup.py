"""Independently interrupt the unmodified browser harness during real training."""

import argparse
import datetime
import hashlib
import json
import os
import signal
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path


def processes():
    rows = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            parts = (entry / "stat").read_text().rsplit(") ", 1)[1].split()
            rows[int(entry.name)] = {
                "parent": int(parts[1]),
                "start": parts[19],
                "state": parts[0],
                "name": (entry / "comm").read_text().strip(),
                "cmd": (entry / "cmdline").read_bytes().split(b"\0"),
            }
        except (OSError, ValueError, IndexError):
            continue
    return rows


def descendants(rows, parent):
    found = {parent}
    changed = True
    while changed:
        extra = {pid for pid, row in rows.items() if row["parent"] in found} - found
        changed = bool(extra)
        found.update(extra)
    return found - {parent}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "binary", "python", "browser", "postgres-bin", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    evidence = args.output / "browser-interrupted"
    log_path = args.output / "harness.log"
    command = [
        str(args.python),
        str(args.source / "tests/e2e/verify_hosted_dashboard.py"),
        "--source",
        str(args.source),
        "--binary",
        str(args.binary),
        "--python",
        str(args.python),
        "--browser",
        str(args.browser),
        "--postgres-bin",
        str(args.postgres_bin),
        "--output",
        str(evidence),
    ]
    observed, root, token, service_url = {}, None, None, None
    namespace = None
    train = None
    started = time.monotonic()
    with log_path.open("w") as log:
        process = subprocess.Popen(command, stdout=log, stderr=log, start_new_session=True)
        try:
            deadline = time.monotonic() + 180
            while time.monotonic() < deadline:
                assert process.poll() is None, "Harness exited before live-training interruption"
                rows = processes()
                for pid in descendants(rows, process.pid):
                    observed[pid] = {key: rows[pid][key] for key in ("start", "name")}
                    cmd = rows[pid]["cmd"]
                    if b"--token-file" in cmd and b"--bind" in cmd:
                        root = Path(os.fsdecode(cmd[cmd.index(b"--token-file") + 1])).parent
                        token = (root / "token").read_text().strip()
                        service_url = "http://" + os.fsdecode(cmd[cmd.index(b"--bind") + 1])
                        namespace = next(
                            os.fsdecode(value.split(b"=", 1)[1])
                            for value in Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
                            if value.startswith(b"AGENT_BROWSER_NAMESPACE=")
                        )
                if service_url:

                    def api(route, base=service_url, key=token):
                        request = urllib.request.Request(
                            base + "/api/v1" + route, headers={"Authorization": "Bearer " + key}
                        )
                        with urllib.request.urlopen(request, timeout=2) as response:
                            return json.load(response)

                    try:
                        for project in api("/projects"):
                            for job in api(f"/projects/{project['id']}/jobs"):
                                if job["operation"] == "train" and job["state"] == "running":
                                    detail = api("/jobs/" + job["id"])
                                    progress = detail.get("progress") or {}
                                    if progress.get("step", 0) >= 20:
                                        train = {
                                            "id": job["id"],
                                            "state": job["state"],
                                            "step": progress["step"],
                                        }
                    except (urllib.error.URLError, TimeoutError):
                        pass
                if train:
                    break
                time.sleep(0.04)
            assert train, "No real training job progressed to step20 within180s"
            rows = processes()
            for pid in descendants(rows, process.pid):
                observed[pid] = {key: rows[pid][key] for key in ("start", "name")}
            actual_workers = [
                pid for pid in observed if pid in rows and b"local_ai_worker" in rows[pid]["cmd"]
            ]
            assert actual_workers, "Numerical-worker process must still be alive at SIGTERM"
            signal_at = time.monotonic()
            process.send_signal(signal.SIGTERM)
            code = process.wait(timeout=40)
            cleanup_seconds = time.monotonic() - signal_at
            assert code == 143, (code, "Expected handler's128+SIGTERM exit")
            record = json.loads((evidence / "environment.json").read_text())
            result = json.loads((evidence / "workflows/result.json").read_text())
            assert record["status"] == "FAIL" and result["status"] == "FAIL"
            assert result["cleanup_errors"] == [], result["cleanup_errors"]
            assert not root.exists(), "Temporary database/token/model/profile root remains"
            # Give daemon-close acknowledgements a short grace period, then
            # compare process start identities so PID reuse is never a failure.
            deadline = time.monotonic() + 5
            remaining = []
            while time.monotonic() < deadline:
                rows = processes()
                remaining = [
                    {"pid": pid, "name": row["name"], "state": row["state"]}
                    for pid, row in rows.items()
                    if pid in observed
                    and row["start"] == observed[pid]["start"]
                    and row["state"] != "Z"
                ]
                if not remaining:
                    break
                time.sleep(0.1)
            assert not remaining, remaining
            namespace_residue = []
            for pid, row in rows.items():
                if row["state"] == "Z":
                    continue
                try:
                    environment = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
                except OSError:
                    continue
                if os.fsencode("AGENT_BROWSER_NAMESPACE=" + namespace) in environment:
                    namespace_residue.append({"pid": pid, "name": row["name"]})
            assert not namespace_residue, namespace_residue
            for path in evidence.rglob("*"):
                if path.is_file():
                    assert path.suffix not in (".gguf", ".safetensors", ".pt", ".pth")
                    assert token.encode() not in path.read_bytes(), "Credential residue"
            hashes = {}
            for filename in ("verify_hosted_dashboard.py", "verify_dashboard_remediation.py"):
                path = args.source / "tests/e2e" / filename
                hashes[filename] = hashlib.sha256(path.read_bytes()).hexdigest()
            report = {
                "utc": datetime.datetime.now(datetime.UTC).isoformat(),
                "control": "SIGTERM unchanged harness during actual CPU training",
                "source_revision": record["source_revision"],
                "source_sha256": hashes,
                "observed_real_training": train,
                "harness_exit": code,
                "cleanup_seconds": cleanup_seconds,
                "elapsed_seconds": time.monotonic() - started,
                "cleanup_errors": result["cleanup_errors"],
                "remaining_live_observed_processes": remaining,
                "remaining_namespace_processes": namespace_residue,
                "observed_actual_worker_pids": actual_workers,
                "observed_fixture_process_count": len(observed),
                "temporary_root_removed": not root.exists(),
                "browser_sandbox_disabled": record["browser_sandbox_disabled"],
                "status": "PASS",
            }
            (args.output / "independent-control.json").write_text(
                json.dumps(report, indent=2) + "\n"
            )
            print(json.dumps(report, indent=2))
        finally:
            if process.poll() is None:
                process.send_signal(signal.SIGTERM)
                process.wait(timeout=40)


if __name__ == "__main__":
    main()
