"""Verify the hosted harness cleans actual fixtures after assertion exit 23."""

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

source = Path("/home/boxd/local_ai-remediation-frontend")
evidence = Path(__file__).resolve().parent
sys.path.insert(0, str(source / "tests/e2e"))
spec = importlib.util.spec_from_file_location("hosted", source / "tests/e2e/verify_hosted_dashboard.py")
hosted = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hosted)
args = argparse.Namespace(
    source=source,
    output=evidence,
    binary=Path("/home/boxd/local_ai/target/debug/local-ai"),
    python=source / ".venv/bin/python",
    postgres_bin=Path("/usr/lib/postgresql/16/bin"),
    browser=Path("/home/boxd/.cache/ms-playwright/chromium-1200/chrome-linux64/chrome"),
    headed=False, browser_no_sandbox=False, timeout_seconds=180,
)
env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
failure = None
try:
    hosted.run_suite(args, "failure-control", str(evidence / "failure-driver.py"), env)
except AssertionError as error:
    failure = str(error)
assert failure and "exit 23" in failure, failure
output = evidence / "failure-control"
state = json.loads((output / "failure-state.json").read_text())
result = json.loads((output / "result.json").read_text())
assert result["exit_code"] == 23 and result["status"] == "FAIL", result
assert result["cleanup_errors"] == [], result
assert not Path(state["fixture_root"]).exists(), "Disposable root was not removed"
deadline = time.monotonic() + 5
leftovers = []
while time.monotonic() < deadline:
    leftovers = []
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit() or int(proc.name) == os.getpid():
            continue
        try:
            command = (proc / "cmdline").read_bytes().decode().replace("\0", " ")
        except (OSError, UnicodeError):
            continue
        if state["fixture_root"] in command or state["session"] in command:
            leftovers.append(int(proc.name))
    if not leftovers:
        break
    time.sleep(0.1)
assert not leftovers, leftovers
for pid in state["worker_pids"]:
    status = Path(f"/proc/{pid}/status")
    assert not status.exists(), f"Numerical worker {pid} was not reaped"
for path in output.rglob("*"):
    assert not path.is_file() or path.suffix in {".log", ".json", ".png"}, path
    assert path.name not in {"token", "browser-runtime.json", "browser-export.gguf"}, path
record = {
    "status": "PASS", "actual_numerical_progress": state["progress_step"],
    "expected_assertion_exit": result["exit_code"], "root_removed": True,
    "remaining_fixture_processes": leftovers, "workers_reaped": state["worker_pids"],
    "no_weights_token_or_profile_in_evidence": True, "cleanup_errors": [],
    "runner_sha256": hosted.sha256(source / "tests/e2e/verify_hosted_dashboard.py"),
    "binary_sha256": hosted.sha256(args.binary),
}
(output / "control-result.json").write_text(json.dumps(record, indent=2) + "\n")
print("PASS assertion-exit23 cleanup control", record)
