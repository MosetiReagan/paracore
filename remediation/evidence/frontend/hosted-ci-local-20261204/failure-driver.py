"""Start genuine CPU training, then deliberately fail the assertion process."""

import argparse
import json
import os
import time
import urllib.request
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--url", required=True)
parser.add_argument("--token-file", type=Path, required=True)
parser.add_argument("--evidence", type=Path, required=True)
parser.add_argument("--session", required=True)
args = parser.parse_args()
token = args.token_file.read_text().strip()


def api(path, body=None):
    headers = {"Authorization": "Bearer " + token}
    if isinstance(body, dict):
        headers["Content-Type"] = "application/json"
        body = json.dumps(body).encode()
    request = urllib.request.Request(
        args.url + "/api/v1" + path,
        data=body,
        method="PUT" if isinstance(body, bytes) and path.endswith(".txt") else None,
        headers=headers,
    )
    with urllib.request.urlopen(request, timeout=10) as response:
        return json.load(response)


def finished(job):
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        current = api("/jobs/" + job["id"])
        if current["state"] == "succeeded":
            return current
        assert current["state"] in {"queued", "running"}, current
        time.sleep(0.05)
    raise AssertionError("Genuine setup job timed out")


project = api("/projects", {"name": "Deliberate assertion failure cleanup"})
prefix = "/projects/" + project["id"]
corpus = "".join(
    f"Document {n}: real numerical training and checkpoint cleanup on CPU.\n"
    for n in range(120)
).encode()
api(prefix + "/sources/failure.txt", corpus)


def submit(operation, spec):
    return api(prefix + "/jobs", {"operation": operation, "threads": 1, "spec": spec})


prepared = finished(submit("prepare_dataset", {
    "sources": ["sources/failure.txt"], "output": "datasets/failure",
    "block_size": 16, "vocab_size": 320, "validation_fraction": 0.2,
}))
vocab = prepared["result"]["manifest"]["vocab_size"]
finished(submit("create_model", {
    "output": "models/failure", "seed": 17, "config": {
        "vocab_size": vocab, "block_size": 16, "d_model": 24, "n_heads": 4,
        "n_layers": 1, "d_ff": 48, "dropout": 0,
    },
}))
training = submit("train", {
    "dataset": "datasets/failure", "model": "models/failure", "mode": "full",
    "steps": 100000, "checkpoint_every": 20, "output": "runs/failure",
})
deadline = time.monotonic() + 60
while time.monotonic() < deadline:
    job = api("/jobs/" + training["id"])
    assert job["state"] in {"queued", "running"}, job
    if job["state"] == "running" and (job.get("progress") or {}).get("step", 0) >= 20:
        fixture = args.token_file.parent
        workers = []
        for proc in Path("/proc").iterdir():
            if not proc.name.isdigit():
                continue
            try:
                command = (proc / "cmdline").read_bytes().decode().replace("\0", " ")
                cwd = (proc / "cwd").resolve()
            except (OSError, UnicodeError):
                continue
            if "local_ai_worker" in command and cwd.is_relative_to(fixture):
                workers.append(int(proc.name))
        assert workers, "No live genuine numerical worker observed"
        state = {
            "fixture_root": str(fixture), "session": args.session,
            "progress_step": job["progress"]["step"], "state": job["state"],
            "worker_pids": workers, "driver_pid": os.getpid(),
        }
        (args.evidence / "failure-state.json").write_text(json.dumps(state, indent=2) + "\n")
        print("PASS genuine live CPU training observed before deliberate exit 23", state, flush=True)
        raise SystemExit(23)
    time.sleep(0.02)
raise AssertionError("Training did not reach actual numerical progress")
