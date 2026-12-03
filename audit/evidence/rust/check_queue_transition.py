"""Observe OS isolation and an existing job after lowering the service thread limit."""
import json
import os
from pathlib import Path
import resource
import sys
import tempfile
import time

binary = Path(sys.argv[1])
source = Path(sys.argv[2])
sys.path.insert(0, str(source / "tests/e2e"))
from verify_api import Service


def wait_for(request, path, wanted, until=30):
    deadline = time.monotonic() + until
    while time.monotonic() < deadline:
        result = request(path)
        if wanted(result):
            return result
        time.sleep(.05)
    raise AssertionError(result)


def worker_pid(service):
    candidates = set()
    for child_list in Path(f"/proc/{service.process.pid}/task").glob("*/children"):
        try:
            candidates.update(int(pid) for pid in child_list.read_text().split())
        except FileNotFoundError:
            continue
    workers = []
    for pid in candidates:
        try:
            if b"local_ai_worker" in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0"):
                workers.append(pid)
        except FileNotFoundError:
            continue
    assert len(workers) == 1, workers
    return workers[0]


with tempfile.TemporaryDirectory(prefix="queue-") as directory:
    svc = Service(binary, source / ".venv/bin/python", Path(directory))
    svc.command += ["--max-threads-per-job", "2", "--worker-memory-limit-bytes", str(4 * 2**30)]
    svc.start()
    try:
        project = svc.request("/api/v1/projects", method="POST", payload={"name": "Independent audit queue"}, expected=201)
        prefix = f"/api/v1/projects/{project['id']}"
        job_endpoint = f"{prefix}/jobs"
        corpus = "".join(f"Record {i:04}: test durable checkpoint recovery with independent workers.\n" for i in range(256))
        source_file = svc.request(f"{prefix}/sources/corpus.txt", method="PUT", payload=corpus.encode(), expected=201)

        def submit(operation, threads, spec, expected=202):
            return svc.request(job_endpoint, method="POST", payload={"operation": operation, "threads": threads, "spec": spec}, expected=expected)

        prepared = submit("prepare_dataset", 1, {"sources": [source_file["path"]], "output": "datasets/queue", "vocab_size": 280, "block_size": 16, "validation_fraction": .2})
        prepared = wait_for(svc.request, f"/api/v1/jobs/{prepared['id']}", lambda job: job["state"] == "succeeded")
        spec = {"dataset": "datasets/queue", "output": "jobs/two-thread", "steps": 800, "batch_size": 8, "checkpoint_every": 1, "config": {"d_model": 64, "n_layers": 2, "n_heads": 4, "d_ff": 96}}
        job = submit("train", 2, spec)
        path = f"/api/v1/jobs/{job['id']}"
        snapshot = wait_for(svc.request, path, lambda job: job["state"] == "running" and (job.get("progress") or {}).get("checkpoint"))
        pid = worker_pid(svc)
        proc = Path(f"/proc/{pid}")
        argv = [item.decode() for item in proc.joinpath("cmdline").read_bytes().split(b"\0") if item]
        variables = dict(item.split(b"=", 1) for item in proc.joinpath("environ").read_bytes().split(b"\0") if b"=" in item)
        status = {key: value.strip() for line in proc.joinpath("status").read_text().splitlines() if ":" in line for key, value in [line.split(":", 1)]}
        limit = resource.prlimit(pid, resource.RLIMIT_AS)
        assert argv[1:] == ["-I", "-u", "-m", "local_ai_worker"], argv
        assert variables[b"OMP_NUM_THREADS"] == variables[b"MKL_NUM_THREADS"] == b"2", list(variables)
        assert variables[b"CUDA_VISIBLE_DEVICES"] == b"", list(variables)
        assert b"LOCAL_AI_AUDIT_SENTINEL" not in variables and b"DATABASE_URL" not in variables
        assert status["NoNewPrivs"] == "1", status["NoNewPrivs"]
        assert status["Uid"].split()[1] == str(os.geteuid())
        assert os.getpgid(pid) == pid
        assert limit == (4 * 2**30, 4 * 2**30), limit
        assert proc.joinpath("cwd").resolve() == svc.workspace / "projects" / project["id"]
        print(json.dumps({"real_worker": {"argv": argv, "thread_budget": 2, "no_new_privileges": status["NoNewPrivs"], "same_uid": True, "private_process_group": True, "virtual_address_limit": limit, "sentinel_and_database_env_absent": True, "checkpoint": snapshot["progress"]["checkpoint"]}}), flush=True)
        svc.request(path + "/cancel", method="POST")
        wait_for(svc.request, path, lambda job: job["state"] == "canceled")
        assert not proc.exists()
        svc.stop()
        svc.command[svc.command.index("--max-threads-per-job") + 1] = "1"
        svc.start()
        assert svc.request("/api/v1/settings")["max_threads_per_job"] == 1
        fresh = submit("train", 2, spec, expected=400)
        resumed = svc.request(path + "/resume", method="POST")
        assert resumed["state"] == "queued" and resumed["threads"] == 2 and resumed["spec"]["resume"], resumed
        check = submit("verify_dataset", 1, {"dataset": "datasets/queue"})
        check = wait_for(svc.request, f"/api/v1/jobs/{check['id']}", lambda job: job["state"] == "succeeded")
        time.sleep(2)
        stranded = svc.request(path)
        assert stranded["state"] == "queued" and stranded["error"] is None, stranded
        assert check["state"] == "succeeded"
        print(json.dumps({"oversize_new_submission": fresh, "oversize_resume_accepted": resumed["state"], "requested_threads": resumed["threads"], "configured_max": 1, "observed_state_after_later_eligible_job_succeeded": stranded["state"], "job_error": stranded["error"]}), flush=True)
        svc.stop()
        svc.command[svc.command.index("--max-threads-per-job") + 1] = "2"
        svc.start()
        start_again = wait_for(svc.request, path, lambda job: job["state"] == "running" and job.get("progress"))
        assert start_again["spec"]["resume"], start_again
        svc.request(path + "/cancel", method="POST")
        wait_for(svc.request, path, lambda job: job["state"] == "canceled")
        print("Original run resumed after restoring the former thread limit. It remained stranded with a valid checkpoint under the lower limit.", flush=True)
    finally:
        svc.stop()
