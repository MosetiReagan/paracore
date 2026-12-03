"""Independent assertions over a real published corpus and clean Local AI processes."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import uuid

from safetensors.torch import load_file
import torch


def digest(contents):
    return hashlib.sha256(contents).hexdigest()


source, corpus, private = map(Path, sys.argv[1:])
sys.path.insert(0, str(source / "tests/e2e"))
from verify_api import Service

with tempfile.TemporaryDirectory(dir=private, prefix="real-corpus-") as root:
    root = Path(root)
    service = Service(source / "target/debug/local-ai", source / ".venv/bin/python", root)
    service.command[-1] = "1048576"
    service.start()
    try:
        def call(path, **kwargs):
            body = kwargs.get("payload")
            print(kwargs.get("method", "GET"), path, f"bytes={len(body)}" if isinstance(body, bytes) else body or "", flush=True)
            return service.request("/api/v1" + path, **kwargs)

        hw = call("/hardware")
        assert hw["architecture"] == "x86_64" and hw["effective_threads"] > 0
        project = call("/projects", method="POST", payload={"name": "Independent real corpus"}, expected=201)
        prefix = "/projects/" + project["id"]
        workspace = service.workspace / "projects" / project["id"]

        def submit(operation, spec):
            return call(prefix + "/jobs", method="POST", expected=202,
                        payload={"operation": operation, "threads": 1, "spec": spec})

        def await_job(job, until=lambda value: value["state"] == "succeeded", deadline=80):
            url = "/api/v1/jobs/" + job["id"]
            end = time.monotonic() + deadline
            while time.monotonic() < end:
                actual = service.request(url)
                if until(actual):
                    print("OBSERVED", url, actual["state"], "progress", actual.get("progress"),
                          "result", actual.get("result"), flush=True)
                    return actual
                if actual["state"] in {"failed", "succeeded", "canceled", "interrupted"}:
                    raise AssertionError(actual)
                time.sleep(.035)
            raise TimeoutError(url)

        contents = corpus.read_bytes()
        uploaded = call(prefix + "/sources/austen-emma.txt", method="PUT", payload=contents, expected=201)
        assert hashlib.sha256((workspace / uploaded["path"]).read_bytes()).hexdigest() == digest(contents)
        prepared = await_job(submit("prepare_dataset", {
            "sources": [uploaded["path"]], "output": "datasets/austen", "block_size": 24,
            "vocab_size": 320, "validation_fraction": 0.08, "seed": 29, "min_chars": 10,
        }))["result"]["manifest"]
        assert prepared["counts"]["retained"] >= 1000 and prepared["vocab_size"] >= 260
        for name, item in prepared["files"].items():
            assert digest((workspace / "datasets/austen" / name).read_bytes()) == item["sha256"]
        checked = await_job(submit("verify_dataset", {"dataset": "datasets/austen"}))
        assert checked["result"]["manifest"]["id"] == prepared["id"]
        model_cfg = {"block_size": 24, "vocab_size": prepared["vocab_size"], "d_model": 24,
                     "n_heads": 4, "n_layers": 1, "d_ff": 48, "dropout": .1}
        base = await_job(submit("create_model", {"output": "models/base", "config": model_cfg, "seed": 99}))["result"]
        initial = load_file(workspace / "models/base/model.safetensors")
        assert sum(t.numel() for t in initial.values()) == base["parameters"]
        run_spec = {"dataset": "datasets/austen", "model": "models/base", "mode": "scratch",
                    "steps": 160, "batch_size": 2, "grad_accum": 2, "checkpoint_every": 4,
                    "seed": 123, "keep_checkpoints": 2, "activation_checkpointing": True}
        training = submit("train", {**run_spec, "output": "runs/interrupted"})
        await_job(training, lambda value: value["state"] == "running" and bool((value.get("progress") or {}).get("checkpoint")))
        call("/jobs/" + training["id"] + "/cancel", method="POST", expected=200)
        await_job(training, lambda value: value["state"] == "canceled")
        call("/jobs/" + training["id"] + "/resume", method="POST", expected=200)
        resumed = await_job(training)["result"]
        clean = await_job(submit("train", {**run_spec, "output": "runs/uninterrupted"}))["result"]
        weights = workspace / resumed["model"] / "model.safetensors"
        assert resumed["steps"] == clean["steps"] == 160
        trained = load_file(weights)
        assert all(torch.isfinite(t).all() for t in trained.values())
        updated = sum(not torch.equal(initial[n], t) for n, t in trained.items())
        assert updated > 0
        assert digest(weights.read_bytes()) == digest((workspace / clean["model"] / "model.safetensors").read_bytes())
        print(f"PASS checkpoint cancellation and replay, updated_tensors={updated}, weights_sha256={digest(weights.read_bytes())}", flush=True)
        evaluation = await_job(submit("evaluate", {"model": resumed["model"], "dataset": "datasets/austen", "max_batches": 8}))["result"]
        assert evaluation["tokens"] > 0 and math.isclose(evaluation["perplexity"], math.exp(evaluation["loss"]))
        paths = {}
        for fmt in ("safetensors", "int8", "gguf"):
            paths[fmt] = await_job(submit("export_model", {
                "model": resumed["model"], "output": "export/" + fmt, "format": fmt,
            }))["result"]["artifact"]
        fp = load_file(workspace / paths["safetensors"] / "model.safetensors")
        assert all(torch.equal(fp[n], trained[n]) for n in fp.keys()) and fp.keys() == trained.keys()
        int8_file = next((workspace / paths["int8"]).glob("*.safetensors"))
        assert any(t.dtype == torch.int8 for t in load_file(int8_file).values())
        gguf = workspace / paths["gguf"] / "model.gguf"
        assert gguf.read_bytes()[:4] == b"GGUF"
        import resource
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        for label, extra in (("defaults", []), ("explicit-context", ["-c", "24"]), ("one-token-prompt", ["-c", "24"])):
            prompt = "Emma Woodhouse" if label != "one-token-prompt" else "E"
            command = ["/tmp/local-ai-llama/build/bin/llama-completion", "-m", str(gguf),
                       "-p", prompt, "-n", "3", "-t", "1", "-ngl", "0", "--no-display-prompt", "--no-warmup", *extra]
            print("$", " ".join(command), flush=True)
            generated = subprocess.run(command, capture_output=True, text=True, timeout=35)
            print("llama", label, "exit", generated.returncode, "stdout:", repr(generated.stdout[:400]), flush=True)
            print("llama stderr tail:", generated.stderr[-5000:], flush=True)
        for fmt in ("safetensors", "int8"):
            native = await_job(submit("infer", {
                "model": paths[fmt], "prompt": "Emma Woodhouse", "max_new_tokens": 4, "seed": 2026,
            }))["result"]
            assert 1 <= len(native["token_ids"]) <= 4
        deployment = call(prefix + "/deployments", method="POST", expected=201,
                          payload={"name": "Austen", "model": paths["int8"]})
        generate_url = "/deployments/" + deployment["id"] + "/generate"
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [executor.submit(call, generate_url, method="POST", expected=202,
                        payload={"prompt": prompt, "threads": 1, "max_new_tokens": 4})
                       for prompt in ("Emma was", "Mr Knightley")]
            jobs = [f.result() for f in futures]
        assert uuid.UUID(jobs[0]["id"]) != uuid.UUID(jobs[1]["id"])
        assert all(await_job(job)["result"]["tokens"] > 0 for job in jobs)
        print("PASS non-GGUF real-corpus workflow and concurrent HTTP submissions", flush=True)
    finally:
        service.stop()
