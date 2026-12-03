"""Retest the preserved 160-step Emma audit with the supported default CPU GGUF launcher.

Adapted from the immutable original audit probe; all original non-GGUF assertions remain.
Arguments: checkout, pinned Emma corpus file, private temporary-directory parent.
Requires DATABASE_URL for a disposable database and LOCAL_AI_LLAMA_SERVER.
"""

import hashlib
import json
import math
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from safetensors.torch import load_file


def digest(contents):
    return hashlib.sha256(contents).hexdigest()


def verify_default_gguf(model, directory):
    with socket.socket() as reserve:
        reserve.bind(("127.0.0.1", 0))
        port = reserve.getsockname()[1]
    address = f"http://127.0.0.1:{port}"
    command = [
        sys.executable,
        "-m",
        "local_ai_worker.gguf_runtime",
        "--model",
        str(model),
        "--server",
        os.environ["LOCAL_AI_LLAMA_SERVER"],
        "--port",
        str(port),
    ]
    log_path = directory / "default-gguf-server.log"
    with log_path.open("wb") as log:
        process = subprocess.Popen(command, stdout=log, stderr=log)
        try:
            deadline = time.monotonic() + 45
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise AssertionError(log_path.read_text(errors="replace")[-5000:])
                try:
                    with urllib.request.urlopen(address + "/health", timeout=2) as response:
                        if response.status == 200:
                            break
                except urllib.error.URLError:
                    pass
                time.sleep(0.05)
            else:
                raise TimeoutError("supported default GGUF launcher did not become ready")
            payload = json.dumps(
                {
                    "prompt": "Emma Woodhouse",
                    "n_predict": 3,
                    "temperature": 0,
                    "parse_special": False,
                    "seed": 2026,
                }
            ).encode()
            request = urllib.request.Request(
                address + "/completion", data=payload, headers={"Content-Type": "application/json"}
            )
            with urllib.request.urlopen(request, timeout=20) as response:
                result = json.load(response)
            assert result["tokens_predicted"] > 0, result
            assert process.poll() is None
            print(
                "PASS real-corpus default CPU GGUF generation",
                json.dumps(
                    {
                        "tokens": result["tokens_predicted"],
                        "gguf_sha256": digest(model.read_bytes()),
                    }
                ),
                flush=True,
            )
        finally:
            if process.poll() is None:
                process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
                raise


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
            print(
                kwargs.get("method", "GET"),
                path,
                f"bytes={len(body)}" if isinstance(body, bytes) else body or "",
                flush=True,
            )
            return service.request("/api/v1" + path, **kwargs)

        hw = call("/hardware")
        assert hw["architecture"] == "x86_64" and hw["effective_threads"] > 0
        project = call(
            "/projects", method="POST", payload={"name": "Independent real corpus"}, expected=201
        )
        prefix = "/projects/" + project["id"]
        workspace = service.workspace / "projects" / project["id"]

        def submit(operation, spec):
            return call(
                prefix + "/jobs",
                method="POST",
                expected=202,
                payload={"operation": operation, "threads": 1, "spec": spec},
            )

        def await_job(job, until=lambda value: value["state"] == "succeeded", deadline=80):
            url = "/api/v1/jobs/" + job["id"]
            end = time.monotonic() + deadline
            while time.monotonic() < end:
                actual = service.request(url)
                if until(actual):
                    print(
                        "OBSERVED",
                        url,
                        actual["state"],
                        "progress",
                        actual.get("progress"),
                        "result",
                        actual.get("result"),
                        flush=True,
                    )
                    return actual
                if actual["state"] in {"failed", "succeeded", "canceled", "interrupted"}:
                    raise AssertionError(actual)
                time.sleep(0.035)
            raise TimeoutError(url)

        contents = corpus.read_bytes()
        assert (
            digest(contents) == "71b0923d75fcf2f1faa897b22da8de8e2476d7478a2b22388eb58a3420e00215"
        )
        print(
            "PINNED_CORPUS",
            json.dumps({"bytes": len(contents), "sha256": digest(contents)}),
            flush=True,
        )
        uploaded = call(
            prefix + "/sources/austen-emma.txt", method="PUT", payload=contents, expected=201
        )
        assert hashlib.sha256((workspace / uploaded["path"]).read_bytes()).hexdigest() == digest(
            contents
        )
        prepared = await_job(
            submit(
                "prepare_dataset",
                {
                    "sources": [uploaded["path"]],
                    "output": "datasets/austen",
                    "block_size": 24,
                    "vocab_size": 320,
                    "validation_fraction": 0.08,
                    "seed": 29,
                    "min_chars": 10,
                },
            )
        )["result"]["manifest"]
        assert prepared["counts"]["retained"] >= 1000 and prepared["vocab_size"] >= 260
        for name, item in prepared["files"].items():
            assert digest((workspace / "datasets/austen" / name).read_bytes()) == item["sha256"]
        checked = await_job(submit("verify_dataset", {"dataset": "datasets/austen"}))
        assert checked["result"]["manifest"]["id"] == prepared["id"]
        model_cfg = {
            "block_size": 24,
            "vocab_size": prepared["vocab_size"],
            "d_model": 24,
            "n_heads": 4,
            "n_layers": 1,
            "d_ff": 48,
            "dropout": 0.1,
        }
        base = await_job(
            submit("create_model", {"output": "models/base", "config": model_cfg, "seed": 99})
        )["result"]
        initial = load_file(workspace / "models/base/model.safetensors")
        assert sum(t.numel() for t in initial.values()) == base["parameters"]
        run_spec = {
            "dataset": "datasets/austen",
            "model": "models/base",
            "mode": "scratch",
            "steps": 160,
            "batch_size": 2,
            "grad_accum": 2,
            "checkpoint_every": 4,
            "seed": 123,
            "keep_checkpoints": 2,
            "activation_checkpointing": True,
        }
        training = submit("train", {**run_spec, "output": "runs/interrupted"})
        await_job(
            training,
            lambda value: (
                value["state"] == "running"
                and bool((value.get("progress") or {}).get("checkpoint"))
            ),
        )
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
        assert digest(weights.read_bytes()) == digest(
            (workspace / clean["model"] / "model.safetensors").read_bytes()
        )
        print(
            f"PASS checkpoint cancellation and replay, updated_tensors={updated}, weights_sha256={digest(weights.read_bytes())}",
            flush=True,
        )
        evaluation = await_job(
            submit(
                "evaluate",
                {"model": resumed["model"], "dataset": "datasets/austen", "max_batches": 8},
            )
        )["result"]
        assert evaluation["tokens"] > 0 and math.isclose(
            evaluation["perplexity"], math.exp(evaluation["loss"])
        )
        paths = {}
        for fmt in ("safetensors", "int8", "gguf"):
            paths[fmt] = await_job(
                submit(
                    "export_model",
                    {
                        "model": resumed["model"],
                        "output": "export/" + fmt,
                        "format": fmt,
                    },
                )
            )["result"]["artifact"]
        fp = load_file(workspace / paths["safetensors"] / "model.safetensors")
        assert all(torch.equal(fp[n], trained[n]) for n in fp) and fp.keys() == trained.keys()
        int8_file = next((workspace / paths["int8"]).glob("*.safetensors"))
        assert any(t.dtype == torch.int8 for t in load_file(int8_file).values())
        gguf = workspace / paths["gguf"] / "model.gguf"
        assert gguf.read_bytes()[:4] == b"GGUF"
        verify_default_gguf(gguf, root)
        for fmt in ("safetensors", "int8"):
            native = await_job(
                submit(
                    "infer",
                    {
                        "model": paths[fmt],
                        "prompt": "Emma Woodhouse",
                        "max_new_tokens": 4,
                        "seed": 2026,
                    },
                )
            )["result"]
            assert 1 <= len(native["token_ids"]) <= 4
        deployment = call(
            prefix + "/deployments",
            method="POST",
            expected=201,
            payload={"name": "Austen", "model": paths["int8"]},
        )
        generate_url = "/deployments/" + deployment["id"] + "/generate"
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [
                executor.submit(
                    call,
                    generate_url,
                    method="POST",
                    expected=202,
                    payload={"prompt": prompt, "threads": 1, "max_new_tokens": 4},
                )
                for prompt in ("Emma was", "Mr Knightley")
            ]
            jobs = [f.result() for f in futures]
        assert uuid.UUID(jobs[0]["id"]) != uuid.UUID(jobs[1]["id"])
        assert all(await_job(job)["result"]["tokens"] > 0 for job in jobs)
        print(
            "PASS full real-corpus workflow, safe default GGUF and concurrent HTTP submissions",
            flush=True,
        )
    finally:
        service.stop()
