"""Test the built Rust service against an empty, disposable PostgreSQL database."""

import argparse
import json
import os
import secrets
import socket
import ssl
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from safetensors.torch import load_file
from torch import equal
from verify_qlora import create_qwen


def port() -> int:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


class Service:
    def __init__(self, binary: Path, python: Path, directory: Path) -> None:
        self.workspace = directory / "workspace"
        self.token = secrets.token_hex(32)
        self.token_file = directory / "token"
        self.token_file.touch(mode=0o600)
        self.token_file.write_text(self.token + "\n")
        self.log = directory / "service.log"
        self.port = port()
        self.command = [
            str(binary),
            "serve",
            "--workspace",
            str(self.workspace),
            "--bind",
            f"127.0.0.1:{self.port}",
            "--token-file",
            str(self.token_file),
            "--python",
            str(python),
            "--max-upload-bytes",
            "32768",
        ]
        self.process = None
        self.ssl_context = None

    def start(self):
        with self.log.open("ab") as log:
            self.process = subprocess.Popen(self.command, stdout=log, stderr=log)
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise AssertionError(self.log.read_text())
            try:
                self.request("/healthz", token="")
                return
            except urllib.error.URLError:
                time.sleep(0.1)
        raise AssertionError("service failed to become healthy")

    def stop(self, *, abrupt=False):
        if self.process is None or self.process.poll() is not None:
            return
        if abrupt:
            self.process.kill()
        else:
            self.process.terminate()
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=5)
            raise
        if not abrupt:
            assert self.process.returncode == 0, self.log.read_text()

    def request(self, path, *, method="GET", payload=None, expected=200, token=None):
        token = self.token if token is None else token
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        if payload is not None and not isinstance(payload, bytes):
            headers["Content-Type"] = "application/json"
            payload = json.dumps(payload).encode()
        scheme = "https" if self.ssl_context is not None else "http"
        request = urllib.request.Request(
            f"{scheme}://127.0.0.1:{self.port}{path}", data=payload, method=method, headers=headers
        )
        try:
            response = urllib.request.urlopen(request, timeout=10, context=self.ssl_context)
        except urllib.error.HTTPError as error:
            response = error
        with response:
            data = response.read()
            assert response.status == expected, (path, response.status, data[:1000])
            if path == "/api/v1/pipeline" and expected != 401:
                assert response.headers.get("Cache-Control") == "no-store"
            if response.headers.get_content_type() == "application/json":
                return json.loads(data)
            return data


def verify_pipeline_status(service: Service, path: Path):
    endpoint = "/api/v1/pipeline"
    assert service.request(endpoint) is None
    sample = {
        "version": 1,
        "state": "running",
        "updated_at": int(time.time()),
        "step": 2,
        "steps": 4,
        "loss": 1.25,
        "workers": [
            {
                "rank": rank,
                "host": f"host-{rank + 1}",
                "transport": transport,
                "threads": 2,
                "effective_threads": 4,
                "memory_total_bytes": 8 << 30,
                "memory_available_bytes": 6 << 30,
                "estimated_bytes": 1 << 30,
                "start": 2 * rank,
                "end": 2 * rank + 2,
                "parameters": 10000,
                "rss_bytes": 400 << 20,
                "cpu_percent": 165.5,
            }
            for rank, transport in enumerate(("local", "ssh"))
        ],
    }
    path.write_text(json.dumps(sample))
    service.request(endpoint, token="", expected=401)
    assert service.request(endpoint) == sample
    path.write_text(json.dumps({**sample, "workspace": str(service.workspace)}))
    assert service.request(endpoint, expected=503) == {"error": "Pipeline status unavailable"}
    path.unlink()
    os.mkfifo(path)
    service.request(endpoint, expected=503)
    path.unlink()
    assert service.request(endpoint) is None
    print("PASS authenticated, uncached pipeline status and invalid file rejection", flush=True)


def run(service):
    api = "/api/v1"
    request = service.request
    assert request(f"{api}/projects", token="", expected=401)["error"]
    request(f"{api}/projects", token="invalid", expected=401)
    request(f"{api}/bogus", token="", expected=401)
    assert request(f"{api}/hardware")["effective_threads"] > 0
    capacity = request(f"{api}/settings")["max_threads_per_job"]
    project = request(f"{api}/projects", method="POST", payload={"name": "API smoke"}, expected=201)
    project_id = project["id"]
    prefix = f"{api}/projects/{project_id}"
    jobs = f"{prefix}/jobs"
    source = f"{prefix}/sources/corpus.txt"
    corpus = "".join(
        f"Document {n}: reproducible CPU training and evaluation.\n" for n in range(40)
    )
    request(f"{prefix}/sources/too-large.txt", method="PUT", payload=b"x" * 32769, expected=413)
    request(f"{prefix}/sources/%2E%2E%2Fbad.txt", method="PUT", payload=b"x", expected=400)
    artifact = request(source, method="PUT", payload=corpus.encode(), expected=201)
    request(source, method="PUT", payload=b"replacement", expected=409)
    assert artifact["path"] == "sources/corpus.txt"
    assert request(f"{prefix}/artifacts")[-1]["bytes"] == len(corpus)
    request(
        jobs,
        method="POST",
        payload={"operation": "train", "spec": {}, "threads": capacity + 1},
        expected=400,
    )
    request(
        jobs, method="POST", payload={"operation": "python", "spec": {}, "threads": 1}, expected=400
    )

    def submit(operation, spec):
        return request(
            jobs,
            method="POST",
            payload={"operation": operation, "spec": spec, "threads": 1},
            expected=202,
        )

    def poll(job, predicate):
        deadline = time.monotonic() + 45
        while time.monotonic() < deadline:
            current = request(f"{api}/jobs/{job['id']}")
            if predicate(current):
                return current
            if current["state"] in {"failed", "succeeded", "canceled", "interrupted"}:
                raise AssertionError(current)
            time.sleep(0.04)
        raise AssertionError(f"job timed out: {job['id']}")

    def succeeded(job):
        return poll(job, lambda current: current["state"] == "succeeded")

    escaped = submit("verify_dataset", {"dataset": "../other"})
    failed = poll(escaped, lambda current: current["state"] == "failed")
    assert "traversal" in failed["error"]
    prepared = succeeded(
        submit(
            "prepare_dataset",
            {
                "sources": [artifact["path"]],
                "output": "datasets/sample",
                "block_size": 12,
                "vocab_size": 280,
                "validation_fraction": 0.2,
            },
        )
    )
    vocab = prepared["result"]["manifest"]["vocab_size"]
    original = succeeded(
        submit(
            "create_model",
            {
                "output": "models/base",
                "config": {
                    "block_size": 12,
                    "vocab_size": vocab,
                    "d_model": 16,
                    "n_heads": 2,
                    "n_layers": 1,
                    "d_ff": 32,
                },
            },
        )
    )
    project_disk = service.workspace / "projects" / project_id
    train_spec = {
        "dataset": "datasets/sample",
        "model": original["result"]["model"],
        "mode": "full",
        "steps": 60,
        "checkpoint_every": 2,
        "output": "runs/recovered",
    }
    training = submit("train", train_spec)
    job_url = f"{api}/jobs/{training['id']}"
    poll(
        training,
        lambda current: bool(
            current.get("progress", None) and current["progress"].get("checkpoint")
        ),
    )
    queued = submit("verify_dataset", {"dataset": "datasets/sample"})
    queued_status = request(f"{api}/jobs/{queued['id']}/cancel", method="POST")
    assert queued_status["state"] == "canceled"
    service.stop(abrupt=True)
    service.start()
    recovered = succeeded(training)
    assert recovered["spec"]["resume"] is True
    assert recovered["result"]["steps"] == 60
    request(f"{job_url}/cancel", method="POST", expected=409)
    progress = request(f"{job_url}/events")
    assert any(event["data"].get("checkpoint") for event in progress)
    assert not request(f"{job_url}/events?after={progress[-1]['id']}")
    final_path = recovered["result"]["model"]
    base = load_file(project_disk / "models/base/model.safetensors")
    updated = load_file(project_disk / final_path / "model.safetensors")
    assert any(not equal(base[name], updated[name]) for name in base)
    evaluate = succeeded(submit("evaluate", {"model": final_path, "dataset": "datasets/sample"}))
    assert evaluate["result"]["perplexity"] > 0
    assert (
        request(f"{prefix}/artifacts/{final_path}/model.safetensors")
        == (project_disk / final_path / "model.safetensors").read_bytes()
    )
    request(f"{prefix}/artifacts/%2E%2E/hidden", expected=400)
    deployments = f"{prefix}/deployments"
    request(deployments, method="POST", payload={"name": "bad", "model": "../models"}, expected=400)
    request(
        deployments,
        method="POST",
        payload={"name": "missing tokenizer", "model": "models/base"},
        expected=400,
    )
    deployment = request(
        deployments, method="POST", payload={"name": "CPU text", "model": final_path}, expected=201
    )
    assert request(deployments) == [deployment]
    invoke = f"{api}/deployments/{deployment['id']}"
    generation = {"prompt": "A reproducible run", "max_new_tokens": 3, "threads": 1}
    generated = succeeded(
        request(f"{invoke}/generate", method="POST", payload=generation, expected=202)
    )
    assert 1 <= generated["result"]["tokens"] <= 3
    assert request(invoke, method="PATCH", payload={"enabled": False})["enabled"] is False
    request(f"{invoke}/generate", method="POST", payload=generation, expected=409)
    for name, hybrid in (("qwen", False), ("qwen35", True)):
        model = f"models/{name}"
        dataset = f"datasets/{name}"
        create_qwen(project_disk / model, hybrid=hybrid)
        prepared = succeeded(
            submit(
                "prepare_dataset",
                {
                    "sources": [artifact["path"]],
                    "output": dataset,
                    "pretrained": model,
                    "block_size": 16,
                },
            )
        )
        assert prepared["result"]["manifest"]["pretrained"]["model_type"] == (
            "qwen3_5" if hybrid else "qwen3"
        )
        native = succeeded(
            submit(
                "create_model",
                {
                    "output": f"models/same-vocab-{name}",
                    "config": {"vocab_size": 288, "block_size": 16},
                },
            )
        )["result"]["model"]
        incompatible = request(
            deployments,
            method="POST",
            expected=400,
            payload={"name": "mixed", "model": native, "dataset": dataset},
        )
        assert "Pretrained" in incompatible["error"]
        tuned = succeeded(
            submit(
                "train",
                {
                    "dataset": dataset,
                    "model": model,
                    "mode": "qlora",
                    "output": f"runs/{name}",
                    "steps": 2,
                },
            )
        )["result"]
        assert tuned["trainable_parameters"] == (1216 if hybrid else 896)
        assert tuned["adapter"] == f"runs/{name}/adapter"
        candidate = {"model": model, "adapter": tuned["adapter"]}
        scored = succeeded(
            submit(
                "evaluate",
                {
                    **candidate,
                    "dataset": dataset,
                    "baseline": model,
                    "max_batches": 1,
                },
            )
        )["result"]
        assert scored["comparison"]["loss_delta"] != 0
        answer = succeeded(
            submit("infer", {**candidate, "prompt": "Document", "max_new_tokens": 1})
        )
        assert answer["result"]["tokens"] == 1
        assert any(
            item["path"] == tuned["adapter"] + "/qlora.json"
            for item in request(f"{prefix}/artifacts")
        )
        print(
            f"PASS API {name} pretrained preparation, QLoRA, baseline comparison and inference",
            flush=True,
        )
    initial_projects = request(f"{api}/projects")
    service.stop()
    service.start()
    assert request(f"{api}/projects") == initial_projects
    assert request(job_url)["state"] == "succeeded"
    assert request(deployments)[0]["enabled"] is False
    print(
        "PASS API authentication, upload limits, path isolation, PostgreSQL persistence, "
        "scheduler cancellation, crash recovery, training, evaluation, downloads, and deployments",
        flush=True,
    )


def verify_tls_and_rotation(service: Service, directory: Path) -> None:
    service.stop()
    unsafe_command = service.command.copy()
    unsafe_command[unsafe_command.index("--bind") + 1] = f"0.0.0.0:{service.port}"
    unsafe = subprocess.run(
        unsafe_command,
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    assert unsafe.returncode != 0 and "--allow-remote" in unsafe.stderr
    cert = directory / "test.pem"
    key = directory / "test.key"
    subprocess.run(
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-days",
            "1",
            "-subj",
            "/CN=localhost",
            "-addext",
            "subjectAltName=IP:127.0.0.1",
            "-addext",
            "basicConstraints=critical,CA:FALSE",
            "-keyout",
            str(key),
            "-out",
            str(cert),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
        timeout=20,
    )
    service.command.extend(["--tls-cert", str(cert), "--tls-key", str(key)])
    service.ssl_context = ssl.create_default_context(cafile=cert)
    old_token = service.token
    service.token = secrets.token_hex(32)
    service.token_file.write_text(service.token + "\n")
    service.start()
    service.request("/api/v1/projects", token=old_token, expected=401)
    assert service.request("/api/v1/projects")
    print("PASS verified TLS, remote binding policy, and token rotation", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--python", default=Path(sys.executable), type=Path)
    parser.add_argument("--verify-tls", action="store_true")
    args = parser.parse_args()
    if not os.environ.get("DATABASE_URL"):
        parser.error("DATABASE_URL must point to an empty, disposable PostgreSQL database")
    with tempfile.TemporaryDirectory(prefix="paracore-api-") as directory:
        service = Service(args.binary.absolute(), args.python.absolute(), Path(directory))
        status = Path(directory) / "pipeline.json"
        service.command.extend(["--pipeline-status-file", str(status)])
        try:
            service.start()
            verify_pipeline_status(service, status)
            run(service)
            if args.verify_tls:
                verify_tls_and_rotation(service, Path(directory))
        finally:
            service.stop()


if __name__ == "__main__":
    main()
