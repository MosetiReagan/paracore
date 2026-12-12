"""Retest a preserved audit GGUF model without changing its original workspace."""

import argparse
import dataclasses
import json
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import gguf
import numpy as np
import torch
from local_ai_worker.model import load_model
from local_ai_worker.paths import sha256_file
from tokenizers import Tokenizer
from verify_cli import Cli
from verify_ml_remediation import post


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--llama-server", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    original = args.project / "exports/gguf/model.gguf"
    original_hash = sha256_file(original)
    weights = args.project / "runs/desktop/model/model.safetensors"
    weights_hash = sha256_file(weights)
    print(
        "PRESERVED_INPUT",
        json.dumps(
            {"original_gguf_sha256": original_hash, "original_weights_sha256": weights_hash},
            sort_keys=True,
        ),
        flush=True,
    )
    with tempfile.TemporaryDirectory(prefix="paracore-exact-original-gguf-") as directory:
        cli = Cli(args.binary.absolute(), Path(sys.executable), Path(directory))
        shutil.copytree(weights.parent, cli.workspace / "model")
        result = cli.run("export_model", {"model": "model", "output": "export", "format": "gguf"})
        model_file = cli.workspace / result["file"]
        before = {tensor.name: tensor.data.copy() for tensor in gguf.GGUFReader(original).tensors}
        after = {tensor.name: tensor.data.copy() for tensor in gguf.GGUFReader(model_file).tensors}
        assert before.keys() == after.keys()
        for name, tensor in before.items():
            np.testing.assert_array_equal(tensor, after[name])
        model = load_model(cli.workspace / "model").eval()
        assert model.config.d_model == 24 and model.config.n_heads == 4
        print(
            "PASS exact historical model tensor parity",
            json.dumps(
                {
                    "config": dataclasses.asdict(model.config),
                    "tensors_compared": len(before),
                    "export": result,
                },
                sort_keys=True,
            ),
            flush=True,
        )
        with socket.socket(socket.AF_INET) as reservation:
            reservation.bind(("127.0.0.1", 0))
            port = reservation.getsockname()[1]
        command = [
            sys.executable,
            "-m",
            "local_ai_worker.gguf_runtime",
            "--model",
            str(model_file),
            "--server",
            str(args.llama_server.absolute()),
            "--port",
            str(port),
        ]
        log_path = cli.workspace / "server.log"
        with log_path.open("wb") as output_log:
            server = subprocess.Popen(command, stdout=output_log, stderr=subprocess.STDOUT)
        try:
            url = f"http://127.0.0.1:{port}"
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline and server.poll() is None:
                try:
                    with urlopen(f"{url}/health", timeout=1) as response:
                        if json.load(response)["status"] == "ok":
                            break
                except (URLError, TimeoutError):
                    time.sleep(0.05)
            else:
                raise AssertionError(log_path.read_text())
            tokenizer = Tokenizer.from_file(str(cli.workspace / "model/tokenizer.json"))
            tokenizer.encode_special_tokens = True
            for prompt in ("Emma", "The", "I"):
                ids = tokenizer.encode(prompt, add_special_tokens=False).ids
                expected = []
                probabilities = []
                with torch.inference_mode():
                    for _ in range(3):
                        distribution = model(torch.tensor([ids]))[0, -1].log_softmax(-1)
                        token = int(distribution.argmax())
                        probabilities.append(distribution.numpy())
                        expected.append(token)
                        ids.append(token)
                        if token == tokenizer.token_to_id("<eos>"):
                            break
                response = post(
                    f"{url}/completion",
                    {
                        "prompt": tokenizer.encode(prompt, add_special_tokens=False).ids,
                        "n_predict": 3,
                        "n_probs": model.config.vocab_size,
                        "temperature": -1.0,
                        "cache_prompt": False,
                        "return_tokens": True,
                    },
                )
                assert response["tokens"] == expected
                steps = response["completion_probabilities"]
                assert len(steps) == len(probabilities)
                largest = 0
                for step, reference in zip(steps, probabilities, strict=True):
                    actual = np.array(
                        [
                            entry["logprob"]
                            for entry in sorted(step["top_logprobs"], key=lambda entry: entry["id"])
                        ]
                    )
                    np.testing.assert_allclose(actual, reference, atol=2e-4, rtol=0)
                    largest = max(largest, float(np.max(np.abs(actual - reference))))
                print(
                    "PASS exact audited model default CPU generation and probability parity",
                    json.dumps(
                        {"prompt": prompt, "tokens": expected, "maximum_logprob_error": largest},
                        sort_keys=True,
                    ),
                    flush=True,
                )
        finally:
            server.terminate()
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait(timeout=5)
            print("SERVER_TRANSCRIPT", log_path.read_text(), flush=True)
    assert sha256_file(original) == original_hash
    assert sha256_file(weights) == weights_hash
    print("PASS original audit inputs unchanged", flush=True)


if __name__ == "__main__":
    main()
