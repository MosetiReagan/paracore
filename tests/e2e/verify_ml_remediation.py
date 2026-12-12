"""Exercise audited GGUF and comparative-evaluation failures through the real CLI."""

import argparse
import json
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

import numpy as np
import torch
from local_ai_worker.model import load_model, save_model
from local_ai_worker.paths import atomic_directory, sha256_file
from tokenizers import Tokenizer
from verify_cli import Cli


def post(url, payload):
    request = Request(
        url, json.dumps(payload).encode(), {"Content-Type": "application/json"}, method="POST"
    )
    with urlopen(request, timeout=10) as response:
        return json.load(response)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--llama-server", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(
        "ENVIRONMENT",
        json.dumps(
            {
                "binary": str(args.binary.absolute()),
                "binary_sha256": sha256_file(args.binary),
                "python": sys.executable,
                "torch": str(torch.__version__),
                "llama_server_sha256": sha256_file(args.llama_server),
                "worker_source": {
                    name: sha256_file(
                        Path(__file__).resolve().parents[2] / "python/local_ai_worker" / name
                    )
                    for name in ("operations.py", "gguf_export.py", "gguf_runtime.py")
                },
            },
            sort_keys=True,
        ),
        flush=True,
    )
    with tempfile.TemporaryDirectory(prefix="paracore-ml-remediation-") as directory:
        cli = Cli(args.binary.absolute(), Path(sys.executable), Path(directory))
        (cli.workspace / "source.txt").write_text(
            "\n".join(
                f"domain corpus record {i:03d} with unique token sequence {i + 52}"
                for i in range(96)
            )
        )
        prepared = cli.run(
            "prepare_dataset",
            {
                "sources": ["source.txt"],
                "output": "packed",
                "block_size": 32,
                "vocab_size": 300,
                "validation_fraction": 0.2,
            },
        )
        initial = cli.run(
            "create_model",
            {
                "output": "base",
                "seed": 55,
                "config": {
                    "vocab_size": prepared["manifest"]["vocab_size"],
                    "block_size": 32,
                    "d_model": 24,
                    "n_heads": 4,
                    "n_layers": 2,
                    "d_ff": 48,
                },
            },
        )["model"]
        common = {"dataset": "packed", "baseline": initial, "max_batches": 2}
        same = cli.run("evaluate", common | {"model": initial, "max_loss_increase": 0})
        assert same["comparison"]["passed"] is True
        assert same["comparison"]["loss_delta"] == 0
        print("PASS original comparative request", json.dumps(same, sort_keys=True), flush=True)
        for mode in ("full", "continued"):
            trained = cli.run(
                "train",
                {
                    "model": initial,
                    "dataset": "packed",
                    "output": mode,
                    "mode": mode,
                    "steps": 2,
                    "seed": 42,
                },
            )
            measured = cli.run("evaluate", common | {"model": trained["model"]})
            print("MEASURED", mode, json.dumps(measured, sort_keys=True), flush=True)
            if mode == "full":
                trained_path = trained["model"]
        for kind in ("safetensors", "int8"):
            exported = cli.run(
                "export_model", {"model": trained_path, "output": f"exports/{kind}", "format": kind}
            )
            reloaded = cli.run("evaluate", common | {"model": exported["artifact"]})
            print("MEASURED", kind, json.dumps(reloaded, sort_keys=True), flush=True)
        bad_model = load_model(cli.workspace / trained_path)
        with torch.no_grad():
            bad_model.lm_head.weight.mul_(100)
        with atomic_directory(cli.workspace / "regressed") as stage:
            save_model(bad_model, stage, tokenizer=cli.workspace / "packed/tokenizer.json")
        failed = cli.run("evaluate", common | {"model": "regressed", "max_loss_increase": 0})
        assert failed["comparison"]["passed"] is False
        assert failed["comparison"]["loss_delta"] > 0.5
        print(
            "PASS measured regression rejects quality gate",
            json.dumps(failed, sort_keys=True),
            flush=True,
        )
        exported = cli.run(
            "export_model", {"model": trained_path, "output": "exports/gguf", "format": "gguf"}
        )
        assert exported["cpu_runtime"]["head_dimension"] == 6
        assert exported["cpu_runtime"]["flash_attention"] == "off"
        print("PASS original shape export", json.dumps(exported, sort_keys=True), flush=True)
        with socket.socket(socket.AF_INET) as reservation:
            reservation.bind(("127.0.0.1", 0))
            port = reservation.getsockname()[1]
        command = [
            sys.executable,
            "-m",
            "local_ai_worker.gguf_runtime",
            "--model",
            str(cli.workspace / exported["file"]),
            "--server",
            str(args.llama_server.absolute()),
            "--port",
            str(port),
        ]
        url = f"http://127.0.0.1:{port}"
        log_path = cli.workspace / "llama-server.log"
        with log_path.open("wb") as output_log:
            server = subprocess.Popen(command, stdout=output_log, stderr=subprocess.STDOUT)
        try:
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
            model = load_model(cli.workspace / trained_path).eval()
            tokenizer = Tokenizer.from_file(str(cli.workspace / "packed/tokenizer.json"))
            # The server omits log probabilities for a completion consisting
            # only of an end token or an unfinished UTF-8 byte. Select three
            # deterministic corpus prefixes whose greedy next piece is visible;
            # this changes no weights or numerical expectations.
            prompts = []
            for text in (
                "domain corpus record 052 with unique token sequence 104",
                "record 001",
                "unique token",
            ):
                for length in range(1, len(text) + 1):
                    prompt = text[:length]
                    tokens = tokenizer.encode(prompt, add_special_tokens=False).ids
                    if len(tokens) >= model.config.block_size:
                        continue
                    with torch.inference_mode():
                        expected = model(torch.tensor([tokens]))[0, -1].log_softmax(-1)
                    selected = int(expected.argmax())
                    piece = tokenizer.decode([selected])
                    if selected >= 4 and piece and "\ufffd" not in piece:
                        prompts.append((prompt, tokens, expected))
                    if len(prompts) == 3:
                        break
                if len(prompts) == 3:
                    break
            assert len(prompts) == 3, "no printable greedy pieces for probability inspection"
            for prompt, tokens, expected in prompts:
                generated = post(
                    f"{url}/completion",
                    {
                        "prompt": tokens,
                        "n_predict": 1,
                        "n_probs": model.config.vocab_size,
                        "temperature": -1.0,
                        "cache_prompt": False,
                        "return_tokens": True,
                    },
                )
                assert generated["tokens"] == [int(expected.argmax())]
                entries = generated["completion_probabilities"][0]["top_logprobs"]
                actual = [item["logprob"] for item in sorted(entries, key=lambda item: item["id"])]
                np.testing.assert_allclose(actual, expected.numpy(), atol=2e-4, rtol=0)
                print(
                    "PASS trained width24/head4 default CPU generation and numerical parity",
                    json.dumps(
                        {
                            "prompt": prompt,
                            "token_ids": generated["tokens"],
                            "max_logprob_error": float(
                                np.max(np.abs(np.array(actual) - expected.numpy()))
                            ),
                        },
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
            print("CPU server transcript", log_path.read_text(), flush=True)


if __name__ == "__main__":
    main()
