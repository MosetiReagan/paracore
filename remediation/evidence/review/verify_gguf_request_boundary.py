"""Independently test the supported launcher with real HTTP requests and CPU generation.

Creates a harmless synthetic model through the supplied CLI. No implementation
functions are imported, and no original training artifacts are needed.
"""

import argparse
import hashlib
import http.client
import json
import socket
import subprocess
import tempfile
import time
from pathlib import Path


def request(port, method, headers=None, payload=None):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        connection.request(method, "/completion", payload, headers or {})
        response = connection.getresponse()
        data = response.read()
        return response.status, dict(response.getheaders()), data
    finally:
        connection.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--llama-server", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            {
                "binary_sha256": hashlib.sha256(args.binary.read_bytes()).hexdigest(),
                "llama_server_sha256": hashlib.sha256(args.llama_server.read_bytes()).hexdigest(),
                "python": str(args.python),
            }
        ),
        flush=True,
    )
    with tempfile.TemporaryDirectory(prefix="la-independent-origin-") as temporary:
        root = Path(temporary)
        (root / "source.txt").write_text(
            "".join(f"Independent public origin fixture record {index}.\n" for index in range(32))
        )

        def execute(operation, spec):
            result = subprocess.run(
                [
                    str(args.binary.resolve()),
                    "run",
                    operation,
                    "--workspace",
                    str(root),
                    "--python",
                    str(args.python.absolute()),
                    "--threads",
                    "1",
                    "--spec",
                    "-",
                ],
                input=json.dumps(spec),
                text=True,
                capture_output=True,
                timeout=60,
                check=False,
            )
            assert result.returncode == 0, result.stderr[-2000:]
            return json.loads(result.stdout)

        prepared = execute(
            "prepare_dataset",
            {"sources": ["source.txt"], "output": "dataset", "vocab_size": 280, "block_size": 16},
        )
        execute(
            "create_model",
            {
                "output": "model",
                "seed": 91,
                "config": {
                    "vocab_size": prepared["manifest"]["vocab_size"],
                    "block_size": 16,
                    "d_model": 24,
                    "n_heads": 4,
                    "n_layers": 1,
                    "d_ff": 48,
                },
            },
        )
        execute(
            "export_model",
            {"model": "model", "dataset": "dataset", "output": "export", "format": "gguf"},
        )
        with socket.socket() as reservation:
            reservation.bind(("127.0.0.1", 0))
            port = reservation.getsockname()[1]
        origin = f"http://127.0.0.1:{port}"
        logfile = root / "server.log"
        with logfile.open("wb") as output:
            server = subprocess.Popen(
                [
                    str(args.python.absolute()),
                    "-m",
                    "local_ai_worker.gguf_runtime",
                    "--model",
                    str(root / "export/model.gguf"),
                    "--server",
                    str(args.llama_server.resolve()),
                    "--port",
                    str(port),
                ],
                stdout=output,
                stderr=subprocess.STDOUT,
            )
        try:
            for _ in range(300):
                assert server.poll() is None, logfile.read_text()
                connection = http.client.HTTPConnection("127.0.0.1", port, timeout=1)
                try:
                    connection.request("GET", "/health")
                    response = connection.getresponse()
                    response.read()
                    if response.status == 200:
                        break
                except OSError:
                    pass
                finally:
                    connection.close()
                time.sleep(0.05)
            else:
                raise AssertionError(logfile.read_text())
            for untrusted in ("https://untrusted.example", "null"):
                status, headers, _ = request(
                    port,
                    "OPTIONS",
                    {
                        "Origin": untrusted,
                        "Access-Control-Request-Method": "POST",
                        "Access-Control-Request-Headers": "Content-Type",
                    },
                )
                assert status == 200
                assert not any(name.lower() == "access-control-allow-origin" for name in headers)
                print(
                    f"PASS untrusted preflight grants no origin permission: {untrusted}", flush=True
                )
            payload = json.dumps(
                {"prompt": [1, 7], "n_predict": 1, "temperature": -1, "return_tokens": True}
            )
            for headers in ({}, {"Origin": origin}):
                status, _, body = request(
                    port, "POST", {"Content-Type": "application/json"} | headers, payload
                )
                assert status == 200 and len(json.loads(body)["tokens"]) == 1
                print(
                    f"PASS trusted CPU generation: {headers or 'Origin-less local client'}",
                    flush=True,
                )
            for headers in (
                {"Origin": "https://untrusted.example"},
                {"Origin": "https://untrusted.example", "Content-Type": "text/plain"},
                {"Origin": "null"},
                {"Origin": "http://127.0.0.1:1"},
                {"Sec-Fetch-Site": "cross-site"},
                {"Sec-Fetch-Site": "same-site"},
                {"Host": "untrusted.example"},
                {"Host": f"127.0.0.1.untrusted.example:{port}"},
                {"Host": f"untrusted.example:{port}", "Origin": f"http://untrusted.example:{port}"},
            ):
                status, _, _ = request(
                    port, "POST", {"Content-Type": "application/json"} | headers, payload
                )
                assert status == 403, (headers, status)
                print("PASS actual HTTP403 before generation: " + json.dumps(headers), flush=True)
        finally:
            server.terminate()
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait(timeout=5)
    print("PASS independent GGUF request-origin and Host boundary", flush=True)


if __name__ == "__main__":
    main()
