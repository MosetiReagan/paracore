"""Preflight a Local AI GGUF artifact and launch its supported CPU server.

llama.cpp's graph builder asserts before its automatic flash-attention fallback
for unaligned GPT-2 Q rows. Keep that decision outside the process being launched.
"""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

from .config import fields, integer
from .paths import file_path, read_json, sha256_file

# This is a compatibility target, not a claim that arbitrary llama.cpp revisions
# have the same CLI or numerical behavior.
LLAMA_CPP_REVISION = "f727eab9afb29fbf6a8a0f1aed30c369a1949bbc"


def cpu_policy(d_model: int, n_heads: int, requested: str = "auto") -> dict:
    if type(d_model) is not int or type(n_heads) is not int or n_heads < 1 or d_model < 1:
        raise ValueError("invalid GGUF attention dimensions")
    if d_model % n_heads:
        raise ValueError("GGUF embedding length must be divisible by attention head count")
    if requested not in {"auto", "on", "off"}:
        raise ValueError("flash attention must be auto, on, or off")
    head_dimension = d_model // n_heads
    q_stride = head_dimension * 4  # F32 Q tensor in the GPT-2 graph, not GGUF file alignment.
    aligned = q_stride % 16 == 0
    if requested == "on" and not aligned:
        raise ValueError(
            f"flash attention on is unsupported for head dimension {head_dimension}: "
            f"FP32 Q row stride {q_stride} bytes is not aligned to 16 bytes in "
            f"llama.cpp {LLAMA_CPP_REVISION}; use auto or off (model dimensions are preserved)"
        )
    selected = "off" if requested == "auto" and not aligned else requested
    return {
        "flash_attention": selected,
        "head_dimension": head_dimension,
        "q_row_stride_bytes": q_stride,
        "reason": (
            "FP32 Q row stride is not aligned to 16 bytes; use unfused attention"
            if not aligned
            else "FP32 Q row stride is aligned to 16 bytes"
        ),
        "llama_cpp_revision": LLAMA_CPP_REVISION,
    }


def write_runtime_manifest(output_file: Path, d_model: int, n_heads: int, context: int) -> dict:
    from .paths import write_json

    policy = cpu_policy(d_model, n_heads)
    manifest = {
        "version": 1,
        "architecture": "gpt2",
        "d_model": d_model,
        "n_heads": n_heads,
        "context_length": context,
        "files": {output_file.name: sha256_file(output_file)},
        "cpu_policy": policy,
    }
    write_json(output_file.with_suffix(".runtime.json"), manifest)
    return policy


def server_command(
    model_file: Path,
    executable: str,
    *,
    host: str = "127.0.0.1",
    port: int = 8081,
    threads: int = 1,
    flash_attention: str = "auto",
) -> tuple[list[str], dict]:
    """Verify the artifact and resolve all safety settings before spawning llama.cpp."""
    import gguf

    if host not in {"127.0.0.1", "::1", "localhost"}:
        raise ValueError("the CPU GGUF launcher binds to loopback; use an authenticated TLS proxy")
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("port must be an integer between 1 and 65535")
    if type(threads) is not int or not 1 <= threads <= len(os.sched_getaffinity(0)):
        raise ValueError("threads must fit the process CPU affinity")
    model_file = file_path(model_file.parent, model_file.name)
    manifest = fields(
        read_json(file_path(model_file.parent, model_file.with_suffix(".runtime.json").name)),
        {"version", "architecture", "d_model", "n_heads", "context_length", "files", "cpu_policy"},
    )
    integer(manifest, "version", 1, 1)
    context = integer(manifest, "context_length", 1, 32768)
    width = integer(manifest, "d_model", 4, 32768)
    heads = integer(manifest, "n_heads", 1, 1024)
    if manifest.get("architecture") != "gpt2":
        raise ValueError("the CPU GGUF launcher supports Local AI GPT-2 exports")
    if manifest.get("files") != {model_file.name: sha256_file(model_file)}:
        raise ValueError("GGUF artifact integrity check failed")
    reader = gguf.GGUFReader(model_file)
    expected = {
        "general.architecture": "gpt2",
        "local_ai.export.version": 1,
        "gpt2.context_length": context,
        "gpt2.embedding_length": width,
        "gpt2.attention.head_count": heads,
    }
    for key, value in expected.items():
        field = reader.get_field(key)
        if field is None or field.contents() != value:
            raise ValueError(f"GGUF runtime manifest does not match metadata: {key}")
    if manifest.get("cpu_policy") != cpu_policy(width, heads):
        raise ValueError("GGUF runtime manifest has an invalid CPU policy")
    policy = cpu_policy(width, heads, flash_attention)
    if not (server := shutil.which(executable)):
        raise ValueError(
            "llama-server executable was not found; pass --server /path/to/llama-server"
        )
    command = [
        str(Path(server).resolve(strict=True)),
        "--model",
        str(model_file.absolute()),
        "--host",
        host,
        "--cors-origins",
        "localhost",
        "--port",
        str(port),
        "--ctx-size",
        str(context),
        "--threads",
        str(threads),
        "--parallel",
        "1",
        "--n-gpu-layers",
        "0",
        "--flash-attn",
        policy["flash_attention"],
        "--cache-type-k",
        "f32",
        "--cache-type-v",
        "f32",
        "--no-warmup",
    ]
    return command, policy


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--server", default="llama-server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--flash-attention", choices=("auto", "on", "off"), default="auto")
    args = parser.parse_args()
    try:
        command, policy = server_command(
            args.model,
            args.server,
            host=args.host,
            port=args.port,
            threads=args.threads,
            flash_attention=args.flash_attention,
        )
    except (ValueError, OSError, TypeError) as error:
        parser.error(str(error))
    print("Local AI CPU GGUF policy: " + json.dumps(policy, sort_keys=True), file=sys.stderr)
    # Replace the launcher: Rust/systemd/user termination reaches the actual
    # server PID, without an extra supervisor or shell interpolation boundary.
    os.execv(command[0], command)
    return 1  # execv only returns by raising an OSError.


if __name__ == "__main__":
    sys.exit(main())
