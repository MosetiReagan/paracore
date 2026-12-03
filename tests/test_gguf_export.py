"""Verify the GGUF tensor layout and, when installed, llama.cpp interoperability."""

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import gguf
import numpy as np
import pytest
import torch
from local_ai_worker.gguf_export import write_gguf
from local_ai_worker.gguf_runtime import cpu_policy, server_command
from local_ai_worker.model import Decoder, ModelConfig
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


def export_fixture(tmp_path, vocab_size=300, *, prefix_space=False, d_model=48):
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=prefix_space)
    tokenizer.decoder = decoders.ByteLevel()
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    tokenizer.train_from_iterator(
        [" hello there! 世界", "we'll see naïve café ☃", "one\n two  three"] * 4,
        trainer=trainers.BpeTrainer(
            vocab_size=vocab_size,
            limit_alphabet=min(len(alphabet), vocab_size - 4),
            initial_alphabet=alphabet[: vocab_size - 4],
            special_tokens=["<pad>", "<bos>", "<eos>", "<unk>"],
            show_progress=False,
        ),
    )
    tokenizer.encode_special_tokens = True
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer.save(str(tokenizer_path))
    torch.manual_seed(921)
    model = Decoder(
        ModelConfig(
            vocab_size=tokenizer.get_vocab_size(),
            block_size=32,
            d_model=d_model,
            n_heads=4,
            n_layers=2,
            d_ff=d_model * 2,
        )
    ).eval()
    # The server defers probabilities for pieces that start an incomplete
    # UTF-8 sequence. Keep standalone invalid bytes out of greedy selection.
    incomplete = [
        token_id
        for token_id in range(tokenizer.get_vocab_size())
        if not (piece := tokenizer.decode([token_id])) or "\ufffd" in piece
    ]
    with torch.no_grad():
        model.lm_head.weight[incomplete] = 0
    return model, tokenizer, tokenizer_path


@pytest.mark.parametrize("vocab_size", [260, 300])
def test_exports_vocab_and_f32_weights_in_gguf_layout(tmp_path, vocab_size):
    model, tokenizer, tokenizer_path = export_fixture(tmp_path, vocab_size)
    output = tmp_path / "model.gguf"
    write_gguf(model, tokenizer_path, output)
    reader = gguf.GGUFReader(output)
    assert reader.get_field("general.architecture").contents() == "gpt2"
    assert reader.get_field("gpt2.context_length").contents() == model.config.block_size
    assert reader.get_field("gpt2.attention.head_count").contents() == model.config.n_heads
    assert reader.get_field("gpt2.attention.layer_norm_epsilon").contents() == pytest.approx(
        model.norm.eps
    )
    token_strings = reader.get_field("tokenizer.ggml.tokens").contents()
    assert token_strings == sorted(tokenizer.get_vocab(), key=tokenizer.token_to_id)
    merges = reader.get_field("tokenizer.ggml.merges").contents()
    expected_merges = json.loads(tokenizer.to_str())["model"]["merges"]
    assert merges == [" ".join(pair) for pair in expected_merges]
    assert bool(merges) == (vocab_size > 260)
    for key, token in (
        (gguf.Keys.Tokenizer.PAD_ID, "<pad>"),
        (gguf.Keys.Tokenizer.BOS_ID, "<bos>"),
        (gguf.Keys.Tokenizer.EOS_ID, "<eos>"),
        (gguf.Keys.Tokenizer.UNK_ID, "<unk>"),
    ):
        assert reader.get_field(key).contents() == tokenizer.token_to_id(token)
    tensors = {tensor.name: tensor for tensor in reader.tensors}
    assert len(tensors) == len(model.state_dict())
    assert all(tensor.tensor_type is gguf.GGMLQuantizationType.F32 for tensor in tensors.values())
    for gguf_name, parameter in (
        ("token_embd.weight", model.tokens.weight),
        ("position_embd.weight", model.positions.weight),
        ("blk.1.attn_qkv.weight", model.blocks[1].qkv.weight),
        ("blk.1.ffn_down.weight", model.blocks[1].ffn_out.weight),
        ("output.weight", model.lm_head.weight),
    ):
        np.testing.assert_array_equal(tensors[gguf_name].data, parameter.detach().numpy())


def test_rejects_incompatible_tokenization_before_writing(tmp_path):
    model, _, tokenizer_path = export_fixture(tmp_path, vocab_size=250)
    output = tmp_path / "model.gguf"
    with pytest.raises(ValueError, match="full byte alphabet"):
        write_gguf(model, tokenizer_path, output)
    assert not output.exists()

    model, _, tokenizer_path = export_fixture(tmp_path, prefix_space=True)
    with pytest.raises(ValueError, match="ByteLevel BPE tokenizer"):
        write_gguf(model, tokenizer_path, output)
    assert not output.exists()


def post_json(url, payload):
    request = Request(
        url,
        json.dumps(payload).encode(),
        {"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=10) as response:
        return json.load(response)


@pytest.mark.parametrize("vocab_size", [260, 300])
def test_llama_server_tokenization_and_next_token_probabilities(tmp_path, vocab_size):
    if not (executable := os.getenv("LOCAL_AI_LLAMA_SERVER")):
        pytest.skip("set LOCAL_AI_LLAMA_SERVER to a llama-server binary")
    model, tokenizer, tokenizer_path = export_fixture(tmp_path, vocab_size)
    output = tmp_path / "model.gguf"
    write_gguf(model, tokenizer_path, output)

    with socket.socket(socket.AF_INET) as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    log_path = tmp_path / "llama-server.log"
    with log_path.open("wb") as output_log:
        server = subprocess.Popen(
            [
                str(Path(executable).resolve(strict=True)),
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--model",
                str(output),
                "--ctx-size",
                str(model.config.block_size),
                "--threads",
                "1",
                "--parallel",
                "1",
                "--n-gpu-layers",
                "0",
                "--cache-type-k",
                "f32",
                "--cache-type-v",
                "f32",
                "--no-warmup",
            ],
            stdout=output_log,
            stderr=subprocess.STDOUT,
        )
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
            pytest.fail(f"llama-server did not become healthy:\n{log_path.read_text()}")

        for prompt in (
            " hello there!",
            "we'll see naïve café ☃",
            " one\n two  three ",
            "<eos> 世界 ok",
        ):
            tokens = tokenizer.encode(prompt, add_special_tokens=False).ids
            assert (
                post_json(
                    f"{url}/tokenize",
                    {"content": prompt, "add_special": False, "parse_special": False},
                )["tokens"]
                == tokens
            )
            with torch.inference_mode():
                expected = model(torch.tensor([tokens]))[0, -1].log_softmax(dim=-1)
            completion = post_json(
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
            assert completion["tokens"] == [int(expected.argmax())]
            entries = completion["completion_probabilities"][0]["top_logprobs"]
            actual = [entry["logprob"] for entry in sorted(entries, key=lambda entry: entry["id"])]
            assert len(actual) == model.config.vocab_size
            np.testing.assert_allclose(actual, expected.numpy(), atol=2e-4, rtol=0)
    finally:
        server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait(timeout=5)


def test_cpu_runtime_preflights_original_head_dimension_and_artifact(tmp_path):
    model, _, tokenizer_path = export_fixture(tmp_path, d_model=24)
    output = tmp_path / "model.gguf"
    write_gguf(model, tokenizer_path, output)
    command, policy = server_command(output, sys.executable)
    assert policy["head_dimension"] == 6
    assert policy["q_row_stride_bytes"] == 24
    assert command[command.index("--flash-attn") + 1] == "off"
    assert command[command.index("--ctx-size") + 1] == "32"
    assert command[command.index("--cors-origins") + 1] == "localhost"
    assert model.config.d_model == 24 and model.config.n_heads == 4
    with pytest.raises(ValueError, match="head dimension 6.*stride 24"):
        server_command(output, sys.executable, flash_attention="on")
    with pytest.raises(ValueError, match="loopback"):
        server_command(output, sys.executable, host="0.0.0.0")
    with output.open("ab") as stream:
        stream.write(b"corrupt")
    with pytest.raises(ValueError, match="integrity"):
        server_command(output, sys.executable)


def test_cpu_runtime_rejects_stale_metadata_and_checks_alignment(tmp_path):
    assert cpu_policy(48, 4, "on")["flash_attention"] == "on"
    assert cpu_policy(48, 4)["flash_attention"] == "auto"
    assert cpu_policy(24, 4, "off")["flash_attention"] == "off"
    model, _, tokenizer_path = export_fixture(tmp_path)
    output = tmp_path / "model.gguf"
    write_gguf(model, tokenizer_path, output)
    sidecar = tmp_path / "model.runtime.json"
    manifest = json.loads(sidecar.read_text())
    manifest["context_length"] = 64
    sidecar.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="does not match metadata"):
        server_command(output, sys.executable)


@pytest.mark.parametrize(
    ("d_model", "flash_attention", "selected"),
    [
        (24, "auto", "off"),
        (24, "off", "off"),
        (48, "auto", "auto"),
        (48, "on", "on"),
        (48, "off", "off"),
    ],
)
def test_documented_cpu_launcher_generates_with_probability_parity(
    tmp_path, d_model, flash_attention, selected
):
    if not (executable := os.getenv("LOCAL_AI_LLAMA_SERVER")):
        pytest.skip("set LOCAL_AI_LLAMA_SERVER to a llama-server binary")
    torch.set_num_threads(1)
    model, tokenizer, tokenizer_path = export_fixture(tmp_path, d_model=d_model)
    output = tmp_path / "model.gguf"
    write_gguf(model, tokenizer_path, output)
    with socket.socket(socket.AF_INET) as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    log_path = tmp_path / "cpu-launcher.log"
    # Exercise the documented, installed entrypoint in another real process,
    # including its preflight, safe default and exec into the pinned runtime.
    command = [
        sys.executable,
        "-m",
        "local_ai_worker.gguf_runtime",
        "--model",
        str(output),
        "--server",
        executable,
        "--port",
        str(port),
    ]
    if flash_attention != "auto":
        command.extend(("--flash-attention", flash_attention))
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
            pytest.fail(f"CPU launcher did not become healthy:\n{log_path.read_text()}")
        assert f'"flash_attention": "{selected}"' in log_path.read_text()
        for prompt in (" hello there!", "naïve café ☃", "<eos> 世界 ok"):
            tokens = tokenizer.encode(prompt, add_special_tokens=False).ids
            assert (
                post_json(
                    f"{url}/tokenize",
                    {"content": prompt, "add_special": False, "parse_special": False},
                )["tokens"]
                == tokens
            )
            expected_steps = []
            expected_ids = []
            context = list(tokens)
            with torch.inference_mode():
                for _ in range(3):
                    expected = model(torch.tensor([context]))[0, -1].log_softmax(dim=-1)
                    expected_steps.append(expected)
                    expected_ids.append(int(expected.argmax()))
                    context.append(expected_ids[-1])
            result = post_json(
                f"{url}/completion",
                {
                    "prompt": tokens,
                    "n_predict": 3,
                    "n_probs": model.config.vocab_size,
                    "temperature": -1.0,
                    "cache_prompt": False,
                    "return_tokens": True,
                },
            )
            assert result["tokens"] == expected_ids
            steps = result["completion_probabilities"]
            assert len(steps) == len(expected_steps)
            for step, expected in zip(steps, expected_steps, strict=True):
                probabilities = [
                    entry["logprob"]
                    for entry in sorted(step["top_logprobs"], key=lambda entry: entry["id"])
                ]
                np.testing.assert_allclose(probabilities, expected.numpy(), atol=2e-4, rtol=0)
    finally:
        server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait(timeout=5)


def test_gguf_rejects_non_finite_weights_before_publishing(tmp_path):
    model, _, tokenizer_path = export_fixture(tmp_path)
    with torch.no_grad():
        model.lm_head.weight[0, 0] = torch.nan
    output = tmp_path / "model.gguf"
    with pytest.raises(ValueError, match="non-finite tensor"):
        write_gguf(model, tokenizer_path, output)
    assert not output.exists()
    assert not output.with_suffix(".runtime.json").exists()


def test_cpu_launcher_enforces_local_http_request_boundary(tmp_path):
    if not (executable := os.getenv("LOCAL_AI_LLAMA_SERVER")):
        pytest.skip("set LOCAL_AI_LLAMA_SERVER to a llama-server binary")
    torch.set_num_threads(1)
    model, tokenizer, tokenizer_path = export_fixture(tmp_path, d_model=24)
    output = tmp_path / "model.gguf"
    write_gguf(model, tokenizer_path, output)
    with socket.socket(socket.AF_INET) as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    log_path = tmp_path / "local-http-boundary.log"
    with log_path.open("wb") as log:
        server = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "local_ai_worker.gguf_runtime",
                "--model",
                str(output),
                "--server",
                executable,
                "--port",
                str(port),
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
        )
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
            pytest.fail(f"CPU launcher did not become healthy:\n{log_path.read_text()}")
        for origin in ("https://untrusted.example", "null"):
            request = Request(
                f"{url}/completion",
                headers={
                    "Origin": origin,
                    "Access-Control-Request-Method": "POST",
                    "Access-Control-Request-Headers": "Content-Type",
                },
                method="OPTIONS",
            )
            with urlopen(request, timeout=10) as response:
                # The pinned server answers preflight before its request-origin
                # middleware. Denial here means no permission-bearing header.
                assert response.status == 200
                assert response.headers.get("Access-Control-Allow-Origin") is None
        payload = json.dumps(
            {
                "prompt": tokenizer.encode(" hello", add_special_tokens=False).ids,
                "n_predict": 1,
                "temperature": -1,
                "cache_prompt": False,
                "return_tokens": True,
            }
        ).encode()
        for headers in ({}, {"Origin": url}):
            request = Request(
                f"{url}/completion",
                payload,
                {"Content-Type": "application/json"} | headers,
                method="POST",
            )
            with urlopen(request, timeout=10) as response:
                assert response.status == 200
                assert len(json.load(response)["tokens"]) == 1
        for headers in (
            {"Origin": "https://untrusted.example"},
            {"Origin": "https://untrusted.example", "Content-Type": "text/plain"},
            {"Origin": "null"},
            {"Origin": "http://127.0.0.1:1"},
            {"Sec-Fetch-Site": "cross-site"},
            {"Host": "untrusted.example"},
            {"Host": f"127.0.0.1.untrusted.example:{port}"},
        ):
            request = Request(
                f"{url}/completion",
                payload,
                {"Content-Type": "application/json"} | headers,
                method="POST",
            )
            with pytest.raises(HTTPError) as error:
                urlopen(request, timeout=10)
            assert error.value.code == 403, (headers, error.value.read())
    finally:
        server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait(timeout=5)
