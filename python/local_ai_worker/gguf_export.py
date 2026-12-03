"""Export the platform's GPT-2-compatible decoder as a float32 GGUF model."""

import json
import math
import struct
from pathlib import Path

import gguf
import numpy as np
import torch
from tokenizers import Tokenizer, pre_tokenizers
from torch import Tensor

from .gguf_runtime import write_runtime_manifest
from .model import Decoder

_SPECIAL_TOKENS = ("<pad>", "<bos>", "<eos>", "<unk>")
_MAX_TOKENIZER_BYTES = 128 << 20
_TOP_LEVEL = {
    "tokens.weight": "token_embd.weight",
    "positions.weight": "position_embd.weight",
    "norm.weight": "output_norm.weight",
    "norm.bias": "output_norm.bias",
    "lm_head.weight": "output.weight",
}
_BLOCK = {
    "attention_norm": "attn_norm",
    "qkv": "attn_qkv",
    "attention_output": "attn_output",
    "ffn_norm": "ffn_norm",
    "ffn_in": "ffn_up",
    "ffn_out": "ffn_down",
}


class _GGUFWriter(gguf.GGUFWriter):
    # GGUF permits empty arrays. Version 0.19.0's serializer rejects them,
    # while llama.cpp requires a STRING array of merges for any GPT-2 model.
    def _pack_val(
        self,
        val: object,
        vtype: gguf.GGUFValueType,
        add_vtype: bool,
        sub_type: gguf.GGUFValueType | None = None,
    ) -> bytes:
        if (
            vtype == gguf.GGUFValueType.ARRAY
            and sub_type == gguf.GGUFValueType.STRING
            and val == []
        ):
            array = struct.pack("<IQ", sub_type, 0)
            return struct.pack("<I", vtype) + array if add_vtype else array
        return super()._pack_val(val, vtype, add_vtype, sub_type)


def _tensor_map(model: Decoder) -> list[tuple[str, Tensor]]:
    parameter_names = dict(_TOP_LEVEL)
    for block in range(model.config.n_layers):
        for local_name, gguf_name in _BLOCK.items():
            for field in ("weight", "bias"):
                parameter_names[f"blocks.{block}.{local_name}.{field}"] = (
                    f"blk.{block}.{gguf_name}.{field}"
                )
    state = model.state_dict()
    if state.keys() != parameter_names.keys():
        raise ValueError(
            "GGUF export requires a plain decoder with any LoRA adapter already merged"
        )
    return [(dest, state[src]) for src, dest in parameter_names.items()]


def _tokenizer_metadata(writer: gguf.GGUFWriter, path: Path, vocab_size: int) -> None:
    with path.open("rb") as stream:
        payload = stream.read(_MAX_TOKENIZER_BYTES + 1)
    if len(payload) > _MAX_TOKENIZER_BYTES:
        raise ValueError("GGUF export tokenizer exceeds 128 MiB")
    try:
        # Canonicalize through Tokenizers, which also accepts older BPE merge syntax.
        tokenizer = Tokenizer.from_buffer(payload)
        tokenizer_json = json.loads(tokenizer.to_str())
    except Exception as error:
        raise ValueError("invalid tokenizer for GGUF export") from error

    pretok = tokenizer_json["pre_tokenizer"] or {}
    decoder = tokenizer_json["decoder"] or {}
    model = tokenizer_json["model"]
    if (
        model["type"] != "BPE"
        or model.get("unk_token") != "<unk>"
        or any(
            model.get(flag)
            for flag in (
                "dropout",
                "continuing_subword_prefix",
                "end_of_word_suffix",
                "byte_fallback",
                "fuse_unk",
                "ignore_merges",
            )
        )
        or pretok.get("type") != "ByteLevel"
        or pretok.get("add_prefix_space") is not False
        or pretok.get("use_regex") is not True
        or decoder.get("type") != "ByteLevel"
        or any(
            tokenizer_json[field] is not None
            for field in ("normalizer", "post_processor", "padding", "truncation")
        )
    ):
        raise ValueError(
            "GGUF export requires the platform's GPT-2 ByteLevel BPE tokenizer without transforms"
        )

    vocab = model["vocab"]
    if len(vocab) != vocab_size or set(vocab.values()) != set(range(vocab_size)):
        raise ValueError("GGUF tokenizer vocabulary must match the decoder's size and token IDs")
    byte_alphabet = set(pre_tokenizers.ByteLevel.alphabet())
    if not byte_alphabet.issubset(vocab):
        raise ValueError(
            "GGUF export requires the full byte alphabet; prepare the dataset with vocab_size >= 260"
        )
    if any(
        not token or not set(token).issubset(byte_alphabet)
        for token in vocab.keys() - set(_SPECIAL_TOKENS)
    ):
        raise ValueError("unsupported characters in GGUF ByteLevel vocabulary")

    specials = tokenizer_json["added_tokens"]
    if (
        len(specials) != len(_SPECIAL_TOKENS)
        or {entry["content"] for entry in specials} != set(_SPECIAL_TOKENS)
        or any(
            entry["id"] != vocab.get(entry["content"])
            or not entry["special"]
            or any(entry[flag] for flag in ("lstrip", "rstrip", "single_word"))
            for entry in specials
        )
    ):
        raise ValueError("GGUF export requires the platform's four special tokens")

    tokens = sorted(vocab, key=vocab.__getitem__)
    types = [gguf.TokenType.NORMAL] * len(tokens)
    pad, bos, eos, unk = (vocab[token] for token in _SPECIAL_TOKENS)
    for token_id in (pad, bos, eos):
        types[token_id] = gguf.TokenType.CONTROL
    types[unk] = gguf.TokenType.UNKNOWN
    merges = [" ".join(pair) for pair in model["merges"]]

    writer.add_tokenizer_model("gpt2")
    writer.add_tokenizer_pre("gpt-2")
    writer.add_token_list(tokens)
    writer.add_token_types(types)
    # llama.cpp requires the merges key even for a vocabulary of pure byte tokens.
    writer.add_key_value(
        gguf.Keys.Tokenizer.MERGES,
        merges,
        gguf.GGUFValueType.ARRAY,
        gguf.GGUFValueType.STRING,
    )
    writer.add_pad_token_id(pad)
    writer.add_bos_token_id(bos)
    writer.add_eos_token_id(eos)
    writer.add_unk_token_id(unk)
    writer.add_add_bos_token(False)
    writer.add_add_eos_token(False)
    writer.add_add_space_prefix(False)
    writer.add_bool("tokenizer.ggml.clean_spaces", False)


def write_gguf(model: Decoder, tokenizer_path: Path, output_file: Path) -> None:
    """Write an F32 GGUF file in the caller's private artifact staging directory."""
    writer = _GGUFWriter(output_file, arch="gpt2")
    config = model.config
    writer.add_name("Local AI Transformer")
    writer.add_uint32("local_ai.export.version", 1)
    writer.add_file_type(gguf.LlamaFileType.ALL_F32)
    writer.add_vocab_size(config.vocab_size)
    writer.add_context_length(config.block_size)
    writer.add_embedding_length(config.d_model)
    writer.add_head_count(config.n_heads)
    writer.add_head_count_kv(config.n_heads)
    writer.add_block_count(config.n_layers)
    writer.add_feed_forward_length(config.d_ff)

    epsilon = model.norm.eps
    if (
        not math.isfinite(epsilon)
        or epsilon <= 0
        or any(
            block.attention_norm.eps != epsilon or block.ffn_norm.eps != epsilon
            for block in model.blocks
        )
    ):
        raise ValueError("GGUF export requires a common positive layer-normalization epsilon")
    writer.add_layer_norm_eps(epsilon)
    _tokenizer_metadata(writer, tokenizer_path, config.vocab_size)

    parameters = _tensor_map(model)
    dtype = np.dtype(np.float32)
    for name, tensor in parameters:
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"GGUF export cannot serialize non-finite tensor: {name}")
        writer.add_tensor_info(name, tensor.shape, dtype, tensor.numel() * dtype.itemsize)
    try:
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_ti_data_to_file()
        for _, tensor in parameters:
            # Each tensor can be written and released before the next is materialized.
            writer.write_tensor_data(
                tensor.to(device="cpu", dtype=torch.float32).contiguous().numpy()
            )
    finally:
        writer.close()
    write_runtime_manifest(output_file, config.d_model, config.n_heads, config.block_size)
