"""Optional CPU parity check using a tiny random model and no downloaded weights.

Run with uv run --locked --with transformers==5.5.4 python tests/e2e/verify_qwen35_parity.py
"""

import torch
import transformers
from local_ai_worker.adapters import LoRAConfig
from local_ai_worker.int4 import PackedWeight
from local_ai_worker.qwen import QwenConfig, QwenDecoder
from torch.nn import functional as F
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig


def models(nested: bool):
    # Three grouped linear layers followed by gated GQA. Deliberately vary the
    # key, value and rotary widths and cross an INT4 group boundary in o_proj.
    text = {
        "model_type": "qwen3_5_text",
        "vocab_size": 67,
        "eos_token_id": 2,
        "hidden_size": 24,
        "intermediate_size": 47,
        "max_position_embeddings": 128,
        "tie_word_embeddings": nested,
        "rms_norm_eps": 1e-6,
        "num_hidden_layers": 4,
        "layer_types": ["linear_attention"] * 3 + ["full_attention"],
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 4,
        "linear_num_key_heads": 2,
        "linear_value_head_dim": 6,
        "linear_num_value_heads": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 24,
        "attn_output_gate": True,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10000000.0,
            "partial_rotary_factor": 0.25,
            "mrope_section": [1, 1, 1],
            "mrope_interleaved": True,
        },
    }
    raw = (
        {
            "model_type": "qwen3_5",
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "tie_word_embeddings": True,
            "text_config": text,
        }
        if nested
        else text
    )
    config = QwenConfig.parse(raw)
    hf = Qwen3_5ForCausalLM(Qwen3_5TextConfig(**text, attn_implementation="eager"))
    hf.requires_grad_(False).eval()
    packed = {}
    shapes = config.shapes()
    for name, weight in hf.named_parameters():
        key = name.replace("model.", "model.language_model.", 1) if nested else name
        assert shapes[key] == tuple(weight.shape)
        weight.normal_(std=0.08)
        if name.endswith("linear_attn.norm.weight"):
            weight.add_(1)
        if name.endswith("A_log"):
            weight.sub_(2)
        if weight.ndim == 2:
            packed[key] = PackedWeight(weight)
            # Compute the reference reconstruction directly, independently of
            # both Paracore's INT4 unpacking and its tiled backward pass.
            for group in weight.split(64, dim=1):
                scale = group.abs().amax(1, keepdim=True) / 7
                group.copy_((group / scale).round() * scale)
        else:
            packed[key] = weight.clone()
    assert packed.keys() == shapes.keys()
    lora = LoRAConfig(rank=3, alpha=5)
    model = QwenDecoder(config, packed, lora)
    assert config.packed_bytes() == model.packed_bytes
    return model, hf, lora


def compare(actual, expected):
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
    return (actual.detach() - expected.detach()).abs().max().item()


def check(nested: bool):
    torch.manual_seed(544)
    model, hf, lora = models(nested)
    tokens = torch.randint(0, model.config.vocab_size, (2, 66))
    logit_error = 0.0
    with torch.no_grad():
        model.eval()
        # Zero-initialized deltas give the base model. Include a sequence
        # crossing the reference implementation's chunk boundary at 64.
        for length in (1, 7, 65):
            ids = tokens[:, :length]
            base = hf(ids, use_cache=False).logits
            logit_error = max(
                logit_error,
                compare(model(ids), base),
                compare(model(ids, last_only=True), base[:, -1:]),
            )
        for parameter in model.parameters():
            parameter.normal_(std=0.04)

    # Apply the same nonzero adapter to the reference as merged FP32 weights.
    # Differentiating through that merge independently checks both LoRA factors.
    factors = {k: v.detach().clone().requires_grad_() for k, v in model.named_parameters()}
    merged = {}
    for name, a in factors.items():
        if not name.endswith(".lora_a"):
            continue
        _, layer, *_, projection, _ = name.split(".")
        kind = "self_attn" if projection in ("q_proj", "v_proj") else "linear_attn"
        weight = f"model.layers.{layer}.{kind}.{projection}.weight"
        b = factors[name.removesuffix(".lora_a") + ".lora_b"]
        merged[weight] = hf.get_parameter(weight) + (b @ a) * (lora.alpha / lora.rank)
    assert len(merged) == 8 and len(factors) == 16
    ids = tokens[:, :-1]
    model.train()
    model.activation_checkpointing = nested
    actual = model(ids)
    expected = torch.func.functional_call(hf, merged, (ids,), {"use_cache": False}).logits
    logit_error = max(logit_error, compare(actual, expected))
    for logits in (actual, expected):
        F.cross_entropy(logits.transpose(1, 2), tokens[:, 1:]).backward()
    gradient_error = 0.0
    for name, parameter in model.named_parameters():
        reference = factors[name].grad
        assert reference is not None and reference.abs().max() > 0
        gradient_error = max(gradient_error, compare(parameter.grad, reference))
    print(
        f"PASS nested={nested}, checkpoint={model.activation_checkpointing}, "
        f"max logit error={logit_error:.3g}, max gradient error={gradient_error:.3g}"
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(f"Transformers {transformers.__version__}, PyTorch {torch.__version__}")
    check(nested=True)
    check(nested=False)
