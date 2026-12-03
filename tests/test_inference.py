"""Native prompt tokenization agrees with dataset and exported-model semantics."""

import hashlib
import json

import pytest
import torch
from local_ai_worker.model import save_model
from local_ai_worker.operations import infer
from local_ai_worker.paths import atomic_directory
from test_gguf_export import export_fixture
from tokenizers import Tokenizer


def test_reserved_token_text_is_content_and_matches_independent_generation(tmp_path):
    torch.set_num_threads(1)
    model, _, tokenizer_path = export_fixture(tmp_path, d_model=24)
    with atomic_directory(tmp_path / "model") as stage:
        save_model(model, stage, tokenizer=tokenizer_path)
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    bos, pad = tokenizer.token_to_id("<bos>"), tokenizer.token_to_id("<pad>")

    def greedy(ids):
        with torch.inference_mode():
            scores = model(torch.tensor([[bos, *ids][-model.config.block_size :]]))[0, -1]
            scores[[bos, pad]] = -torch.inf
            return int(scores.argmax())

    # Choose a deterministic prompt where treating a literal reserved-token
    # string as an injected control token changes the model's next token. The
    # old inference implementation therefore fails this regression assertion.
    control = Tokenizer.from_file(str(tokenizer_path))
    tokenizer.encode_special_tokens = True
    for prompt in ("<bos>", "hello <eos>", "literal <pad> world", "<unk> 世界"):
        literal_ids = tokenizer.encode(prompt, add_special_tokens=False).ids
        control_ids = control.encode(prompt, add_special_tokens=False).ids
        if literal_ids != control_ids and greedy(literal_ids) != greedy(control_ids):
            break
    else:
        pytest.fail("fixture did not distinguish literal and control-token semantics")
    expected = greedy(literal_ids)
    result = infer(
        tmp_path, {"model": "model", "prompt": prompt, "max_new_tokens": 1}, lambda _: None
    )
    assert result["token_ids"] == [expected]
    assert expected != greedy(control_ids)


@pytest.mark.parametrize("option", ["truncation", "padding"])
def test_inference_refuses_embedded_token_loss_or_artificial_padding(tmp_path, option):
    model, tokenizer, tokenizer_path = export_fixture(tmp_path, d_model=24)
    with atomic_directory(tmp_path / "model") as stage:
        save_model(model, stage, tokenizer=tokenizer_path)
    if option == "truncation":
        tokenizer.enable_truncation(max_length=3)
    else:
        tokenizer.enable_padding(length=32)
    target = tmp_path / "model/tokenizer.json"
    tokenizer.save(str(target))
    metadata_path = tmp_path / "model/artifact.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["files"]["tokenizer.json"] = hashlib.sha256(target.read_bytes()).hexdigest()
    metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="embedded truncation or padding"):
        infer(
            tmp_path,
            {"model": "model", "prompt": "hello there", "max_new_tokens": 1},
            lambda _: None,
        )
