"""Dense numerical oracles and storage checks for frozen INT4 kernels."""

import pytest
import torch
from local_ai_worker import int4
from safetensors import safe_open
from safetensors.torch import save_file
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def _reference(source):
    # An independent, unpacked per-group calculation with no padded columns.
    result = []
    for group in source.detach().float().split(64, dim=1):
        scale = group.abs().amax(dim=1, keepdim=True) / 7
        scale[scale == 0] = 1
        result.append((group / scale).round().clamp(-7, 7) * scale)
    return torch.cat(result, dim=1)


@pytest.mark.parametrize("columns", [1, 63, 64, 65, 130, 2560])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_tiled_linear_and_tied_embedding(monkeypatch, columns, dtype):
    monkeypatch.setattr(int4, "_TILE_ELEMENTS", 256)
    generator = torch.Generator().manual_seed(1)
    source = torch.randn(columns, 11, generator=generator).t().to(dtype)
    source[0].zero_()
    source.requires_grad_()
    original = source.detach().clone()
    packed = int4.PackedWeight(source)
    assert torch.equal(source, original)
    assert not list(packed.parameters()) and not packed.state_dict()
    assert packed.nbytes == int4.packed_bytes(11, columns)
    assert packed.nbytes == 11 * ((columns + 1) // 2 + 4 * ((columns + 63) // 64))

    dense = _reference(source)
    ids = torch.tensor([[10, 2, 7], [2, 0, 9]], dtype=torch.int32)
    assert torch.equal(packed.embedding(ids), dense[ids])
    inputs = torch.randn((2, columns, 3), generator=generator).transpose(1, 2).requires_grad_()
    reference = inputs.detach().clone().requires_grad_()
    outputs = packed.linear(inputs)
    expected = F.linear(reference, dense)
    torch.testing.assert_close(outputs, expected, rtol=1e-4, atol=4e-5)
    grad = torch.randn((2, 11, 3), generator=generator).transpose(1, 2)
    outputs.backward(grad)
    expected.backward(grad)
    torch.testing.assert_close(inputs.grad, reference.grad)
    assert source.grad is None


def test_mapped_safetensors_are_read_only_and_detached(tmp_path):
    path = tmp_path / "model.safetensors"
    original = torch.randn(10, 128)
    save_file({"layer": original}, path)
    with safe_open(path, framework="pt", device="cpu") as source:
        matrix = source.get_tensor("layer")
        packed = int4.PackedWeight(matrix)
        assert torch.equal(matrix, original)
    del matrix
    path.unlink()
    assert torch.equal(packed.embedding(torch.arange(10)), _reference(original))


def test_saved_tensors_only_reference_packed_buffers():
    packed = int4.PackedWeight(torch.randn(99, 128))
    inputs = torch.randn(2, 128, requires_grad=True)
    saved = []

    def track(tensor):
        saved.append(tensor.data_ptr())
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(track, lambda tensor: tensor):
        packed.linear(inputs).sum().backward()
    assert saved == [tensor.data_ptr() for tensor in packed.buffers()]


def test_checkpointing_preserves_gradients_and_does_not_retain_base():
    source = torch.randn(127, 65)
    dense = _reference(source)
    packed = int4.PackedWeight(source)
    source.fill_(float("nan"))
    inputs = torch.randn(3, 65, requires_grad=True)
    actual = checkpoint(packed.linear, inputs, use_reentrant=False)
    assert torch.equal(actual, F.linear(inputs, dense))
    actual.sum().backward()
    torch.testing.assert_close(inputs.grad, dense.sum(dim=0).expand_as(inputs))


def test_zeroes_empty_batches_and_vectors():
    packed = int4.PackedWeight(torch.zeros(3, 17))
    assert torch.equal(packed.linear(torch.ones(17)), torch.zeros(3))
    assert torch.equal(packed.embedding(torch.tensor(1)), torch.zeros(17))
    assert packed.embedding(torch.empty((1, 0), dtype=torch.long)).shape == (1, 0, 17)
    inputs = torch.empty(0, 17, requires_grad=True)
    actual = packed.linear(inputs)
    assert actual.shape == (0, 3)
    actual.sum().backward()
    assert inputs.grad.shape == inputs.shape


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_reject_nonfinite_tail(monkeypatch, bad):
    monkeypatch.setattr(int4, "_TILE_ELEMENTS", 128)
    source = torch.ones(7, 65)
    source[-1, -1] = bad
    with pytest.raises(ValueError, match="non-finite"):
        int4.PackedWeight(source)


def test_reject_invalid_shapes_and_types():
    for bad in (torch.empty(0, 2), torch.ones(2), torch.ones(2, 4, dtype=torch.int8)):
        with pytest.raises(ValueError):
            int4.PackedWeight(bad)
    with pytest.raises(ValueError):
        int4.packed_bytes(2, 0)
    packed = int4.PackedWeight(torch.ones(5, 4))
    with pytest.raises(ValueError, match="input dimension"):
        packed.linear(torch.ones(1, 5))
    with pytest.raises(ValueError, match="float32"):
        packed.linear(torch.ones(1, 4, dtype=torch.int32))
    with pytest.raises(ValueError, match="indices"):
        packed.embedding(torch.ones(2))
    for value in (-1, 5):
        with pytest.raises(IndexError):
            packed.embedding(torch.tensor([value]))


def test_empty_ddp_rank_skips_unpacking(monkeypatch):
    weight = int4.PackedWeight(torch.randn(77, 99))
    monkeypatch.setattr(int4, "_unpack", lambda *_: pytest.fail("empty rank unpacked a tile"))
    x = torch.empty(0, 3, 99, requires_grad=True)
    output = weight.linear(x)
    assert output.shape == (0, 3, 77)
    output.sum().backward()
    assert x.grad.shape == x.shape
