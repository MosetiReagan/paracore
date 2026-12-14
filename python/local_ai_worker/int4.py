"""Frozen CPU weights with two offset-binary INT4 values per byte.

Each group of up to 64 consecutive values in a row has a float32 scale.
Linear operations unpack bounded tiles into float32 for both passes. Only
packed buffers are saved for backward, even with activation checkpointing.
"""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

GROUP_SIZE = 64
_TILE_ELEMENTS = 1 << 20


def _groups(columns: int) -> int:
    return (columns + GROUP_SIZE - 1) // GROUP_SIZE


def packed_bytes(rows: int, columns: int) -> int:
    """Exact storage for a matrix, including scales and any final half-byte."""
    if rows < 1 or columns < 1:
        raise ValueError("matrix dimensions must be positive")
    return rows * ((columns + 1) // 2 + 4 * _groups(columns))


def _tile_rows(columns: int) -> int:
    return max(1, _TILE_ELEMENTS // (_groups(columns) * GROUP_SIZE))


@torch.no_grad()
def _pack(weight: Tensor) -> tuple[Tensor, Tensor]:
    rows, columns = weight.shape
    packed = torch.empty((rows, (columns + 1) // 2), dtype=torch.uint8)
    scales = torch.empty((rows, _groups(columns)), dtype=torch.float32)
    # Copy a tile even for FP32 to avoid mutating a Safetensors memory map.
    tile_rows = _tile_rows(columns)
    for start in range(0, rows, tile_rows):
        section = slice(start, start + tile_rows)
        block, codes, scale = weight[section], packed[section], scales[section]
        values = block.to(dtype=torch.float32, copy=True, memory_format=torch.contiguous_format)
        if columns % GROUP_SIZE:
            values = F.pad(values, (0, GROUP_SIZE - columns % GROUP_SIZE))
        groups = values.view(len(block), -1, GROUP_SIZE)
        torch.amax(groups.abs(), dim=2, out=scale)
        if not torch.isfinite(scale).all():
            raise ValueError("non-finite weight in INT4 matrix")
        scale.div_(7).masked_fill_(scale == 0, 1.0)
        groups.div_(scale.unsqueeze(-1)).round_().clamp_(-7, 7).add_(8)
        nibbles = values[:, : codes.size(1) * 2].to(torch.uint8)
        torch.bitwise_or(nibbles[:, ::2], nibbles[:, 1::2] << 4, out=codes)
    return packed, scales


def _unpack(codes: Tensor, scales: Tensor, columns: int) -> Tensor:
    padded = scales.size(1) * GROUP_SIZE
    values = torch.empty((len(codes), padded), dtype=torch.float32)
    width = codes.size(1) * 2
    torch.bitwise_and(codes, 15, out=values[:, :width:2])
    torch.bitwise_right_shift(codes, 4, out=values[:, 1:width:2])
    if padded != width:
        values[:, width:] = 8
    values.sub_(8).view(len(codes), -1, GROUP_SIZE).mul_(scales.unsqueeze(-1))
    return values[:, :columns]


class _PackedLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs: Tensor, packed: Tensor, scales: Tensor) -> Tensor:
        ctx.save_for_backward(packed, scales)
        ctx.columns = inputs.size(-1)
        flat = inputs.reshape(-1, ctx.columns)
        result = inputs.new_empty((len(flat), len(packed)))
        if not len(flat):
            return result.view(*inputs.shape[:-1], len(packed))
        rows = _tile_rows(ctx.columns)
        for start in range(0, len(packed), rows):
            section = slice(start, start + rows)
            tile = _unpack(packed[section], scales[section], ctx.columns)
            torch.mm(flat, tile.t(), out=result[:, section])
        return result.view(*inputs.shape[:-1], len(packed))

    @staticmethod
    def backward(ctx, grad_output: Tensor) -> tuple[Tensor, None, None]:
        packed, scales = ctx.saved_tensors
        flat = grad_output.reshape(-1, len(packed))
        gradient = flat.new_zeros((len(flat), ctx.columns))
        if not len(flat):
            return gradient.view(*grad_output.shape[:-1], ctx.columns), None, None
        rows = _tile_rows(ctx.columns)
        for start in range(0, len(packed), rows):
            section = slice(start, start + rows)
            tile = _unpack(packed[section], scales[section], ctx.columns)
            gradient.addmm_(flat[:, section], tile)
        return gradient.view(*grad_output.shape[:-1], ctx.columns), None, None


class PackedWeight(nn.Module):
    """A frozen [output, input] matrix reconstructed from the base on resume."""

    def __init__(self, weight: Tensor) -> None:
        super().__init__()
        if weight.device.type != "cpu" or weight.dtype not in (
            torch.float16,
            torch.bfloat16,
            torch.float32,
        ):
            raise ValueError("INT4 weights must be CPU float16, bfloat16 or float32")
        if weight.ndim != 2 or not weight.numel():
            raise ValueError("INT4 weights must be nonempty matrices")
        self.out_features, self.in_features = weight.shape
        packed, scales = _pack(weight)
        self.register_buffer("_packed", packed, persistent=False)
        self.register_buffer("_scales", scales, persistent=False)

    @property
    def nbytes(self) -> int:
        return self._packed.nbytes + self._scales.nbytes

    def linear(self, inputs: Tensor) -> Tensor:
        if inputs.device.type != "cpu" or inputs.dtype != torch.float32:
            raise ValueError("INT4 linear inputs must be float32 CPU tensors")
        if inputs.ndim < 1 or inputs.size(-1) != self.in_features:
            raise ValueError("linear input dimension does not match the INT4 weight")
        return _PackedLinear.apply(inputs, self._packed, self._scales)

    def embedding(self, indices: Tensor) -> Tensor:
        if indices.device.type != "cpu" or indices.dtype not in (torch.int32, torch.int64):
            raise ValueError("embedding indices must be CPU int32 or int64")
        flat = indices.reshape(-1)
        result = torch.empty((len(flat), self.in_features), dtype=torch.float32)
        rows = _tile_rows(self.in_features)
        for start in range(0, len(flat), rows):
            selected = flat[start : start + rows]
            result[start : start + rows] = _unpack(
                self._packed.index_select(0, selected),
                self._scales.index_select(0, selected),
                self.in_features,
            )
        return result.view(*indices.shape, self.in_features)
