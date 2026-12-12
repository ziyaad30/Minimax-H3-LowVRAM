#!/usr/bin/env python3
"""Fused Triton Q4_K matrix-vector/matrix multiplication prototype.

Dequantizes each 256-value Q4_K block inside the kernel and immediately
accumulates its dot product. No full floating-point weight matrix is created.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _q4k_linear_kernel(
    weights, activations, output,
    IN_FEATURES: tl.constexpr,
    BLOCKS_PER_ROW: tl.constexpr,
    TOKENS: tl.constexpr,
    OUT_FEATURES: tl.constexpr,
):
    row = tl.program_id(0)
    token = tl.program_id(1)
    k = tl.arange(0, 256)
    group = k // 32

    total = tl.full((256,), 0.0, tl.float32)
    for block in range(BLOCKS_PER_ROW):
        base = (row * BLOCKS_PER_ROW + block) * 144
        weights_fp16 = weights.to(tl.pointer_type(tl.float16))
        d = tl.load(weights_fp16 + base // 2).to(tl.float32)
        dmin = tl.load(weights_fp16 + base // 2 + 1).to(tl.float32)

        a = tl.load(weights + base + 8 + group).to(tl.int32)
        b = tl.load(weights + base + 4 + group).to(tl.int32)
        c = tl.load(weights + base + group).to(tl.int32)

        scale_low = b & 63
        min_low = a & 63
        scale_high = (a & 15) | ((c >> 2) & 48)
        min_high = (a >> 4) | ((b >> 2) & 48)
        scale = tl.where(group < 4, scale_low, scale_high).to(tl.float32)
        minimum = tl.where(group < 4, min_low, min_high).to(tl.float32)

        packed_offset = 16 + (k // 64) * 32 + (k % 32)
        packed = tl.load(weights + base + packed_offset).to(tl.int32)
        quant = tl.where((group & 1) == 0, packed & 15, packed >> 4).to(tl.float32)

        x = tl.load(activations + token * IN_FEATURES + block * 256 + k)
        values = (d * scale * quant - dmin * minimum) * x
        total += values
    result = tl.sum(total, 0)
    tl.store(output + token * OUT_FEATURES + row, result)


def q4k_linear(weights: torch.Tensor, activations: torch.Tensor) -> torch.Tensor:
    """Run fused Q4_K linear: weights [out, in] uint8 bytes, x [tokens, in]."""
    if not weights.is_cuda or not activations.is_cuda:
        raise ValueError("The Triton Q4_K kernel requires CUDA tensors")
    if weights.dtype != torch.uint8 or weights.ndim != 2:
        raise TypeError("weights must be a 2D uint8 tensor of packed Q4_K bytes")
    if activations.dtype != torch.float32 or activations.ndim != 2:
        raise TypeError("activations must be a 2D float32 tensor")
    out_features, packed_width = weights.shape
    tokens, in_features = activations.shape
    if in_features % 256 or packed_width != (in_features // 256) * 144:
        raise ValueError("Packed weight width does not match Q4_K input width")
    if tokens < 1 or out_features < 1:
        raise ValueError("Empty matrix dimensions are not supported")

    output = torch.empty((tokens, out_features), device=activations.device, dtype=torch.float32)
    _q4k_linear_kernel[(out_features, tokens)](
        weights, activations, output,
        in_features, in_features // 256, tokens, out_features,
        num_warps=8,
    )
    return output


__all__ = ["q4k_linear"]
