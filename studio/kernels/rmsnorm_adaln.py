"""Fused FP32 RMSNorm + AdaLN scale/shift for MiniMax-H3.

The kernel is deliberately opt-in at the transformer call site until parity and
GTX 1650 end-to-end timings have been checked.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

HIDDEN = 5376
NORM_EPS = 1e-5


@triton.jit
def _rmsnorm_adaln_kernel(
    X, WEIGHT, SCALE, SHIFT, Y,
    stride_x0: tl.constexpr, stride_x1: tl.constexpr,
    stride_s0: tl.constexpr, stride_s1: tl.constexpr,
    stride_b0: tl.constexpr, stride_b1: tl.constexpr,
    TOKENS: tl.constexpr, WIDTH: tl.constexpr,
    EPS: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    mask = col < WIDTH

    x = tl.load(X + row * stride_x0 + col * stride_x1, mask, other=0).to(tl.float32)
    w = tl.load(WEIGHT + col, mask, other=0).to(tl.float32)
    scale = tl.load(SCALE + row * stride_s0 + col * stride_s1, mask, other=0).to(tl.float32)
    shift = tl.load(SHIFT + row * stride_b0 + col * stride_b1, mask, other=0).to(tl.float32)

    mean_square = tl.sum(x * x, axis=0) / WIDTH
    inv_rms = tl.rsqrt(mean_square + EPS)
    normalized = (x * inv_rms) * w
    result = normalized * (1.0 + scale) + shift
    tl.store(Y + row * WIDTH + col, result, mask)


@torch.inference_mode()
def rmsnorm_adaln(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    *,
    eps: float = NORM_EPS,
) -> torch.Tensor:
    """Compute RMSNorm(x, weight) * (1 + scale) + shift in one CUDA kernel."""
    if not x.is_cuda or not weight.is_cuda or not scale.is_cuda or not shift.is_cuda:
        raise ValueError("Fused RMSNorm/AdaLN requires CUDA tensors")
    if x.dtype != torch.float32 or weight.dtype != torch.float32:
        raise TypeError("Fused RMSNorm/AdaLN currently supports FP32 only")
    if scale.dtype != torch.float32 or shift.dtype != torch.float32:
        raise TypeError("Fused RMSNorm/AdaLN modulation must be FP32")
    if x.ndim != 2 or x.shape[1] != HIDDEN:
        raise ValueError(f"x must have shape [tokens,{HIDDEN}]")
    if weight.shape != (HIDDEN,) or scale.shape != x.shape or shift.shape != x.shape:
        raise ValueError("RMSNorm weight or AdaLN scale/shift shape mismatch")
    if not (x.is_contiguous() and weight.is_contiguous()
            and scale.is_contiguous() and shift.is_contiguous()):
        raise ValueError("Fused RMSNorm/AdaLN inputs must be contiguous")
    if not eps > 0:
        raise ValueError("eps must be positive")

    tokens = x.shape[0]
    output = torch.empty_like(x)
    _rmsnorm_adaln_kernel[(tokens,)](
        x, weight, scale, shift, output,
        x.stride(0), x.stride(1),
        scale.stride(0), scale.stride(1),
        shift.stride(0), shift.stride(1),
        tokens, HIDDEN, eps, triton.next_power_of_2(HIDDEN),
        num_warps=8,
        enable_fp_fusion=False,
    )
    return output


__all__ = ["rmsnorm_adaln", "HIDDEN", "NORM_EPS"]
