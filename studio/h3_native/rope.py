"""Minimal split-half RoPE primitives adapted from Lemonade Community thenoise (Apache-2.0)."""
from __future__ import annotations
import torch
def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = torch.chunk(x, 2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)
def apply_rope_split_half(xq: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    if cos.shape != sin.shape: raise ValueError("RoPE needs cos and sin of one shape")
    half = cos.shape[-1]
    if not half or 2 * half > xq.shape[-1]:
        raise ValueError(f"a rotation of {2 * half} channels does not fit a head of {xq.shape[-1]}")
    cos, sin = (torch.cat((band, band), dim=-1) for band in (cos, sin))
    rotated, rest = xq[..., :2 * half], xq[..., 2 * half:]
    rotated = rotated * cos + _rotate_half(rotated) * sin
    if rest.shape[-1]: rotated = torch.cat((rotated, rest), dim=-1)
    return rotated.to(xq.dtype)
def split_half_rope_axes(scale: torch.Tensor, angle_scale: float = 1.0):
    def build(pos: torch.Tensor):
        angles = (angle_scale * pos[:, :, None] * scale.to(pos)).flatten(1)
        return angles.cos()[None, None], angles.sin()[None, None]
    return build
