#!/usr/bin/env python3
"""Independent PyTorch Q4_K decoder with parity checks against gguf-py."""

from __future__ import annotations

import numpy as np
import torch
from gguf.quants import Q4_K


QK_K = 256
Q4_K_BLOCK_BYTES = 144


def dequantize_q4_k_torch(blocks: np.ndarray, device: str | torch.device = "cpu") -> torch.Tensor:
    """Decode raw GGML Q4_K blocks [n, 144] to float32 [n, 256].

    Input bytes use the canonical GGML layout:
      fp16 d, fp16 dmin, 12 packed scale/min bytes, 128 packed nibble bytes.
    """
    if not isinstance(blocks, np.ndarray) or blocks.dtype != np.uint8:
        raise TypeError("blocks must be a uint8 NumPy array")
    if blocks.ndim != 2 or blocks.shape[1] != Q4_K_BLOCK_BYTES:
        raise ValueError(f"Expected [n, 144] uint8 blocks, got {blocks.shape}")
    if blocks.shape[0] == 0:
        raise ValueError("At least one Q4_K block is required")

    raw = torch.from_numpy(np.array(blocks, dtype=np.uint8, order="C", copy=True)).to(device=device)
    n = raw.shape[0]

    d = raw[:, 0:2].contiguous().view(torch.float16).to(torch.float32)
    dmin = raw[:, 2:4].contiguous().view(torch.float16).to(torch.float32)

    packed_scales = raw[:, 4:16].reshape(n, 3, 4)
    s0, s1, s2 = packed_scales[:, 0], packed_scales[:, 1], packed_scales[:, 2]
    scales = torch.cat((s0 & 0x3F, (s2 & 0x0F) | ((s0 >> 2) & 0x30)), dim=1)
    mins = torch.cat((s1 & 0x3F, (s2 >> 4) | ((s1 >> 2) & 0x30)), dim=1)

    packed_qs = raw[:, 16:].reshape(n, 4, 32)
    low = packed_qs & 0x0F
    high = packed_qs >> 4
    qs = torch.stack((low, high), dim=2).reshape(n, 8, 32).to(torch.float32)

    scaled = (d * scales.to(torch.float32)).reshape(n, 8, 1)
    minimum = (dmin * mins.to(torch.float32)).reshape(n, 8, 1)
    return (scaled * qs - minimum).reshape(n, QK_K)


def run_tests() -> None:
    rng = np.random.default_rng(20261212)
    blocks = rng.integers(0, 256, size=(7, Q4_K_BLOCK_BYTES), dtype=np.uint8)
    # Keep the two fp16 block scales finite, positive and non-zero.
    blocks[:, 0:2] = np.frombuffer(np.float16(0.03125).tobytes(), dtype=np.uint8)
    blocks[:, 2:4] = np.frombuffer(np.float16(0.015625).tobytes(), dtype=np.uint8)

    reference = Q4_K.dequantize_blocks(blocks.copy())
    actual = dequantize_q4_k_torch(blocks).cpu().numpy()
    max_error = float(np.max(np.abs(reference - actual)))
    if not np.allclose(reference, actual, rtol=0.0, atol=1e-6):
        raise AssertionError(f"Q4_K parity failed; max_abs_error={max_error:.8g}")

    # Verify malformed input is rejected rather than silently misdecoded.
    try:
        dequantize_q4_k_torch(np.zeros((1, 143), dtype=np.uint8))
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid block size was not rejected")

    print(
        f"Q4_K decoder: PASS | blocks={len(blocks)} | values={actual.size} "
        f"| max_abs_error={max_error:.3g} | gguf-py parity"
    )


if __name__ == "__main__":
    run_tests()
