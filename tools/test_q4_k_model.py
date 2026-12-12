#!/usr/bin/env python3
"""Validate Q4_K decoding against real MiniMax-H3 GGUF tensor payloads.

Reads only small samples from four block-0 matrices; it does not dequantize or
write complete model tensors to disk.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from gguf import GGUFReader, GGMLQuantizationType
from gguf.quants import Q4_K

from test_q4_k import Q4_K_BLOCK_BYTES, dequantize_q4_k_torch


MODEL_PATH = Path(
    r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models"
    r"\minimax_h3_fl2va_pruned-Q4_K.gguf"
)
SAMPLE_BLOCKS = 8
TARGETS = (
    "blocks.0.attn.qkv_proj.weight",
    "blocks.0.attn.out_proj.weight",
    "blocks.0.mlp.fc1.weight",
    "blocks.0.mlp.fc2.weight",
)


def sample_tensor(reader: GGUFReader, name: str) -> tuple[int, float]:
    tensor = next((item for item in reader.tensors if item.name == name), None)
    if tensor is None:
        raise KeyError(f"Missing tensor: {name}")
    if tensor.tensor_type != GGMLQuantizationType.Q4_K:
        raise TypeError(f"{name}: expected Q4_K, got {tensor.tensor_type}")

    raw = np.asarray(tensor.data).reshape(-1, Q4_K_BLOCK_BYTES)
    if raw.shape[0] * 256 != tensor.n_elements:
        raise ValueError(f"{name}: payload/block count does not match tensor elements")

    count = min(SAMPLE_BLOCKS, raw.shape[0])
    indices = np.unique(np.concatenate((
        np.arange(count),
        np.arange(max(0, raw.shape[0] - count), raw.shape[0]),
    )))
    sample = np.ascontiguousarray(raw[indices], dtype=np.uint8)

    expected = Q4_K.dequantize_blocks(sample.copy())
    actual = dequantize_q4_k_torch(sample).cpu().numpy()
    max_error = float(np.max(np.abs(expected - actual)))
    if not np.allclose(expected, actual, rtol=0.0, atol=1e-6):
        raise AssertionError(f"{name}: gguf-py parity failed ({max_error:.8g})")
    return int(len(indices)), max_error


def main() -> None:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
    reader = GGUFReader(MODEL_PATH)
    total_blocks = 0
    worst_error = 0.0
    for name in TARGETS:
        blocks, error = sample_tensor(reader, name)
        total_blocks += blocks
        worst_error = max(worst_error, error)
    print(
        "Real GGUF Q4_K samples: PASS"
        f" | tensors={len(TARGETS)} | sampled_blocks={total_blocks}"
        f" | max_abs_error={worst_error:.3g}"
    )


if __name__ == "__main__":
    main()
