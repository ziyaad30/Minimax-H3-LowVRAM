#!/usr/bin/env python3
"""Check sampled real H3 Q4_K matrix-vector/matrix multiplication parity."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from gguf import GGUFReader, GGMLQuantizationType
from gguf.quants import Q4_K

from test_q4_k import Q4_K_BLOCK_BYTES, dequantize_q4_k_torch


MODEL_PATH = Path(
    r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models"
    r"\minimax_h3_fl2va_pruned-Q4_K.gguf"
)
TOKEN_COUNT = 3
OUTPUT_ROWS = 4
SEED = 20261212

# GGUF shape is reversed from logical [out_features, in_features].
TARGETS = {
    "blocks.0.attn.qkv_proj.weight": (21504, 5376),
    "blocks.0.attn.out_proj.weight": (5376, 7168),
    "blocks.0.mlp.fc1.weight": (28672, 5376),
    "blocks.0.mlp.fc2.weight": (5376, 14336),
}


def check_tensor(reader: GGUFReader, name: str, out_features: int, in_features: int,
                 device: torch.device) -> float:
    tensor = next((item for item in reader.tensors if item.name == name), None)
    if tensor is None:
        raise KeyError(f"Missing tensor: {name}")
    if tensor.tensor_type != GGMLQuantizationType.Q4_K:
        raise TypeError(f"{name}: expected Q4_K, got {tensor.tensor_type}")
    if in_features % 256:
        raise ValueError(f"{name}: input width is not Q4_K block aligned")

    raw = np.asarray(tensor.data).reshape(-1, Q4_K_BLOCK_BYTES)
    blocks_per_row = in_features // 256
    expected_blocks = out_features * blocks_per_row
    if raw.shape[0] != expected_blocks:
        raise ValueError(
            f"{name}: expected {expected_blocks} blocks, found {raw.shape[0]}"
        )

    rows = min(OUTPUT_ROWS, out_features)
    selected = np.ascontiguousarray(raw[:rows * blocks_per_row])
    decoded = dequantize_q4_k_torch(selected, device=device).reshape(rows, in_features)

    reference_np = Q4_K.dequantize_blocks(selected.copy())
    reference = torch.from_numpy(reference_np.copy()).to(device).reshape(rows, in_features)

    generator = torch.Generator(device="cpu").manual_seed(SEED)
    activations = torch.randn(TOKEN_COUNT, in_features, generator=generator)
    activations = activations.to(device=device, dtype=torch.float32)

    actual_out = torch.nn.functional.linear(activations, decoded)
    reference_out = torch.nn.functional.linear(activations, reference)
    error = float((actual_out - reference_out).abs().max().item())
    if not torch.allclose(actual_out, reference_out, rtol=0.0, atol=1e-5):
        raise AssertionError(f"{name}: matmul parity failed; max_abs_error={error:.8g}")
    if not torch.isfinite(actual_out).all():
        raise AssertionError(f"{name}: non-finite matmul output")
    return error


def main() -> None:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
    reader = GGUFReader(MODEL_PATH)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    worst = 0.0
    for name, (out_features, in_features) in TARGETS.items():
        worst = max(worst, check_tensor(
            reader, name, out_features, in_features, device
        ))
    print(
        "Real GGUF Q4_K matmul: PASS"
        f" | tensors={len(TARGETS)} | rows_per_tensor={OUTPUT_ROWS}"
        f" | tokens={TOKEN_COUNT} | device={device.type}"
        f" | max_abs_error={worst:.3g}"
    )


if __name__ == "__main__":
    main()
