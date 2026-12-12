#!/usr/bin/env python3
"""Compare fused Triton Q4_K linear against gguf-py on real H3 weights."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import sys
import torch
import torch.nn.functional as F
from gguf import GGUFReader, GGMLQuantizationType
from gguf.quants import Q4_K

from test_q4_k import Q4_K_BLOCK_BYTES
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "studio" / "kernels"))
from q4_k_triton import q4k_linear


MODEL_PATH = Path(
    r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models"
    r"\minimax_h3_fl2va_pruned-Q4_K.gguf"
)
TOKEN_COUNT = 3
OUTPUT_ROWS = 4
SEED = 20261212
TARGETS = {
    "blocks.0.attn.qkv_proj.weight": (21504, 5376),
    "blocks.0.attn.out_proj.weight": (5376, 7168),
    "blocks.0.mlp.fc1.weight": (28672, 5376),
    "blocks.0.mlp.fc2.weight": (5376, 14336),
}


def check(reader: GGUFReader, name: str, out_features: int,
          in_features: int, generator: torch.Generator) -> float:
    tensor = next((item for item in reader.tensors if item.name == name), None)
    if tensor is None:
        raise KeyError(f"Missing tensor: {name}")
    if tensor.tensor_type != GGMLQuantizationType.Q4_K:
        raise TypeError(f"{name}: expected Q4_K, got {tensor.tensor_type}")

    blocks_per_row = in_features // 256
    raw_all = np.asarray(tensor.data).reshape(-1, Q4_K_BLOCK_BYTES)
    if raw_all.shape[0] != out_features * blocks_per_row:
        raise ValueError(f"{name}: GGUF payload shape mismatch")

    raw = np.array(
        raw_all[:OUTPUT_ROWS * blocks_per_row],
        dtype=np.uint8, order="C", copy=True,
    )
    packed = torch.from_numpy(raw).to("cuda").reshape(
        OUTPUT_ROWS, blocks_per_row * Q4_K_BLOCK_BYTES
    )
    reference_weight = Q4_K.dequantize_blocks(raw.copy())
    reference_weight = torch.from_numpy(reference_weight.copy()).to(
        device="cuda", dtype=torch.float32
    ).reshape(OUTPUT_ROWS, in_features)

    x = torch.randn(
        TOKEN_COUNT, in_features, generator=generator, dtype=torch.float32
    ).to("cuda")
    actual = q4k_linear(packed, x)
    expected = F.linear(x, reference_weight)
    error = float((actual - expected).abs().max().item())
    if not torch.allclose(actual, expected, rtol=1e-5, atol=1e-4):
        raise AssertionError(f"{name}: fused kernel parity failed ({error:.8g})")
    if not torch.isfinite(actual).all():
        raise AssertionError(f"{name}: non-finite output")
    return error


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this Triton kernel test")
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    reader = GGUFReader(MODEL_PATH)
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    torch.cuda.reset_peak_memory_stats()
    worst = 0.0
    for name, (out_features, in_features) in TARGETS.items():
        worst = max(worst, check(reader, name, out_features, in_features, generator))
    peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    print(
        "Fused Triton Q4_K: PASS"
        f" | tensors={len(TARGETS)} | rows={OUTPUT_ROWS} | tokens={TOKEN_COUNT}"
        f" | device=cuda | peak_vram_mb={peak_mb:.1f}"
        f" | max_abs_error={worst:.3g}"
    )


if __name__ == "__main__":
    main()
