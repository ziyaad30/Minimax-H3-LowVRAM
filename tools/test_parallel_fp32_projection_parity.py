#!/usr/bin/env python3
"""Numerical parity test for parallel Q4_K decode -> FP32 CUDA projections.

Checks every output element for all four block-0 Q4_K projections against
NumPy FP32 matmul using the same decoded tile. Temporary test only.
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
import torch.nn.functional as F
from gguf import GGUFReader, GGMLQuantizationType
from gguf.quants import Q4_K


MODEL_PATH = Path(
    r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models"
    r"\minimax_h3_fl2va_pruned-Q4_K.gguf"
)
BLOCK_ID = 0
ROW_CHUNK = 512
WORKERS = 8
TOKEN_COUNTS = (4, 64)
SEED = 20261212
ATOL = 2e-4
RTOL = 2e-4
TARGETS = {
    "attn.qkv_proj.weight": (21504, 5376),
    "attn.out_proj.weight": (5376, 7168),
    "mlp.fc1.weight": (28672, 5376),
    "mlp.fc2.weight": (5376, 14336),
}


def decode_numpy_q4k(raw: np.ndarray) -> np.ndarray:
    n = raw.shape[0]
    if raw.dtype != np.uint8 or raw.ndim != 2 or raw.shape[1] != 144:
        raise ValueError("Expected uint8 Q4_K blocks with shape [n,144]")
    d = raw[:, 0:2].copy().view("<f2").astype(np.float32).reshape(n, 1, 1)
    dmin = raw[:, 2:4].copy().view("<f2").astype(np.float32).reshape(n, 1, 1)
    packed = raw[:, 4:16].reshape(n, 3, 4)
    s0, s1, s2 = packed[:, 0], packed[:, 1], packed[:, 2]
    scales = np.concatenate(
        (s0 & 0x3F, (s2 & 0x0F) | ((s0 >> 2) & 0x30)), axis=1
    ).astype(np.float32)[:, :, None]
    mins = np.concatenate(
        (s1 & 0x3F, (s2 >> 4) | ((s1 >> 2) & 0x30)), axis=1
    ).astype(np.float32)[:, :, None]
    packed_qs = raw[:, 16:].reshape(n, 4, 32)
    qs = np.stack((packed_qs & 0x0F, packed_qs >> 4), axis=2)
    qs = qs.reshape(n, 8, 32).astype(np.float32)
    return ((d * scales * qs) - (dmin * mins)).reshape(n, 256)


def get_tiles(reader: GGUFReader, suffix: str, out_features: int,
              in_features: int) -> Iterator[np.ndarray]:
    name = f"blocks.{BLOCK_ID}.{suffix}"
    tensor = next((item for item in reader.tensors if item.name == name), None)
    if tensor is None:
        raise KeyError(f"Missing tensor: {name}")
    if tensor.tensor_type != GGMLQuantizationType.Q4_K:
        raise TypeError(f"{name}: expected Q4_K")
    if in_features % 256:
        raise ValueError(f"{name}: input width is not Q4_K aligned")
    raw = np.asarray(tensor.data).reshape(-1, 144)
    blocks_per_row = in_features // 256
    if raw.shape[0] != out_features * blocks_per_row:
        raise ValueError(f"{name}: payload shape mismatch")
    for row_start in range(0, out_features, ROW_CHUNK):
        row_end = min(row_start + ROW_CHUNK, out_features)
        yield raw[row_start * blocks_per_row:row_end * blocks_per_row]


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.backends.cuda.matmul.allow_tf32 = False
    reader = GGUFReader(MODEL_PATH)
    max_error = 0.0
    max_relative = 0.0
    checked_outputs = 0
    print(
        "H3 parallel FP32 projection parity "
        f"(workers={WORKERS}; rows={ROW_CHUNK}; tokens={TOKEN_COUNTS})"
    )

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for token_count in TOKEN_COUNTS:
            generator = torch.Generator(device="cpu").manual_seed(SEED + token_count)
            for suffix, (out_features, in_features) in TARGETS.items():
                x_cpu = torch.randn(
                    token_count, in_features, generator=generator,
                    dtype=torch.float32,
                )
                x_cuda = x_cpu.to("cuda")
                for raw_tile in get_tiles(reader, suffix, out_features, in_features):
                    decoded = next(iter(pool.map(decode_numpy_q4k, (raw_tile,))))
                    rows = decoded.shape[0] // (in_features // 256)
                    weight_cpu = decoded.reshape(rows, in_features)
                    reference = x_cpu.numpy() @ weight_cpu.T
                    weight_cuda = torch.from_numpy(weight_cpu).to("cuda")
                    actual = F.linear(x_cuda, weight_cuda)
                    actual_cpu = actual.cpu().numpy()
                    error = float(np.max(np.abs(reference - actual_cpu)))
                    denom = np.maximum(np.abs(reference), 1e-6)
                    relative = float(np.max(np.abs(reference - actual_cpu) / denom))
                    max_error = max(max_error, error)
                    max_relative = max(max_relative, relative)
                    if not np.allclose(reference, actual_cpu, atol=ATOL, rtol=RTOL):
                        raise AssertionError(
                            f"{suffix}: CUDA/NumPy mismatch, "
                            f"max_abs={error:.7g}, max_rel={relative:.7g}"
                        )
                    checked_outputs += reference.size
                    del decoded, weight_cpu, reference, weight_cuda, actual, actual_cpu
                del x_cpu, x_cuda
                print(
                    f"tokens={token_count} {suffix}: PASS "
                    f"| rows={out_features} | input={in_features}"
                )

    if not math.isfinite(max_error) or not math.isfinite(max_relative):
        raise AssertionError("Non-finite parity error")
    print(
        "H3 parallel FP32 projection parity: PASS"
        f" | output_values={checked_outputs}"
        f" | max_abs_error={max_error:.7g}"
        f" | max_rel_error={max_relative:.7g}"
    )


if __name__ == "__main__":
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
    main()
