#!/usr/bin/env python3
"""Benchmark a low-allocation Q4_K NumPy decoder against gguf-py.

Writes each of the eight 32-value groups directly into its final FP32 output
buffer, avoiding concatenate/stack intermediates. Exact parity is mandatory.
Temporary engineering benchmark; not application code.
"""

from __future__ import annotations

import gc
import time
from pathlib import Path

import numpy as np
from gguf import GGUFReader, GGMLQuantizationType
from gguf.quants import Q4_K


MODEL_PATH = Path(
    r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models"
    r"\minimax_h3_fl2va_pruned-Q4_K.gguf"
)
BLOCK_ID = 0
ROW_CHUNK = 512
TARGETS = {
    "attn.qkv_proj.weight": (21504, 5376),
    "attn.out_proj.weight": (5376, 7168),
    "mlp.fc1.weight": (28672, 5376),
    "mlp.fc2.weight": (5376, 14336),
}


def decode_numpy_direct(raw: np.ndarray) -> np.ndarray:
    """Decode Q4_K [n,144] directly into [n,256] FP32.

    Adjacent 32-value groups share each packed byte: even groups use its
    low nibble and odd groups use its high nibble.
    """
    if raw.dtype != np.uint8 or raw.ndim != 2 or raw.shape[1] != 144:
        raise ValueError("Expected uint8 Q4_K blocks with shape [n,144]")

    n = raw.shape[0]
    d = raw[:, 0:2].copy().view("<f2").astype(np.float32).reshape(n, 1)
    dmin = raw[:, 2:4].copy().view("<f2").astype(np.float32).reshape(n, 1)

    s0 = raw[:, 4:8]
    s1 = raw[:, 8:12]
    s2 = raw[:, 12:16]
    packed_qs = raw[:, 16:].reshape(n, 4, 32)

    output = np.empty((n, 256), dtype=np.float32)
    groups = output.reshape(n, 8, 32)

    for group in range(8):
        scale_index = group & 3
        packed_index = group // 2
        if group < 4:
            scale = (s0[:, scale_index] & 0x3F).astype(np.float32)
            minimum = (s1[:, scale_index] & 0x3F).astype(np.float32)
        else:
            scale = (
                (s2[:, scale_index] & 0x0F)
                | ((s0[:, scale_index] >> 2) & 0x30)
            ).astype(np.float32)
            minimum = (
                (s2[:, scale_index] >> 4)
                | ((s1[:, scale_index] >> 2) & 0x30)
            ).astype(np.float32)

        packed = packed_qs[:, packed_index, :]
        if group & 1:
            quant = (packed >> 4).astype(np.float32)
        else:
            quant = (packed & 0x0F).astype(np.float32)

        groups[:, group, :] = (
            (d * scale[:, None]) * quant
            - dmin * minimum[:, None]
        )

    return output


def main() -> None:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    reader = GGUFReader(MODEL_PATH)
    gguf_total = 0.0
    direct_total = 0.0
    old_numpy_total = 0.0
    max_error = 0.0
    tile_count = 0

    print("H3 Q4_K direct-output decoder (ms; block 0; four matrices)")
    for suffix, (out_features, in_features) in TARGETS.items():
        name = f"blocks.{BLOCK_ID}.{suffix}"
        tensor = next((item for item in reader.tensors if item.name == name), None)
        if tensor is None:
            raise KeyError(f"Missing tensor: {name}")
        if tensor.tensor_type != GGMLQuantizationType.Q4_K:
            raise TypeError(f"{name}: expected Q4_K")

        raw = np.asarray(tensor.data).reshape(-1, 144)
        blocks_per_row = in_features // 256
        if in_features % 256 or raw.shape[0] != out_features * blocks_per_row:
            raise ValueError(f"{name}: payload shape mismatch")

        matrix_gguf = 0.0
        matrix_direct = 0.0
        for row_start in range(0, out_features, ROW_CHUNK):
            row_end = min(row_start + ROW_CHUNK, out_features)
            tile = raw[row_start * blocks_per_row:row_end * blocks_per_row]

            start = time.perf_counter()
            expected = Q4_K.dequantize_blocks(tile)
            matrix_gguf += (time.perf_counter() - start) * 1000.0

            start = time.perf_counter()
            actual = decode_numpy_direct(tile)
            matrix_direct += (time.perf_counter() - start) * 1000.0

            error = float(np.max(np.abs(
                np.asarray(expected, dtype=np.float32) - actual
            )))
            max_error = max(max_error, error)
            if error != 0.0:
                raise AssertionError(f"{name}: parity error {error}")
            tile_count += 1
            del expected, actual, tile

        gguf_total += matrix_gguf
        direct_total += matrix_direct
        print(
            f"{suffix}: gguf={matrix_gguf:.0f}ms"
            f" | direct_numpy={matrix_direct:.0f}ms"
        )
        del raw
        gc.collect()

    print(
        "H3 direct-output decoder: PASS"
        f" | gguf_total_ms={gguf_total:.0f}"
        f" | direct_numpy_total_ms={direct_total:.0f}"
        f" | tiles={tile_count} | max_abs_error={max_error:.0f}"
    )


if __name__ == "__main__":
    main()
