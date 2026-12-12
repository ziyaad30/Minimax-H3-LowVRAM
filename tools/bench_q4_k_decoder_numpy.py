#!/usr/bin/env python3
"""Compare gguf-py and vectorized NumPy Q4_K decoding on real H3 tiles.

Decodes bounded output-row tiles only; verifies exact numerical parity before
reporting timings. Temporary engineering benchmark, not application code.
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
ROW_CHUNKS = (128, 256, 512)
TARGETS = {
    "attn.qkv_proj.weight": (21504, 5376),
    "attn.out_proj.weight": (5376, 7168),
    "mlp.fc1.weight": (28672, 5376),
    "mlp.fc2.weight": (5376, 14336),
}


def decode_numpy_q4k(raw: np.ndarray) -> np.ndarray:
    """Decode [n,144] Q4_K bytes to float32 [n,256] using NumPy."""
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

    qs_packed = raw[:, 16:].reshape(n, 4, 32)
    low = qs_packed & 0x0F
    high = qs_packed >> 4
    qs = np.stack((low, high), axis=2).reshape(n, 8, 32).astype(np.float32)
    values = (d * scales * qs) - (dmin * mins)
    return values.reshape(n, 256)


def main() -> None:
    reader = GGUFReader(MODEL_PATH)
    print("H3 Q4_K decoder comparison (milliseconds; block 0; four matrices)")
    for row_chunk in ROW_CHUNKS:
        numpy_total = 0.0
        gguf_total = 0.0
        max_error = 0.0
        tile_count = 0

        for suffix, (out_features, in_features) in TARGETS.items():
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

            for row_start in range(0, out_features, row_chunk):
                row_end = min(row_start + row_chunk, out_features)
                tile = raw[
                    row_start * blocks_per_row:row_end * blocks_per_row
                ]

                start = time.perf_counter()
                expected = Q4_K.dequantize_blocks(tile)
                gguf_total += (time.perf_counter() - start) * 1000.0

                start = time.perf_counter()
                actual = decode_numpy_q4k(tile)
                numpy_total += (time.perf_counter() - start) * 1000.0

                error = float(np.max(np.abs(
                    np.asarray(expected, dtype=np.float32) - actual
                )))
                max_error = max(max_error, error)
                if error != 0.0:
                    raise AssertionError(
                        f"{name}: decoder mismatch, max_abs_error={error}"
                    )
                tile_count += 1
                del expected, actual, tile
            del raw
            gc.collect()

        print(
            f"rows={row_chunk}: gguf={gguf_total:.0f}ms"
            f" | numpy={numpy_total:.0f}ms"
            f" | tiles={tile_count} | max_abs_error={max_error:.0f}"
        )

    print("H3 Q4_K decoder comparison: PASS | exact parity")


if __name__ == "__main__":
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
    main()
