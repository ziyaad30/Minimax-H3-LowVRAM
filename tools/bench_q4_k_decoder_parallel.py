#!/usr/bin/env python3
"""Benchmark parallel CPU Q4_K dequantization on real MiniMax-H3 tensors.

Uses the exact-parity vectorized NumPy decoder. NumPy's array operations release
the GIL, so a thread pool can parallelize independent row tiles without
serializing the large GGUF payload through multiprocessing queues.

Temporary engineering benchmark; not application code.
"""

from __future__ import annotations

import gc
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterator

import numpy as np
from gguf import GGUFReader, GGMLQuantizationType
from gguf.quants import Q4_K


MODEL_PATH = Path(
    r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models"
    r"\minimax_h3_fl2va_pruned-Q4_K.gguf"
)
BLOCK_ID = 0
ROW_CHUNK = 512
WORKERS = (1, 2, 4, 8)
TARGETS = {
    "attn.qkv_proj.weight": (21504, 5376),
    "attn.out_proj.weight": (5376, 7168),
    "mlp.fc1.weight": (28672, 5376),
    "mlp.fc2.weight": (5376, 14336),
}


def decode_numpy_q4k(raw: np.ndarray) -> np.ndarray:
    """Decode [n,144] Q4_K blocks to float32 [n,256]."""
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
    return ((d * scales * qs) - (dmin * mins)).reshape(n, 256)


def iter_tiles(reader: GGUFReader) -> Iterator[tuple[str, np.ndarray]]:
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

        for row_start in range(0, out_features, ROW_CHUNK):
            row_end = min(row_start + ROW_CHUNK, out_features)
            start = row_start * blocks_per_row
            end = row_end * blocks_per_row
            yield name, raw[start:end]


def checksum_tile(item: tuple[str, np.ndarray]) -> float:
    _, raw = item
    decoded = decode_numpy_q4k(raw)
    return float(decoded[0, 0] + decoded[-1, -1])


def main() -> None:
    reader = GGUFReader(MODEL_PATH)

    # Validate the selected decoder against gguf-py on one real tile per tensor.
    checked: set[str] = set()
    for name, raw in iter_tiles(reader):
        if name in checked:
            continue
        expected = Q4_K.dequantize_blocks(raw)
        actual = decode_numpy_q4k(raw)
        error = float(np.max(np.abs(
            np.asarray(expected, dtype=np.float32) - actual
        )))
        if error != 0.0:
            raise AssertionError(f"{name}: parity error {error}")
        checked.add(name)
        del expected, actual
        if len(checked) == len(TARGETS):
            break

    print(
        "H3 parallel CPU Q4_K decode (ms; block 0; four matrices; "
        f"rows={ROW_CHUNK})"
    )
    for workers in WORKERS:
        start = time.perf_counter()
        if workers == 1:
            checksum = sum(checksum_tile(item) for item in iter_tiles(reader))
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                checksum = sum(pool.map(checksum_tile, iter_tiles(reader)))
        elapsed = (time.perf_counter() - start) * 1000.0
        print(
            f"workers={workers}: total={elapsed:.0f}ms"
            f" | checksum={checksum:.5f}"
        )
        gc.collect()

    if not math.isfinite(checksum):
        raise AssertionError("Non-finite decoder checksum")
    print("H3 parallel CPU decode: PASS | four-tensor parity | checksum finite")


if __name__ == "__main__":
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
    main()
