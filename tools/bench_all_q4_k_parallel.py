#!/usr/bin/env python3
"""Measure bounded parallel CPU Q4_K decoding across the complete H3 GGUF.

Enumerates every 2D Q4_K tensor, decodes output-row tiles without retaining
expanded matrices, and compares 1/2/4/8 worker throughput. Validates the first
tile of every tensor against gguf-py. Temporary benchmark, not app code.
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
ROW_CHUNK = 512
WORKERS = (1, 2, 4, 8)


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
    packed_qs = raw[:, 16:].reshape(n, 4, 32)
    qs = np.stack((packed_qs & 0x0F, packed_qs >> 4), axis=2)
    qs = qs.reshape(n, 8, 32).astype(np.float32)
    return ((d * scales * qs) - (dmin * mins)).reshape(n, 256)


def q4k_tensors(reader: GGUFReader) -> list[tuple[str, int, int, np.ndarray]]:
    found = []
    for tensor in reader.tensors:
        if tensor.tensor_type != GGMLQuantizationType.Q4_K:
            continue
        if len(tensor.shape) != 2:
            continue
        in_features, out_features = (int(v) for v in tensor.shape)
        if in_features % 256:
            raise ValueError(
                f"{tensor.name}: Q4_K input dimension {in_features} "
                "is not divisible by 256"
            )
        raw = np.asarray(tensor.data).reshape(-1, 144)
        blocks_per_row = in_features // 256
        expected_blocks = out_features * blocks_per_row
        if raw.shape[0] != expected_blocks:
            raise ValueError(
                f"{tensor.name}: payload blocks {raw.shape[0]} "
                f"!= expected {expected_blocks}"
            )
        found.append((tensor.name, in_features, out_features, raw))
    if not found:
        raise RuntimeError("No 2D Q4_K tensors found")
    return found


def iter_tiles(tensors: list[tuple[str, int, int, np.ndarray]]) -> Iterator[np.ndarray]:
    for _name, in_features, out_features, raw in tensors:
        blocks_per_row = in_features // 256
        for row_start in range(0, out_features, ROW_CHUNK):
            row_end = min(row_start + ROW_CHUNK, out_features)
            yield raw[row_start * blocks_per_row:row_end * blocks_per_row]


def validate_all_tensors(
    tensors: list[tuple[str, int, int, np.ndarray]]
) -> None:
    for name, _in_features, _out_features, raw in tensors:
        tile = raw[:min(raw.shape[0], ROW_CHUNK * (_in_features // 256))]
        expected = np.asarray(Q4_K.dequantize_blocks(tile), dtype=np.float32)
        actual = decode_numpy_q4k(tile)
        error = float(np.max(np.abs(expected - actual)))
        if error != 0.0:
            raise AssertionError(f"{name}: gguf-py parity error {error}")
        del tile, expected, actual


def decode_tile_checksum(raw: np.ndarray) -> tuple[float, int]:
    decoded = decode_numpy_q4k(raw)
    checksum = float(decoded[0, 0] + decoded[-1, -1])
    return checksum, int(decoded.size)


def main() -> None:
    reader = GGUFReader(MODEL_PATH)
    tensors = q4k_tensors(reader)
    tensor_count = len(tensors)
    quantized_bytes = sum(raw.nbytes for _, _, _, raw in tensors)
    output_values = sum(in_features * out_features
                        for _, in_features, out_features, _ in tensors)

    print(
        "H3 complete GGUF parallel Q4_K decode "
        f"(tensors={tensor_count}; rows={ROW_CHUNK}; "
        f"quantized_gb={quantized_bytes / (1024 ** 3):.3f}; "
        f"fp32_gb={output_values * 4 / (1024 ** 3):.3f})"
    )
    validate_all_tensors(tensors)
    print(f"Parity: PASS | tensors={tensor_count} | max_abs_error=0")

    for workers in WORKERS:
        start = time.perf_counter()
        checksum = 0.0
        decoded_values = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for tile_checksum, tile_values in pool.map(
                decode_tile_checksum, iter_tiles(tensors)
            ):
                checksum += tile_checksum
                decoded_values += tile_values
        elapsed = (time.perf_counter() - start) * 1000.0
        if decoded_values != output_values or not math.isfinite(checksum):
            raise AssertionError(
                f"workers={workers}: decoded values/checksum invalid"
            )
        print(
            f"workers={workers}: total={elapsed:.0f}ms"
            f" | decoded_values={decoded_values}"
            f" | checksum={checksum:.5f}"
        )
        gc.collect()

    print(
        "H3 complete GGUF Q4_K decode: PASS"
        f" | tensors={tensor_count} | decoded_values={output_values}"
    )


if __name__ == "__main__":
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
    main()
