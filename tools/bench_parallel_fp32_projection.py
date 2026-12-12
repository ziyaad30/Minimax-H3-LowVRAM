#!/usr/bin/env python3
"""Benchmark parallel Q4_K decode feeding real FP32 CUDA projections.

Uses bounded batches of independently decoded output-row tiles. It measures the
combined CPU decode, host-to-device transfer, and CUDA F.linear path on four
real block-0 H3 matrices. Temporary engineering benchmark; not app code.
"""

from __future__ import annotations

import gc
import math
import time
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
WORKERS = (1, 2, 4, 8)
TOKEN_COUNTS = (4, 64)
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
    qs_packed = raw[:, 16:].reshape(n, 4, 32)
    qs = np.stack((qs_packed & 0x0F, qs_packed >> 4), axis=2)
    qs = qs.reshape(n, 8, 32).astype(np.float32)
    return ((d * scales * qs) - (dmin * mins)).reshape(n, 256)


def tensor_tiles(reader: GGUFReader, suffix: str, out_features: int,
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


def batches(items: Iterator[np.ndarray], size: int) -> Iterator[list[np.ndarray]]:
    while True:
        batch = []
        try:
            for _ in range(size):
                batch.append(next(items))
        except StopIteration:
            pass
        if not batch:
            return
        yield batch


def validate_decoder(reader: GGUFReader) -> None:
    for suffix, (out_features, in_features) in TARGETS.items():
        tile = next(tensor_tiles(reader, suffix, out_features, in_features))
        expected = np.asarray(Q4_K.dequantize_blocks(tile), dtype=np.float32)
        actual = decode_numpy_q4k(tile)
        error = float(np.max(np.abs(expected - actual)))
        if error != 0.0:
            raise AssertionError(f"{suffix}: exact parity failed ({error})")
        del expected, actual, tile


def run_case(reader: GGUFReader, workers: int, token_count: int) -> tuple[float, float]:
    generator = torch.Generator(device="cpu").manual_seed(20261212 + token_count)
    checksum_gpu = torch.zeros((), device="cuda", dtype=torch.float32)
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for suffix, (out_features, in_features) in TARGETS.items():
            x = torch.randn(token_count, in_features, generator=generator).to("cuda")
            for raw_batch in batches(
                tensor_tiles(reader, suffix, out_features, in_features),
                max(1, workers * 2),
            ):
                for decoded in pool.map(decode_numpy_q4k, raw_batch):
                    rows = decoded.shape[0] // (in_features // 256)
                    weight = torch.from_numpy(decoded.reshape(rows, in_features)).to("cuda")
                    result = F.linear(x, weight)
                    checksum_gpu.add_(result[0, 0])
                    del result, weight, decoded
            del x
    torch.cuda.synchronize()
    total_checksum = float(checksum_gpu.item())
    elapsed = (time.perf_counter() - start) * 1000.0
    if not math.isfinite(total_checksum):
        raise AssertionError("Non-finite projection checksum")
    return elapsed, total_checksum


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this benchmark")
    torch.backends.cuda.matmul.allow_tf32 = False
    reader = GGUFReader(MODEL_PATH)
    validate_decoder(reader)
    print(
        "H3 parallel decode + FP32 CUDA projection (ms; block 0; "
        f"row_chunk={ROW_CHUNK}; tokens={TOKEN_COUNTS})"
    )
    torch.cuda.reset_peak_memory_stats()
    for token_count in TOKEN_COUNTS:
        reference_checksum = None
        for workers in WORKERS:
            elapsed, checksum = run_case(reader, workers, token_count)
            if reference_checksum is None:
                reference_checksum = checksum
            elif not math.isclose(checksum, reference_checksum, rel_tol=1e-5, abs_tol=1e-5):
                raise AssertionError(
                    f"workers={workers}: projection checksum differs "
                    f"({checksum} vs {reference_checksum})"
                )
            print(
                f"tokens={token_count} workers={workers}: total={elapsed:.0f}ms"
                f" | checksum={checksum:.5f}"
            )
            gc.collect()
    peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    print(
        "H3 parallel FP32 projection: PASS | decoder parity | "
        f"peak_vram_mb={peak_mb:.1f}"
    )


if __name__ == "__main__":
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
    main()
