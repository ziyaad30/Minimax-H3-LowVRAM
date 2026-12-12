#!/usr/bin/env python3
"""Memory-bounded whole-GGUF Q4_K decode benchmark.

Processes one tensor at a time, bounds in-flight tile jobs, and periodically
collects/trims host memory. Temporary benchmark only; never imported by Studio.
"""
from __future__ import annotations

import gc
import math
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterator
import ctypes
import os

import numpy as np
from gguf import GGUFReader, GGMLQuantizationType
from gguf.quants import Q4_K

MODEL_PATH = Path(
    r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models"
    r"\minimax_h3_fl2va_pruned-Q4_K.gguf"
)
ROW_CHUNK = 512
WORKERS = (1, 2, 4, 8)
MAX_PENDING_FACTOR = 2
TRIM_EVERY_TENSORS = 8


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


def trim_host_memory() -> None:
    """Collect Python garbage and ask Windows to trim this process working set."""
    gc.collect()
    if os.name == "nt":
        try:
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.GetCurrentProcess.restype = ctypes.c_void_p
            process = kernel32.GetCurrentProcess()
            kernel32.SetProcessWorkingSetSize.argtypes = (
                ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t
            )
            kernel32.SetProcessWorkingSetSize.restype = ctypes.c_int
            kernel32.SetProcessWorkingSetSize(
                process, ctypes.c_size_t(-1).value, ctypes.c_size_t(-1).value
            )
        except (AttributeError, OSError):
            pass


def q4k_tensor_info(tensor):
    if tensor.tensor_type != GGMLQuantizationType.Q4_K or len(tensor.shape) != 2:
        return None
    in_features, out_features = (int(v) for v in tensor.shape)
    if in_features % 256:
        raise ValueError(f"{tensor.name}: input dimension {in_features} not divisible by 256")
    blocks_per_row = in_features // 256
    raw = tensor.data.reshape(-1, 144)
    expected = out_features * blocks_per_row
    if raw.shape[0] != expected:
        raise ValueError(f"{tensor.name}: payload blocks {raw.shape[0]} != {expected}")
    return in_features, out_features, blocks_per_row, raw


def tile_views(raw: np.ndarray, out_features: int, blocks_per_row: int) -> Iterator[np.ndarray]:
    for row_start in range(0, out_features, ROW_CHUNK):
        row_end = min(row_start + ROW_CHUNK, out_features)
        yield raw[row_start * blocks_per_row:row_end * blocks_per_row]


def decode_tile_checksum(raw: np.ndarray) -> tuple[float, int]:
    decoded = decode_numpy_q4k(raw)
    return float(decoded[0, 0] + decoded[-1, -1]), int(decoded.size)


def bounded_parallel_decode(raw, out_features, blocks_per_row, workers):
    """Keep at most workers*2 tile futures alive; never queue the full tensor."""
    pending = deque()
    iterator = iter(tile_views(raw, out_features, blocks_per_row))
    limit = max(1, workers * MAX_PENDING_FACTOR)
    checksum = 0.0
    decoded_values = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while True:
            while len(pending) < limit:
                try:
                    tile = next(iterator)
                except StopIteration:
                    break
                pending.append(pool.submit(decode_tile_checksum, tile))
            if not pending:
                break
            tile_checksum, tile_values = pending.popleft().result()
            checksum += tile_checksum
            decoded_values += tile_values
    return checksum, decoded_values


def main():
    run_start = time.perf_counter()
    print("[1/3] Opening GGUF and indexing Q4_K tensors...", flush=True)
    reader = GGUFReader(MODEL_PATH)
    q4k_count = 0
    total_values = 0
    total_quantized_bytes = 0
    tensor_records = []
    # Retain only lightweight tensor metadata/references, never expanded matrices.
    for tensor in reader.tensors:
        info = q4k_tensor_info(tensor)
        if info is None:
            continue
        in_features, out_features, blocks_per_row, raw = info
        tensor_records.append((tensor, in_features, out_features, blocks_per_row))
        q4k_count += 1
        total_values += in_features * out_features
        total_quantized_bytes += raw.nbytes
        del raw
        if q4k_count % 25 == 0:
            print(f"  indexed {q4k_count} Q4_K tensors...", flush=True)

    if not tensor_records:
        raise RuntimeError("No 2D Q4_K tensors found")
    print(
        f"H3 memory-bounded Q4_K decode | tensors={q4k_count}"
        f" | quantized_gb={total_quantized_bytes / 1024**3:.3f}"
        f" | expanded_fp32_gb={total_values * 4 / 1024**3:.3f}"
        f" | row_chunk={ROW_CHUNK} | max_pending_per_worker={MAX_PENDING_FACTOR}"
    )

    # Validate one tile at a time, trimming after each tensor.
    print("[2/3] Checking decoder parity (one tile per tensor)...", flush=True)
    phase_start = time.perf_counter()
    for index, (tensor, in_features, out_features, blocks_per_row) in enumerate(tensor_records, 1):
        raw = tensor.data.reshape(-1, 144)
        first = raw[:min(raw.shape[0], ROW_CHUNK * blocks_per_row)]
        expected = np.asarray(Q4_K.dequantize_blocks(first), dtype=np.float32)
        actual = decode_numpy_q4k(first)
        error = float(np.max(np.abs(expected - actual)))
        if error != 0.0:
            raise AssertionError(f"{tensor.name}: parity error {error}")
        del raw, first, expected, actual
        if index % TRIM_EVERY_TENSORS == 0:
            trim_host_memory()
        if index % 20 == 0 or index == q4k_count:
            elapsed = time.perf_counter() - phase_start
            print(f"  parity {index}/{q4k_count} tensors | {elapsed:.1f}s", flush=True)
    trim_host_memory()
    print(f"Parity: PASS | tensors={q4k_count} | max_abs_error=0", flush=True)

    print("[3/3] Benchmarking bounded parallel decode...", flush=True)
    for workers in WORKERS:
        start = time.perf_counter()
        print(f"  workers={workers}: starting", flush=True)
        checksum = 0.0
        decoded_values = 0
        for index, (tensor, _in_features, out_features, blocks_per_row) in enumerate(tensor_records, 1):
            raw = tensor.data.reshape(-1, 144)
            part_sum, part_values = bounded_parallel_decode(
                raw, out_features, blocks_per_row, workers
            )
            checksum += part_sum
            decoded_values += part_values
            del raw
            if index % TRIM_EVERY_TENSORS == 0:
                trim_host_memory()
            if index % 20 == 0 or index == q4k_count:
                elapsed_now = time.perf_counter() - start
                print(f"    workers={workers}: {index}/{q4k_count} tensors | {elapsed_now:.1f}s", flush=True)
        trim_host_memory()
        elapsed = (time.perf_counter() - start) * 1000.0
        if decoded_values != total_values or not math.isfinite(checksum):
            raise AssertionError(f"workers={workers}: invalid decoded count/checksum")
        print(
            f"workers={workers}: total={elapsed:.0f}ms"
            f" | decoded_values={decoded_values} | checksum={checksum:.5f}",
            flush=True,
        )
        trim_host_memory()

    print(
        f"H3 memory-bounded Q4_K decode: PASS"
        f" | tensors={q4k_count} | decoded_values={total_values}"
    )
    print(f"Total elapsed: {(time.perf_counter() - run_start) / 60:.1f} minutes", flush=True)


if __name__ == "__main__":
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
    main()
