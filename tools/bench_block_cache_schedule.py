#!/usr/bin/env python3
"""Measure a realistic active H3 block weight-cache schedule.

This temporary engineering benchmark decodes the four block-0 Q4_K projection
matrices into FP32 host-resident arrays using bounded parallel NumPy tiles,
then reuses those arrays for CUDA projections. It does not implement a DiT
block and must never be imported by Studio.
"""
from __future__ import annotations

import ctypes
import gc
import os
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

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
WORKER_SWEEP = (1, 2, 4, 8)
MAX_PENDING_PER_WORKER = 1
TOKEN_COUNTS = (4, 64)
CACHE_REUSE_PASSES = 3

# GGUF dimensions are [input, output]; host matrices are [output, input].
TARGETS = {
    "attn.qkv_proj.weight": (21504, 5376),
    "attn.out_proj.weight": (5376, 7168),
    "mlp.fc1.weight": (28672, 5376),
    "mlp.fc2.weight": (5376, 14336),
}


def decode_numpy_q4k(raw: np.ndarray) -> np.ndarray:
    """Decode Q4_K [n,144] blocks to FP32 [n,256], matching gguf-py exactly."""
    if raw.dtype != np.uint8 or raw.ndim != 2 or raw.shape[1] != 144:
        raise ValueError(f"Expected uint8 Q4_K [n,144], got {raw.shape}/{raw.dtype}")
    n = raw.shape[0]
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


def process_memory_mb() -> tuple[float | None, float | None]:
    """Return current Windows working-set and commit usage in MiB."""
    if os.name != "nt":
        return None, None

    class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong),
            ("PageFaultCount", ctypes.c_ulong),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    try:
        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        get_current_process = kernel32.GetCurrentProcess
        get_current_process.restype = ctypes.c_void_p
        get_info = psapi.GetProcessMemoryInfo
        get_info.argtypes = (
            ctypes.c_void_p,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            ctypes.c_ulong,
        )
        get_info.restype = ctypes.c_int
        if not get_info(get_current_process(), ctypes.byref(counters), counters.cb):
            return None, None
        return (
            counters.WorkingSetSize / (1024 ** 2),
            counters.PagefileUsage / (1024 ** 2),
        )
    except (AttributeError, OSError):
        return None, None


def memory_label() -> str:
    working_set, commit = process_memory_mb()
    if working_set is None or commit is None:
        return "process_memory=n/a"
    return f"working_set_mb={working_set:.0f} | process_commit_mb={commit:.0f}"


def trim_host_memory() -> None:
    gc.collect()
    if os.name == "nt":
        try:
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            get_current_process = kernel32.GetCurrentProcess
            get_current_process.restype = ctypes.c_void_p
            set_working_set = kernel32.SetProcessWorkingSetSize
            set_working_set.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t)
            set_working_set.restype = ctypes.c_int
            set_working_set(
                get_current_process(),
                ctypes.c_size_t(-1).value,
                ctypes.c_size_t(-1).value,
            )
        except (AttributeError, OSError):
            pass


def bounded_decode_matrix(
    raw: np.ndarray,
    out_features: int,
    in_features: int,
    workers: int,
) -> np.ndarray:
    """Decode into a resident FP32 matrix with at most workers tiles in flight."""
    blocks_per_row = in_features // 256
    expected_blocks = out_features * blocks_per_row
    if raw.shape != (expected_blocks, 144):
        raise ValueError(f"Q4_K payload mismatch: {raw.shape}, expected {(expected_blocks, 144)}")

    output = np.empty((out_features, in_features), dtype=np.float32)
    pending = deque()
    next_row = 0
    limit = max(1, workers * MAX_PENDING_PER_WORKER)

    def decode_rows(row_start: int, row_end: int):
        first = row_start * blocks_per_row
        last = row_end * blocks_per_row
        decoded = decode_numpy_q4k(raw[first:last])
        return row_start, row_end, decoded

    with ThreadPoolExecutor(max_workers=workers) as pool:
        while next_row < out_features or pending:
            while next_row < out_features and len(pending) < limit:
                row_start = next_row
                row_end = min(row_start + ROW_CHUNK, out_features)
                pending.append(pool.submit(decode_rows, row_start, row_end))
                next_row = row_end

            row_start, row_end, decoded = pending.popleft().result()
            output[row_start:row_end] = decoded.reshape(row_end - row_start, in_features)
            del decoded

    return output


def load_block_weights(reader: GGUFReader, workers: int):
    weights: dict[str, np.ndarray] = {}
    total_bytes = 0
    start = time.perf_counter()
    tensor_map = {tensor.name: tensor for tensor in reader.tensors}

    for index, (suffix, (out_features, in_features)) in enumerate(TARGETS.items(), 1):
        name = f"blocks.{BLOCK_ID}.{suffix}"
        tensor = tensor_map.get(name)
        if tensor is None:
            raise KeyError(f"Missing tensor: {name}")
        if tensor.tensor_type != GGMLQuantizationType.Q4_K:
            raise TypeError(f"{name}: expected Q4_K, got {tensor.tensor_type}")

        raw = np.asarray(tensor.data).reshape(-1, 144)
        if in_features % 256:
            raise ValueError(f"{name}: input width is not Q4_K aligned")

        # Check a real tile against the trusted gguf-py decoder before loading.
        first = raw[:min(raw.shape[0], ROW_CHUNK * (in_features // 256))]
        expected = np.asarray(Q4_K.dequantize_blocks(first), dtype=np.float32)
        actual = decode_numpy_q4k(first)
        error = float(np.max(np.abs(expected - actual)))
        if error != 0.0:
            raise AssertionError(f"{name}: decoder parity failed, max_abs_error={error}")
        del first, expected, actual

        weights[suffix] = bounded_decode_matrix(raw, out_features, in_features, workers)
        total_bytes += weights[suffix].nbytes
        print(
            f"  decoded {index}/4 {suffix} | resident_fp32_gb={total_bytes / 1024**3:.3f}"
            f" | {memory_label()}",
            flush=True,
        )
        del raw

    return weights, total_bytes, (time.perf_counter() - start) * 1000.0


@torch.inference_mode()
def benchmark_cached_projections(weights: dict[str, np.ndarray]) -> dict[int, float]:
    torch.backends.cuda.matmul.allow_tf32 = False
    generator = torch.Generator(device="cpu").manual_seed(20261212)
    timings: dict[int, float] = {}
    torch.cuda.reset_peak_memory_stats()

    for tokens in TOKEN_COUNTS:
        inputs = {
            suffix: torch.randn(
                tokens, matrix.shape[1], generator=generator, dtype=torch.float32
            ).to("cuda")
            for suffix, matrix in weights.items()
        }

        # Warm up one tile per projection, then measure repeated reuse of the
        # same host-resident FP32 weights. Only one 512-row weight tile is on GPU.
        for suffix, matrix in weights.items():
            warm = torch.from_numpy(matrix[:min(ROW_CHUNK, matrix.shape[0])]).to("cuda")
            _ = F.linear(inputs[suffix], warm)
            del warm
        torch.cuda.synchronize()

        start = time.perf_counter()
        for _pass in range(CACHE_REUSE_PASSES):
            for suffix, matrix in weights.items():
                x = inputs[suffix]
                for row_start in range(0, matrix.shape[0], ROW_CHUNK):
                    row_end = min(row_start + ROW_CHUNK, matrix.shape[0])
                    tile = torch.from_numpy(matrix[row_start:row_end]).to("cuda")
                    result = F.linear(x, tile)
                    del result, tile
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) * 1000.0
        timings[tokens] = elapsed / CACHE_REUSE_PASSES
        del inputs

    return timings


def main() -> None:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the projection-reuse measurement")

    run_start = time.perf_counter()
    print("[1/4] Opening GGUF and locating block-0 projection tensors...", flush=True)
    reader = GGUFReader(MODEL_PATH)
    print(
        f"Target block FP32 residency: approximately 1.44 GiB"
        f" | tile_rows={ROW_CHUNK} | bounded_pending=workers x {MAX_PENDING_PER_WORKER}",
        flush=True,
    )

    results = []
    print("[2/4] Sweeping bounded CPU decode worker counts...", flush=True)
    for workers in WORKER_SWEEP:
        print(f"  workers={workers}: decoding active block...", flush=True)
        weights, resident_bytes, decode_ms = load_block_weights(reader, workers)
        print(
            f"  workers={workers}: decode_ms={decode_ms:.0f}"
            f" | resident_fp32_gb={resident_bytes / 1024**3:.3f}"
            f" | {memory_label()}",
            flush=True,
        )
        results.append((decode_ms, workers))
        del weights
        trim_host_memory()
        print(f"  workers={workers}: released active block | {memory_label()}", flush=True)

    best_decode_ms, best_workers = min(results)
    print(
        f"[3/4] Reloading active block with fastest setting: workers={best_workers}"
        f" | decode_ms={best_decode_ms:.0f}",
        flush=True,
    )
    weights, resident_bytes, actual_decode_ms = load_block_weights(reader, best_workers)

    print(
        f"[4/4] Reusing resident block weights for {CACHE_REUSE_PASSES} projection passes...",
        flush=True,
    )
    projection_ms = benchmark_cached_projections(weights)
    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)

    for tokens, elapsed in projection_ms.items():
        print(
            f"  tokens={tokens}: cached_projection_pass_ms={elapsed:.0f}",
            flush=True,
        )
    print(
        "H3 active-block cache schedule: PASS"
        f" | block={BLOCK_ID} | matrices={len(weights)}"
        f" | workers={best_workers}"
        f" | resident_fp32_gb={resident_bytes / 1024**3:.3f}"
        f" | decode_ms={actual_decode_ms:.0f}"
        f" | peak_vram_mb={peak_vram_mb:.1f}"
        f" | {memory_label()}",
        flush=True,
    )
    print(
        f"Total elapsed: {(time.perf_counter() - run_start) / 60:.1f} minutes",
        flush=True,
    )
    del weights, reader
    trim_host_memory()


if __name__ == "__main__":
    main()
