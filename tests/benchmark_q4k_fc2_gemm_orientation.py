#!/usr/bin/env python3
"""Compare equivalent FC2 GEMM orientations on real Q4_K weights.

Tests F.linear(X, W) against (W @ X.T).T for the same projection chunks.
Profiles the selected CUDA SGEMM kernel and measures the complete projection.
Run directly from PyCharm; no production changes or file writes.
"""
from __future__ import annotations

import gc
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from gguf import GGUFReader, GGMLQuantizationType

from management.settings import DIFFUSION_MODEL_PATH
from studio.transformer import _decode_q4k_cuda

TENSOR_NAME = "blocks.0.mlp.fc2.weight"
OUT_FEATURES = 5376
IN_FEATURES = 14336
DECODE_TILE = 512
REPEATS = 5
CASES = (
    (7000, 512),
    (7000, 768),
    (7168, 128),
    (7168, 512),
    (7300, 896),
    (7300, 512),
    (7500, 384),
    (7500, 1024),
    (7700, 256),
    (7700, 768),
    (7900, 512),
    (7900, 1792),
)


def decode_weight(raw: np.ndarray) -> torch.Tensor:
    blocks_per_row = IN_FEATURES // 256
    weight = torch.empty((OUT_FEATURES, IN_FEATURES), device="cuda", dtype=torch.float32)
    for row0 in range(0, OUT_FEATURES, DECODE_TILE):
        row1 = min(row0 + DECODE_TILE, OUT_FEATURES)
        decoded = _decode_q4k_cuda(
            raw[row0 * blocks_per_row:row1 * blocks_per_row],
            row1 - row0,
            IN_FEATURES,
        )
        weight[row0:row1].copy_(decoded)
        del decoded
    torch.cuda.synchronize()
    return weight


def run_linear(x: torch.Tensor, w: torch.Tensor, tile: int) -> torch.Tensor:
    output = torch.empty((x.shape[0], OUT_FEATURES), device="cuda", dtype=torch.float32)
    for row0 in range(0, OUT_FEATURES, tile):
        row1 = min(row0 + tile, OUT_FEATURES)
        output[:, row0:row1].copy_(F.linear(x, w[row0:row1]))
    return output


def run_transposed_mm(x: torch.Tensor, w: torch.Tensor, tile: int) -> torch.Tensor:
    output = torch.empty((x.shape[0], OUT_FEATURES), device="cuda", dtype=torch.float32)
    xt = x.transpose(0, 1)
    for row0 in range(0, OUT_FEATURES, tile):
        row1 = min(row0 + tile, OUT_FEATURES)
        # Equivalent to F.linear(x, w[row0:row1]), but presents GEMM as W @ X.T.
        output[:, row0:row1].copy_(torch.mm(w[row0:row1], xt).transpose(0, 1))
    return output


def measure(fn, x, weight, tile):
    # Warm-up the exact operation.
    y = fn(x, weight, tile)
    torch.cuda.synchronize()
    del y
    samples = []
    for _ in range(REPEATS):
        torch.cuda.synchronize()
        start = time.perf_counter()
        y = fn(x, weight, tile)
        torch.cuda.synchronize()
        samples.append(time.perf_counter() - start)
        del y
    return sorted(samples)[len(samples) // 2]


def profile_kernel(fn, x, weight, tile):
    w = weight[:tile]
    if fn is run_linear:
        op = lambda: F.linear(x, w)
    else:
        op = lambda: torch.mm(w, x.transpose(0, 1))
    y = op()
    torch.cuda.synchronize()
    del y
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ],
        profile_memory=False,
    ) as prof:
        y = op()
        torch.cuda.synchronize()
    del y
    kernels = []
    for event in prof.key_averages():
        cuda_ms = getattr(event, "self_device_time_total", 0.0) / 1000.0
        if cuda_ms > 0 and ("sgemm" in event.key.lower() or "gemm" in event.key.lower()):
            kernels.append((cuda_ms, event.key))
    kernels.sort(reverse=True)
    if not kernels:
        return "kernel=not-reported"
    return f"kernel={kernels[0][1][:100]} cuda_ms={kernels[0][0]:.2f}"


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if not DIFFUSION_MODEL_PATH.is_file():
        raise FileNotFoundError(DIFFUSION_MODEL_PATH)

    print(
        f"CONFIG | {torch.cuda.get_device_name(0)} | {TENSOR_NAME} "
        f"| cases={len(CASES)} | repeats={REPEATS}",
        flush=True,
    )
    reader = GGUFReader(str(DIFFUSION_MODEL_PATH), mode="r")
    tensor = next((item for item in reader.tensors if item.name == TENSOR_NAME), None)
    if tensor is None:
        raise KeyError(f"Checkpoint tensor not found: {TENSOR_NAME}")
    if tensor.tensor_type != GGMLQuantizationType.Q4_K:
        raise TypeError(f"Expected Q4_K, got {tensor.tensor_type}")

    raw = np.asarray(tensor.data).reshape(-1, 144)
    print("STAGE | decode FC2 weight", flush=True)
    weight = decode_weight(raw)
    print(f"READY | weight={weight.numel() * weight.element_size() / 2**20:.0f}MiB", flush=True)

    for tokens, tile in CASES:
        x = torch.randn((tokens, IN_FEATURES), device="cuda", dtype=torch.float32)
        print(f"CASE | tokens={tokens} rows={tile}", flush=True)

        linear_kernel = profile_kernel(run_linear, x, weight, tile)
        transposed_kernel = profile_kernel(run_transposed_mm, x, weight, tile)
        linear_time = measure(run_linear, x, weight, tile)
        transposed_time = measure(run_transposed_mm, x, weight, tile)

        # Verify one chunk numerically; both paths must compute the same projection.
        expected = F.linear(x[:8], weight[:tile])
        actual = torch.mm(weight[:tile], x[:8].transpose(0, 1)).transpose(0, 1)
        torch.cuda.synchronize()
        max_error = (expected - actual).abs().max().item()
        print(
            f"RESULT | linear={linear_time:.3f}s [{linear_kernel}] "
            f"| W_XT={transposed_time:.3f}s [{transposed_kernel}] "
            f"| speedup={linear_time / transposed_time:.2f}x "
            f"| parity_max={max_error:.6g}",
            flush=True,
        )
        del x, expected, actual
        gc.collect()
        torch.cuda.empty_cache()

    del weight, raw, tensor, reader
    gc.collect()
    torch.cuda.empty_cache()
    print("RESULT | equivalent GEMM orientation comparison complete; production unchanged", flush=True)


if __name__ == "__main__":
    main()
