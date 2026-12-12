#!/usr/bin/env python3
"""Benchmark real-checkpoint Q4_K projection: production vs fused Triton.

Run directly from PyCharm. Uses a small activation batch to keep the GTX 1650
test bounded; no model generation, checkpoint writes, or production changes.
"""
from __future__ import annotations

import gc
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from gguf import GGUFReader, GGMLQuantizationType

from management.settings import DIFFUSION_MODEL_PATH
from studio.transformer import _project_q4k
from studio.kernels.q4_k_triton import q4k_linear

TENSOR_NAME = "blocks.0.attn.out_proj.weight"
OUT_FEATURES = 5376
IN_FEATURES = 7168
TOKENS = 128
ROW_TILE = 512
WARMUPS = 1
REPEATS = 3


def measure(fn):
    fn()
    torch.cuda.synchronize()
    samples = []
    torch.cuda.reset_peak_memory_stats()
    for _ in range(REPEATS):
        start = time.perf_counter()
        result = fn()
        torch.cuda.synchronize()
        samples.append(time.perf_counter() - start)
        del result
    peak = torch.cuda.max_memory_allocated() / 2**20
    return sorted(samples)[len(samples) // 2], peak


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if not DIFFUSION_MODEL_PATH.is_file():
        raise FileNotFoundError(DIFFUSION_MODEL_PATH)

    torch.manual_seed(1234)
    torch.cuda.init()
    print(
        f"CONFIG | {torch.cuda.get_device_name(0)} | tensor={TENSOR_NAME} "
        f"| shape={OUT_FEATURES}x{IN_FEATURES} tokens={TOKENS} "
        f"| row_tile={ROW_TILE}",
        flush=True,
    )

    reader = GGUFReader(str(DIFFUSION_MODEL_PATH), mode="r")
    tensor = next((item for item in reader.tensors if item.name == TENSOR_NAME), None)
    if tensor is None:
        raise KeyError(f"Checkpoint tensor not found: {TENSOR_NAME}")
    if tensor.tensor_type != GGMLQuantizationType.Q4_K:
        raise TypeError(f"Expected Q4_K, got {tensor.tensor_type}")

    raw = np.asarray(tensor.data).reshape(-1)
    expected_bytes = OUT_FEATURES * (IN_FEATURES // 256) * 144
    if raw.size != expected_bytes:
        raise ValueError(f"Unexpected tensor bytes: {raw.size} != {expected_bytes}")

    packed = torch.from_numpy(raw.copy()).to(device="cuda").reshape(
        OUT_FEATURES, (IN_FEATURES // 256) * 144
    )
    x = torch.randn((TOKENS, IN_FEATURES), device="cuda", dtype=torch.float32)

    print("RUN | production CUDA decode + F.linear", flush=True)
    production_fn = lambda: _project_q4k(
        x, tensor, OUT_FEATURES, IN_FEATURES, "benchmark", ROW_TILE
    )
    production, production_peak = measure(production_fn)
    reference = production_fn()
    torch.cuda.synchronize()
    print(
        f"PRODUCTION | median={production:.4f}s peak={production_peak:.0f}MiB",
        flush=True,
    )

    print("RUN | fused Triton Q4_K", flush=True)
    triton_fn = lambda: q4k_linear(packed, x)
    fused, fused_peak = measure(triton_fn)
    candidate = triton_fn()
    torch.cuda.synchronize()

    diff = (candidate - reference).abs()
    max_abs = float(diff.max().item())
    mean_abs = float(diff.mean().item())
    rms = float(diff.square().mean().sqrt().item())
    cosine = float(torch.nn.functional.cosine_similarity(
        candidate.reshape(1, -1), reference.reshape(1, -1)
    ).item())
    speedup = production / fused if fused else 0.0
    print(
        f"TRITON | median={fused:.4f}s peak={fused_peak:.0f}MiB "
        f"speedup={speedup:.2f}x",
        flush=True,
    )
    print(
        f"PARITY | max={max_abs:.6g} mean={mean_abs:.6g} "
        f"rms={rms:.6g} cosine={cosine:.9f}",
        flush=True,
    )
    print(
        "RESULT | "
        + ("candidate faster; inspect parity before considering integration"
           if speedup > 1.05 and cosine > 0.99999
           else "no production change; fused path did not clear speed/parity gate"),
        flush=True,
    )

    del candidate, reference, packed, x, tensor, reader
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
