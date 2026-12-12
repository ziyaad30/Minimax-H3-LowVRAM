#!/usr/bin/env python3
"""Benchmark production Q4_K projection tiles at realistic H3 sequence lengths.

Run directly from PyCharm. Real checkpoint tensor, production CUDA decoder,
no model generation, no writes, and no production changes.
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

TENSOR_NAME = "blocks.0.attn.out_proj.weight"
OUT_FEATURES = 5376
IN_FEATURES = 7168
TOKEN_COUNTS = (2048, 4096, 7700)
ROW_TILES = (256, 512, 1024)
REPEATS = 3


def measure(fn):
    result = fn()
    torch.cuda.synchronize()
    del result
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    samples = []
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

    print(
        f"CONFIG | {torch.cuda.get_device_name(0)} | {TENSOR_NAME} "
        f"| weight={OUT_FEATURES}x{IN_FEATURES} "
        f"| token_counts={TOKEN_COUNTS} | row_tiles={ROW_TILES}",
        flush=True,
    )

    reader = GGUFReader(str(DIFFUSION_MODEL_PATH), mode="r")
    tensor = next((item for item in reader.tensors if item.name == TENSOR_NAME), None)
    if tensor is None:
        raise KeyError(f"Checkpoint tensor not found: {TENSOR_NAME}")
    if tensor.tensor_type != GGMLQuantizationType.Q4_K:
        raise TypeError(f"Expected Q4_K, got {tensor.tensor_type}")

    for tokens in TOKEN_COUNTS:
        x = torch.randn((tokens, IN_FEATURES), device="cuda", dtype=torch.float32)
        print(f"SECTION | tokens={tokens}", flush=True)
        results = []
        for tile in ROW_TILES:
            try:
                fn = lambda: _project_q4k(
                    x, tensor, OUT_FEATURES, IN_FEATURES, "tile benchmark", tile
                )
                elapsed, peak = measure(fn)
                results.append((tile, elapsed, peak))
                print(
                    f"TILE | rows={tile} median={elapsed:.3f}s "
                    f"peak={peak:.0f}MiB",
                    flush=True,
                )
            except torch.cuda.OutOfMemoryError:
                print(f"TILE | rows={tile} OUT_OF_MEMORY", flush=True)
                torch.cuda.empty_cache()
                gc.collect()
        if results:
            fastest = min(results, key=lambda item: item[1])
            baseline = next((item for item in results if item[0] == 512), None)
            if baseline:
                print(
                    f"BEST | rows={fastest[0]} time={fastest[1]:.3f}s "
                    f"vs_512={baseline[1] / fastest[1]:.2f}x",
                    flush=True,
                )
            else:
                print(
                    f"BEST | rows={fastest[0]} time={fastest[1]:.3f}s",
                    flush=True,
                )
        del x
        gc.collect()
        torch.cuda.empty_cache()

    del tensor, reader
    print("RESULT | benchmark only; production unchanged", flush=True)


if __name__ == "__main__":
    main()
