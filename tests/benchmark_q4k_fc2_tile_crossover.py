#!/usr/bin/env python3
"""Focused MLP-FC2 Q4_K row-tile crossover benchmark.

Run directly from PyCharm. Real checkpoint tensor and production CUDA decoder.
No generation, no writes, no production changes.
"""
from __future__ import annotations

import gc
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from gguf import GGUFReader, GGMLQuantizationType

from management.settings import DIFFUSION_MODEL_PATH
from studio.transformer import _project_q4k

TENSOR_NAME = "blocks.0.mlp.fc2.weight"
OUT_FEATURES = 5376
IN_FEATURES = 14336
TOKEN_COUNTS = (7000, 7168, 7300, 7500, 7700, 7900)
ROW_TILES = (256, 512, 768, 1024)
REPEATS = 7


def run_once(x, tensor, tile):
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    result = _project_q4k(
        x, tensor, OUT_FEATURES, IN_FEATURES, "MLP-FC2", tile
    )
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated() / 2**20
    del result
    gc.collect()
    torch.cuda.empty_cache()
    return elapsed, peak


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if not DIFFUSION_MODEL_PATH.is_file():
        raise FileNotFoundError(DIFFUSION_MODEL_PATH)

    print(
        f"CONFIG | {torch.cuda.get_device_name(0)} | {TENSOR_NAME} "
        f"| weight={OUT_FEATURES}x{IN_FEATURES} "
        f"| tokens={TOKEN_COUNTS} tiles={ROW_TILES} repeats={REPEATS}",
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
        samples = {tile: [] for tile in ROW_TILES}
        peaks = {tile: [] for tile in ROW_TILES}
        print(f"SECTION | tokens={tokens}", flush=True)

        for tile in ROW_TILES:
            elapsed, _ = run_once(x, tensor, tile)
            print(f"WARMUP | rows={tile} time={elapsed:.3f}s", flush=True)

        for repeat in range(REPEATS):
            offset = repeat % len(ROW_TILES)
            order = ROW_TILES[offset:] + ROW_TILES[:offset]
            for tile in order:
                try:
                    elapsed, peak = run_once(x, tensor, tile)
                    samples[tile].append(elapsed)
                    peaks[tile].append(peak)
                except torch.cuda.OutOfMemoryError:
                    samples[tile].append(float("inf"))
                    print(f"TILE | rows={tile} OOM", flush=True)
                    gc.collect()
                    torch.cuda.empty_cache()

        medians = {}
        for tile in ROW_TILES:
            valid = sorted(v for v in samples[tile] if v != float("inf"))
            if not valid:
                print(f"TILE | rows={tile} OOM all runs", flush=True)
                continue
            median = valid[len(valid) // 2]
            medians[tile] = median
            print(
                f"TILE | rows={tile} median={median:.3f}s "
                f"min={valid[0]:.3f}s max={valid[-1]:.3f}s "
                f"peak={max(peaks[tile]):.0f}MiB runs={len(valid)}/{REPEATS} "
                f"samples={','.join(f'{v:.3f}' for v in samples[tile] if v != float('inf'))}",
                flush=True,
            )

        if medians:
            fastest = min(medians, key=medians.get)
            print(
                f"BEST | rows={fastest} time={medians[fastest]:.3f}s "
                f"vs_256={medians.get(256, float('nan')) / medians[fastest]:.2f}x "
                f"vs_512={medians.get(512, float('nan')) / medians[fastest]:.2f}x "
                f"vs_1024={medians.get(1024, float('nan')) / medians[fastest]:.2f}x",
                flush=True,
            )
        del x
        gc.collect()
        torch.cuda.empty_cache()

    del tensor, reader
    print("RESULT | MLP-FC2 crossover only; production unchanged", flush=True)


if __name__ == "__main__":
    main()
