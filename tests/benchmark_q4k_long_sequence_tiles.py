#!/usr/bin/env python3
"""Focused Q4_K row-tile crossover benchmark near H3's long-sequence workload.

Run directly from PyCharm. Real checkpoint tensor, production CUDA decoder,
no generation, no writes, and no production changes.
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

TENSOR_NAME = "blocks.0.attn.out_proj.weight"
OUT_FEATURES = 5376
IN_FEATURES = 7168
TOKEN_COUNTS = (7000, 7168, 7300, 7500, 7700, 7900)
ROW_TILES = (512, 768, 1024)
REPEATS = 7


def run_once(x, tensor, tile):
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    result = _project_q4k(
        x, tensor, OUT_FEATURES, IN_FEATURES, "focused tile crossover", tile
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
        f"| tokens={TOKEN_COUNTS} | tiles={ROW_TILES} | repeats={REPEATS}",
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
                elapsed, peak = run_once(x, tensor, tile)
                samples[tile].append(elapsed)
                peaks[tile].append(peak)

        medians = {}
        for tile in ROW_TILES:
            values = sorted(samples[tile])
            medians[tile] = values[len(values) // 2]
            print(
                f"TILE | rows={tile} median={medians[tile]:.3f}s "
                f"min={values[0]:.3f}s max={values[-1]:.3f}s "
                f"peak={max(peaks[tile]):.0f}MiB",
                flush=True,
            )
        fastest = min(medians, key=medians.get)
        print(
            f"BEST | rows={fastest} time={medians[fastest]:.3f}s "
            f"vs_512={medians[512] / medians[fastest]:.2f}x "
            f"vs_768={medians[768] / medians[fastest]:.2f}x",
            flush=True,
        )
        del x
        gc.collect()
        torch.cuda.empty_cache()

    del tensor, reader
    print("RESULT | focused crossover only; production unchanged", flush=True)


if __name__ == "__main__":
    main()
