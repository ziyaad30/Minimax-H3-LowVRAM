#!/usr/bin/env python3
"""Benchmark Q4_K row tiles across every H3 transformer projection.

Run directly from PyCharm. Real GGUF tensors, real production CUDA decoder,
one projection at a time, no generation, no writes, no production changes.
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

# name, output rows, input columns
PROJECTIONS = (
    ("blocks.0.attn.qkv_proj.weight", 21504, 5376),
    ("blocks.0.attn.out_proj.weight", 5376, 7168),
    ("blocks.0.mlp.fc1.weight", 28672, 5376),
    ("blocks.0.mlp.fc2.weight", 5376, 14336),
)
TOKEN_COUNTS = (7000, 7700)
ROW_TILES = (256, 512, 768, 1024)
REPEATS = 3


def run_once(x, tensor, out_features, in_features, name, tile):
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    result = _project_q4k(
        x, tensor, out_features, in_features, name, tile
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
        f"CONFIG | {torch.cuda.get_device_name(0)} | "
        f"tokens={TOKEN_COUNTS} tiles={ROW_TILES} repeats={REPEATS}",
        flush=True,
    )
    reader = GGUFReader(str(DIFFUSION_MODEL_PATH), mode="r")
    tensors = {item.name: item for item in reader.tensors}

    for tensor_name, out_features, in_features in PROJECTIONS:
        tensor = tensors.get(tensor_name)
        if tensor is None:
            raise KeyError(f"Missing checkpoint tensor: {tensor_name}")
        if tensor.tensor_type != GGMLQuantizationType.Q4_K:
            raise TypeError(f"{tensor_name}: expected Q4_K, got {tensor.tensor_type}")

        print(
            f"PROJECTION | {tensor_name} | weight={out_features}x{in_features}",
            flush=True,
        )
        for tokens in TOKEN_COUNTS:
            x = torch.randn((tokens, in_features), device="cuda", dtype=torch.float32)
            samples = {tile: [] for tile in ROW_TILES}
            peaks = {tile: [] for tile in ROW_TILES}
            print(f"SECTION | tokens={tokens}", flush=True)

            for tile in ROW_TILES:
                try:
                    elapsed, _ = run_once(
                        x, tensor, out_features, in_features, tensor_name, tile
                    )
                    print(f"WARMUP | rows={tile} time={elapsed:.3f}s", flush=True)
                except torch.cuda.OutOfMemoryError:
                    print(f"WARMUP | rows={tile} OOM", flush=True)
                    torch.cuda.empty_cache()

            for repeat in range(REPEATS):
                offset = repeat % len(ROW_TILES)
                order = ROW_TILES[offset:] + ROW_TILES[:offset]
                for tile in order:
                    try:
                        elapsed, peak = run_once(
                            x, tensor, out_features, in_features, tensor_name, tile
                        )
                        samples[tile].append(elapsed)
                        peaks[tile].append(peak)
                    except torch.cuda.OutOfMemoryError:
                        samples[tile].append(float("inf"))
                        print(f"TILE | rows={tile} OOM", flush=True)
                        gc.collect()
                        torch.cuda.empty_cache()

            medians = {}
            for tile in ROW_TILES:
                values = sorted(samples[tile])
                valid = [value for value in values if value != float("inf")]
                if not valid:
                    print(f"TILE | rows={tile} OOM all runs", flush=True)
                    continue
                median = valid[len(valid) // 2]
                medians[tile] = median
                print(
                    f"TILE | rows={tile} median={median:.3f}s "
                    f"min={min(valid):.3f}s max={max(valid):.3f}s "
                    f"peak={max(peaks[tile]):.0f}MiB runs={len(valid)}/{REPEATS}",
                    flush=True,
                )

            if medians:
                fastest = min(medians, key=medians.get)
                baseline = medians.get(512)
                comparison = f" vs_512={baseline / medians[fastest]:.2f}x" if baseline else ""
                print(
                    f"BEST | rows={fastest} time={medians[fastest]:.3f}s{comparison}",
                    flush=True,
                )
            del x
            gc.collect()
            torch.cuda.empty_cache()

    del tensors, reader
    print("RESULT | all-projection benchmark only; production unchanged", flush=True)


if __name__ == "__main__":
    main()
