#!/usr/bin/env python3
"""Isolate FC2 GEMM timing with pre-decoded Q4_K weights.

Run directly from PyCharm. Decodes the real checkpoint tensor once into a
resident FP32 weight matrix, then benchmarks only F.linear using row slices.
No generation, no file writes, and no production changes.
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
TOKEN_COUNTS = (7000, 7168, 7300, 7500, 7700, 7900)
ROW_TILES = (256, 512, 768, 1024)
REPEATS = 5
DECODE_TILE = 512
SEED = 30217


def decode_full_weight(raw: np.ndarray) -> torch.Tensor:
    blocks_per_row = IN_FEATURES // 256
    weight = torch.empty(
        (OUT_FEATURES, IN_FEATURES), device="cuda", dtype=torch.float32
    )
    for row0 in range(0, OUT_FEATURES, DECODE_TILE):
        row1 = min(row0 + DECODE_TILE, OUT_FEATURES)
        b0, b1 = row0 * blocks_per_row, row1 * blocks_per_row
        decoded = _decode_q4k_cuda(raw[b0:b1], row1 - row0, IN_FEATURES)
        weight[row0:row1].copy_(decoded)
        del decoded
    torch.cuda.synchronize()
    return weight


def run_projection(x: torch.Tensor, weight: torch.Tensor, tile: int) -> float:
    output = torch.empty(
        (x.shape[0], OUT_FEATURES), device="cuda", dtype=torch.float32
    )
    torch.cuda.synchronize()
    start = time.perf_counter()
    for row0 in range(0, OUT_FEATURES, tile):
        row1 = min(row0 + tile, OUT_FEATURES)
        output[:, row0:row1].copy_(F.linear(x, weight[row0:row1]))
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    del output
    return elapsed


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if not DIFFUSION_MODEL_PATH.is_file():
        raise FileNotFoundError(DIFFUSION_MODEL_PATH)

    torch.manual_seed(SEED)
    random.seed(SEED)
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

    raw = np.asarray(tensor.data).reshape(-1, 144)
    print("STAGE | decoding full FC2 weight once", flush=True)
    weight = decode_full_weight(raw)
    print(
        f"READY | weight_cuda={weight.numel() * weight.element_size() / 2**20:.0f}MiB "
        f"allocated={torch.cuda.memory_allocated() / 2**20:.0f}MiB",
        flush=True,
    )

    for tokens in TOKEN_COUNTS:
        x = torch.randn((tokens, IN_FEATURES), device="cuda", dtype=torch.float32)
        samples = {tile: [] for tile in ROW_TILES}
        print(f"SECTION | tokens={tokens}", flush=True)

        # Warm each shape once before collecting measurements.
        for tile in ROW_TILES:
            elapsed = run_projection(x, weight, tile)
            print(f"WARMUP | rows={tile} gemm={elapsed:.3f}s", flush=True)

        # Rotate the starting point and shuffle the remaining tile order.
        for repeat in range(REPEATS):
            order = list(ROW_TILES)
            random.Random(SEED + repeat).shuffle(order)
            for tile in order:
                samples[tile].append(run_projection(x, weight, tile))

        medians = {}
        for tile in ROW_TILES:
            values = sorted(samples[tile])
            median = values[len(values) // 2]
            medians[tile] = median
            print(
                f"TILE | rows={tile} median={median:.3f}s "
                f"min={values[0]:.3f}s max={values[-1]:.3f}s "
                f"samples={','.join(f'{v:.3f}' for v in samples[tile])}",
                flush=True,
            )

        best = min(medians, key=medians.get)
        print(
            f"BEST | rows={best} time={medians[best]:.3f}s "
            f"spread={max(medians.values()) / min(medians.values()):.2f}x",
            flush=True,
        )
        del x
        gc.collect()
        torch.cuda.empty_cache()

    del weight, raw, tensor, reader
    gc.collect()
    torch.cuda.empty_cache()
    print("RESULT | pre-decoded GEMM-only benchmark; production unchanged", flush=True)


if __name__ == "__main__":
    main()
