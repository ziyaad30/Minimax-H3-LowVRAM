#!/usr/bin/env python3
"""Separate Q4_K decode and GEMM timing for the real MLP-FC2 tensor.

Run directly from PyCharm. Diagnostic only: no generation, no file writes,
and no production changes.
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
import torch.nn.functional as F
from gguf import GGUFReader, GGMLQuantizationType

from management.settings import DIFFUSION_MODEL_PATH
from studio.transformer import _decode_q4k_cuda

TENSOR_NAME = "blocks.0.mlp.fc2.weight"
OUT_FEATURES = 5376
IN_FEATURES = 14336
TOKEN_COUNTS = (7000, 7168, 7300, 7500, 7700, 7900)
ROW_TILES = (256, 512, 768, 1024)
REPEATS = 3


def timed_projection(x, raw, tile):
    blocks_per_row = IN_FEATURES // 256
    activation = x.float()
    output = torch.empty(
        (x.shape[0], OUT_FEATURES), device="cuda", dtype=torch.float32
    )
    decode_seconds = 0.0
    gemm_seconds = 0.0

    for row0 in range(0, OUT_FEATURES, tile):
        row1 = min(row0 + tile, OUT_FEATURES)
        b0, b1 = row0 * blocks_per_row, row1 * blocks_per_row

        torch.cuda.synchronize()
        start = time.perf_counter()
        weight = _decode_q4k_cuda(raw[b0:b1], row1 - row0, IN_FEATURES)
        torch.cuda.synchronize()
        decode_seconds += time.perf_counter() - start

        start = time.perf_counter()
        output[:, row0:row1].copy_(F.linear(activation, weight))
        torch.cuda.synchronize()
        gemm_seconds += time.perf_counter() - start
        del weight

    del output, activation
    gc.collect()
    torch.cuda.empty_cache()
    return decode_seconds, gemm_seconds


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
    raw = np.asarray(tensor.data).reshape(-1, 144)

    for tokens in TOKEN_COUNTS:
        x = torch.randn((tokens, IN_FEATURES), device="cuda", dtype=torch.float32)
        measurements = {tile: {"decode": [], "gemm": []} for tile in ROW_TILES}
        print(f"SECTION | tokens={tokens}", flush=True)

        # Rotate tile order on every repetition to reduce fixed-order bias.
        for repeat in range(REPEATS):
            offset = repeat % len(ROW_TILES)
            order = ROW_TILES[offset:] + ROW_TILES[:offset]
            for tile in order:
                decode_s, gemm_s = timed_projection(x, raw, tile)
                measurements[tile]["decode"].append(decode_s)
                measurements[tile]["gemm"].append(gemm_s)

        for tile in ROW_TILES:
            decode = sorted(measurements[tile]["decode"])
            gemm = sorted(measurements[tile]["gemm"])
            d = decode[len(decode) // 2]
            g = gemm[len(gemm) // 2]
            print(
                f"TILE | rows={tile} decode={d:.3f}s "
                f"gemm={g:.3f}s total={d + g:.3f}s",
                flush=True,
            )
        del x
        gc.collect()
        torch.cuda.empty_cache()

    del raw, tensor, reader
    print("RESULT | decode-vs-GEMM diagnostic only; production unchanged", flush=True)


if __name__ == "__main__":
    main()
