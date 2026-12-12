#!/usr/bin/env python3
"""Full FC2 tile/orientation sweep using a pre-decoded real Q4_K weight.

Compares F.linear(X, W) with (W @ X.T).T for every output row tile.
Run directly from PyCharm. No production changes and no files are written.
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
ROW_TILES = (128, 256, 384, 512, 640, 768, 896, 1024, 1280, 1536, 1792, 2048, 2688, 5376)
REPEATS = 5
DECODE_TILE = 512
SEED = 87231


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


def project(x: torch.Tensor, weight: torch.Tensor, tile: int, orientation: str) -> float:
    output = torch.empty((x.shape[0], OUT_FEATURES), device="cuda", dtype=torch.float32)
    xt = x.transpose(0, 1) if orientation == "W_XT" else None
    torch.cuda.synchronize()
    start = time.perf_counter()
    for row0 in range(0, OUT_FEATURES, tile):
        row1 = min(row0 + tile, OUT_FEATURES)
        w = weight[row0:row1]
        if orientation == "LINEAR":
            part = F.linear(x, w)
        else:
            part = torch.mm(w, xt).transpose(0, 1)
        output[:, row0:row1].copy_(part)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    del output, xt
    return elapsed


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if not DIFFUSION_MODEL_PATH.is_file():
        raise FileNotFoundError(DIFFUSION_MODEL_PATH)

    print(
        f"CONFIG | {torch.cuda.get_device_name(0)} | {TENSOR_NAME} "
        f"| tokens={TOKEN_COUNTS} | tiles={ROW_TILES} | repeats={REPEATS}",
        flush=True,
    )
    reader = GGUFReader(str(DIFFUSION_MODEL_PATH), mode="r")
    tensor = next((item for item in reader.tensors if item.name == TENSOR_NAME), None)
    if tensor is None:
        raise KeyError(f"Checkpoint tensor not found: {TENSOR_NAME}")
    if tensor.tensor_type != GGMLQuantizationType.Q4_K:
        raise TypeError(f"Expected Q4_K, got {tensor.tensor_type}")

    raw = np.asarray(tensor.data).reshape(-1, 144)
    print("STAGE | decode FC2 weight once", flush=True)
    weight = decode_weight(raw)
    print(f"READY | weight={weight.numel() * weight.element_size() / 2**20:.0f}MiB", flush=True)

    for tokens in TOKEN_COUNTS:
        x = torch.randn((tokens, IN_FEATURES), device="cuda", dtype=torch.float32)
        samples = {(tile, orient): [] for tile in ROW_TILES for orient in ("LINEAR", "W_XT")}
        print(f"SECTION | tokens={tokens}", flush=True)

        # Warm both paths for each tile, then measure in randomized order.
        for tile in ROW_TILES:
            for orient in ("LINEAR", "W_XT"):
                elapsed = project(x, weight, tile, orient)
                print(
                    f"WARMUP | rows={tile} orientation={orient} time={elapsed:.3f}s",
                    flush=True,
                )

        for repeat in range(REPEATS):
            jobs = [(tile, orient) for tile in ROW_TILES for orient in ("LINEAR", "W_XT")]
            random.Random(SEED + repeat).shuffle(jobs)
            for tile, orient in jobs:
                samples[(tile, orient)].append(project(x, weight, tile, orient))

        results = []
        for tile in ROW_TILES:
            for orient in ("LINEAR", "W_XT"):
                values = sorted(samples[(tile, orient)])
                median = values[len(values) // 2]
                results.append((median, tile, orient))
                print(
                    f"RESULT | rows={tile} orientation={orient} median={median:.3f}s "
                    f"min={values[0]:.3f}s max={values[-1]:.3f}s",
                    flush=True,
                )

        best = min(results)
        print(
            f"BEST | rows={best[1]} orientation={best[2]} time={best[0]:.3f}s",
            flush=True,
        )
        del x
        gc.collect()
        torch.cuda.empty_cache()

    del weight, raw, tensor, reader
    gc.collect()
    torch.cuda.empty_cache()
    print("RESULT | full FC2 tile/orientation sweep complete; production unchanged", flush=True)


if __name__ == "__main__":
    main()
