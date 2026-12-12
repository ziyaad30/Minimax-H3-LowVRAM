"""Full QKV projection benchmark using the configured real MiniMax-H3 GGUF.

Run:
    python tests/benchmark_q4k_full_projection.py

Unlike the tile microbenchmark, this measures every output row for each tile
size. Production code and settings are not modified.
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
from gguf import GGUFReader, GGMLQuantizationType

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from management.settings import DIFFUSION_MODEL_PATH
from studio.transformer import _project_q4k

TILE_SIZES = (128, 256, 512)
TOKEN_COUNTS = (64, 256, 512, 1024)
REPEATS = 2


def main() -> int:
    if not torch.cuda.is_available():
        print("H3_Q4K_FULL | skipped | CUDA unavailable")
        return 2
    if not DIFFUSION_MODEL_PATH.is_file():
        print(f"H3_Q4K_FULL | error | missing checkpoint: {DIFFUSION_MODEL_PATH}")
        return 2

    reader = GGUFReader(str(DIFFUSION_MODEL_PATH), mode="r")
    try:
        tensor = next(
            (item for item in reader.tensors
             if item.name == "blocks.0.attn.qkv_proj.weight"),
            None,
        )
        if tensor is None or tensor.tensor_type != GGMLQuantizationType.Q4_K:
            raise RuntimeError("Real QKV Q4_K tensor missing or wrong type")

        out_features, in_features = 21504, 5376
        raw = np.asarray(tensor.data).reshape(-1, 144)
        if raw.shape[0] != out_features * (in_features // 256):
            raise RuntimeError(f"Unexpected QKV storage shape: {raw.shape}")

        torch.manual_seed(2026)
        results = []
        print(
            "H3_Q4K_FULL | starting | "
            + json.dumps({
                "gpu": torch.cuda.get_device_name(0),
                "projection_rows": out_features,
                "input_width": in_features,
                "tile_sizes": TILE_SIZES,
                "tokens": TOKEN_COUNTS,
                "repeats": REPEATS,
                "note": "Full projection; includes all tile decodes, copies and GEMMs.",
            }, separators=(",", ":")),
            flush=True,
        )

        for tokens in TOKEN_COUNTS:
            x = torch.randn((tokens, in_features), device="cuda", dtype=torch.float32)
            # Keep the exact same activation tensor for all tile sizes.
            for tile in TILE_SIZES:
                times = []
                peak_before = torch.cuda.max_memory_allocated()
                for iteration in range(REPEATS + 1):
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    y = _project_q4k(
                        x, tensor, out_features, in_features,
                        "full QKV benchmark", tile,
                    )
                    torch.cuda.synchronize()
                    elapsed = (time.perf_counter() - start) * 1000.0
                    if iteration:
                        times.append(elapsed)
                    del y
                    torch.cuda.empty_cache()
                results.append({
                    "tokens": tokens,
                    "tile_rows": tile,
                    "full_projection_median_ms": round(statistics.median(times), 2),
                    "peak_cuda_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
                })
                torch.cuda.reset_peak_memory_stats()
            del x
            torch.cuda.empty_cache()

        print("H3_Q4K_FULL | results | " + json.dumps(results, separators=(",", ":")))
        print("H3_Q4K_FULL | complete")
        return 0
    finally:
        del reader


if __name__ == "__main__":
    raise SystemExit(main())
