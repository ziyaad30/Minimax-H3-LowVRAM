"""Focused GTX 1650 Q4_K projection microbenchmark.

Run from the repository root:
    python tests/benchmark_q4k_projection.py

Read-only: benchmarks real Q4_K bytes from the configured GGUF. Does not
change production settings or write model/intermediate files.
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from gguf import GGUFReader, GGMLQuantizationType

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from management.settings import DIFFUSION_MODEL_PATH
from studio.transformer import _decode_q4k_cuda

Q4_VALUES = 256
Q4_BYTES = 144
TILE_ROWS = (128, 256, 512)
TOKEN_COUNTS = (64, 256, 512, 1024)
REPEATS = 3


def median_ms(samples: list[float]) -> float:
    return round(statistics.median(samples), 3)


def time_decode(raw: np.ndarray, rows: int, width: int) -> tuple[torch.Tensor, float]:
    samples = []
    decoded = None
    for iteration in range(REPEATS + 1):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        decoded = _decode_q4k_cuda(raw, rows, width)
        end.record()
        end.synchronize()
        if iteration:
            samples.append(start.elapsed_time(end))
        if iteration != REPEATS:
            del decoded
    assert decoded is not None
    return decoded, median_ms(samples)


def time_gemm(x: torch.Tensor, weight: torch.Tensor) -> float:
    samples = []
    for iteration in range(REPEATS + 1):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        result = F.linear(x, weight)
        end.record()
        end.synchronize()
        if iteration:
            samples.append(start.elapsed_time(end))
        del result
    return median_ms(samples)


def main() -> int:
    if not torch.cuda.is_available():
        print("H3_Q4K_BENCH | skipped | CUDA unavailable")
        return 2
    if not DIFFUSION_MODEL_PATH.is_file():
        print(f"H3_Q4K_BENCH | error | missing checkpoint: {DIFFUSION_MODEL_PATH}")
        return 2

    reader = GGUFReader(str(DIFFUSION_MODEL_PATH), mode="r")
    try:
        tensor = next(
            (item for item in reader.tensors
             if item.name == "blocks.0.attn.qkv_proj.weight"),
            None,
        )
        if tensor is None or tensor.tensor_type != GGMLQuantizationType.Q4_K:
            raise RuntimeError("blocks.0.attn.qkv_proj.weight is missing or not Q4_K")

        width = 5376
        raw_all = np.asarray(tensor.data).reshape(-1, Q4_BYTES)
        blocks_per_row = width // Q4_VALUES
        gpu_name = torch.cuda.get_device_name(0)
        print(
            "H3_Q4K_BENCH | starting | "
            + json.dumps({
                "gpu": gpu_name,
                "checkpoint_gib": round(DIFFUSION_MODEL_PATH.stat().st_size / 2**30, 2),
                "projection": "blocks.0.attn.qkv_proj.weight",
                "tile_rows": TILE_ROWS,
                "tokens": TOKEN_COUNTS,
                "repeats": REPEATS,
            }, separators=(",", ":")),
            flush=True,
        )

        results = []
        for rows in TILE_ROWS:
            raw = raw_all[:rows * blocks_per_row]
            weight, decode_ms = time_decode(raw, rows, width)
            for tokens in TOKEN_COUNTS:
                torch.manual_seed(1234)
                x = torch.randn((tokens, width), device="cuda", dtype=torch.float32)
                gemm_ms = time_gemm(x, weight)
                results.append({
                    "rows": rows,
                    "tokens": tokens,
                    "decode_ms": decode_ms,
                    "gemm_ms": gemm_ms,
                    "decode_gemm_ratio": round(decode_ms / max(gemm_ms, 1e-9), 2),
                    "combined_ms": round(decode_ms + gemm_ms, 3),
                })
                del x
            del weight, raw
            torch.cuda.empty_cache()

        print("H3_Q4K_BENCH | results | " + json.dumps(results, separators=(",", ":")))
        print("H3_Q4K_BENCH | complete")
        return 0
    finally:
        del reader


if __name__ == "__main__":
    raise SystemExit(main())
