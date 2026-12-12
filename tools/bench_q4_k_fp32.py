#!/usr/bin/env python3
"""Full-matrix FP32 baseline for real MiniMax-H3 Q4_K projections.

Weights are dequantized once to FP32 host memory, then streamed to CUDA in
output-row chunks. This deliberately measures the FP32 route without requiring
the entire matrix to fit in 4 GB VRAM.
"""

from __future__ import annotations

import gc
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from gguf import GGUFReader, GGMLQuantizationType
from gguf.quants import Q4_K


MODEL_PATH = Path(
    r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models"
    r"\minimax_h3_fl2va_pruned-Q4_K.gguf"
)
TOKEN_COUNT = 4
ROW_CHUNK = 128
SEED = 20261212
TARGETS = {
    "blocks.0.attn.qkv_proj.weight": (21504, 5376),
    "blocks.0.attn.out_proj.weight": (5376, 7168),
    "blocks.0.mlp.fc1.weight": (28672, 5376),
    "blocks.0.mlp.fc2.weight": (5376, 14336),
}


def benchmark_tensor(reader: GGUFReader, name: str, out_features: int,
                     in_features: int, generator: torch.Generator) -> tuple[float, float]:
    tensor = next((item for item in reader.tensors if item.name == name), None)
    if tensor is None:
        raise KeyError(f"Missing tensor: {name}")
    if tensor.tensor_type != GGMLQuantizationType.Q4_K:
        raise TypeError(f"{name}: expected Q4_K, got {tensor.tensor_type}")

    raw = np.asarray(tensor.data).reshape(-1, 144)
    blocks_per_row = in_features // 256
    if in_features % 256 or raw.shape[0] != out_features * blocks_per_row:
        raise ValueError(f"{name}: GGUF payload shape mismatch")

    start = time.perf_counter()
    decoded = Q4_K.dequantize_blocks(raw)
    weight = torch.from_numpy(np.asarray(decoded, dtype=np.float32)).reshape(
        out_features, in_features
    )
    decode_ms = (time.perf_counter() - start) * 1000.0

    x = torch.randn(TOKEN_COUNT, in_features, generator=generator).to(
        device="cuda", dtype=torch.float32
    )

    # Warm up CUDA/cuBLAS on the first chunk, then time all output rows.
    first = weight[:ROW_CHUNK].to("cuda")
    _ = F.linear(x, first)
    torch.cuda.synchronize()
    del first

    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    start_event.record()
    for row_start in range(0, out_features, ROW_CHUNK):
        row_end = min(row_start + ROW_CHUNK, out_features)
        chunk = weight[row_start:row_end].to("cuda", non_blocking=False)
        _ = F.linear(x, chunk)
        del chunk
    end_event.record()
    end_event.synchronize()
    linear_ms = start_event.elapsed_time(end_event)

    del weight, decoded, raw, x
    gc.collect()
    torch.cuda.empty_cache()
    return decode_ms, linear_ms


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the FP32 GPU baseline")
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    torch.backends.cuda.matmul.allow_tf32 = False
    reader = GGUFReader(MODEL_PATH)
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    torch.cuda.reset_peak_memory_stats()
    total_decode = 0.0
    total_linear = 0.0

    for name, (out_features, in_features) in TARGETS.items():
        decode_ms, linear_ms = benchmark_tensor(
            reader, name, out_features, in_features, generator
        )
        total_decode += decode_ms
        total_linear += linear_ms
        print(
            f"{name}: decode_fp32={decode_ms:.0f}ms"
            f" | cuda_linear={linear_ms:.0f}ms"
        )

    peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    print(
        "H3 FP32 baseline: PASS"
        f" | tensors={len(TARGETS)} | tokens={TOKEN_COUNT}"
        f" | row_chunk={ROW_CHUNK} | decode_total={total_decode:.0f}ms"
        f" | linear_total={total_linear:.0f}ms | peak_vram_mb={peak_mb:.1f}"
    )


if __name__ == "__main__":
    main()
