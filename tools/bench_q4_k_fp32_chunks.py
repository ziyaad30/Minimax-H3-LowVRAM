#!/usr/bin/env python3
"""Benchmark FP32 Q4_K projection streaming across row chunks and token counts."""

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
TOKEN_COUNTS = (4, 64)
ROW_CHUNKS = (64, 128, 256, 512)
SEED = 20261212
TARGETS = {
    "blocks.0.attn.qkv_proj.weight": (21504, 5376),
    "blocks.0.attn.out_proj.weight": (5376, 7168),
    "blocks.0.mlp.fc1.weight": (28672, 5376),
    "blocks.0.mlp.fc2.weight": (5376, 14336),
}


def run_case(weight: torch.Tensor, x: torch.Tensor, row_chunk: int) -> float:
    out_features = weight.shape[0]
    torch.cuda.synchronize()
    start = time.perf_counter()
    for row_start in range(0, out_features, row_chunk):
        chunk = weight[row_start:row_start + row_chunk].to("cuda")
        result = F.linear(x, chunk)
        del result, chunk
    torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1000.0


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    torch.backends.cuda.matmul.allow_tf32 = False
    reader = GGUFReader(MODEL_PATH)
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    results: dict[tuple[int, int], list[float]] = {
        (tokens, chunk): [] for tokens in TOKEN_COUNTS for chunk in ROW_CHUNKS
    }
    decode_total = 0.0
    torch.cuda.reset_peak_memory_stats()

    for name, (out_features, in_features) in TARGETS.items():
        tensor = next((item for item in reader.tensors if item.name == name), None)
        if tensor is None:
            raise KeyError(f"Missing tensor: {name}")
        if tensor.tensor_type != GGMLQuantizationType.Q4_K:
            raise TypeError(f"{name}: expected Q4_K")

        raw = np.asarray(tensor.data).reshape(-1, 144)
        if raw.shape[0] != out_features * (in_features // 256):
            raise ValueError(f"{name}: unexpected GGUF payload shape")

        start = time.perf_counter()
        decoded = Q4_K.dequantize_blocks(raw)
        weight = torch.from_numpy(np.asarray(decoded, dtype=np.float32)).reshape(
            out_features, in_features
        )
        decode_total += (time.perf_counter() - start) * 1000.0

        for token_count in TOKEN_COUNTS:
            x = torch.randn(
                token_count, in_features, generator=generator, dtype=torch.float32
            ).to("cuda")
            for row_chunk in ROW_CHUNKS:
                # Warm up each shape before measuring.
                warm_rows = min(row_chunk, out_features)
                warm_weight = weight[:warm_rows].to("cuda")
                _ = F.linear(x, warm_weight)
                torch.cuda.synchronize()
                del warm_weight
                elapsed = run_case(weight, x, row_chunk)
                results[(token_count, row_chunk)].append(elapsed)
            del x

        del weight, decoded, raw
        gc.collect()
        torch.cuda.empty_cache()

    peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    print("FP32 stream benchmark (milliseconds; four real H3 projections)")
    for token_count in TOKEN_COUNTS:
        fields = []
        for row_chunk in ROW_CHUNKS:
            total = sum(results[(token_count, row_chunk)])
            fields.append(f"rows{row_chunk}={total:.0f}")
        print(f"tokens={token_count}: " + " | ".join(fields))
    print(
        "FP32 stream benchmark: PASS"
        f" | decode_total_ms={decode_total:.0f}"
        f" | peak_vram_mb={peak_mb:.1f}"
        f" | device=cuda"
    )


if __name__ == "__main__":
    main()
