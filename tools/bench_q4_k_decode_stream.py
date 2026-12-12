#!/usr/bin/env python3
"""Benchmark row-chunked Q4_K decode + FP32 CUDA linear on real H3 weights.

Unlike the residency benchmark, this never materializes a complete FP32
projection. Each output-row tile is decoded, copied to CUDA, multiplied, and
released before the next tile. Temporary engineering tool only.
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
BLOCK_ID = 0
TOKEN_COUNTS = (4, 64)
ROW_CHUNKS = (128, 256, 512)
SEED = 20261212
TARGETS = {
    "attn.qkv_proj.weight": (21504, 5376),
    "attn.out_proj.weight": (5376, 7168),
    "mlp.fc1.weight": (28672, 5376),
    "mlp.fc2.weight": (5376, 14336),
}


def run_projection(raw: np.ndarray, out_features: int, in_features: int,
                   tokens: int, row_chunk: int, generator: torch.Generator
                   ) -> tuple[float, float]:
    blocks_per_row = in_features // 256
    x = torch.randn(tokens, in_features, generator=generator, dtype=torch.float32).cuda()
    decode_ms = 0.0
    torch.cuda.synchronize()
    total_start = time.perf_counter()

    for row_start in range(0, out_features, row_chunk):
        row_end = min(row_start + row_chunk, out_features)
        block_start = row_start * blocks_per_row
        block_end = row_end * blocks_per_row

        start = time.perf_counter()
        decoded = Q4_K.dequantize_blocks(raw[block_start:block_end])
        weight_np = np.asarray(decoded, dtype=np.float32).reshape(
            row_end - row_start, in_features
        )
        weight = torch.from_numpy(weight_np)
        decode_ms += (time.perf_counter() - start) * 1000.0

        weight_cuda = weight.cuda()
        result = F.linear(x, weight_cuda)
        del result, weight_cuda, weight, weight_np, decoded

    torch.cuda.synchronize()
    total_ms = (time.perf_counter() - total_start) * 1000.0
    del x
    return decode_ms, total_ms


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    torch.backends.cuda.matmul.allow_tf32 = False
    reader = GGUFReader(MODEL_PATH)
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    # Exclude CUDA context creation and first-kernel startup from measurements.
    warm_x = torch.randn(4, 256, device="cuda", dtype=torch.float32)
    warm_w = torch.randn(128, 256, device="cuda", dtype=torch.float32)
    _ = F.linear(warm_x, warm_w)
    torch.cuda.synchronize()
    del warm_x, warm_w
    torch.cuda.reset_peak_memory_stats()

    print("H3 streamed Q4_K -> FP32 benchmark (ms; block 0; four projections)")
    for tokens in TOKEN_COUNTS:
        fields = []
        for row_chunk in ROW_CHUNKS:
            decode_total = 0.0
            total_total = 0.0
            for suffix, (out_features, in_features) in TARGETS.items():
                name = f"blocks.{BLOCK_ID}.{suffix}"
                tensor = next((item for item in reader.tensors if item.name == name), None)
                if tensor is None:
                    raise KeyError(f"Missing tensor: {name}")
                if tensor.tensor_type != GGMLQuantizationType.Q4_K:
                    raise TypeError(f"{name}: expected Q4_K")
                raw = np.asarray(tensor.data).reshape(-1, 144)
                expected = out_features * (in_features // 256)
                if in_features % 256 or raw.shape[0] != expected:
                    raise ValueError(f"{name}: unexpected GGUF payload shape")

                decoded_ms, total_ms = run_projection(
                    raw, out_features, in_features, tokens, row_chunk, generator
                )
                decode_total += decoded_ms
                total_total += total_ms
                del raw
            fields.append(
                f"rows{row_chunk}=decode{decode_total:.0f}/total{total_total:.0f}"
            )
            gc.collect()
            torch.cuda.empty_cache()
        print(f"tokens={tokens}: " + " | ".join(fields))

    peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    print(
        "H3 streamed decode: PASS"
        f" | block={BLOCK_ID} | matrices={len(TARGETS)}"
        f" | row_chunks={','.join(map(str, ROW_CHUNKS))}"
        f" | peak_vram_mb={peak_mb:.1f}"
    )


if __name__ == "__main__":
    main()
