#!/usr/bin/env python3
"""Measure one complete H3 transformer block with FP32 weights resident in RAM.

This is a temporary engineering benchmark, not application code. It keeps all
four block-0 Q4_K projection matrices decoded in FP32 host memory at once and
streams 512 output rows per CUDA operation.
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
ROW_CHUNK = 512
TARGETS = {
    "attn.qkv_proj.weight": (21504, 5376),
    "attn.out_proj.weight": (5376, 7168),
    "mlp.fc1.weight": (28672, 5376),
    "mlp.fc2.weight": (5376, 14336),
}


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    torch.backends.cuda.matmul.allow_tf32 = False
    reader = GGUFReader(MODEL_PATH)
    decoded_weights: dict[str, torch.Tensor] = {}
    decode_ms = 0.0
    total_bytes = 0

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

        start = time.perf_counter()
        decoded = Q4_K.dequantize_blocks(raw)
        fp32 = np.asarray(decoded, dtype=np.float32).reshape(out_features, in_features)
        decoded_weights[suffix] = torch.from_numpy(fp32)
        decode_ms += (time.perf_counter() - start) * 1000.0
        total_bytes += fp32.nbytes
        del raw, decoded, fp32

    generator = torch.Generator(device="cpu").manual_seed(20261212)
    timings: dict[int, float] = {}
    torch.cuda.reset_peak_memory_stats()

    for token_count in TOKEN_COUNTS:
        total_ms = 0.0
        for suffix, weight in decoded_weights.items():
            x = torch.randn(
                token_count, weight.shape[1], generator=generator, dtype=torch.float32
            ).to("cuda")

            # Warm-up the exact streaming shape.
            warm = weight[:ROW_CHUNK].to("cuda")
            _ = F.linear(x, warm)
            torch.cuda.synchronize()
            del warm

            start = time.perf_counter()
            for row_start in range(0, weight.shape[0], ROW_CHUNK):
                chunk = weight[row_start:row_start + ROW_CHUNK].to("cuda")
                result = F.linear(x, chunk)
                del result, chunk
            torch.cuda.synchronize()
            total_ms += (time.perf_counter() - start) * 1000.0
            del x
        timings[token_count] = total_ms

    peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    print(
        "H3 block FP32 residency: PASS"
        f" | block={BLOCK_ID} | matrices={len(decoded_weights)}"
        f" | resident_fp32_gb={total_bytes / (1024 ** 3):.2f}"
        f" | decode_ms={decode_ms:.0f}"
        f" | tokens4_linear_ms={timings[4]:.0f}"
        f" | tokens64_linear_ms={timings[64]:.0f}"
        f" | row_chunk={ROW_CHUNK} | peak_vram_mb={peak_mb:.1f}"
    )
    decoded_weights.clear()
    gc.collect()


if __name__ == "__main__":
    main()
