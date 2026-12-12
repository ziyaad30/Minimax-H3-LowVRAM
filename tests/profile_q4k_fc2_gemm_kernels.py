#!/usr/bin/env python3
"""Profile fast/slow FC2 GEMM shapes and print only the dominant CUDA kernels.

Run directly from PyCharm. Uses the real checkpoint tensor, decodes it once,
and profiles one GEMM per case. No production files or model weights are changed.
"""
from __future__ import annotations

import gc
import sys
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
DECODE_TILE = 512
CASES = (
    (7000, 512, "fast"),
    (7000, 768, "slow"),
    (7168, 128, "fast"),
    (7168, 512, "slow"),
    (7300, 896, "fast"),
    (7300, 512, "slow"),
    (7500, 384, "fast"),
    (7500, 1024, "slow"),
    (7700, 256, "fast"),
    (7700, 768, "slow"),
    (7900, 512, "fast"),
    (7900, 1792, "slow"),
)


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


def profile_case(x: torch.Tensor, weight: torch.Tensor, tile: int, label: str) -> None:
    # Warm up this exact matrix shape before profiling.
    y = F.linear(x, weight[:tile])
    torch.cuda.synchronize()
    del y

    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ],
        record_shapes=False,
        profile_memory=False,
    ) as prof:
        y = F.linear(x, weight[:tile])
        torch.cuda.synchronize()
    del y

    events = sorted(
        prof.key_averages(),
        key=lambda event: getattr(event, "self_device_time_total", 0.0),
        reverse=True,
    )
    print(
        f"CASE | tokens={x.shape[0]} rows={tile} class={label}",
        flush=True,
    )
    shown = 0
    for event in events:
        cuda_ms = getattr(event, "self_device_time_total", 0.0) / 1000.0
        if cuda_ms <= 0:
            continue
        print(
            f"KERNEL | cuda_ms={cuda_ms:.3f} calls={event.count} "
            f"name={event.key[:180]}",
            flush=True,
        )
        shown += 1
        if shown == 3:
            break
    if shown == 0:
        print("KERNEL | no CUDA kernel events reported", flush=True)


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if not DIFFUSION_MODEL_PATH.is_file():
        raise FileNotFoundError(DIFFUSION_MODEL_PATH)

    print(
        f"CONFIG | {torch.cuda.get_device_name(0)} | {TENSOR_NAME} "
        f"| cases={len(CASES)} | profiler=CUDA",
        flush=True,
    )
    reader = GGUFReader(str(DIFFUSION_MODEL_PATH), mode="r")
    tensor = next((item for item in reader.tensors if item.name == TENSOR_NAME), None)
    if tensor is None:
        raise KeyError(f"Checkpoint tensor not found: {TENSOR_NAME}")
    if tensor.tensor_type != GGMLQuantizationType.Q4_K:
        raise TypeError(f"Expected Q4_K, got {tensor.tensor_type}")

    raw = np.asarray(tensor.data).reshape(-1, 144)
    print("STAGE | decode FC2 weight", flush=True)
    weight = decode_weight(raw)
    print(
        f"READY | weight={weight.numel() * weight.element_size() / 2**20:.0f}MiB",
        flush=True,
    )

    for tokens, tile, label in CASES:
        x = torch.randn((tokens, IN_FEATURES), device="cuda", dtype=torch.float32)
        profile_case(x, weight, tile, label)
        del x
        gc.collect()
        torch.cuda.empty_cache()

    del weight, raw, tensor, reader
    gc.collect()
    torch.cuda.empty_cache()
    print("RESULT | FC2 GEMM kernel profile complete; production unchanged", flush=True)


if __name__ == "__main__":
    main()
