#!/usr/bin/env python3
"""Focused H3 hot-path benchmarks; diagnostic only, never imported by the app.

Measures the two expensive execution choices visible in the current transformer:
1) The exact production CUDA Q4_K decode + projection across row-tile sizes.
2) Chunked SDPA with current periodic CUDA synchronizations versus one final sync.

Run from the repository root in the H3 environment:
    python tools/test_h3_hotpath.py
Optional:
    python tools/test_h3_hotpath.py --tokens 256 --sequence 2048 --rows 256 --repeats 3
"""
from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from gguf import GGUFReader, GGMLQuantizationType
from studio.transformer import _decode_q4k_cuda

from management.settings import DIFFUSION_MODEL_PATH

BLOCK_BYTES = 144
TARGET = "blocks.0.attn.out_proj.weight"
IN_FEATURES = 7168
OUT_FEATURES = 5376


def median_ms(samples: list[float]) -> float:
    return statistics.median(samples) * 1000.0


def benchmark_q4(reader: GGUFReader, args: argparse.Namespace) -> None:
    tensor = next((t for t in reader.tensors if t.name == TARGET), None)
    if tensor is None:
        raise KeyError(f"Missing benchmark tensor: {TARGET}")
    if tensor.tensor_type != GGMLQuantizationType.Q4_K:
        raise TypeError(f"{TARGET}: expected Q4_K, got {tensor.tensor_type}")

    blocks_per_row = IN_FEATURES // 256
    raw = np.asarray(tensor.data).reshape(-1, BLOCK_BYTES)
    if raw.shape[0] != OUT_FEATURES * blocks_per_row:
        raise ValueError(f"{TARGET}: unexpected Q4_K payload shape {raw.shape}")

    rows = min(args.rows, OUT_FEATURES)
    x = torch.randn(args.tokens, IN_FEATURES, device="cuda", dtype=torch.float32)
    print(f"Production CUDA Q4_K projection | tensor={TARGET} | rows={rows} | tokens={args.tokens}")
    results = []
    for tile in (128, 256, 512):
        samples = []
        for repeat in range(args.repeats):
            output = torch.empty((args.tokens, rows), device="cuda", dtype=torch.float32)
            torch.cuda.synchronize()
            start = time.perf_counter()
            for row0 in range(0, rows, tile):
                row1 = min(row0 + tile, rows)
                b0, b1 = row0 * blocks_per_row, row1 * blocks_per_row
                weight = _decode_q4k_cuda(raw[b0:b1], row1 - row0, IN_FEATURES)
                output[:, row0:row1].copy_(F.linear(x, weight))
                del weight
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            if not bool(torch.isfinite(output).all()):
                raise FloatingPointError("Production CUDA Q4_K projection produced NaN/Inf")
            samples.append(elapsed)
            del output
        median = median_ms(samples)
        results.append((median, tile))
        print(f"  row_tile={tile:3d} total={median:8.1f}ms")
    fastest, tile = min(results)
    print(f"  FASTEST | row_tile={tile} | median={fastest:.1f}ms")
    del x

def run_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                  query_tile: int, sync_every_eight: bool) -> float:
    sequence = q.shape[0]
    qh, kh, vh = (t.permute(1, 0, 2).unsqueeze(0) for t in (q, k, v))
    output = torch.empty_like(qh)
    start = time.perf_counter()
    for chunk_index, q0 in enumerate(range(0, sequence, query_tile), 1):
        q1 = min(q0 + query_tile, sequence)
        output[:, :, q0:q1] = F.scaled_dot_product_attention(
            qh[:, :, q0:q1], kh, vh, dropout_p=0.0,
            is_causal=False, scale=128 ** -0.5,
        )
        if sync_every_eight and chunk_index % 8 == 0:
            torch.cuda.synchronize()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    del qh, kh, vh, output
    return elapsed


def benchmark_attention(args: argparse.Namespace) -> None:
    # H3 uses [sequence, 56 heads, 128 head_dim].
    q = torch.randn(args.sequence, 56, 128, device="cuda", dtype=torch.float32)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    print(f"Chunked SDPA | sequence={args.sequence} | heads=56 | head_dim=128")
    for tile in (64, 128, 256):
        for sync in (True, False):
            samples = []
            for _ in range(args.repeats):
                samples.append(run_attention(q, k, v, tile, sync))
            label = "sync-every-8" if sync else "final-sync-only"
            print(f"  query_tile={tile:3d} {label:15s} median={median_ms(samples):7.1f}ms")
    del q, k, v


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--sequence", type=int, default=512)
    parser.add_argument("--rows", type=int, default=OUT_FEATURES)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if min(args.tokens, args.sequence, args.rows, args.repeats) < 1:
        parser.error("all numeric arguments must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for H3 hot-path benchmarks")
    if not Path(DIFFUSION_MODEL_PATH).is_file():
        raise FileNotFoundError(DIFFUSION_MODEL_PATH)

    print(
        f"H3 hot-path benchmark | device={torch.cuda.get_device_name(0)}"
        f" | torch={torch.__version__} | model={Path(DIFFUSION_MODEL_PATH).name}"
    )
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats()
    reader = GGUFReader(str(DIFFUSION_MODEL_PATH), mode="r")
    try:
        benchmark_q4(reader, args)
        benchmark_attention(args)
    finally:
        del reader
        torch.cuda.synchronize()
    print(
        f"PASS | peak_cuda={torch.cuda.max_memory_allocated() / 2**20:.0f}MiB"
        f" | allocated={torch.cuda.memory_allocated() / 2**20:.0f}MiB"
    )


if __name__ == "__main__":
    main()
