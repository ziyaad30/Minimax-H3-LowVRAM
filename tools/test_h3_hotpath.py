#!/usr/bin/env python3
"""Focused H3 hot-path benchmarks; diagnostic only, never imported by the app.

Measures the two expensive execution choices visible in the current transformer:
1) Q4_K CPU dequantization + H2D copy + projection across row-tile sizes.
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
from gguf.quants import Q4_K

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
    expected = OUT_FEATURES * blocks_per_row
    if raw.shape[0] != expected:
        raise ValueError(f"{TARGET}: expected {expected} Q4_K blocks, got {raw.shape[0]}")

    rows = min(args.rows, OUT_FEATURES)
    selected = np.ascontiguousarray(raw[:rows * blocks_per_row])
    x = torch.randn(args.tokens, IN_FEATURES, device="cuda", dtype=torch.float32)
    print(f"Q4_K projection | tensor={TARGET} | rows={rows} | tokens={args.tokens}")
    for tile in (128, 256, 512, 1024):
        samples = []
        decode_ms = copy_ms = matmul_ms = 0.0
        for _ in range(args.repeats):
            torch.cuda.synchronize()
            start = time.perf_counter()
            decoded = Q4_K.dequantize_blocks(selected.copy())
            decode_done = time.perf_counter()
            weight = torch.from_numpy(np.asarray(decoded, dtype=np.float32).reshape(rows, IN_FEATURES).copy()).to("cuda")
            torch.cuda.synchronize()
            copy_done = time.perf_counter()

            output = torch.empty((args.tokens, rows), device="cuda", dtype=torch.float32)
            for row0 in range(0, rows, tile):
                row1 = min(row0 + tile, rows)
                # The current production path decodes and transfers one row tile at a time.
                b0, b1 = row0 * blocks_per_row, row1 * blocks_per_row
                tile_np = Q4_K.dequantize_blocks(raw[b0:b1].copy())
                tile_weight = torch.from_numpy(
                    np.asarray(tile_np, dtype=np.float32).reshape(row1 - row0, IN_FEATURES).copy()
                ).to("cuda")
                output[:, row0:row1].copy_(F.linear(x, tile_weight))
                del tile_np, tile_weight
            torch.cuda.synchronize()
            end = time.perf_counter()
            decode_ms += decode_done - start
            copy_ms += copy_done - decode_done
            matmul_ms += end - copy_done
            samples.append(end - start)
            del decoded, weight, output
        print(
            f"  row_tile={tile:4d} total={median_ms(samples):7.1f}ms"
            f" | sample_decode={decode_ms / args.repeats * 1000:6.1f}ms"
            f" | full_decode+copy={copy_ms / args.repeats * 1000:6.1f}ms"
            f" | tiled_project={matmul_ms / args.repeats * 1000:6.1f}ms"
        )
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
    for tile in (64, 128, 256, 512):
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
    parser.add_argument("--sequence", type=int, default=1024)
    parser.add_argument("--rows", type=int, default=256)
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
