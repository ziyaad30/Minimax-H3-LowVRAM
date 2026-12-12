"""Benchmark FP32 vs FP16 SDPA at the H3 608x320 / 124-frame workload.

Run from the repository root:
    python tests/benchmark_attention_precision.py

This is an isolated attention benchmark: it does not load or modify the model,
checkpoint, sampler, production transformer, or memory-trimming behaviour.
"""
from __future__ import annotations

import argparse
import statistics
import time

import torch
import torch.nn.functional as F

from management.settings import AUDIO_LATENT_RATE
from studio.h3_native.vae import TemporalPlan, snap_frames


WIDTH = 608
HEIGHT = 320
REQUESTED_FRAMES = 124
FPS = 24
HEADS = 56
HEAD_DIM = 128
QUERY_TILE = 128


def attention_pass(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                   *, use_fp16: bool, query_tile: int) -> torch.Tensor:
    """Mirror production query chunking, including dtype conversion overhead."""
    if use_fp16:
        q, k, v = q.half(), k.half(), v.half()

    q, k, v = (
        value.permute(1, 0, 2).unsqueeze(0)
        for value in (q, k, v)
    )
    attended = torch.empty_like(q)
    sequence = q.shape[2]
    for chunk_index, q0 in enumerate(range(0, sequence, query_tile), 1):
        q1 = min(q0 + query_tile, sequence)
        attended[:, :, q0:q1] = F.scaled_dot_product_attention(
            q[:, :, q0:q1], k, v,
            dropout_p=0.0,
            is_causal=False,
            scale=HEAD_DIM ** -0.5,
        )
        if chunk_index % 8 == 0:
            torch.cuda.synchronize()
    result = attended.squeeze(0).transpose(0, 1).reshape(sequence, -1)
    return result.float() if use_fp16 else result


def timed_mode(q, k, v, *, use_fp16: bool, repeats: int):
    # Warm-up includes the same conversions and chunking as the measured pass.
    warm = attention_pass(q, k, v, use_fp16=use_fp16, query_tile=QUERY_TILE)
    del warm
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    timings = []
    output = None
    for _ in range(repeats):
        start = time.perf_counter()
        current = attention_pass(
            q, k, v, use_fp16=use_fp16, query_tile=QUERY_TILE
        )
        torch.cuda.synchronize()
        timings.append(time.perf_counter() - start)
        if output is not None:
            del output
        output = current

    peak_mib = torch.cuda.max_memory_allocated() / 2**20
    return output, statistics.median(timings), peak_mib


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--text-tokens", type=int, default=256,
        help="Text sequence length used to complete the packed H3 sequence (default: 256).",
    )
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    if args.text_tokens < 1 or args.repeats < 1:
        raise SystemExit("text-tokens and repeats must be positive")

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    device_name = torch.cuda.get_device_name(0)

    actual_frames = snap_frames(REQUESTED_FRAMES, upward=False)
    plan = TemporalPlan.of_frames(actual_frames)
    audio_t = max(1, round(actual_frames / FPS * AUDIO_LATENT_RATE))
    video_rows = plan.latent_t * (HEIGHT // 32) * (WIDTH // 32)
    audio_rows = 2 * audio_t
    sequence = args.text_tokens + audio_rows + video_rows

    print(
        "NOTE | synthetic QKV; text_tokens sets sequence length only, "
        "not prompt-content fidelity",
        flush=True,
    )
    print(
        f"CONFIG | device={device_name} | resolution={WIDTH}x{HEIGHT} "
        f"| frames={actual_frames} | latent_t={plan.latent_t} "
        f"| video_tokens={video_rows} | audio_tokens={audio_rows} "
        f"| text_tokens={args.text_tokens} | sequence={sequence} "
        f"| heads={HEADS} | head_dim={HEAD_DIM} | query_tile={QUERY_TILE}",
        flush=True,
    )

    torch.manual_seed(20261212)
    q = torch.randn(sequence, HEADS, HEAD_DIM, device="cuda", dtype=torch.float32)
    k = torch.randn_like(q)
    v = torch.randn_like(q)

    print("RUN | FP32 baseline", flush=True)
    out32, time32, peak32 = timed_mode(
        q, k, v, use_fp16=False, repeats=args.repeats
    )
    print(
        f"FP32 | median={time32:.3f}s | peak_cuda={peak32:.0f}MiB",
        flush=True,
    )

    print("RUN | FP16 SDPA including QKV cast + FP32 output cast", flush=True)
    out16, time16, peak16 = timed_mode(
        q, k, v, use_fp16=True, repeats=args.repeats
    )
    diff = (out32 - out16).abs()
    max_abs = diff.max().item()
    mean_abs = diff.mean().item()
    rms_abs = diff.square().mean().sqrt().item()
    cosine = F.cosine_similarity(
        out32.reshape(1, -1), out16.reshape(1, -1), dim=1
    ).item()

    print(
        f"FP16 | median={time16:.3f}s | peak_cuda={peak16:.0f}MiB "
        f"| speedup={time32 / time16:.2f}x",
        flush=True,
    )
    print(
        f"PARITY | max_abs={max_abs:.6g} | mean_abs={mean_abs:.6g} "
        f"| rms_abs={rms_abs:.6g} | cosine={cosine:.9f}",
        flush=True,
    )
    print(
        "RESULT | "
        + ("FP16 faster" if time16 < time32 else "FP16 not faster")
        + " | production unchanged",
        flush=True,
    )


if __name__ == "__main__":
    main()
