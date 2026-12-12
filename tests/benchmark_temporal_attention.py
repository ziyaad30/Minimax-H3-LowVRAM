"""Benchmark exact global SDPA against temporal-local video attention.

Target: 608x320, 124-frame H3 workload. This is an attention-only experiment;
it does not load the checkpoint or alter production code. Windowed attention is
an approximation because the released transformer uses global attention.

Run:
    python tests/benchmark_temporal_attention.py
    python tests/benchmark_temporal_attention.py --radius 2 --repeats 2
"""
from __future__ import annotations

import argparse
import statistics
import time

import torch
import torch.nn.functional as F

from management.settings import AUDIO_LATENT_RATE
from studio.h3_native.vae import TemporalPlan, snap_frames


WIDTH, HEIGHT, REQUESTED_FRAMES, FPS = 608, 320, 124, 24
HEADS, HEAD_DIM = 56, 128
QUERY_TILE = 128


def sdpa(q, k, v):
    return F.scaled_dot_product_attention(
        q, k, v, dropout_p=0.0, is_causal=False, scale=HEAD_DIM ** -0.5
    )


def global_attention(q, k, v):
    # Production layout: [sequence, heads, head_dim], query chunks of 128.
    q, k, v = (x.permute(1, 0, 2).unsqueeze(0) for x in (q, k, v))
    out = torch.empty_like(q)
    for chunk_index, q0 in enumerate(range(0, q.shape[2], QUERY_TILE), 1):
        q1 = min(q0 + QUERY_TILE, q.shape[2])
        out[:, :, q0:q1] = sdpa(q[:, :, q0:q1], k, v)
        if chunk_index % 8 == 0:
            torch.cuda.synchronize()
    torch.cuda.synchronize()
    return out.squeeze(0).transpose(0, 1).contiguous()


def temporal_window_attention(q, k, v, *, text_audio_rows, video_frames,
                              spatial_rows, radius):
    """Text/audio queries stay global; each video frame sees global text/audio
    plus video keys from +/- radius latent frames.
    """
    qh, kh, vh = (x.permute(1, 0, 2).unsqueeze(0) for x in (q, k, v))
    output = torch.empty_like(qh)
    global_end = text_audio_rows
    output[:, :, :global_end] = global_attention(
        q[:global_end], k, v
    ).permute(1, 0, 2).unsqueeze(0)

    for frame in range(video_frames):
        q0 = global_end + frame * spatial_rows
        q1 = q0 + spatial_rows
        first = max(0, frame - radius)
        last = min(video_frames, frame + radius + 1)
        key0 = global_end + first * spatial_rows
        key1 = global_end + last * spatial_rows
        local_k = torch.cat((kh[:, :, :global_end], kh[:, :, key0:key1]), dim=2)
        local_v = torch.cat((vh[:, :, :global_end], vh[:, :, key0:key1]), dim=2)
        output[:, :, q0:q1] = sdpa(qh[:, :, q0:q1], local_k, local_v)
    torch.cuda.synchronize()
    return output.squeeze(0).transpose(0, 1).contiguous()


def measure(fn, repeats):
    fn()  # warmup
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    samples = []
    result = None
    for _ in range(repeats):
        start = time.perf_counter()
        current = fn()
        torch.cuda.synchronize()
        samples.append(time.perf_counter() - start)
        if result is not None:
            del result
        result = current
    peak = torch.cuda.max_memory_allocated() / 2**20
    return result, statistics.median(samples), peak


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--text-tokens", type=int, default=256)
    parser.add_argument("--radius", type=int, default=1,
                        help="Video latent-frame attention radius (1 = 3-frame window).")
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    if args.text_tokens < 1 or args.radius < 0 or args.repeats < 1:
        raise SystemExit("text-tokens/repeats must be positive and radius non-negative")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")

    frames = snap_frames(REQUESTED_FRAMES, upward=False)
    plan = TemporalPlan.of_frames(frames)
    audio_t = max(1, round(frames / FPS * AUDIO_LATENT_RATE))
    spatial_rows = (HEIGHT // 32) * (WIDTH // 32)
    video_rows = plan.latent_t * spatial_rows
    audio_rows = 2 * audio_t
    text_audio_rows = args.text_tokens + audio_rows
    sequence = text_audio_rows + video_rows

    print(
        f"CONFIG | device={torch.cuda.get_device_name(0)} | {WIDTH}x{HEIGHT} "
        f"| frames={frames} | latent_t={plan.latent_t} "
        f"| spatial/frame={spatial_rows} | video={video_rows} "
        f"| text_audio={text_audio_rows} | sequence={sequence} "
        f"| temporal_radius={args.radius} | query_tile={QUERY_TILE}",
        flush=True,
    )
    print("NOTE | windowed mode is approximate; production remains global", flush=True)

    torch.manual_seed(20261213)
    q = torch.randn(sequence, HEADS, HEAD_DIM, device="cuda", dtype=torch.float32)
    k = torch.randn_like(q)
    v = torch.randn_like(q)

    print("RUN | global attention", flush=True)
    out_global, t_global, m_global = measure(
        lambda: global_attention(q, k, v), args.repeats
    )
    print(f"GLOBAL | median={t_global:.3f}s | peak_cuda={m_global:.0f}MiB", flush=True)

    print("RUN | global text/audio + temporal-local video attention", flush=True)
    out_local, t_local, m_local = measure(
        lambda: temporal_window_attention(
            q, k, v, text_audio_rows=text_audio_rows,
            video_frames=plan.latent_t, spatial_rows=spatial_rows,
            radius=args.radius,
        ),
        args.repeats,
    )
    diff = (out_global - out_local).abs()
    cosine = F.cosine_similarity(
        out_global.reshape(1, -1), out_local.reshape(1, -1), dim=1
    ).item()
    print(
        f"WINDOWED | median={t_local:.3f}s | peak_cuda={m_local:.0f}MiB "
        f"| speedup={t_global / t_local:.2f}x",
        flush=True,
    )
    print(
        f"DRIFT | max_abs={diff.max().item():.6g} "
        f"| mean_abs={diff.mean().item():.6g} "
        f"| rms_abs={diff.square().mean().sqrt().item():.6g} "
        f"| cosine={cosine:.9f}",
        flush=True,
    )
    print("RESULT | experimental only; no production changes", flush=True)


if __name__ == "__main__":
    main()
