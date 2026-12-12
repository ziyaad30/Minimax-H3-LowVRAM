"""H3 attention strategy benchmark: exact global tiles vs temporal windows.

Synthetic Q/K/V for the representative 608x320, 124-frame workload.
No checkpoint, production code, or model semantics are changed.

Run directly from the IDE: tests/benchmark_temporal_attention.py
Edit the small TEST CONFIG section below to change workload/sweep values.
"""
from __future__ import annotations

import gc
import statistics
import time
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F

from management.settings import AUDIO_LATENT_RATE
from studio.h3_native.vae import TemporalPlan, snap_frames


# ----------------------------- TEST CONFIG -----------------------------
WIDTH, HEIGHT, REQUESTED_FRAMES, FPS = 608, 320, 124, 24
HEADS, HEAD_DIM = 56, 128
TEXT_TOKENS = 256
EXACT_QUERY_TILES = (64, 128, 256, 512)
TEMPORAL_RADII = (1, 2, 4, 8)
REPEATS = 2
# -----------------------------------------------------------------------


def sdpa(q, k, v):
    return F.scaled_dot_product_attention(
        q, k, v, dropout_p=0.0, is_causal=False, scale=HEAD_DIM ** -0.5
    )


def global_attention(q, k, v, query_tile):
    qh, kh, vh = (x.permute(1, 0, 2).unsqueeze(0) for x in (q, k, v))
    out = torch.empty_like(qh)
    for index, q0 in enumerate(range(0, qh.shape[2], query_tile), 1):
        q1 = min(q0 + query_tile, qh.shape[2])
        out[:, :, q0:q1] = sdpa(qh[:, :, q0:q1], kh, vh)
        if index % 8 == 0:
            torch.cuda.synchronize()
    torch.cuda.synchronize()
    return out.squeeze(0).transpose(0, 1).contiguous()


def global_attention_backend(q, k, v, backend):
    from torch.nn.attention import sdpa_kernel

    with sdpa_kernel(backends=[backend]):
        return global_attention(q, k, v, 128)


def temporal_window_attention(q, k, v, *, text_audio_rows, video_frames,
                              spatial_rows, radius):
    qh, kh, vh = (x.permute(1, 0, 2).unsqueeze(0) for x in (q, k, v))
    output = torch.empty_like(qh)
    output[:, :, :text_audio_rows] = global_attention(
        q[:text_audio_rows], k, v, 128
    ).permute(1, 0, 2).unsqueeze(0)

    for frame in range(video_frames):
        q0 = text_audio_rows + frame * spatial_rows
        q1 = q0 + spatial_rows
        first = max(0, frame - radius)
        last = min(video_frames, frame + radius + 1)
        key0 = text_audio_rows + first * spatial_rows
        key1 = text_audio_rows + last * spatial_rows
        local_k = torch.cat((kh[:, :, :text_audio_rows], kh[:, :, key0:key1]), dim=2)
        local_v = torch.cat((vh[:, :, :text_audio_rows], vh[:, :, key0:key1]), dim=2)
        output[:, :, q0:q1] = sdpa(qh[:, :, q0:q1], local_k, local_v)
    torch.cuda.synchronize()
    return output.squeeze(0).transpose(0, 1).contiguous()


def measure(fn):
    fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    samples = []
    result = None
    for _ in range(REPEATS):
        start = time.perf_counter()
        current = fn()
        torch.cuda.synchronize()
        samples.append(time.perf_counter() - start)
        if result is not None:
            del result
        result = current
    peak = torch.cuda.max_memory_allocated() / 2**20
    return result, statistics.median(samples), peak


def report_drift(reference, candidate):
    diff = (reference - candidate).abs()
    cosine = F.cosine_similarity(
        reference.reshape(1, -1), candidate.reshape(1, -1), dim=1
    ).item()
    return (
        f"max={diff.max().item():.5g} mean={diff.mean().item():.5g} "
        f"rms={diff.square().mean().sqrt().item():.5g} cosine={cosine:.7f}"
    )


def main():
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")

    frames = snap_frames(REQUESTED_FRAMES, upward=False)
    plan = TemporalPlan.of_frames(frames)
    audio_t = max(1, round(frames / FPS * AUDIO_LATENT_RATE))
    spatial_rows = (HEIGHT // 32) * (WIDTH // 32)
    video_rows = plan.latent_t * spatial_rows
    audio_rows = 2 * audio_t
    text_audio_rows = TEXT_TOKENS + audio_rows
    sequence = text_audio_rows + video_rows

    print(
        f"CONFIG | {torch.cuda.get_device_name(0)} | {WIDTH}x{HEIGHT} "
        f"| frames={frames} latent_t={plan.latent_t} spatial/frame={spatial_rows} "
        f"| text_audio={text_audio_rows} video={video_rows} seq={sequence}",
        flush=True,
    )
    torch.manual_seed(20261213)
    q = torch.randn(sequence, HEADS, HEAD_DIM, device="cuda", dtype=torch.float32)
    k = torch.randn_like(q)
    v = torch.randn_like(q)

    print("SECTION | exact global SDPA query-tile sweep", flush=True)
    reference, ref_time, ref_peak = measure(
        lambda: global_attention(q, k, v, 128)
    )
    print(
        f"REFERENCE | tile=128 time={ref_time:.3f}s peak={ref_peak:.0f}MiB",
        flush=True,
    )
    for tile in EXACT_QUERY_TILES:
        if tile == 128:
            continue
        try:
            def run_exact_tile():
                return global_attention(q, k, v, tile)

            candidate, elapsed, peak = measure(run_exact_tile)
            print(
                f"EXACT | tile={tile} time={elapsed:.3f}s "
                f"speedup={ref_time / elapsed:.2f}x peak={peak:.0f}MiB "
                f"| {report_drift(reference, candidate)}",
                flush=True,
            )
            del candidate
        except torch.cuda.OutOfMemoryError:
            print(f"EXACT | tile={tile} OUT_OF_MEMORY", flush=True)
            torch.cuda.empty_cache()
        gc.collect()

    print("SECTION | exact SDPA backend sweep", flush=True)
    from torch.nn.attention import SDPBackend

    backends = (
        ("MATH", SDPBackend.MATH),
        ("EFFICIENT", SDPBackend.EFFICIENT_ATTENTION),
        ("FLASH", SDPBackend.FLASH_ATTENTION),
    )
    for backend_name, backend in backends:
        try:
            def run_backend():
                return global_attention_backend(q, k, v, backend)

            candidate, elapsed, peak = measure(run_backend)
            print(
                f"BACKEND | {backend_name} time={elapsed:.3f}s "
                f"speedup={ref_time / elapsed:.2f}x peak={peak:.0f}MiB "
                f"| {report_drift(reference, candidate)}",
                flush=True,
            )
            del candidate
        except (RuntimeError, NotImplementedError) as exc:
            message = str(exc).splitlines()[0][:180]
            print(f"BACKEND | {backend_name} unavailable: {message}", flush=True)
        except torch.cuda.OutOfMemoryError:
            print(f"BACKEND | {backend_name} OUT_OF_MEMORY", flush=True)
            torch.cuda.empty_cache()
        gc.collect()

    print("SECTION | approximate temporal-window sweep", flush=True)
    for radius in TEMPORAL_RADII:
        try:
            def run_temporal_radius():
                return temporal_window_attention(
                    q, k, v, text_audio_rows=text_audio_rows,
                    video_frames=plan.latent_t, spatial_rows=spatial_rows,
                    radius=radius,
                )

            candidate, elapsed, peak = measure(run_temporal_radius)
            print(
                f"WINDOW | radius={radius} frames={2 * radius + 1} "
                f"time={elapsed:.3f}s speedup={ref_time / elapsed:.2f}x "
                f"peak={peak:.0f}MiB | {report_drift(reference, candidate)}",
                flush=True,
            )
            del candidate
        except torch.cuda.OutOfMemoryError:
            print(f"WINDOW | radius={radius} OUT_OF_MEMORY", flush=True)
            torch.cuda.empty_cache()
        gc.collect()

    print("RESULT | synthetic attention-only tests; production unchanged", flush=True)


if __name__ == "__main__":
    main()
