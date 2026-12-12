#!/usr/bin/env python3
"""Measure exact-shape H3 FL2VA attention on the local CUDA GPU.

Temporary engineering test only. Uses synthetic Q/K/V at the actual H3 head
geometry and the 512x288 / 121-frame packed-length estimate. It does not load
the checkpoint or claim end-to-end generation performance.
"""
from __future__ import annotations

import gc
import math
import time

import torch
import torch.nn.functional as F

FRAMES = 121
FPS = 24
HEIGHT = 288
WIDTH = 512
VIDEO_T = ((FRAMES - 5) // 17) * 5 + 2
AUDIO_T = round(FRAMES / FPS * 40)
AUDIO_CHANNELS = 2
TEXT_TOKENS = 256  # illustrative; measure the real encoder output later
HEADS = 56
HEAD_DIM = 128
CHUNK_SIZES = (64, 128, 256)
PROGRESS_EVERY = 8


def log(start: float, message: str) -> None:
    print(f"[{time.perf_counter() - start:7.1f}s] {message}", flush=True)


def run_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                  chunk_size: int, start: float) -> tuple[float, float]:
    batch, heads, seq_len, head_dim = q.shape
    output = torch.empty_like(q)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    chunks = math.ceil(seq_len / chunk_size)

    for index, q_start in enumerate(range(0, seq_len, chunk_size), 1):
        q_end = min(q_start + chunk_size, seq_len)
        output[:, :, q_start:q_end] = F.scaled_dot_product_attention(
            q[:, :, q_start:q_end, :], k, v,
            dropout_p=0.0, is_causal=False,
        )
        if index % PROGRESS_EVERY == 0 or index == chunks:
            torch.cuda.synchronize()
            log(start, f"chunk={index}/{chunks} | q_rows={q_start}:{q_end} | "
                       f"cuda_alloc={torch.cuda.memory_allocated()/1024**2:.0f}MB")

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    peak = torch.cuda.max_memory_allocated() / 1024**2
    checksum = float(output.float().mean().item())
    if not torch.isfinite(output).all().item() or not math.isfinite(checksum):
        raise RuntimeError("Attention produced non-finite values")
    del output
    gc.collect()
    torch.cuda.empty_cache()
    return elapsed, peak


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; run this test in the configured CUDA environment")

    device = torch.device("cuda")
    spatial_alignment = 32
    used_h = (HEIGHT // spatial_alignment) * spatial_alignment
    used_w = (WIDTH // spatial_alignment) * spatial_alignment
    grid_h = used_h // 32
    grid_w = used_w // 32
    video_tokens = VIDEO_T * grid_h * grid_w
    audio_tokens = AUDIO_T * AUDIO_CHANNELS
    seq_len = video_tokens + audio_tokens + TEXT_TOKENS

    start = time.perf_counter()
    print("MiniMax-H3 FL2VA | exact-shape attention benchmark", flush=True)
    log(start, f"GPU={torch.cuda.get_device_name(0)} | capability={torch.cuda.get_device_capability(0)}")
    log(start, f"frames={FRAMES} ({FRAMES/FPS:.3f}s) | canvas={used_w}x{used_h}")
    log(start, f"video_t={VIDEO_T} | video_tokens={video_tokens} | stereo_audio={audio_tokens} | text={TEXT_TOKENS}")
    log(start, f"sequence_length={seq_len} | heads={HEADS} | head_dim={HEAD_DIM} | dtype=float16")
    log(start, "Allocating synthetic Q/K/V tensors (not model weights)...")

    torch.manual_seed(20261212)
    shape = (1, HEADS, seq_len, HEAD_DIM)
    q = torch.randn(shape, device=device, dtype=torch.float16)
    k = torch.randn(shape, device=device, dtype=torch.float16)
    v = torch.randn(shape, device=device, dtype=torch.float16)
    torch.cuda.synchronize()
    log(start, f"Q/K/V ready | allocated={torch.cuda.memory_allocated()/1024**2:.0f}MB")

    results = []
    for chunk_size in CHUNK_SIZES:
        log(start, f"Starting exact SDPA with query_chunk={chunk_size}")
        try:
            elapsed, peak = run_attention(q, k, v, chunk_size, start)
            results.append((chunk_size, elapsed, peak))
            log(start, f"PASS | chunk={chunk_size} | elapsed={elapsed:.2f}s | "
                       f"peak_cuda={peak:.0f}MB")
        except torch.cuda.OutOfMemoryError:
            log(start, f"OOM | chunk={chunk_size} | clearing CUDA cache")
            torch.cuda.empty_cache()
            gc.collect()
        except Exception as exc:
            log(start, f"FAIL | chunk={chunk_size} | {type(exc).__name__}: {exc}")
            raise

    del q, k, v
    gc.collect()
    torch.cuda.empty_cache()
    log(start, f"Complete | successful_configs={len(results)}/{len(CHUNK_SIZES)}")
    for chunk_size, elapsed, peak in results:
        print(f"RESULT chunk={chunk_size} elapsed_s={elapsed:.3f} peak_cuda_mb={peak:.1f}", flush=True)
    print("NOTE: query-chunked SDPA is mathematically the same full attention; this test measures attention only.", flush=True)
    print("NOTE: no GGUF weights, denoising steps, VAE, text encoder, or output media are loaded.", flush=True)


if __name__ == "__main__":
    main()
