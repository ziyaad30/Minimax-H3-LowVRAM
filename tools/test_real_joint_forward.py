#!/usr/bin/env python3
"""One real-checkpoint joint FL2VA model-forward evaluation.

Uses real Qwen/ClipProj conditioning and real GGUF projections, all 50
transformer blocks, final AdaLN/output heads, and latent unpacking. Initial
video/audio latents are seeded noise; this is not a denoising render.
"""
from __future__ import annotations

import gc
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from management.settings import (
    DIFFUSION_MODEL_PATH,
    TEXT_ENCODER_PATH,
    CLIP_PROJECTION_PATH,
    DEFAULT_WIDTH,
    DEFAULT_HEIGHT,
    DEFAULT_FPS,
    DEFAULT_FRAMES,
    AUDIO_LATENT_RATE,
    VIDEO_FLOW_SHIFT,
    AUDIO_FLOW_SHIFT,
)
from studio.text_encoder import encode_prompt, close_cached_encoder
from studio.text_conditioning import refine_text_embeddings
from studio.model_forward import H3ModelForward
from studio.scheduler import build_schedule

PROMPT = "A cinematic wide shot of a coastal city at sunrise, waves moving along the shore."
FRAMES = DEFAULT_FRAMES
FPS = DEFAULT_FPS
HEIGHT = DEFAULT_HEIGHT
WIDTH = DEFAULT_WIDTH
VIDEO_T = ((FRAMES - 5) // 17) * 5 + 2
AUDIO_T = round(FRAMES / FPS * AUDIO_LATENT_RATE)
VIDEO_SHAPE = (1, 24, VIDEO_T, HEIGHT // 16, WIDTH // 16)
AUDIO_SHAPE = (2, 32, AUDIO_T)
SEED = 20261212
TEST_SIGMA_INDEX = 3
TEST_SCHEDULE_STEPS = 8


def log(start: float, message: str) -> None:
    print(f"[{time.perf_counter()-start:6.1f}s] {message}", flush=True)


def main() -> None:
    start = time.perf_counter()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    for path in (DIFFUSION_MODEL_PATH, TEXT_ENCODER_PATH, CLIP_PROJECTION_PATH):
        if not path.is_file():
            raise FileNotFoundError(path)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    log(start, f"GPU={torch.cuda.get_device_name(0)} | target={WIDTH}x{HEIGHT} | frames={FRAMES}")

    log(start, "1/3 Encode prompt with Qwen3-VL + ClipProj")
    text_states = encode_prompt(
        PROMPT,
        TEXT_ENCODER_PATH,
        CLIP_PROJECTION_PATH,
        unload_after_encode=True,
        n_gpu_layers=-1,
    )
    close_cached_encoder()
    log(start, f"Qwen/ClipProj output={tuple(text_states.shape)}")

    log(start, "2/3 Apply real GGUF condition projection and token refiners")
    text_embeddings = refine_text_embeddings(text_states, DIFFUSION_MODEL_PATH, device="cuda")
    del text_states
    close_cached_encoder()
    log(start, f"Refined text embeddings={tuple(text_embeddings.shape)}")

    video_sigmas, audio_sigmas = build_schedule(
        "euler", TEST_SCHEDULE_STEPS, VIDEO_FLOW_SHIFT, AUDIO_FLOW_SHIFT
    )
    sigma_video = float(video_sigmas[TEST_SIGMA_INDEX])
    sigma_audio = float(audio_sigmas[TEST_SIGMA_INDEX])
    log(start, f"Using distinct schedule sigmas | video={sigma_video:.6f} audio={sigma_audio:.6f}")

    generator = torch.Generator(device="cpu").manual_seed(SEED)
    video_latent = torch.randn(VIDEO_SHAPE, generator=generator)
    audio_latent = torch.randn(AUDIO_SHAPE, generator=generator)
    torch.cuda.reset_peak_memory_stats()

    def on_progress(event: dict):
        stage = event.get("stage")
        if stage == "memory_trim":
            log(
                start,
                f"MEMORY TRIM after block {event['block']}/50 | "
                f"{event['report']} CUDA={event['cuda_mib']:.0f}MiB",
            )
        elif stage == "transformer_block":
            log(
                start,
                f"BLOCK {event['block']:02d}/50 PASS | "
                f"block={event['elapsed_s']:.1f}s total={event['total_elapsed_s']:.1f}s "
                f"CUDA={event['cuda_mib']:.0f}MiB peak={event['peak_cuda_mib']:.0f}MiB",
            )
        elif stage == "model_forward_complete":
            log(
                start,
                f"JOINT FORWARD COMPLETE | video={event['video_shape']} "
                f"audio={event['audio_shape']}",
            )
        return True

    log(start, "3/3 Run one complete production joint model-forward evaluation")
    with H3ModelForward(
        text_embeddings,
        VIDEO_SHAPE,
        AUDIO_SHAPE,
        model_path=DIFFUSION_MODEL_PATH,
        progress_callback=on_progress,
    ) as model:
        del text_embeddings
        gc.collect()
        torch.cuda.empty_cache()
        video_prediction, audio_prediction = model(
            video_latent,
            audio_latent,
            sigma_video,
            sigma_audio,
            step_index=0,
            total_steps=1,
        )

    if tuple(video_prediction.shape) != VIDEO_SHAPE:
        raise AssertionError(
            f"Video prediction shape {tuple(video_prediction.shape)} != {VIDEO_SHAPE}"
        )
    if tuple(audio_prediction.shape) != AUDIO_SHAPE:
        raise AssertionError(
            f"Audio prediction shape {tuple(audio_prediction.shape)} != {AUDIO_SHAPE}"
        )
    if not bool(torch.isfinite(video_prediction).all()) or not bool(
        torch.isfinite(audio_prediction).all()
    ):
        raise FloatingPointError("Joint predictions contain NaN/Inf")

    peak = torch.cuda.max_memory_allocated() / 2**20
    elapsed = time.perf_counter() - start
    log(
        start,
        f"PASS | video={tuple(video_prediction.shape)} "
        f"audio={tuple(audio_prediction.shape)} peak_cuda={peak:.0f}MiB",
    )
    print(
        f"RESULT joint_forward=PASS video={tuple(video_prediction.shape)} "
        f"audio={tuple(audio_prediction.shape)} peak_cuda_mb={peak:.1f} "
        f"elapsed_s={elapsed:.1f}",
        flush=True,
    )
    print(
        "LIMIT: prompt conditioning and model weights are real; input latents are "
        "seeded noise. Iterative denoising and VAE decode are not run.",
        flush=True,
    )
    del video_latent, audio_latent, video_prediction, audio_prediction
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
