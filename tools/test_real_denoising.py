#!/usr/bin/env python3
"""Run real-checkpoint joint FL2VA denoising through the production sampler.

Default is one real denoising step to keep the GTX 1650 test bounded. Increase
--steps (1..20) or select --sampler to exercise longer real generations.
The VAE decode/mux stage is intentionally not part of this integration test.
"""
from __future__ import annotations

import argparse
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
    DEFAULT_SAMPLER,
    DEFAULT_STEPS,
    VIDEO_FLOW_SHIFT,
    AUDIO_FLOW_SHIFT,
    validate_steps,
    validate_sampler,
)
from studio.text_encoder import encode_prompt, close_cached_encoder
from studio.text_conditioning import refine_text_embeddings
from studio.model_forward import H3ModelForward
from studio.sampler import JointFlowSampler

PROMPT = "A cinematic wide shot of a coastal city at sunrise, waves moving along the shore."
SEED = 20261212


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=1, help="Real denoising steps (1-20); default: 1")
    parser.add_argument(
        "--sampler", choices=("euler", "res_multistep"),
        default=DEFAULT_SAMPLER, help="Joint scheduler",
    )
    return parser.parse_args()


def log(start: float, message: str) -> None:
    print(f"[{time.perf_counter()-start:6.1f}s] {message}", flush=True)


def main() -> None:
    args = parse_args()
    steps = validate_steps(args.steps)
    sampler_name = validate_sampler(args.sampler)
    start = time.perf_counter()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    for path in (DIFFUSION_MODEL_PATH, TEXT_ENCODER_PATH, CLIP_PROJECTION_PATH):
        if not path.is_file():
            raise FileNotFoundError(path)

    frames, fps = DEFAULT_FRAMES, DEFAULT_FPS
    video_t = ((frames - 5) // 17) * 5 + 2
    audio_t = round(frames / fps * AUDIO_LATENT_RATE)
    video_shape = (1, 24, video_t, DEFAULT_HEIGHT // 16, DEFAULT_WIDTH // 16)
    audio_shape = (2, 32, audio_t)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    log(
        start,
        f"GPU={torch.cuda.get_device_name(0)} | target={DEFAULT_WIDTH}x{DEFAULT_HEIGHT} "
        f"frames={frames} | sampler={sampler_name} steps={steps}",
    )

    log(start, "1/3 Encode prompt with Qwen3-VL + ClipProj")
    text_states = encode_prompt(
        PROMPT,
        TEXT_ENCODER_PATH,
        CLIP_PROJECTION_PATH,
        unload_after_encode=True,
        n_gpu_layers=-1,
    )
    close_cached_encoder()
    log(start, f"Prompt encoder output={tuple(text_states.shape)}")

    log(start, "2/3 Apply real GGUF condition projection and token refiners")
    text_embeddings = refine_text_embeddings(
        text_states, DIFFUSION_MODEL_PATH, device="cuda"
    )
    del text_states
    close_cached_encoder()
    log(start, f"Refined conditioning={tuple(text_embeddings.shape)}")

    generator = torch.Generator(device="cpu").manual_seed(SEED)
    video_noise = torch.randn(video_shape, generator=generator)
    audio_noise = torch.randn(audio_shape, generator=generator)
    torch.cuda.reset_peak_memory_stats()

    def on_model_progress(event: dict):
        stage = event.get("stage")
        if stage == "memory_trim":
            log(
                start,
                f"TRIM block {event['block']}/50 | {event['report']} "
                f"CUDA={event['cuda_mib']:.0f}MiB",
            )
        elif stage == "transformer_block":
            log(
                start,
                f"BLOCK {event['block']:02d}/50 | "
                f"{event['elapsed_s']:.1f}s total={event['total_elapsed_s']:.1f}s "
                f"CUDA={event['cuda_mib']:.0f}MiB peak={event['peak_cuda_mib']:.0f}MiB",
            )
        elif stage == "model_forward_complete":
            log(
                start,
                f"MODEL EVAL {event['step']}/{event['steps']} | "
                f"video={event['video_shape']} audio={event['audio_shape']}",
            )
        return True

    def on_sampler_progress(event: dict):
        stage = event.get("stage")
        if stage == "denoising":
            log(
                start,
                f"DENOISE {event['step']}/{event['steps']} | "
                f"sigma_v={event['sigma_video']:.6f} "
                f"sigma_a={event['sigma_audio']:.6f}",
            )
        elif stage == "step_complete":
            log(start, f"STEP {event['step']}/{event['steps']} COMPLETE")
        return True

    log(start, "3/3 Run real joint denoising with production H3ModelForward + JointFlowSampler")
    with H3ModelForward(
        text_embeddings,
        video_shape,
        audio_shape,
        model_path=DIFFUSION_MODEL_PATH,
        progress_callback=on_model_progress,
    ) as model:
        del text_embeddings
        gc.collect()
        torch.cuda.empty_cache()
        result = JointFlowSampler(
            video_shift=VIDEO_FLOW_SHIFT,
            audio_shift=AUDIO_FLOW_SHIFT,
        ).sample(
            video_noise,
            audio_noise,
            model,
            steps=steps,
            sampler=sampler_name,
            progress_callback=on_sampler_progress,
        )

    if tuple(result.video.shape) != video_shape or tuple(result.audio.shape) != audio_shape:
        raise AssertionError("Final denoised latent shapes do not match their inputs")
    if not bool(torch.isfinite(result.video).all()) or not bool(
        torch.isfinite(result.audio).all()
    ):
        raise FloatingPointError("Final denoised latents contain NaN/Inf")

    peak = torch.cuda.max_memory_allocated() / 2**20
    elapsed = time.perf_counter() - start
    log(
        start,
        f"PASS | sampler={result.sampler} steps={result.steps} "
        f"video={tuple(result.video.shape)} audio={tuple(result.audio.shape)} "
        f"peak_cuda={peak:.0f}MiB",
    )
    print(
        f"RESULT real_denoising=PASS sampler={result.sampler} steps={result.steps} "
        f"video={tuple(result.video.shape)} audio={tuple(result.audio.shape)} "
        f"peak_cuda_mb={peak:.1f} elapsed_s={elapsed:.1f}",
        flush=True,
    )
    print(
        "LIMIT: real iterative denoising is verified; VAE decode and media mux are not run.",
        flush=True,
    )
    del video_noise, audio_noise, result
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
