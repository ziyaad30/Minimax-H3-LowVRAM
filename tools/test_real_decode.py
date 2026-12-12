#!/usr/bin/env python3
"""One-step real MiniMax-H3 denoising followed by both production VAE decoders.

Sampler latents stay in memory; no intermediate latent files are written.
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
    DIFFUSION_MODEL_PATH, TEXT_ENCODER_PATH, CLIP_PROJECTION_PATH,
    VIDEO_VAE_PATH, AUDIO_VAE_PATH, DEFAULT_WIDTH, DEFAULT_HEIGHT,
    DEFAULT_FPS, DEFAULT_FRAMES, AUDIO_LATENT_RATE, DEFAULT_SAMPLER,
    VIDEO_FLOW_SHIFT, AUDIO_FLOW_SHIFT, validate_steps, validate_sampler,
)
from studio.text_encoder import encode_prompt, close_cached_encoder
from studio.text_conditioning import refine_text_embeddings
from studio.model_forward import H3ModelForward
from studio.sampler import JointFlowSampler
from studio.memory import host_memory_snapshot, cuda_memory_snapshot

PROMPT = "A cinematic wide shot of a coastal city at sunrise, waves moving along the shore."
SEED = 20261212


def log(start: float, message: str) -> None:
    print(f"[{time.perf_counter()-start:6.1f}s] {message}", flush=True)


def log_memory(start: float, stage: str) -> None:
    host = host_memory_snapshot()
    cuda = cuda_memory_snapshot()
    if host.get("available"):
        host_text = (
            f"RSS={host['process_rss_mib']:.0f}MiB "
            f"available={host['system_available_mib']:.0f}MiB"
        )
    else:
        host_text = "host=n/a"
    if cuda.get("available"):
        cuda_text = (
            f"CUDA allocated={cuda['allocated_mib']:.0f}MiB "
            f"reserved={cuda['reserved_mib']:.0f}MiB"
        )
    else:
        cuda_text = "CUDA=n/a"
    log(start, f"MEMORY {stage} | {host_text} | {cuda_text}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=1, help="Real denoising steps (1-20); default: 1")
    parser.add_argument("--sampler", choices=("euler", "res_multistep"), default=DEFAULT_SAMPLER)
    args = parser.parse_args()
    steps = validate_steps(args.steps)
    sampler_name = validate_sampler(args.sampler)
    started = time.perf_counter()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the H3 video decoder.")
    for path in (DIFFUSION_MODEL_PATH, TEXT_ENCODER_PATH, CLIP_PROJECTION_PATH,
                 VIDEO_VAE_PATH, AUDIO_VAE_PATH):
        if not path.is_file():
            raise FileNotFoundError(path)

    frames, fps = DEFAULT_FRAMES, DEFAULT_FPS
    # TemporalPlan computes geometry only; no VAE checkpoint/model is loaded here.
    from studio.h3_native.vae import TemporalPlan
    plan = TemporalPlan.of_frames(frames)
    video_shape = (1, 24, plan.latent_t, DEFAULT_HEIGHT // 16, DEFAULT_WIDTH // 16)
    audio_t = round(frames / fps * AUDIO_LATENT_RATE)
    audio_shape = (2, 32, audio_t)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    log(started, f"GPU={torch.cuda.get_device_name(0)} | {DEFAULT_WIDTH}x{DEFAULT_HEIGHT} "
                 f"frames={frames} fps={fps} latent_t={plan.latent_t} "
                 f"sampler={sampler_name} steps={steps}")

    log(started, "1/4 Encode prompt with Qwen3-VL + ClipProj")
    text_states = encode_prompt(
        PROMPT, TEXT_ENCODER_PATH, CLIP_PROJECTION_PATH,
        unload_after_encode=True, n_gpu_layers=-1,
    )
    close_cached_encoder()
    log(started, f"Prompt encoder output={tuple(text_states.shape)}")
    # encode_prompt's temporary Llama instance is closed in its finally block.
    # This checkpoint verifies whether its host allocations actually disappear.
    log_memory(started, "AFTER QWEN/LLAMA CLOSE")

    log(started, "2/4 Apply real GGUF condition projection and token refiners")
    text_embeddings = refine_text_embeddings(text_states, DIFFUSION_MODEL_PATH, device="cuda")
    # Release the original Qwen states before constructing transformer components.
    del text_states
    close_cached_encoder()
    gc.collect()
    torch.cuda.empty_cache()
    log(started, f"Refined conditioning={tuple(text_embeddings.shape)}")
    log_memory(started, "AFTER CONDITIONING REFINERS")

    generator = torch.Generator(device="cpu").manual_seed(SEED)
    video_noise = torch.randn(video_shape, generator=generator)
    audio_noise = torch.randn(audio_shape, generator=generator)
    torch.cuda.reset_peak_memory_stats()

    def on_model_progress(event: dict):
        stage = event.get("stage")
        if stage == "memory_trim":
            log(started, f"TRIM block {event['block']}/50 | {event['report']} "
                         f"CUDA={event['cuda_mib']:.0f}MiB")
        elif stage == "transformer_block":
            log(started, f"BLOCK {event['block']:02d}/50 | "
                         f"{event['elapsed_s']:.1f}s total={event['total_elapsed_s']:.1f}s "
                         f"CUDA={event['cuda_mib']:.0f}MiB peak={event['peak_cuda_mib']:.0f}MiB")
        elif stage == "model_forward_complete":
            log(started, f"MODEL EVAL {event['step']}/{event['steps']} | "
                         f"video={event['video_shape']} audio={event['audio_shape']}")
        return True

    def on_sampler_progress(event: dict):
        if event.get("stage") == "step_complete":
            log(started, f"DENOISE STEP {event['step']}/{event['steps']} COMPLETE")
        return True

    log(started, "3/4 Run production joint denoising")
    model = None
    try:
        with H3ModelForward(
            text_embeddings, video_shape, audio_shape,
            model_path=DIFFUSION_MODEL_PATH, progress_callback=on_model_progress,
        ) as model:
            log_memory(started, "TRANSFORMER CONSTRUCTED")
            del text_embeddings
            gc.collect()
            torch.cuda.empty_cache()
            result = JointFlowSampler(
                video_shift=VIDEO_FLOW_SHIFT, audio_shift=AUDIO_FLOW_SHIFT,
            ).sample(
                video_noise, audio_noise, model, steps=steps, sampler=sampler_name,
                progress_callback=on_sampler_progress,
            )
    finally:
        # __exit__ closes transformer, output heads and projections. Drop the
        # now-empty wrapper before constructing either decoder.
        model = None
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

    del video_noise, audio_noise
    gc.collect()
    torch.cuda.empty_cache()
    if tuple(result.video.shape) != video_shape or tuple(result.audio.shape) != audio_shape:
        raise AssertionError("Denoised latent shapes do not match planned decoder inputs")
    if not bool(torch.isfinite(result.video).all()) or not bool(torch.isfinite(result.audio).all()):
        raise FloatingPointError("Denoised latents contain NaN/Inf")
    log(started, f"DENOISING PASS | video={tuple(result.video.shape)} audio={tuple(result.audio.shape)}")
    log_memory(started, "TRANSFORMER CLOSED; BEFORE ANY VAE LOAD")

    # Import decoder implementations only now; neither VAE module/checkpoint is
    # initialized or loaded during text encoding, conditioning, or denoising.
    from studio.video_vae import H3VideoDecoder
    from studio.audio_vae import H3AudioDecoder, SAMPLE_RATE, SAMPLES_PER_LATENT

    log(started, "4/4 Decode real sampler outputs with production Video VAE")
    video_decoder = H3VideoDecoder(VIDEO_VAE_PATH)
    try:
        video = video_decoder.decode(result.video)
        expected_video = (plan.frames, DEFAULT_HEIGHT, DEFAULT_WIDTH, 3)
        if tuple(video.shape) != expected_video:
            raise AssertionError(f"Decoded video {tuple(video.shape)} != expected {expected_video}")
        if not bool(torch.isfinite(video).all()):
            raise FloatingPointError("Decoded video contains NaN/Inf")
        video_frames = int(video.shape[0])
        video_duration = video_frames / fps
        log(started, f"VIDEO DECODE PASS | frames={tuple(video.shape)} "
                     f"peak_cuda={video_decoder.last_cuda_memory.get('peak_allocated_mib', 'n/a')}MiB "
                     f"host={video_decoder.last_host_memory}")
    finally:
        video_decoder.close()
        del video_decoder
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

    # The decoded RGB tensor can be hundreds of MiB. Validate it, then release
    # it before loading the Audio VAE so the two decoder outputs never overlap.
    del video
    gc.collect()
    log(started, f"VIDEO OUTPUT RELEASED | frames={video_frames} duration={video_duration:.3f}s")

    log(started, "Loading Audio VAE only after Video VAE close/release")
    audio_decoder = H3AudioDecoder(AUDIO_VAE_PATH)
    try:
        # Sampler [stereo, channels, time] -> decoder [batch, channels, stereo, time].
        audio_input = result.audio.permute(1, 0, 2).unsqueeze(0).contiguous()
        waveform = audio_decoder.decode(audio_input)
        expected_samples = audio_t * SAMPLES_PER_LATENT
        if tuple(waveform.shape) != (2, expected_samples):
            raise AssertionError(f"Decoded audio {tuple(waveform.shape)} != (2,{expected_samples})")
        if not bool(torch.isfinite(waveform).all()):
            raise FloatingPointError("Decoded audio contains NaN/Inf")
        log(started, f"AUDIO DECODE PASS | waveform={tuple(waveform.shape)} "
                     f"sample_rate={SAMPLE_RATE}Hz duration={waveform.shape[-1]/SAMPLE_RATE:.3f}s "
                     f"host={audio_decoder.last_host_memory}")
    finally:
        audio_decoder.close()
        del audio_decoder
        gc.collect()

    audio_duration = waveform.shape[-1] / SAMPLE_RATE
    peak = torch.cuda.max_memory_allocated() / 2**20
    if abs(video_duration - audio_duration) > 1.0 / fps:
        raise AssertionError(
            f"Decoded duration mismatch: video={video_duration:.4f}s audio={audio_duration:.4f}s"
        )
    log(started, f"PASS | one-step denoising + both VAEs | "
                 f"video={video_frames} frames/{video_duration:.3f}s "
                 f"audio={waveform.shape[-1]} samples/{audio_duration:.3f}s")
    print(
        f"RESULT real_decode=PASS sampler={sampler_name} steps={steps} "
        f"video_frames={video_frames} audio_samples={waveform.shape[-1]} "
        f"sample_rate={SAMPLE_RATE} video_seconds={video_duration:.4f} "
        f"audio_seconds={audio_duration:.4f} peak_cuda_mb={peak:.1f} "
        f"elapsed_s={time.perf_counter()-started:.1f}",
        flush=True,
    )
    print("LIMIT: decoder outputs validated; media encoding/mux is not run.", flush=True)

    del result, waveform, audio_input
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
