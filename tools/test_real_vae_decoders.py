"""Independent smoke test for the proven MiniMax-H3 video/audio VAE decoders.

Uses deterministic zero latents at the production 512x288 / 124-frame geometry.
No latent or intermediate files are written.
"""
from __future__ import annotations

import gc
import time

import torch

from management.settings import (
    AUDIO_VAE_PATH,
    VIDEO_VAE_PATH,
    DEFAULT_FRAMES,
    DEFAULT_FPS,
    AUDIO_LATENT_RATE,
    DEFAULT_HEIGHT,
    DEFAULT_WIDTH,
)
from studio.h3_native.vae import TemporalPlan
from studio.audio_vae import H3AudioDecoder, SAMPLE_RATE, SAMPLES_PER_LATENT
from studio.video_vae import H3VideoDecoder


def log(message: str, started: float) -> None:
    print(f"[{time.perf_counter() - started:6.1f}s] {message}", flush=True)


def main() -> None:
    started = time.perf_counter()
    if not torch.cuda.is_available():
        raise RuntimeError("Video VAE smoke test requires CUDA.")

    video_shape = (
        1, 24,
        TemporalPlan.of_frames(DEFAULT_FRAMES).latent_t,
        DEFAULT_HEIGHT // 16,
        DEFAULT_WIDTH // 16,
    )
    audio_t = round(DEFAULT_FRAMES / DEFAULT_FPS * AUDIO_LATENT_RATE)

    log(f"VIDEO VAE load | latent={video_shape}", started)
    video_decoder = H3VideoDecoder(VIDEO_VAE_PATH)
    try:
        video_latent = torch.zeros(video_shape, dtype=torch.float32)
        video = video_decoder.decode(video_latent)
        expected_video = (DEFAULT_FRAMES, DEFAULT_HEIGHT, DEFAULT_WIDTH, 3)
        if tuple(video.shape) != expected_video:
            raise RuntimeError(
                f"Video VAE shape {tuple(video.shape)}; expected {expected_video}"
            )
        if not bool(torch.isfinite(video).all().item()):
            raise RuntimeError("Video VAE output contains NaN or Inf.")
        peak = video_decoder.last_cuda_memory.get("peak_allocated_mib", "n/a")
        log(f"VIDEO VAE PASS | frames={tuple(video.shape)} peak_cuda={peak}MiB", started)
        del video, video_latent
    finally:
        video_decoder.close()
        del video_decoder
        gc.collect()
        torch.cuda.empty_cache()

    log(f"AUDIO VAE load | latent=(1,32,2,{audio_t})", started)
    audio_decoder = H3AudioDecoder(AUDIO_VAE_PATH)
    try:
        # The sampler uses [2,32,T]; the reference decoder contract is [1,32,2,T].
        audio_latent = torch.zeros((1, 32, 2, audio_t), dtype=torch.float32)
        waveform = audio_decoder.decode(audio_latent)
        expected_samples = audio_t * SAMPLES_PER_LATENT
        if tuple(waveform.shape) != (2, expected_samples):
            raise RuntimeError(
                f"Audio VAE shape {tuple(waveform.shape)}; "
                f"expected (2,{expected_samples})"
            )
        if not bool(torch.isfinite(waveform).all().item()):
            raise RuntimeError("Audio VAE output contains NaN or Inf.")
        log(
            f"AUDIO VAE PASS | waveform={tuple(waveform.shape)} "
            f"sample_rate={SAMPLE_RATE}Hz",
            started,
        )
        del waveform, audio_latent
    finally:
        audio_decoder.close()
        del audio_decoder
        gc.collect()

    log("PASS | both reference VAE decoders independently validated", started)


if __name__ == "__main__":
    main()
