#!/usr/bin/env python3
"""End-to-end real-GGUF transformer + final-head test using production modules.

Prompt conditioning and latent inputs are prepared here. The production
H3Transformer runs all 50 blocks; H3OutputHeads produces final audio/video
patch predictions. Latents remain synthetic until the joint sampler is wired.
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
    DIFFUSION_MODEL_PATH, TEXT_ENCODER_PATH, CLIP_PROJECTION_PATH,
    DEFAULT_WIDTH, DEFAULT_HEIGHT, DEFAULT_FPS, DEFAULT_FRAMES,
    VIDEO_FLOW_SHIFT, AUDIO_FLOW_SHIFT, TRANSFORMER_ROW_TILE,
    ATTENTION_QUERY_TILE, OUTPUT_HEAD_ROW_TILE, AUDIO_LATENT_RATE,
)
from studio.text_encoder import encode_prompt, close_cached_encoder
from studio.text_conditioning import refine_text_embeddings
from studio.packing import (
    build_packed_fl2va,
    assemble_joint_embeddings,
    load_fl2va_input_projections,
)
from studio.transformer import H3Transformer
from studio.output_heads import H3OutputHeads
from studio.scheduler import time_shift_sigma

MODEL_PATH = DIFFUSION_MODEL_PATH
QWEN_PATH = TEXT_ENCODER_PATH
CLIP_PATH = CLIP_PROJECTION_PATH

PROMPT = "A cinematic wide shot of a coastal city at sunrise, waves moving along the shore."
FRAMES, FPS, HEIGHT, WIDTH = DEFAULT_FRAMES, DEFAULT_FPS, DEFAULT_HEIGHT, DEFAULT_WIDTH
HIDDEN = 5376
VIDEO_T = ((FRAMES - 5) // 17) * 5 + 2
AUDIO_T = round(FRAMES / FPS * AUDIO_LATENT_RATE)
LATENT_SHAPE = (VIDEO_T, HEIGHT // 16, WIDTH // 16)
SEED = 20261212
SIGMA_VIDEO = 0.5
SIGMA_AUDIO = time_shift_sigma(SIGMA_VIDEO, VIDEO_FLOW_SHIFT, AUDIO_FLOW_SHIFT)


def log(start: float, message: str) -> None:
    print(f"[{time.perf_counter()-start:6.1f}s] {message}", flush=True)


def main() -> None:
    start = time.perf_counter()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    for path in (MODEL_PATH, QWEN_PATH, CLIP_PATH):
        if not path.is_file():
            raise FileNotFoundError(path)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    log(start, f"GPU={torch.cuda.get_device_name(0)} | target={WIDTH}x{HEIGHT} | frames={FRAMES}")

    log(start, "1/4 Encoding prompt with Qwen3-VL + ClipProj")
    text_states = encode_prompt(
        PROMPT, QWEN_PATH, CLIP_PATH, unload_after_encode=True, n_gpu_layers=-1
    )
    close_cached_encoder()
    log(start, f"Qwen/ClipProj output={tuple(text_states.shape)}")

    log(start, "2/4 Applying real GGUF condition projection and token refiners")
    text_embeddings = refine_text_embeddings(text_states, MODEL_PATH, device="cuda")
    text_len = int(text_embeddings.shape[1])
    log(start, f"Refined text rows={text_len}")

    log(start, "3/4 Building packed sequence and real modality input projections")
    packed = build_packed_fl2va(text_len, LATENT_SHAPE, AUDIO_T, audio_channels=2)
    expected_video_rows = LATENT_SHAPE[0] * (HEIGHT // 32) * (WIDTH // 32)
    expected_audio_rows = 2 * AUDIO_T
    if (packed["video_rows"], packed["audio_rows"]) != (
        expected_video_rows, expected_audio_rows
    ):
        raise AssertionError(
            f"Target row geometry mismatch: "
            f"video={packed['video_rows']} (expected {expected_video_rows}), "
            f"audio={packed['audio_rows']} (expected {expected_audio_rows})"
        )
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    video_latent = torch.randn((1, 24, *LATENT_SHAPE), generator=generator)
    audio_latent = torch.randn((2, 32, AUDIO_T), generator=generator)
    video_proj, audio_proj = load_fl2va_input_projections(str(MODEL_PATH), device="cuda")
    hidden = assemble_joint_embeddings(
        text_embeddings, video_latent, audio_latent, packed,
        video_projection=video_proj, audio_projection=audio_proj,
    )
    del text_embeddings, text_states, video_latent, audio_latent, video_proj, audio_proj
    close_cached_encoder()
    gc.collect()
    torch.cuda.empty_cache()
    seq = packed["seq_len"]
    if tuple(hidden.shape) != (1, seq, HIDDEN) or not bool(torch.isfinite(hidden).all()):
        raise AssertionError(f"Invalid joint embeddings: {tuple(hidden.shape)}")
    log(
        start,
        f"Joint embeddings ready | text={text_len} "
        f"audio={packed['audio_rows']} video={packed['video_rows']} seq={seq}",
    )

    log(start, "4/4 Running production H3Transformer (50 streamed GGUF blocks)")
    torch.cuda.reset_peak_memory_stats()

    def on_block(event: dict) -> None:
        if event.get("stage") == "memory_trim":
            log(
                start,
                f"MEMORY TRIM after block {event['block']}/50 | "
                f"{event['report']} CUDA={event['cuda_mib']:.0f}MiB",
            )
            return
        log(
            start,
            f"BLOCK {event['block']:02d}/50 PASS | "
            f"block={event['elapsed_s']:.1f}s total={event['total_elapsed_s']:.1f}s "
            f"CUDA={event['cuda_mib']:.0f}MiB peak={event['peak_cuda_mib']:.0f}MiB",
        )

    with H3Transformer(MODEL_PATH, row_tile=TRANSFORMER_ROW_TILE, query_tile=ATTENTION_QUERY_TILE) as transformer:
        hidden_out = transformer.forward(
            hidden, packed,
            sigma_video=SIGMA_VIDEO,
            sigma_audio=SIGMA_AUDIO,
            progress_callback=on_block,
        )
    del hidden
    peak = torch.cuda.max_memory_allocated() / 2**20
    if tuple(hidden_out.shape) != (seq, HIDDEN) or not bool(torch.isfinite(hidden_out).all()):
        raise AssertionError(f"Invalid transformer output: {tuple(hidden_out.shape)}")
    log(start, f"ALL 50 TRANSFORMER BLOCKS PASS | output={tuple(hidden_out.shape)} peak_cuda={peak:.0f}MiB")

    log(start, "Running final AdaLN and streamed video/audio output heads")
    target_hidden = hidden_out[text_len:]
    timestep_video = 1.0 - SIGMA_VIDEO
    timestep_audio = 1.0 - SIGMA_AUDIO
    unique_times = sorted({timestep_video, timestep_audio})
    lookup = {value: index for index, value in enumerate(unique_times)}
    final_indices = torch.tensor(
        [lookup[timestep_audio]] * packed["audio_rows"]
        + [lookup[timestep_video]] * packed["video_rows"],
        dtype=torch.long,
    )
    heads = H3OutputHeads(str(MODEL_PATH), row_tile=OUTPUT_HEAD_ROW_TILE)
    try:
        final_table = heads.final_modulation(unique_times)
        final_modulation = final_table.index_select(0, final_indices)
        video_all, audio_all = heads(target_hidden, final_modulation)
        audio_count = packed["audio_rows"]
        audio_prediction = audio_all[:audio_count]
        video_prediction = video_all[audio_count:]
        if tuple(audio_prediction.shape) != (expected_audio_rows, 32):
            raise AssertionError(
                f"Unexpected audio prediction: {tuple(audio_prediction.shape)} "
                f"(expected {(expected_audio_rows, 32)})"
            )
        if tuple(video_prediction.shape) != (expected_video_rows, 96):
            raise AssertionError(
                f"Unexpected video prediction: {tuple(video_prediction.shape)} "
                f"(expected {(expected_video_rows, 96)})"
            )
        if not bool(torch.isfinite(audio_prediction).all() and torch.isfinite(video_prediction).all()):
            raise FloatingPointError("Final heads produced NaN/Inf")
        log(
            start,
            f"FINAL HEADS PASS | audio={tuple(audio_prediction.shape)} "
            f"video={tuple(video_prediction.shape)}",
        )
    finally:
        heads.close()

    print(
        f"RESULT blocks=50 final_heads=PASS text_tokens={text_len} "
        f"audio_rows={audio_count} video_rows={packed['video_rows']} "
        f"seq={seq} peak_cuda_mb={peak:.1f} elapsed_s={time.perf_counter()-start:.1f}",
        flush=True,
    )
    print(
        "LIMIT: latents are synthetic; joint denoising, VAE decode and media generation are not run.",
        flush=True,
    )
    del hidden_out, target_hidden, final_table, final_modulation
    del audio_prediction, video_prediction, audio_all, video_all
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
