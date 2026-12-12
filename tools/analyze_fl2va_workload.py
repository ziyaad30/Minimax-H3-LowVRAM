#!/usr/bin/env python3
"""Estimate real MiniMax-H3 FL2VA sequence sizes for five-second widescreen clips.

Engineering calculator only. It does not run the transformer or claim generation
speed. The assumptions are printed so they can be reconciled with the official
VAE implementation before being treated as exact.
"""
from __future__ import annotations

import math

FPS = 24
DURATION_SECONDS = 5.0
VIDEO_TEMPORAL_LATENTS = 37  # documented H3 layout estimate for 124 frames
AUDIO_TOKENS_PER_SECOND_PER_CHANNEL = 40
AUDIO_CHANNELS = 2
VIDEO_SPATIAL_DOWNSAMPLE = 16
VIDEO_PATCH = 2
ALIGNMENT = VIDEO_SPATIAL_DOWNSAMPLE * VIDEO_PATCH
REFERENCE_SEQUENCE = 6144

# Exact 16:9 requests, plus nearby aligned canvases where useful.
CANDIDATES = (
    ("512x288", 512, 288),
    ("640x360", 640, 360),
    ("768x432", 768, 432),
    ("896x504", 896, 504),
    ("1024x576", 1024, 576),
    ("1280x720", 1280, 720),
    ("1536x864", 1536, 864),
)


def aligned(value: int, multiple: int) -> int:
    return math.ceil(value / multiple) * multiple


def main() -> None:
    frames = round(DURATION_SECONDS * FPS)
    # H3 VAE frame layout documented as 17n+5; choose the next legal count.
    legal_frames = frames if frames >= 5 and (frames - 5) % 17 == 0 else (
        5 + math.ceil((frames - 5) / 17) * 17
    )
    duration = legal_frames / FPS
    audio_tokens = math.ceil(duration * AUDIO_TOKENS_PER_SECOND_PER_CHANNEL) * AUDIO_CHANNELS

    print("MiniMax-H3 FL2VA | five-second widescreen workload estimate", flush=True)
    print(f"Requested: {DURATION_SECONDS:.2f}s @ {FPS} FPS | nominal_frames={frames}", flush=True)
    print(f"VAE frame layout: {legal_frames} frames ({duration:.3f}s) | video_latent_frames={VIDEO_TEMPORAL_LATENTS}", flush=True)
    print(f"Audio estimate: {AUDIO_TOKENS_PER_SECOND_PER_CHANNEL} tokens/s/channel x {AUDIO_CHANNELS} channels = {audio_tokens} tokens", flush=True)
    print(f"Video token grid: latent spatial downsample={VIDEO_SPATIAL_DOWNSAMPLE}, patch={VIDEO_PATCH}, alignment={ALIGNMENT}", flush=True)
    print("NOTE: spatial/temporal/audio rates are engineering assumptions from current architecture notes; verify against official VAE/tokenizer code.", flush=True)
    print()
    print(f"{'request':>10} {'canvas':>11} {'crop/pad':>11} {'video':>9} {'audio':>7} {'joint':>9} {'vs 6144':>9} {'attn²':>9}")
    print("-" * 88)

    for label, requested_w, requested_h in CANDIDATES:
        canvas_w = aligned(requested_w, ALIGNMENT)
        canvas_h = aligned(requested_h, ALIGNMENT)
        video_grid_w = canvas_w // ALIGNMENT
        video_grid_h = canvas_h // ALIGNMENT
        video_tokens = VIDEO_TEMPORAL_LATENTS * video_grid_w * video_grid_h
        joint = video_tokens + audio_tokens
        ratio = joint / REFERENCE_SEQUENCE
        attention_ratio = ratio * ratio
        crop = f"{requested_w}x{requested_h}" if (canvas_w, canvas_h) != (requested_w, requested_h) else "none"
        print(
            f"{label:>10} {canvas_w:4}x{canvas_h:<6} {crop:>11} "
            f"{video_tokens:9,d} {audio_tokens:7,d} {joint:9,d} "
            f"{ratio:8.2f}x {attention_ratio:8.2f}x",
            flush=True,
        )

    print()
    print("Interpretation:")
    print("- 'joint' is estimated video + stereo-audio sequence length, before packing/padding details.")
    print("- 'attn²' is the dense-attention sequence-area ratio vs 6,144 tokens, not a runtime prediction.")
    print("- Cropping/padding is shown because the DiT patch grid needs aligned dimensions; verify actual VAE padding rules.")
    print("- Conditioning/text tokens are not added: they may be cross-attention context rather than self-attention sequence.")
    print("- No ETA is inferred from the synthetic 50-block test.")


if __name__ == "__main__":
    main()
