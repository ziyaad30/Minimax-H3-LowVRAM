#!/usr/bin/env python3
"""Calculate MiniMax-H3 FL2VA's packed sequence from the released layout formulas.

This is a shape calculator, not a runtime or memory predictor. Geometry and
packing formulas mirror the public H3 inference implementation.
"""
from __future__ import annotations

FPS = 24
NUM_FRAMES = 121  # user's previous five-second workload: 121 frames ~= 5.04s
TEXT_TOKENS = 256  # illustrative prompt length; replace with measured Qwen3-VL length
KEYFRAME_COUNT = 0  # T2VA=0; first/last-frame FL2VA can use 1 or 2
VIDEO_VAE_SPATIAL = 16
VIDEO_PATCH = 2
AUDIO_RATE = 40
AUDIO_CHANNELS = 2
REFERENCE_SEQUENCE = 6144

CANDIDATES = (
    ("512x288", 512, 288),
    ("640x360", 640, 360),
    ("768x432", 768, 432),
    ("896x504", 896, 504),
    ("1024x576", 1024, 576),
    ("1280x720", 1280, 720),
    ("1536x864", 1536, 864),
)


def main() -> None:
    # Matches public FL2VA inference latent allocation.
    video_latent_t = ((NUM_FRAMES - 5) // 17) * 5 + 2
    audio_latent_t = round(NUM_FRAMES / FPS * AUDIO_RATE)
    audio_rows = audio_latent_t * AUDIO_CHANNELS
    alignment = VIDEO_VAE_SPATIAL * VIDEO_PATCH

    print("MiniMax-H3 FL2VA | exact packed-shape calculator", flush=True)
    print(f"Frames={NUM_FRAMES} | duration={NUM_FRAMES / FPS:.3f}s | fps={FPS}", flush=True)
    print(f"Video latent T=((frames-5)//17)*5+2 = {video_latent_t}", flush=True)
    print(f"Audio latent T=round(frames/24*40) = {audio_latent_t} per channel | stereo rows={audio_rows}", flush=True)
    print(f"Spatial: VAE /{VIDEO_VAE_SPATIAL}, patch /{VIDEO_PATCH} | input alignment={alignment}", flush=True)
    print(f"Text tokens={TEXT_TOKENS} (illustrative; replace with actual prompt embedding length) | keyframes={KEYFRAME_COUNT}", flush=True)
    print("Non-aligned dimensions are center-cropped/down-aligned by the released VAE processor, not rounded up.", flush=True)
    print()
    print(f"{'request':>10} {'used canvas':>13} {'grid':>9} {'video':>9} {'audio':>7} {'cond':>7} {'seq_len':>9} {'vs6144':>8} {'attn²':>8}")
    print("-" * 100)

    for label, requested_w, requested_h in CANDIDATES:
        used_w = (requested_w // alignment) * alignment
        used_h = (requested_h // alignment) * alignment
        latent_w, latent_h = used_w // VIDEO_VAE_SPATIAL, used_h // VIDEO_VAE_SPATIAL
        grid_w, grid_h = latent_w // VIDEO_PATCH, latent_h // VIDEO_PATCH
        rows_per_frame = grid_w * grid_h
        video_rows = video_latent_t * rows_per_frame
        cond_rows = KEYFRAME_COUNT * rows_per_frame
        seq_len = TEXT_TOKENS + cond_rows + audio_rows + video_rows
        ratio = seq_len / REFERENCE_SEQUENCE
        print(
            f"{label:>10} {used_w:5}x{used_h:<7} {grid_w:3}x{grid_h:<3} "
            f"{video_rows:9,d} {audio_rows:7,d} {cond_rows:7,d} {seq_len:9,d} "
            f"{ratio:7.2f}x {ratio * ratio:7.2f}x",
            flush=True,
        )

    print()
    print("Interpretation:")
    print("- seq_len = text_len + keyframe_condition_rows + stereo_audio_rows + video_patch_rows.")
    print("- One keyframe adds one spatial frame grid; two keyframes add two.")
    print("- attn² is only the theoretical dense-attention area ratio vs 6,144 tokens, not an ETA.")
    print("- Public H3 release uses full attention; its sparse-attention implementation is not included.")
    print("- This does not include reference-media rows, padding, or any prompt-specific token length beyond TEXT_TOKENS.")
    print("- This calculator does not execute H3 or predict whether a candidate fits the GTX 1650.")


if __name__ == "__main__":
    main()
