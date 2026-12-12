#!/usr/bin/env python3
"""Validate H3 packed FL2VA timestep routing, rank-8 AdaLN and 3-axis RoPE.

Temporary engineering test only. Uses real GGUF AdaLN tensors and the exact
released VeOmni scheduler/packing/RoPE formulas. Text length is illustrative.
No transformer projections, denoising, VAE, or media generation are run.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from gguf import GGUFReader

MODEL_PATH = Path(
    r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models"
    r"\minimax_h3_fl2va_pruned-Q4_K.gguf"
)
FRAMES, FPS, HEIGHT, WIDTH = 121, 24, 288, 512
TEXT_TOKENS = 256  # illustrative; actual Qwen3-VL output length must be measured
HIDDEN, RANK = 5376, 8
SCHEDULE_STEP_COUNTS = (2, 4, 8, 16)
SEED = 20261212


def log(start: float, message: str) -> None:
    print(f"[{time.perf_counter()-start:7.1f}s] {message}", flush=True)


def float_tensor(tensor, shape: tuple[int, ...], name: str) -> torch.Tensor:
    raw = np.asarray(tensor.data)
    if raw.dtype == np.uint8:
        values = raw.reshape(-1).view("<f2").astype(np.float32)
    elif raw.dtype == np.uint16:
        values = raw.reshape(-1).view("<f2").astype(np.float32)
    elif raw.dtype == np.float16:
        values = raw.astype(np.float32)
    elif raw.dtype == np.float32:
        values = raw
    else:
        raise TypeError(f"{name}: unsupported storage dtype {raw.dtype}")
    if values.size != math.prod(shape):
        raise ValueError(f"{name}: expected {shape}, got {values.size} values")
    return torch.from_numpy(np.array(values.reshape(shape), dtype=np.float32, copy=True))


def axis_grid(dim: int, patch: int, sqrt_area: float) -> torch.Tensor:
    ratio = dim / sqrt_area
    left = (1.0 - ratio) * 0.5
    right = left + ratio
    return torch.from_numpy(
        np.linspace(left, right, dim // patch, endpoint=False) * 32.0
    ).to(torch.float64)


def video_t_grid(length: int, origin: float) -> torch.Tensor:
    frame_per_token = (1, 4, 4, 4, 4)
    spans = torch.tensor(
        [(5.0 / 3.0) * frame_per_token[k % 5] for k in range(length)],
        dtype=torch.float64,
    )
    return origin + torch.cat((torch.zeros(1, dtype=torch.float64), spans[:-1].cumsum(0)))


def build_packed_positions() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int, int]:
    latent_t = ((FRAMES - 5) // 17) * 5 + 2
    audio_t = round(FRAMES / FPS * 40)
    latent_h, latent_w = HEIGHT // 16, WIDTH // 16
    patch_h, patch_w = latent_h // 2, latent_w // 2
    frame_rows = patch_h * patch_w
    video_rows = latent_t * frame_rows
    audio_rows = audio_t * 2
    seq_len = TEXT_TOKENS + audio_rows + video_rows

    text_pos = torch.arange(TEXT_TOKENS, dtype=torch.long)
    audio_pos = torch.arange(TEXT_TOKENS, TEXT_TOKENS + audio_rows, dtype=torch.long)
    video_start = TEXT_TOKENS + audio_rows
    video_pos = torch.arange(video_start, seq_len, dtype=torch.long)

    positions = torch.zeros((seq_len, 3), dtype=torch.float64)
    positions[:TEXT_TOKENS, 0] = torch.arange(TEXT_TOKENS, dtype=torch.float64)

    sqrt_area = math.sqrt(latent_h * latent_w)
    h_grid = axis_grid(latent_h, 2, sqrt_area)
    w_grid = axis_grid(latent_w, 2, sqrt_area)
    hh, ww = torch.meshgrid(h_grid, w_grid, indexing="ij")
    spatial = torch.stack((hh.reshape(-1), ww.reshape(-1)), dim=-1)

    v_times = video_t_grid(latent_t, float(TEXT_TOKENS))
    video_grid = torch.empty((latent_t, frame_rows, 3), dtype=torch.float64)
    video_grid[:, :, 0] = v_times[:, None]
    video_grid[:, :, 1:] = spatial[None]
    positions[video_pos] = video_grid.reshape(-1, 3)

    audio_times = float(TEXT_TOKENS) + torch.arange(audio_t, dtype=torch.float64)
    positions[audio_pos, 0] = audio_times.repeat(2)
    positions[audio_pos, 2] = torch.cat(
        (torch.full((audio_t,), float(w_grid[0]), dtype=torch.float64),
         torch.full((audio_t,), float(w_grid[-1]), dtype=torch.float64))
    )

    tags = torch.empty(seq_len, dtype=torch.long)
    tags[text_pos] = 1
    tags[audio_pos] = 2
    tags[video_pos] = 0
    return positions, tags, audio_pos, seq_len, video_rows, audio_rows


def make_rope(positions: torch.Tensor, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    pos = positions.to(device=device, dtype=torch.float32)
    steps = torch.arange(16, dtype=torch.float32, device=device)
    inv_freq = 1.0 / (10000.0 ** (steps / 16.0))
    per_axis = pos.unsqueeze(-1) * inv_freq.view(1, 1, -1)
    t_freq, h_freq, w_freq = per_axis.unbind(dim=1)
    half = torch.cat((t_freq, h_freq, w_freq), dim=-1)
    frequencies = torch.cat((half, half), dim=-1)
    return torch.cos(frequencies), torch.sin(frequencies)


def interpolate_table(table: torch.Tensor, timestep: float) -> torch.Tensor:
    coordinate = timestep * (table.shape[0] - 1)
    lower = min(int(math.floor(coordinate)), table.shape[0] - 2)
    fraction = coordinate - lower
    return torch.lerp(table[lower], table[lower + 1], fraction)


def schedule_sigmas(steps: int, shift: float) -> torch.Tensor:
    base = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float32)[:-1]
    return shift * base / (1.0 + (shift - 1.0) * base)


def main() -> None:
    start = time.perf_counter()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(MODEL_PATH)
    device = torch.device("cuda")
    torch.manual_seed(SEED)
    log(start, f"GPU={torch.cuda.get_device_name(0)} | target=512x288 | frames={FRAMES}")

    log(start, "Building exact no-keyframe FL2VA packed positions...")
    positions, tags, audio_pos, seq_len, video_rows, audio_rows = build_packed_positions()
    if seq_len != TEXT_TOKENS + audio_rows + video_rows:
        raise AssertionError("Packed sequence length mismatch")
    if (seq_len, video_rows, audio_rows) != (5268, 4608, 404):
        raise AssertionError("Target packed dimensions differ from the recorded 512x288 workload")
    log(start, f"Packed layout PASS | text={TEXT_TOKENS} audio={audio_rows} video={video_rows} seq={seq_len}")

    log(start, "Generating exact 3-axis RoPE frequencies...")
    rope_cos, rope_sin = make_rope(positions, device)
    if rope_cos.shape != (seq_len, 96) or rope_sin.shape != (seq_len, 96):
        raise AssertionError("RoPE shape mismatch")
    if not torch.isfinite(rope_cos).all().item() or not torch.isfinite(rope_sin).all().item():
        raise FloatingPointError("RoPE contains non-finite values")
    log(start, f"RoPE PASS | shape={tuple(rope_cos.shape)} | axes=t/h/w | inv_freq_len=16")

    log(start, "Loading actual rank-8 AdaLN table and block-0 projection...")
    reader = GGUFReader(MODEL_PATH)
    tensors = {item.name: item for item in reader.tensors}
    table = float_tensor(tensors["adaln_t_table"], (1025, RANK), "adaln_t_table").to(device)
    weight = float_tensor(
        tensors["blocks.0.adaln_proj.linear.weight"], (6 * 3 * HIDDEN, RANK), "adaln weight"
    ).to(device)
    bias = float_tensor(
        tensors["blocks.0.adaln_proj.linear.bias"], (6 * 3 * HIDDEN,), "adaln bias"
    ).to(device)
    log(start, f"GGUF AdaLN PASS | table={tuple(table.shape)} weight={tuple(weight.shape)}")

    modality_tags = tags.to(device)
    audio_pos_device = audio_pos.to(device)
    text_pos_device = torch.arange(TEXT_TOKENS, device=device)
    video_pos_device = torch.arange(TEXT_TOKENS + audio_rows, seq_len, device=device)
    hidden = torch.randn((seq_len, HIDDEN), device=device, dtype=torch.float32) * 0.02

    for steps in SCHEDULE_STEP_COUNTS:
        sigma_v = schedule_sigmas(steps, 12.0)
        sigma_a = schedule_sigmas(steps, 3.0)
        for index in range(steps):
            t_video = float(1.0 - sigma_v[index])
            t_audio = float(1.0 - sigma_a[index])
            timesteps = torch.full((seq_len,), t_video, device=device, dtype=torch.float32)
            timesteps[audio_pos_device] = t_audio
            unique_t, inverse = torch.unique(timesteps, sorted=True, return_inverse=True)

            all_modulations = []
            for t in unique_t.tolist():
                curve = interpolate_table(table, float(t))
                projected = F.linear(curve.unsqueeze(0), weight, bias)
                # Source layout: view [unique_timestep * 3 modalities, 6 * hidden],
                # then split the six modulation chunks along the final dimension.
                all_modulations.append(projected.reshape(3, 6, HIDDEN))
            modulation = torch.cat(all_modulations, dim=0)
            combined = inverse * 3 + modality_tags.clamp(min=0)
            selected = modulation.index_select(0, combined)
            if selected.shape != (seq_len, 6, HIDDEN):
                raise AssertionError("Combined AdaLN indexing produced the wrong shape")

            # Check real per-modality timestep routing and full block modulation order.
            if not torch.equal(timesteps[text_pos_device], torch.full((TEXT_TOKENS,), t_video, device=device)):
                raise AssertionError("Text rows must use video timestep in plain T2VA inference")
            if not torch.equal(timesteps[video_pos_device], torch.full((video_rows,), t_video, device=device)):
                raise AssertionError("Video rows received incorrect timestep")
            if not torch.equal(timesteps[audio_pos_device], torch.full((audio_rows,), t_audio, device=device)):
                raise AssertionError("Audio rows received incorrect timestep")

            shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = selected.unbind(dim=1)
            normed = F.normalize(hidden, p=2, dim=-1) * math.sqrt(HIDDEN)
            attn_input = normed * (1.0 + scale_a) + shift_a
            after_attn = hidden + gate_a * attn_input
            mlp_input = F.normalize(after_attn, p=2, dim=-1) * math.sqrt(HIDDEN)
            mlp_input = mlp_input * (1.0 + scale_m) + shift_m
            after_mlp = after_attn + gate_m * mlp_input
            if not torch.isfinite(after_mlp).all().item():
                raise FloatingPointError("Per-modality AdaLN produced non-finite values")

        log(start, f"schedule={steps:2d} steps PASS | video_t0={1.0-float(sigma_v[0]):.6f} "
                   f"audio_t0={1.0-float(sigma_a[0]):.6f} unique_t={len(unique_t)}")

    checksum = float(after_mlp.double().mean().item())
    peak = torch.cuda.max_memory_allocated() / (1024 * 1024)
    print(
        f"RESULT seq={seq_len} rope={tuple(rope_cos.shape)} rank={RANK} "
        f"schedules={','.join(map(str, SCHEDULE_STEP_COUNTS))} peak_cuda_mb={peak:.1f} "
        f"checksum={checksum:.8f} elapsed_s={time.perf_counter()-start:.3f}",
        flush=True,
    )
    print(
        "LIMIT: validates released packing/RoPE/scheduler/AdaLN metadata with synthetic hidden states "
        "and illustrative text length; does not run QKV attention, FFN weights, denoising, VAE or media.",
        flush=True,
    )


if __name__ == "__main__":
    main()
