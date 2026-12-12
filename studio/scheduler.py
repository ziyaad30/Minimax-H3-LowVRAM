"""MiniMax-H3 FL2VA joint rectified-flow sampling math.

This module contains only the scheduler and coupled video/audio update rules.
It has no dependency on the reference engine, ComfyUI, or model-loading code.
"""
from __future__ import annotations

import math
import torch


def time_shift_sigma(sigma: float, from_shift: float, to_shift: float) -> float:
    """Map a video sigma to its synchronized audio sigma."""
    if from_shift <= 0.0 or to_shift <= 0.0:
        raise ValueError("Sigma shifts must be positive")
    sigma = float(sigma)
    if not math.isfinite(sigma) or not 0.0 <= sigma <= 1.0:
        raise ValueError(f"sigma must be finite and in [0, 1], got {sigma}")
    base = sigma / (from_shift + sigma * (1.0 - from_shift))
    return to_shift * base / (1.0 + (to_shift - 1.0) * base)


def build_res_multistep_sigmas(
    steps: int,
    video_shift: float = 12.0,
    audio_shift: float = 3.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build the reference 1000-entry shifted sigma grid for both modalities."""
    if isinstance(steps, bool) or int(steps) != steps or not 1 <= int(steps) <= 20:
        raise ValueError("steps must be an integer from 1 through 20")
    if not math.isfinite(float(video_shift)) or not math.isfinite(float(audio_shift)):
        raise ValueError("Sigma shifts must be finite")
    if video_shift <= 0.0 or audio_shift <= 0.0:
        raise ValueError("Sigma shifts must be positive")

    steps = int(steps)
    base = torch.arange(1, 1001, dtype=torch.float32) / 1000.0
    table = float(video_shift) * base / (
        1.0 + (float(video_shift) - 1.0) * base
    )
    stride = 1000.0 / steps
    values = [
        float(table[-(1 + int(index * stride))].item())
        for index in range(steps)
    ]
    video_sigmas = torch.tensor(values + [0.0], dtype=torch.float32)
    audio_values = [
        time_shift_sigma(value, float(video_shift), float(audio_shift))
        for value in values
    ]
    audio_sigmas = torch.tensor(audio_values + [0.0], dtype=torch.float32)

    _validate_sigma_grid(video_sigmas, steps, "video")
    _validate_sigma_grid(audio_sigmas, steps, "audio")
    for video_sigma, audio_sigma in zip(video_sigmas[:-1], audio_sigmas[:-1]):
        expected = time_shift_sigma(float(video_sigma), video_shift, audio_shift)
        if abs(expected - float(audio_sigma)) >= 1e-6:
            raise RuntimeError("Video/audio sigma mapping mismatch")
    return video_sigmas, audio_sigmas


def _validate_sigma_grid(sigmas: torch.Tensor, steps: int, name: str) -> None:
    if sigmas.dtype != torch.float32 or sigmas.device.type != "cpu":
        raise TypeError(f"{name} sigmas must be CPU float32")
    if tuple(sigmas.shape) != (steps + 1,):
        raise ValueError(f"{name} sigma count must be steps + 1")
    if not bool(torch.isfinite(sigmas).all()):
        raise ValueError(f"{name} sigma grid contains non-finite values")
    if not bool(torch.all(sigmas[:-1] > sigmas[1:])):
        raise ValueError(f"{name} sigma grid must be strictly descending")
    if float(sigmas[-1]) != 0.0:
        raise ValueError(f"{name} sigma grid must terminate at zero")


def _res_coefficients(sigmas: torch.Tensor, index: int):
    sigma_next = sigmas[index + 1]
    if index == 0 or float(sigma_next) == 0.0:
        return None
    t = -sigmas[index].log()
    t_next = -sigma_next.log()
    t_prev = -sigmas[index - 1].log()
    h = t_next - t
    c2 = (t_prev - t) / h
    phi1 = torch.expm1(-h) / (-h)
    phi2 = (phi1 - 1.0) / (-h)
    b1 = torch.nan_to_num(phi1 - phi2 / c2, nan=0.0)
    b2 = torch.nan_to_num(phi2 / c2, nan=0.0)
    return h, b1, b2


def res_multistep_update(
    sample: torch.Tensor,
    denoised: torch.Tensor,
    old_denoised: torch.Tensor | None,
    sigmas: torch.Tensor,
    index: int,
) -> torch.Tensor:
    """Second-order RES update with the reference Euler boundary behavior."""
    if not 0 <= int(index) < sigmas.numel() - 1:
        raise IndexError(f"Sampler index {index} outside sigma schedule")
    if sample.shape != denoised.shape:
        raise ValueError("sample and denoised tensors must have identical shapes")
    if old_denoised is not None and old_denoised.shape != sample.shape:
        raise ValueError("old_denoised shape does not match sample")
    sigma = float(sigmas[index])
    sigma_next = float(sigmas[index + 1])
    if sigma <= 0.0:
        raise ValueError("Current sigma must be positive")

    coefficients = None if old_denoised is None else _res_coefficients(sigmas, index)
    x = sample.float()
    d = denoised.float()
    if coefficients is None:
        derivative = (x - d) / sigma
        return x + derivative * (sigma_next - sigma)
    h, b1, b2 = coefficients
    return (-h).exp() * x + h * (b1 * d + b2 * old_denoised.float())


def joint_res_multistep_step(
    video_latent: torch.Tensor,
    audio_latent: torch.Tensor,
    video_prediction: torch.Tensor,
    audio_prediction: torch.Tensor,
    video_sigmas: torch.Tensor,
    audio_sigmas: torch.Tensor,
    index: int,
    *,
    old_video_denoised: torch.Tensor | None = None,
    old_audio_denoised: torch.Tensor | None = None,
    audio_carried: torch.Tensor | None = None,
    audio_scale: float = 4.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply one synchronized RES update and return both history tensors."""
    if video_latent.shape != video_prediction.shape:
        raise ValueError("Video prediction shape does not match video latent")
    if audio_latent.shape != audio_prediction.shape:
        raise ValueError("Audio prediction shape does not match audio latent")
    if video_sigmas.numel() != audio_sigmas.numel():
        raise ValueError("Video/audio sigma schedules must have equal lengths")
    if not 0 <= int(index) < video_sigmas.numel() - 1:
        raise IndexError(f"Sampler index {index} outside sigma schedule")
    if not math.isfinite(float(audio_scale)) or audio_scale <= 0.0:
        raise ValueError("audio_scale must be finite and positive")

    sigma_v = float(video_sigmas[index])
    sigma_a = float(audio_sigmas[index])
    sigma_v_next = float(video_sigmas[index + 1])
    sigma_a_next = float(audio_sigmas[index + 1])
    if sigma_v <= 0.0 or sigma_a <= 0.0:
        raise ValueError("Current video/audio sigmas must be positive")

    x_video = video_latent.float()
    video_denoised = x_video + video_prediction.float() * sigma_v
    next_video = res_multistep_update(
        x_video, video_denoised, old_video_denoised, video_sigmas, index
    )

    x_audio = audio_latent.float()
    if audio_carried is None or index == 0 or audio_carried.shape != x_audio.shape:
        audio_carried = x_audio * (sigma_v / sigma_a)
    dy = (1.0 - audio_scale) * x_audio + (
        1.0 + (audio_scale - 1.0) * sigma_a
    ) * audio_prediction.float().neg()
    audio_denoised = audio_carried - dy * sigma_v
    next_audio_carried = res_multistep_update(
        audio_carried, audio_denoised, old_audio_denoised, video_sigmas, index
    )
    if sigma_v_next == 0.0:
        next_audio = next_audio_carried / audio_scale
    else:
        next_audio = next_audio_carried * (sigma_a_next / sigma_v_next)

    for name, tensor in (
        ("video latent", next_video),
        ("audio latent", next_audio),
        ("video denoised", video_denoised),
        ("audio denoised", audio_denoised),
        ("audio carried", next_audio_carried),
    ):
        if not bool(torch.isfinite(tensor).all()):
            raise FloatingPointError(f"{name} became non-finite at step {index + 1}")

    return (
        next_video.to(video_latent.dtype),
        next_audio.to(audio_latent.dtype),
        video_denoised,
        audio_denoised,
        next_audio_carried,
    )


__all__ = [
    "time_shift_sigma",
    "build_res_multistep_sigmas",
    "res_multistep_update",
    "joint_res_multistep_step",
    "build_euler_sigmas",
    "build_euler_schedule",
    "euler_update",
    "joint_euler_step",
    "build_schedule",
    "joint_sampler_step",
]


def build_euler_sigmas(
    steps: int,
    shift: float,
) -> torch.Tensor:
    """Build the official H3 Euler schedule: shifted linspace(1, 0, steps+1)."""
    if isinstance(steps, bool) or int(steps) != steps or not 1 <= int(steps) <= 20:
        raise ValueError("steps must be an integer from 1 through 20")
    if not math.isfinite(float(shift)) or float(shift) <= 0.0:
        raise ValueError("shift must be finite and positive")
    base = torch.linspace(1.0, 0.0, int(steps) + 1, dtype=torch.float32)
    sigmas = float(shift) * base / (1.0 + (float(shift) - 1.0) * base)
    _validate_sigma_grid(sigmas, int(steps), "Euler")
    return sigmas


def build_euler_schedule(
    steps: int,
    video_shift: float = 12.0,
    audio_shift: float = 3.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build independent video/audio Euler schedules with H3's modality shifts."""
    video = build_euler_sigmas(steps, video_shift)
    audio = build_euler_sigmas(steps, audio_shift)
    for sv, sa in zip(video[:-1], audio[:-1]):
        expected = time_shift_sigma(float(sv), video_shift, audio_shift)
        if abs(expected - float(sa)) >= 1e-6:
            raise RuntimeError("Euler video/audio sigma mapping mismatch")
    return video, audio


def euler_update(
    sample: torch.Tensor,
    prediction: torch.Tensor,
    sigmas: torch.Tensor,
    index: int,
) -> torch.Tensor:
    """H3 data-ward Euler update, algebraically matching H3FlowScheduler.step."""
    if not 0 <= int(index) < sigmas.numel() - 1:
        raise IndexError(f"Sampler index {index} outside sigma schedule")
    if sample.shape != prediction.shape:
        raise ValueError("sample and prediction tensors must have identical shapes")
    sigma = sigmas[index].to(device=sample.device, dtype=torch.float32)
    sigma_next = sigmas[index + 1].to(device=sample.device, dtype=torch.float32)
    updated = sample.float() + (sigma - sigma_next) * prediction.float()
    if not bool(torch.isfinite(updated).all()):
        raise FloatingPointError(f"Euler update became non-finite at step {index + 1}")
    return updated.to(sample.dtype)


def joint_euler_step(
    video_latent: torch.Tensor,
    audio_latent: torch.Tensor,
    video_prediction: torch.Tensor,
    audio_prediction: torch.Tensor,
    video_sigmas: torch.Tensor,
    audio_sigmas: torch.Tensor,
    index: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Update video and audio independently using their synchronized Euler grids."""
    if video_sigmas.numel() != audio_sigmas.numel():
        raise ValueError("Video/audio sigma schedules must have equal lengths")
    next_video = euler_update(video_latent, video_prediction, video_sigmas, index)
    next_audio = euler_update(audio_latent, audio_prediction, audio_sigmas, index)
    return next_video, next_audio


def build_schedule(
    sampler: str,
    steps: int,
    video_shift: float = 12.0,
    audio_shift: float = 3.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create schedules for the selected production sampler."""
    name = str(sampler).lower()
    if name == "euler":
        return build_euler_schedule(steps, video_shift, audio_shift)
    if name == "res_multistep":
        return build_res_multistep_sigmas(steps, video_shift, audio_shift)
    raise ValueError("sampler must be 'euler' or 'res_multistep'")


def joint_sampler_step(
    sampler: str,
    video_latent: torch.Tensor,
    audio_latent: torch.Tensor,
    video_prediction: torch.Tensor,
    audio_prediction: torch.Tensor,
    video_sigmas: torch.Tensor,
    audio_sigmas: torch.Tensor,
    index: int,
    *,
    old_video_denoised: torch.Tensor | None = None,
    old_audio_denoised: torch.Tensor | None = None,
    audio_carried: torch.Tensor | None = None,
    audio_scale: float = 4.0,
):
    """Common scheduler dispatch used by the joint FL2VA sampler."""
    name = str(sampler).lower()
    if name == "euler":
        video, audio = joint_euler_step(
            video_latent, audio_latent, video_prediction, audio_prediction,
            video_sigmas, audio_sigmas, index,
        )
        return video, audio, None, None, None
    if name == "res_multistep":
        return joint_res_multistep_step(
            video_latent, audio_latent, video_prediction, audio_prediction,
            video_sigmas, audio_sigmas, index,
            old_video_denoised=old_video_denoised,
            old_audio_denoised=old_audio_denoised,
            audio_carried=audio_carried,
            audio_scale=audio_scale,
        )
    raise ValueError("sampler must be 'euler' or 'res_multistep'")
