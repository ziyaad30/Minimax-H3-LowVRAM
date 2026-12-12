"""Production joint video/audio denoising loop for MiniMax-H3 FL2VA.

The model callback performs one complete 50-block transformer evaluation and
returns predictions in the original latent layouts. Scheduler math is kept in
studio.scheduler so Euler and RES Multistep remain interchangeable.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch

from .scheduler import build_schedule, joint_sampler_step


@dataclass
class JointSamplerResult:
    video: torch.Tensor
    audio: torch.Tensor
    sampler: str
    steps: int


ModelForward = Callable[
    [torch.Tensor, torch.Tensor, float, float, int, int],
    tuple[torch.Tensor, torch.Tensor],
]


class JointFlowSampler:
    """Run coupled H3 video/audio flow denoising over caller-owned latents."""

    SUPPORTED = ("euler", "res_multistep")

    def __init__(
        self,
        *,
        video_shift: float = 12.0,
        audio_shift: float = 3.0,
        audio_scale: float | None = None,
    ) -> None:
        if video_shift <= 0 or audio_shift <= 0:
            raise ValueError("Video/audio shifts must be positive")
        self.video_shift = float(video_shift)
        self.audio_shift = float(audio_shift)
        self.audio_scale = (
            self.video_shift / self.audio_shift
            if audio_scale is None else float(audio_scale)
        )
        if self.audio_scale <= 0:
            raise ValueError("audio_scale must be positive")

    @torch.inference_mode()
    def sample(
        self,
        video_latent: torch.Tensor,
        audio_latent: torch.Tensor,
        model_forward: ModelForward,
        *,
        steps: int = 8,
        sampler: str = "res_multistep",
        progress_callback: Callable[[dict], object] | None = None,
    ) -> JointSamplerResult:
        """Denoise both modalities; model_forward is called exactly once per step.

        Callback arguments are (video_latent, audio_latent, sigma_video,
        sigma_audio, step_index_zero_based, total_steps). It must return
        (video_prediction, audio_prediction) with the corresponding latent
        shapes. The callback may report progress independently for all 50
        transformer blocks.
        """
        name = str(sampler).lower()
        if name not in self.SUPPORTED:
            raise ValueError(f"sampler must be one of {self.SUPPORTED}")
        if isinstance(steps, bool) or int(steps) != steps or not 1 <= int(steps) <= 20:
            raise ValueError("steps must be an integer from 1 through 20")
        if not callable(model_forward):
            raise TypeError("model_forward must be callable")
        if video_latent.numel() == 0 or audio_latent.numel() == 0:
            raise ValueError("Video/audio latents must not be empty")

        video_sigmas, audio_sigmas = build_schedule(
            name, int(steps), self.video_shift, self.audio_shift
        )
        old_video_denoised = None
        old_audio_denoised = None
        audio_carried = None

        for index in range(int(steps)):
            sigma_video = float(video_sigmas[index])
            sigma_audio = float(audio_sigmas[index])
            if progress_callback is not None:
                keep_going = progress_callback({
                    "stage": "denoising",
                    "sampler": name,
                    "step": index + 1,
                    "steps": int(steps),
                    "sigma_video": sigma_video,
                    "sigma_audio": sigma_audio,
                })
                if keep_going is False:
                    raise InterruptedError(f"Generation cancelled before step {index + 1}")

            video_prediction, audio_prediction = model_forward(
                video_latent, audio_latent, sigma_video, sigma_audio,
                index, int(steps),
            )
            if video_prediction.shape != video_latent.shape:
                raise ValueError(
                    "Video prediction shape mismatch: "
                    f"{tuple(video_prediction.shape)} vs {tuple(video_latent.shape)}"
                )
            if audio_prediction.shape != audio_latent.shape:
                raise ValueError(
                    "Audio prediction shape mismatch: "
                    f"{tuple(audio_prediction.shape)} vs {tuple(audio_latent.shape)}"
                )
            if not bool(torch.isfinite(video_prediction).all()) or not bool(
                torch.isfinite(audio_prediction).all()
            ):
                raise FloatingPointError(f"Non-finite model prediction at step {index + 1}")

            (
                video_latent,
                audio_latent,
                old_video_denoised,
                old_audio_denoised,
                audio_carried,
            ) = joint_sampler_step(
                name,
                video_latent,
                audio_latent,
                video_prediction,
                audio_prediction,
                video_sigmas,
                audio_sigmas,
                index,
                old_video_denoised=old_video_denoised,
                old_audio_denoised=old_audio_denoised,
                audio_carried=audio_carried,
                audio_scale=self.audio_scale,
            )
            del video_prediction, audio_prediction

            if progress_callback is not None:
                progress_callback({
                    "stage": "step_complete",
                    "sampler": name,
                    "step": index + 1,
                    "steps": int(steps),
                })

        return JointSamplerResult(
            video=video_latent,
            audio=audio_latent,
            sampler=name,
            steps=int(steps),
        )


__all__ = ["JointFlowSampler", "JointSamplerResult", "ModelForward"]
