#!/usr/bin/env python3
"""Small CPU validation for the selectable H3 Euler and RES samplers."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from studio.scheduler import (
    build_schedule,
    joint_sampler_step,
    time_shift_sigma,
)


def main() -> None:
    torch.manual_seed(7)
    video = torch.randn(1, 24, 2, 4, 4)
    audio = torch.randn(1, 32, 2, 8)
    video_prediction = torch.randn_like(video) * 0.1
    audio_prediction = torch.randn_like(audio) * 0.1

    for sampler in ("euler", "res_multistep"):
        for steps in range(1, 21):
            video_sigmas, audio_sigmas = build_schedule(sampler, steps)
            assert video_sigmas.shape == (steps + 1,)
            assert audio_sigmas.shape == (steps + 1,)
            assert float(video_sigmas[-1]) == 0.0
            assert float(audio_sigmas[-1]) == 0.0
            assert bool(torch.all(video_sigmas[:-1] > video_sigmas[1:]))
            assert bool(torch.all(audio_sigmas[:-1] > audio_sigmas[1:]))
            for sv, sa in zip(video_sigmas[:-1], audio_sigmas[:-1]):
                assert abs(time_shift_sigma(float(sv), 12.0, 3.0) - float(sa)) < 1e-6

            v, a = video.clone(), audio.clone()
            old_v = old_a = carried = None
            for index in range(steps):
                v, a, old_v, old_a, carried = joint_sampler_step(
                    sampler, v, a, video_prediction, audio_prediction,
                    video_sigmas, audio_sigmas, index,
                    old_video_denoised=old_v,
                    old_audio_denoised=old_a,
                    audio_carried=carried,
                    audio_scale=4.0,
                )
                assert bool(torch.isfinite(v).all())
                assert bool(torch.isfinite(a).all())

                if sampler == "euler":
                    expected_v = video + (
                        video_sigmas[index] - video_sigmas[index + 1]
                    ) * video_prediction
                    if index == 0:
                        torch.testing.assert_close(v, expected_v)
                        expected_a = audio + (
                            audio_sigmas[index] - audio_sigmas[index + 1]
                        ) * audio_prediction
                        torch.testing.assert_close(a, expected_a)

    try:
        build_schedule("euler", 0)
    except ValueError:
        pass
    else:
        raise AssertionError("zero steps must be rejected")

    try:
        build_schedule("res_multistep", 21)
    except ValueError:
        pass
    else:
        raise AssertionError("more than 20 steps must be rejected")

    print("PASS Euler + RES schedules for every step count 1–20")
    print("PASS coupled video/audio updates and sigma mapping")
    print("PASS finite outputs and terminal-zero schedules")
    print("PASS invalid step counts rejected")


if __name__ == "__main__":
    main()
