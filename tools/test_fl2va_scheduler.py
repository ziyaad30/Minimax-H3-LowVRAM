#!/usr/bin/env python3
"""CPU validation of the standalone MiniMax-H3 FL2VA RES sampler math."""
from __future__ import annotations

import torch

from studio.scheduler import (
    build_res_multistep_sigmas,
    joint_res_multistep_step,
    res_multistep_update,
    time_shift_sigma,
)


def main() -> None:
    video_sigmas, audio_sigmas = build_res_multistep_sigmas(4, 12.0, 3.0)
    assert video_sigmas.shape == audio_sigmas.shape == (5,)
    assert torch.equal(video_sigmas[-1:], torch.zeros(1))
    assert torch.equal(audio_sigmas[-1:], torch.zeros(1))
    assert torch.all(video_sigmas[:-1] > video_sigmas[1:])
    assert torch.all(audio_sigmas[:-1] > audio_sigmas[1:])
    for sv, sa in zip(video_sigmas[:-1], audio_sigmas[:-1]):
        assert abs(time_shift_sigma(float(sv), 12.0, 3.0) - float(sa)) < 1e-6

    sample = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    denoised = sample * 0.25
    first = res_multistep_update(sample, denoised, None, video_sigmas, 0)
    sigma, sigma_next = map(float, video_sigmas[:2])
    expected = sample + ((sample - denoised) / sigma) * (sigma_next - sigma)
    torch.testing.assert_close(first, expected, rtol=0, atol=0)

    video = torch.randn((1, 24, 2, 4, 4), generator=torch.Generator().manual_seed(10))
    audio = torch.randn((1, 32, 2, 5), generator=torch.Generator().manual_seed(11))
    old_v = old_a = carried = None
    for index in range(4):
        pred_v = torch.randn(video.shape, generator=torch.Generator().manual_seed(100 + index))
        pred_a = torch.randn(audio.shape, generator=torch.Generator().manual_seed(200 + index))
        video, audio, old_v, old_a, carried = joint_res_multistep_step(
            video, audio, pred_v, pred_a, video_sigmas, audio_sigmas, index,
            old_video_denoised=old_v, old_audio_denoised=old_a,
            audio_carried=carried, audio_scale=4.0,
        )
        assert torch.isfinite(video).all()
        assert torch.isfinite(audio).all()

    print("PASS sigma grids: 4 evaluations + terminal zero")
    print("PASS video/audio sigma mapping: shifts 12.0 / 3.0")
    print("PASS RES Euler boundary update")
    print("PASS coupled video/audio RES updates: 4/4")
    print(f"RESULT video={tuple(video.shape)} audio={tuple(audio.shape)} finite=True")


if __name__ == "__main__":
    main()
