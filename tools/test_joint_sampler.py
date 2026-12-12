#!/usr/bin/env python3
"""Exercise the production joint sampler with a deterministic tiny model."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from studio.sampler import JointFlowSampler


def main() -> None:
    torch.manual_seed(23)
    for scheduler in ("euler", "res_multistep"):
        for steps in (1, 2, 4, 8, 20):
            video = torch.randn(1, 24, 2, 4, 4)
            audio = torch.randn(1, 32, 2, 8)
            calls = []
            progress = []

            def model_forward(v, a, sigma_v, sigma_a, index, total):
                calls.append((index, sigma_v, sigma_a))
                return torch.zeros_like(v), torch.zeros_like(a)

            def on_progress(event):
                progress.append(event)
                return True

            result = JointFlowSampler().sample(
                video, audio, model_forward,
                steps=steps, sampler=scheduler,
                progress_callback=on_progress,
            )
            assert result.sampler == scheduler and result.steps == steps
            assert len(calls) == steps
            assert len([p for p in progress if p["stage"] == "denoising"]) == steps
            assert bool(torch.isfinite(result.video).all())
            assert bool(torch.isfinite(result.audio).all())

    print("PASS production joint sampler: Euler + RES Multistep")
    print("PASS configurable step counts: 1, 2, 4, 8, 20")
    print("PASS one joint model evaluation per denoising step")
    print("PASS progress callbacks and finite video/audio outputs")


if __name__ == "__main__":
    main()
