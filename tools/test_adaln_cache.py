"""Focused CUDA parity test for the bounded AdaLN host cache.

Run from the repository root:
    python tools/test_adaln_cache.py
"""
from __future__ import annotations

import torch

from studio.adaln_cache import AdaLNPlanCache, PLAN_BYTES


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the AdaLN cache transfer test.")

    cache = AdaLNPlanCache(PLAN_BYTES)
    key = ("synthetic-checkpoint", "video-time", "audio-time", False, "highest")
    video = torch.randn((6, 5376), device="cuda", dtype=torch.float32)
    text = torch.randn((6, 5376), device="cuda", dtype=torch.float32)
    audio = torch.randn((6, 5376), device="cuda", dtype=torch.float32)

    assert cache.get(key, 0) is None
    cache.put(key, 0, video, text, audio)
    torch.cuda.synchronize()
    restored = cache.get(key, 0)
    assert restored is not None
    if not (
        torch.equal(restored[0], video)
        and torch.equal(restored[1], text)
        and torch.equal(restored[2], audio)
    ):
        raise AssertionError("AdaLN host-cache round trip changed FP32 values.")

    stats = cache.stats()
    print(
        "ADALN_CACHE | parity=PASS"
        f" | hits={stats['hits']} misses={stats['misses']}"
        f" | plan={PLAN_BYTES / 2**20:.2f}MiB"
        f" | pinned={stats['pinned_plans']}"
        f" | pageable={stats['pageable_plans']}"
    )
    del restored, video, text, audio
    cache.clear()
    torch.cuda.synchronize()


if __name__ == "__main__":
    main()
