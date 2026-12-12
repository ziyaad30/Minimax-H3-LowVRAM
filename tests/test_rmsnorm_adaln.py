"""CUDA parity and focused timing test for fused RMSNorm + AdaLN.

Run from the repository root:
    python tests/test_rmsnorm_adaln.py
"""
from __future__ import annotations

import json
import statistics
import time

import torch

from studio.kernels.rmsnorm_adaln import rmsnorm_adaln, HIDDEN, NORM_EPS


TOKENS = (128, 512, 1024)
REPEATS = 5


def reference(x, weight, scale, shift):
    normalized = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + NORM_EPS) * weight
    return normalized * (1.0 + scale) + shift


def median_ms(fn):
    values = []
    for index in range(REPEATS + 1):
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = fn()
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) * 1000.0
        if index:
            values.append(elapsed)
        del result
    return round(statistics.median(values), 3)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    print("H3_RMS_ADALN | starting | " + json.dumps({
        "gpu": torch.cuda.get_device_name(0),
        "width": HIDDEN,
        "tokens": TOKENS,
        "repeats": REPEATS,
    }, separators=(",", ":")), flush=True)

    results = []
    for tokens in TOKENS:
        torch.manual_seed(5376 + tokens)
        x = torch.randn((tokens, HIDDEN), device="cuda", dtype=torch.float32)
        weight = torch.randn((HIDDEN,), device="cuda", dtype=torch.float32)
        # Match production: unbind() produces strided [tokens,hidden] views.
        modulation = torch.randn((tokens, 6, HIDDEN), device="cuda", dtype=torch.float32) * 0.1
        scale = modulation[:, 1, :]
        shift = modulation[:, 4, :]

        expected = reference(x, weight, scale, shift)
        actual = rmsnorm_adaln(x, weight, scale, shift)
        torch.cuda.synchronize()
        difference = (actual - expected).abs()
        max_error = float(difference.max().item())
        mean_error = float(difference.mean().item())
        if not torch.allclose(actual, expected, rtol=2e-5, atol=2e-5):
            raise AssertionError(
                f"Parity failed at {tokens} tokens: max={max_error:.3e}, "
                f"mean={mean_error:.3e}"
            )

        reference_ms = median_ms(lambda: reference(x, weight, scale, shift))
        fused_ms = median_ms(lambda: rmsnorm_adaln(x, weight, scale, shift))
        results.append({
            "tokens": tokens,
            "strided_modulation": not scale.is_contiguous(),
            "parity": "PASS",
            "max_abs_error": round(max_error, 8),
            "mean_abs_error": round(mean_error, 8),
            "reference_ms": reference_ms,
            "fused_ms": fused_ms,
            "speedup": round(reference_ms / fused_ms, 3) if fused_ms else None,
        })
        del x, weight, modulation, scale, shift, expected, actual, difference
        torch.cuda.empty_cache()

    print("H3_RMS_ADALN | results | " + json.dumps(results, separators=(",", ":")))
    print("H3_RMS_ADALN | complete")


if __name__ == "__main__":
    main()
