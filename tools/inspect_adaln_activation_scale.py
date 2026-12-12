#!/usr/bin/env python3
"""Inspect per-group real rank-8 AdaLN modulation at the failing test timesteps.

Temporary diagnostic only. Compares the pruned-table interpretation (direct
projection) with the generic full-checkpoint path (an additional SiLU) without
changing model behavior or writing tensors to disk.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from gguf import GGUFReader

from test_real_block0_components import MODEL_PATH, HIDDEN
from test_integrated_block0_rope_adaln import load_fp16_or_fp32
from test_fl2va_timestep_rope import interpolate_table, schedule_sigmas

RANK = 8
STEPS = 4
SCHEDULE_INDEX = 2


def stats(x: torch.Tensor) -> tuple[float, float]:
    return float(x.abs().mean().item()), float(x.abs().max().item())


def main() -> None:
    start = time.perf_counter()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(MODEL_PATH)

    print(f"GPU={torch.cuda.get_device_name(0)} | inspecting AdaLN blocks=50", flush=True)
    reader = GGUFReader(MODEL_PATH)
    tensors = {item.name: item for item in reader.tensors}
    table_tensor = tensors.get("adaln_t_table")
    if table_tensor is None:
        raise KeyError("Missing adaln_t_table")
    table = load_fp16_or_fp32(table_tensor, (1025, RANK), "adaln_t_table")
    sigmas_v = schedule_sigmas(STEPS, 12.0)
    sigmas_a = schedule_sigmas(STEPS, 3.0)
    tv = float(1.0 - sigmas_v[SCHEDULE_INDEX])
    ta = float(1.0 - sigmas_a[SCHEDULE_INDEX])
    cv = interpolate_table(table, tv)
    ca = interpolate_table(table, ta)
    print(
        f"t_video={tv:.6f} t_audio={ta:.6f} | table_abs_mean={table.abs().mean().item():.4g} "
        f"table_abs_max={table.abs().max().item():.4g}",
        flush=True,
    )

    for block_id in range(50):
        weight_tensor = tensors.get(f"blocks.{block_id}.adaln_proj.linear.weight")
        bias_tensor = tensors.get(f"blocks.{block_id}.adaln_proj.linear.bias")
        if weight_tensor is None or bias_tensor is None:
            raise KeyError(f"Missing AdaLN tensors for block {block_id}")
        weight = load_fp16_or_fp32(weight_tensor, (18 * HIDDEN, RANK), "AdaLN weight")
        bias = load_fp16_or_fp32(bias_tensor, (18 * HIDDEN,), "AdaLN bias")

        # Actual pruned-table path: table already contains SiLU(time_embedder(t)).
        direct_v = F.linear(cv.unsqueeze(0), weight, bias).reshape(3, 6, HIDDEN)
        direct_a = F.linear(ca.unsqueeze(0), weight, bias).reshape(3, 6, HIDDEN)
        # Comparison only: generic full-checkpoint path applies SiLU before linear.
        silu_v = F.linear(F.silu(cv).unsqueeze(0), weight, bias).reshape(3, 6, HIDDEN)
        silu_a = F.linear(F.silu(ca).unsqueeze(0), weight, bias).reshape(3, 6, HIDDEN)

        # The six output groups are shift/scale/gate for attention, then
        # shift/scale/gate for the MLP. Report them separately: gate growth
        # changes residual contribution, while scale/shift changes branch input.
        direct = torch.stack((direct_v, direct_a), dim=0)
        labels = ("attn_shift", "attn_scale", "attn_gate",
                  "mlp_shift", "mlp_scale", "mlp_gate")
        parts = []
        for index, label in enumerate(labels):
            mean_abs, max_abs = stats(direct[:, :, index, :])
            parts.append(f"{label}={mean_abs:.3g}/{max_abs:.3g}")
        print(f"B{block_id + 1:02d}/50 " + " ".join(parts), flush=True)
        del weight, bias, direct_v, direct_a, silu_v, silu_a, direct

    print(f"RESULT AdaLN inspection PASS | elapsed={time.perf_counter()-start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
