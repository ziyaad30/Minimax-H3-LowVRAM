#!/usr/bin/env python3
"""Validate real rank-8 MiniMax-H3 AdaLN reconstruction from the GGUF.

Temporary engineering test only. Uses the actual adaln_t_table and block-0
AdaLN projection weight/bias. Tests interpolation, modality reshaping, and
scale/shift/gate selection for the 512x288 packed token layout. It does not
run a DiT block or claim end-to-end model correctness.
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
TEXT_TOKENS = 256  # illustrative; real Qwen3-VL length not yet measured
VIDEO_T = ((FRAMES - 5) // 17) * 5 + 2
AUDIO_T = round(FRAMES / FPS * 40)
VIDEO_ROWS = VIDEO_T * (HEIGHT // 32) * (WIDTH // 32)
AUDIO_ROWS = AUDIO_T * 2
SEQ = TEXT_TOKENS + AUDIO_ROWS + VIDEO_ROWS
HIDDEN = 5376
RANK = 8
TIMESTEP = 0.37
SEED = 20261212


def log(start: float, message: str) -> None:
    print(f"[{time.perf_counter()-start:7.1f}s] {message}", flush=True)


def float_tensor(tensor, expected_shape: tuple[int, ...], name: str) -> torch.Tensor:
    raw = np.asarray(tensor.data)
    if raw.dtype == np.uint8:
        if raw.size % 2:
            raise ValueError(f"{name}: odd byte count")
        values = raw.reshape(-1).view("<f2").astype(np.float32)
    elif raw.dtype == np.uint16:
        values = raw.reshape(-1).view("<f2").astype(np.float32)
    elif raw.dtype == np.float16:
        values = raw.astype(np.float32)
    elif raw.dtype == np.float32:
        values = raw
    else:
        raise TypeError(f"{name}: unsupported storage dtype {raw.dtype}")
    if values.size != math.prod(expected_shape):
        raise ValueError(f"{name}: expected {expected_shape}, got {values.size} values")
    return torch.from_numpy(np.array(values.reshape(expected_shape), dtype=np.float32, copy=True))


def main() -> None:
    start = time.perf_counter()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(MODEL_PATH)
    torch.manual_seed(SEED)
    log(start, f"GPU={torch.cuda.get_device_name(0)} | target=512x288 | seq={SEQ}")
    log(start, "Opening GGUF and loading real rank-8 AdaLN tensors...")
    reader = GGUFReader(MODEL_PATH)
    tensors = {item.name: item for item in reader.tensors}

    table_tensor = tensors.get("adaln_t_table")
    weight_tensor = tensors.get("blocks.0.adaln_proj.linear.weight")
    bias_tensor = tensors.get("blocks.0.adaln_proj.linear.bias")
    if table_tensor is None or weight_tensor is None or bias_tensor is None:
        raise KeyError("Missing rank-8 AdaLN table/weight/bias")
    table = float_tensor(table_tensor, (1025, RANK), "adaln_t_table").cuda()
    # GGUF metadata lists reversed dimensions, but its raw row-major payload
    # reshapes directly to the logical PyTorch [out_features, rank] matrix.
    weight = float_tensor(weight_tensor, (3 * 6 * HIDDEN, RANK), "adaln weight").cuda()
    bias = float_tensor(bias_tensor, (3 * 6 * HIDDEN,), "adaln bias").cuda()
    log(start, f"Loaded table={tuple(table.shape)} | projection={tuple(weight.shape)} | bias={tuple(bias.shape)}")

    # The pruned table stores silu(time_embedder(t)); no additional SiLU is
    # applied before the compressed linear projection.
    position = TIMESTEP * (table.shape[0] - 1)
    lower = min(int(math.floor(position)), table.shape[0] - 2)
    fraction = position - lower
    coordinates = torch.lerp(table[lower], table[lower + 1], fraction)
    projected = F.linear(coordinates.unsqueeze(0), weight, bias)
    modulation = projected.reshape(3, 6, HIDDEN)
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = modulation.unbind(dim=1)
    log(start, f"Interpolated t={TIMESTEP:.3f} | modulation={tuple(modulation.shape)}")

    # FL2VA packed order is [text | condition | audio | video]. No keyframes
    # here, so the segment is [text | audio | video].
    modality = torch.empty((SEQ,), device="cuda", dtype=torch.long)
    modality[:TEXT_TOKENS] = 1
    modality[TEXT_TOKENS:TEXT_TOKENS + AUDIO_ROWS] = 2
    modality[TEXT_TOKENS + AUDIO_ROWS:] = 0
    hidden = torch.randn((SEQ, HIDDEN), device="cuda", dtype=torch.float32) * 0.02
    selected_scale = scale_msa.index_select(0, modality)
    selected_shift = shift_msa.index_select(0, modality)
    selected_gate = gate_msa.index_select(0, modality)
    selected_mlp_scale = scale_mlp.index_select(0, modality)
    selected_mlp_shift = shift_mlp.index_select(0, modality)
    selected_mlp_gate = gate_mlp.index_select(0, modality)

    modulated_attn = hidden * (1.0 + selected_scale) + selected_shift
    modulated_mlp = hidden * (1.0 + selected_mlp_scale) + selected_mlp_shift
    gated_attn = hidden + selected_gate * modulated_attn
    gated_mlp = hidden + selected_mlp_gate * modulated_mlp
    tensors_to_check = (modulation, modulated_attn, modulated_mlp, gated_attn, gated_mlp)
    if not all(torch.isfinite(x).all().item() for x in tensors_to_check):
        raise FloatingPointError("AdaLN produced non-finite values")
    checksum = float(gated_attn.double().mean().item() + gated_mlp.double().mean().item())
    log(start, f"PASS | modality rows text={TEXT_TOKENS} audio={AUDIO_ROWS} video={VIDEO_ROWS}")
    log(start, f"PASS | scale/shift/gate selected for all {SEQ} rows | checksum={checksum:.8f}")
    print(
        f"RESULT seq={SEQ} rank={RANK} timestep={TIMESTEP:.3f} "
        f"modulation_shape={tuple(modulation.shape)} checksum={checksum:.8f}",
        flush=True,
    )
    print(
        "LIMIT: validates the compressed AdaLN math and modality indexing with a synthetic "
        "timestep/hidden state; does not run a DiT block or verify the scheduler's per-modality timesteps.",
        flush=True,
    )


if __name__ == "__main__":
    main()
