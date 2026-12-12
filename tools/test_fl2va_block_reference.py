#!/usr/bin/env python3
"""Single-block FL2VA reference-equation and Q4_K streaming parity test.

Temporary engineering test. Uses the actual FL2VA block-0 GGUF weights and
packed 512x288 sequence. For each projection it compares the existing tiled
Q4_K path against a canonical full-matrix dequantize + torch.nn.functional.linear
reference, then executes one block in the released FL2VA operation order.

This validates Q4_K streaming and local block equations; synthetic input means
it does NOT validate real text/latent embeddings, the rank-8 pruning conversion,
or 50-block inference stability.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from gguf import GGUFReader, GGMLQuantizationType
from gguf.quants import Q4_K

from test_real_block0_components import (
    MODEL_PATH, SEQ, HIDDEN, HEADS, HEAD_DIM, FFN, ATTN,
    ROW_CHUNK, QUERY_CHUNK, PROJECTIONS, log, load_bf16,
    rms_norm, project_stream,
)
from test_integrated_block0_rope_adaln import apply_partial_rope, load_fp16_or_fp32
from test_fl2va_timestep_rope import (
    build_packed_positions, make_rope, interpolate_table,
)

BLOCK_ID = 0
RANK = 8
FRAMES = 121
TIMESTEP_VIDEO = 0.0769230769
TIMESTEP_AUDIO = 0.25
SEED = 20261212
ATOL = 2e-2
RTOL = 2e-2


def direct_project(x: torch.Tensor, raw: np.ndarray, out_features: int,
                   in_features: int, name: str) -> torch.Tensor:
    """Canonical full-matrix Q4_K dequantization followed by one F.linear."""
    blocks_per_row = in_features // 256
    if raw.shape != (out_features * blocks_per_row, 144):
        raise ValueError(f"{name}: invalid Q4_K payload {raw.shape}")
    decoded = Q4_K.dequantize_blocks(raw)
    matrix = np.asarray(decoded, dtype=np.float32).reshape(out_features, in_features)
    weight = torch.from_numpy(matrix.copy()).to("cuda")
    with torch.no_grad():
        result = F.linear(x.float(), weight).to(torch.float16)
    del decoded, matrix, weight
    return result


def checked_project(x: torch.Tensor, raw: np.ndarray, out_features: int,
                    in_features: int, name: str, start: float) -> torch.Tensor:
    """Compare tiled runtime projection to canonical full-matrix reference."""
    streamed = project_stream(
        x, raw, out_features, in_features, name, start, verbose=False
    )
    reference = direct_project(x, raw, out_features, in_features, name)
    torch.cuda.synchronize()
    diff = (streamed.float() - reference.float()).abs()
    max_abs = float(diff.max().item())
    ref_rms = float(reference.float().square().mean().sqrt().item())
    rel_rms = float(diff.square().mean().sqrt().item()) / max(ref_rms, 1e-8)
    log(start, f"{name} projection parity | max_abs={max_abs:.3g} rel_rms={rel_rms:.3g}")
    if not torch.allclose(streamed, reference, atol=ATOL, rtol=RTOL):
        raise AssertionError(
            f"{name}: tiled/full Q4_K projection mismatch "
            f"(max_abs={max_abs:.6g}, rel_rms={rel_rms:.6g})"
        )
    del streamed, diff
    return reference


def load_modulation(tensors, table, modality):
    weight = load_fp16_or_fp32(
        tensors["blocks.0.adaln_proj.linear.weight"],
        (18 * HIDDEN, RANK), "block-0 AdaLN weight"
    )
    bias = load_fp16_or_fp32(
        tensors["blocks.0.adaln_proj.linear.bias"],
        (18 * HIDDEN,), "block-0 AdaLN bias"
    )
    curve_v = interpolate_table(table, TIMESTEP_VIDEO)
    curve_a = interpolate_table(table, TIMESTEP_AUDIO)
    mod_v = F.linear(curve_v.unsqueeze(0), weight, bias).reshape(3, 6, HIDDEN)
    mod_a = F.linear(curve_a.unsqueeze(0), weight, bias).reshape(3, 6, HIDDEN)
    selected = torch.empty((SEQ, 6, HIDDEN), device="cuda", dtype=torch.float32)
    selected[modality == 0] = mod_v[0]  # video
    selected[modality == 1] = mod_v[1]  # text
    selected[modality == 2] = mod_a[2]  # audio
    del weight, bias, curve_v, curve_a, mod_v, mod_a
    return selected.unbind(dim=1)


def main() -> None:
    start = time.perf_counter()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(MODEL_PATH)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    log(start, f"GPU={torch.cuda.get_device_name(0)} | FL2VA block={BLOCK_ID} | seq={SEQ}")
    log(start, "Loading actual block-0 GGUF tensors and FL2VA packed metadata...")
    reader = GGUFReader(MODEL_PATH)
    tensors = {tensor.name: tensor for tensor in reader.tensors}

    raw_weights = {}
    for suffix, (out_dim, in_dim) in PROJECTIONS.items():
        tensor = tensors.get(f"blocks.0.{suffix}")
        if tensor is None or tensor.tensor_type != GGMLQuantizationType.Q4_K:
            raise TypeError(f"Missing/non-Q4_K projection: blocks.0.{suffix}")
        raw_weights[suffix] = np.asarray(tensor.data).reshape(-1, 144)

    positions, modality_cpu, audio_pos, seq_len, video_rows, audio_rows = build_packed_positions()
    if seq_len != SEQ:
        raise AssertionError(f"packed sequence {seq_len} != expected {SEQ}")
    modality = modality_cpu.to("cuda")
    rope_cos, rope_sin = make_rope(positions, torch.device("cuda"))
    table = load_fp16_or_fp32(tensors["adaln_t_table"], (1025, RANK), "adaln_t_table")
    shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = load_modulation(
        tensors, table, modality
    )

    norm1 = load_bf16(tensors["blocks.0.norm1.weight"], HIDDEN, "norm1")
    norm2 = load_bf16(tensors["blocks.0.norm2.weight"], HIDDEN, "norm2")
    q_norm = load_bf16(tensors["blocks.0.attn.q_norm.weight"], HEAD_DIM, "q_norm")
    k_norm = load_bf16(tensors["blocks.0.attn.k_norm.weight"], HEAD_DIM, "k_norm")

    # Synthetic normalized hidden input is deliberate: this test checks
    # implementation parity, not whether the real encoder produces this state.
    hidden = torch.randn((SEQ, HIDDEN), device="cuda", dtype=torch.float32)
    hidden = hidden * torch.rsqrt(hidden.square().mean(dim=-1, keepdim=True) + 1e-5)
    log(start, "Running one reference-order FL2VA block with per-projection parity checks...")

    # Reference block: norm -> AdaLN -> interleaved QKV -> Q/K norm -> RoPE -> SDPA.
    residual = hidden
    normed = rms_norm(hidden, norm1)
    attn_input = (normed * (1.0 + scale_a) + shift_a).to(normed.dtype)
    qkv = checked_project(
        attn_input, raw_weights["attn.qkv_proj.weight"],
        3 * ATTN, HIDDEN, "QKV", start
    )
    qkv = qkv.reshape(SEQ, HEADS, 3, HEAD_DIM)
    q, k, v = qkv[:, :, 0, :], qkv[:, :, 1, :], qkv[:, :, 2, :]
    q = rms_norm(q.float(), q_norm).half()
    k = rms_norm(k.float(), k_norm).half()
    q = apply_partial_rope(q, rope_cos, rope_sin)
    k = apply_partial_rope(k, rope_cos, rope_sin)
    q, k, v = (z.permute(1, 0, 2).unsqueeze(0) for z in (q, k, v))
    attended = torch.empty_like(q)
    for q0 in range(0, SEQ, QUERY_CHUNK):
        q1 = min(q0 + QUERY_CHUNK, SEQ)
        attended[:, :, q0:q1] = F.scaled_dot_product_attention(
            q[:, :, q0:q1], k, v, dropout_p=0.0, is_causal=False
        )
    attended = attended.squeeze(0).transpose(0, 1).reshape(SEQ, ATTN)
    attn_out = checked_project(
        attended, raw_weights["attn.out_proj.weight"],
        HIDDEN, ATTN, "attention-output", start
    )
    x = (residual + gate_a * attn_out.float()).to(residual.dtype)
    del residual, normed, attn_input, qkv, q, k, v, attended, attn_out

    # Reference gated MLP: norm -> AdaLN -> split(gate, up) -> SiLU(gate)*up -> fc2.
    residual = x
    normed = rms_norm(x, norm2)
    mlp_input = (normed * (1.0 + scale_m) + shift_m).to(normed.dtype)
    fc1 = checked_project(
        mlp_input, raw_weights["mlp.fc1.weight"],
        2 * FFN, HIDDEN, "MLP-FC1", start
    )
    gate, up = fc1.chunk(2, dim=-1)
    mlp_hidden = (F.silu(gate.float()) * up.float()).half()
    ff_out = checked_project(
        mlp_hidden, raw_weights["mlp.fc2.weight"],
        HIDDEN, FFN, "MLP-FC2", start
    )
    output = (residual + gate_m * ff_out.float()).to(residual.dtype)

    torch.cuda.synchronize()
    if not torch.isfinite(output).all().item():
        raise FloatingPointError("Reference-order block output contains non-finite values")
    log(
        start,
        f"ONE-BLOCK REFERENCE PASS | output_rms={output.float().square().mean().sqrt().item():.4g} "
        f"peak_cuda={torch.cuda.max_memory_allocated()/1024**2:.0f}MB "
        f"elapsed={time.perf_counter()-start:.1f}s"
    )
    log(start, "LIMIT: synthetic hidden input; no real Qwen embeddings/token refiner, patch embeddings, or 50-block inference.")


if __name__ == "__main__":
    main()
