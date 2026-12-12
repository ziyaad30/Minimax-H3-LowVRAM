#!/usr/bin/env python3
"""Integrated block-0 attention + FFN test with real Q4_K and rank-8 AdaLN.

Temporary engineering test. Uses synthetic hidden states, but real block-0
Q4_K projections, BF16 norms, rank-8 AdaLN tensors, released packed positions,
3-axis RoPE, and exact partial-prefix rotation. Not a full denoising pipeline.
"""
from __future__ import annotations

import gc
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from gguf import GGUFReader, GGMLQuantizationType

from test_real_block0_components import (
    MODEL_PATH, FRAMES, FPS, HEIGHT, WIDTH, TEXT_TOKENS, SEQ,
    HIDDEN, HEADS, HEAD_DIM, FFN, ATTN, ROW_CHUNK, QUERY_CHUNK,
    PROJECTIONS, log, load_bf16, rms_norm, project_stream,
)
from test_fl2va_timestep_rope import build_packed_positions, make_rope, interpolate_table

TIMESTEP_VIDEO, TIMESTEP_AUDIO = 0.37, 0.42
RANK = 8


def apply_partial_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # VeOmni partial/eager.py: rotate first cos.shape[-1] channels only.
    rotary_dim = cos.shape[-1]
    rotated, passed = x[..., :rotary_dim], x[..., rotary_dim:]
    # Keep the activation dtype: the released eager op receives RoPE tables
    # prepared in the attention dtype, and SDPA requires Q/K/V dtype agreement.
    cos = cos.to(dtype=x.dtype).unsqueeze(1)
    sin = sin.to(dtype=x.dtype).unsqueeze(1)
    first, second = rotated.chunk(2, dim=-1)
    rotate_half = torch.cat((-second, first), dim=-1)
    embedded = rotated * cos + rotate_half * sin
    return torch.cat((embedded, passed), dim=-1)


def load_fp16_or_fp32(tensor, shape: tuple[int, ...], name: str) -> torch.Tensor:
    raw = np.asarray(tensor.data)
    if raw.dtype == np.uint8:
        values = raw.reshape(-1).view("<f2").astype(np.float32)
    elif raw.dtype == np.uint16:
        values = raw.reshape(-1).view("<f2").astype(np.float32)
    elif raw.dtype in (np.float16, np.float32):
        values = raw.astype(np.float32, copy=False)
    else:
        raise TypeError(f"{name}: unsupported storage {raw.dtype}")
    if values.size != math.prod(shape):
        raise ValueError(f"{name}: expected {shape}, got {values.size}")
    return torch.from_numpy(np.array(values.reshape(shape), dtype=np.float32, copy=True)).cuda()


def main() -> None:
    start = time.perf_counter()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(MODEL_PATH)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(20261212)
    log(start, f"GPU={torch.cuda.get_device_name(0)} | target=512x288 | frames={FRAMES} | seq={SEQ}")
    log(start, "Opening GGUF and validating real block-0 weights...")
    reader = GGUFReader(MODEL_PATH)
    tensors = {t.name: t for t in reader.tensors}
    raw_weights = {}
    for suffix, (out_dim, in_dim) in PROJECTIONS.items():
        name = f"blocks.0.{suffix}"
        tensor = tensors.get(name)
        if tensor is None or tensor.tensor_type != GGMLQuantizationType.Q4_K:
            raise TypeError(f"Missing/non-Q4_K tensor: {name}")
        raw = np.asarray(tensor.data).reshape(-1, 144)
        if raw.shape != (out_dim * (in_dim // 256), 144):
            raise ValueError(f"{name}: invalid Q4_K payload {raw.shape}")
        raw_weights[suffix] = raw

    norm1 = load_bf16(tensors["blocks.0.norm1.weight"], HIDDEN, "norm1")
    norm2 = load_bf16(tensors["blocks.0.norm2.weight"], HIDDEN, "norm2")
    q_norm = load_bf16(tensors["blocks.0.attn.q_norm.weight"], HEAD_DIM, "q_norm")
    k_norm = load_bf16(tensors["blocks.0.attn.k_norm.weight"], HEAD_DIM, "k_norm")

    log(start, "Building packed positions, 3-axis RoPE and real rank-8 AdaLN...")
    positions, modality_cpu, audio_pos, seq_len, video_rows, audio_rows = build_packed_positions()
    if seq_len != SEQ:
        raise AssertionError(f"packed sequence mismatch: {seq_len} != {SEQ}")
    rope_cos, rope_sin = make_rope(positions, torch.device("cuda"))
    if rope_cos.shape != (SEQ, 96):
        raise AssertionError(f"unexpected RoPE shape {tuple(rope_cos.shape)}")

    table = load_fp16_or_fp32(tensors["adaln_t_table"], (1025, RANK), "adaln_t_table")
    adaln_w = load_fp16_or_fp32(tensors["blocks.0.adaln_proj.linear.weight"],
                                (18 * HIDDEN, RANK), "AdaLN weight")
    adaln_b = load_fp16_or_fp32(tensors["blocks.0.adaln_proj.linear.bias"],
                                (18 * HIDDEN,), "AdaLN bias")
    curve_v = interpolate_table(table, TIMESTEP_VIDEO)
    curve_a = interpolate_table(table, TIMESTEP_AUDIO)
    mod_v = F.linear(curve_v.unsqueeze(0), adaln_w, adaln_b).reshape(3, 6, HIDDEN)
    mod_a = F.linear(curve_a.unsqueeze(0), adaln_w, adaln_b).reshape(3, 6, HIDDEN)
    # Modality order from released implementation: video=0, text=1, audio=2.
    modality = modality_cpu.cuda()
    selected = torch.empty((SEQ, 6, HIDDEN), device="cuda", dtype=torch.float32)
    selected[modality == 0] = mod_v[0]
    selected[modality == 1] = mod_v[1]
    selected[modality == 2] = mod_a[2]
    shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = selected.unbind(dim=1)

    hidden = torch.randn((SEQ, HIDDEN), device="cuda", dtype=torch.float32) * 0.02
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    log(start, f"Starting integrated block-0 pass | text={TEXT_TOKENS} audio={audio_rows} video={video_rows}")

    # Attention sublayer: AdaLN modulation -> real QKV -> real Q/K norm -> partial RoPE -> SDPA.
    normed = rms_norm(hidden, norm1)
    attn_input = normed * (1.0 + scale_a) + shift_a
    qkv = project_stream(attn_input, raw_weights["attn.qkv_proj.weight"],
                         3 * ATTN, HIDDEN, "QKV", start)
    del normed, attn_input
    q, k, v = qkv.split(ATTN, dim=-1)
    q = rms_norm(q.reshape(SEQ, HEADS, HEAD_DIM).float(), q_norm).half()
    k = rms_norm(k.reshape(SEQ, HEADS, HEAD_DIM).float(), k_norm).half()
    v = v.reshape(SEQ, HEADS, HEAD_DIM)
    q = apply_partial_rope(q, rope_cos, rope_sin)
    k = apply_partial_rope(k, rope_cos, rope_sin)
    q, k, v = (z.permute(1, 0, 2).unsqueeze(0) for z in (q, k, v))
    del qkv
    attended = torch.empty_like(q)
    chunks = math.ceil(SEQ / QUERY_CHUNK)
    for i, q0 in enumerate(range(0, SEQ, QUERY_CHUNK), 1):
        q1 = min(q0 + QUERY_CHUNK, SEQ)
        attended[:, :, q0:q1] = F.scaled_dot_product_attention(
            q[:, :, q0:q1], k, v, dropout_p=0.0, is_causal=False
        )
        if i % 8 == 0 or i == chunks:
            torch.cuda.synchronize()
            log(start, f"RoPE-SDPA chunk={i}/{chunks} | cuda={torch.cuda.memory_allocated()/1024**2:.0f}MB")
    attended = attended.squeeze(0).transpose(0, 1).reshape(SEQ, ATTN)
    del q, k, v
    attn_out = project_stream(attended, raw_weights["attn.out_proj.weight"],
                              HIDDEN, ATTN, "attention-output", start)
    del attended
    hidden = hidden + gate_a * attn_out.float()
    del attn_out
    log(start, "Attention sublayer PASS | real AdaLN + partial RoPE + projections")

    # FFN sublayer: real norm, modality-specific AdaLN, real gated FFN projections.
    normed = rms_norm(hidden, norm2)
    mlp_input = normed * (1.0 + scale_m) + shift_m
    del normed
    fc1 = project_stream(mlp_input, raw_weights["mlp.fc1.weight"],
                         2 * FFN, HIDDEN, "MLP-FC1", start)
    del mlp_input
    gate, up = fc1.chunk(2, dim=-1)
    ff_hidden = (F.silu(gate.float()) * up.float()).half()
    del fc1, gate, up
    ff_out = project_stream(ff_hidden, raw_weights["mlp.fc2.weight"],
                            HIDDEN, FFN, "MLP-FC2", start)
    del ff_hidden
    hidden = hidden + gate_m * ff_out.float()
    del ff_out
    torch.cuda.synchronize()

    finite = bool(torch.isfinite(hidden).all().item())
    checksum = float(hidden.double().mean().item())
    peak = torch.cuda.max_memory_allocated() / 1024**2
    if not finite or not math.isfinite(checksum):
        raise FloatingPointError("Integrated block-0 pass produced non-finite values")
    log(start, f"INTEGRATED BLOCK-0 PASS | checksum={checksum:.8f} | peak_cuda={peak:.1f}MB")
    print(f"RESULT seq={SEQ} real_q4k=PASS rank8_adaln=PASS partial_rope=PASS "
          f"attention=PASS ffn=PASS peak_cuda_mb={peak:.1f} elapsed_s={time.perf_counter()-start:.3f}",
          flush=True)
    print("LIMIT: synthetic hidden states and illustrative text length; no token-refiner, "
          "full 50-block denoising, final heads, VAE or media generation.", flush=True)
    del hidden, raw_weights, tensors, reader
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
