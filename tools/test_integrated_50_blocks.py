#!/usr/bin/env python3
"""Integrated 50-block MiniMax-H3 streaming test at 512x288.

Temporary engineering test only. Uses synthetic hidden states and illustrative
256-token text segment, but real GGUF Q4_K projections, BF16 norms, rank-8
AdaLN, packed FL2VA positions, modality timesteps, partial RoPE and chunked
attention for all 50 transformer blocks. Not a generation pipeline.
"""
from __future__ import annotations

import ctypes
import gc
import math
import time
from ctypes import wintypes

import numpy as np
import torch
import torch.nn.functional as F
from gguf import GGUFReader, GGMLQuantizationType

from test_real_block0_components import (
    MODEL_PATH, FRAMES, FPS, HEIGHT, WIDTH, TEXT_TOKENS, SEQ,
    HIDDEN, HEADS, HEAD_DIM, FFN, ATTN, ROW_CHUNK, QUERY_CHUNK,
    PROJECTIONS, log, load_bf16, rms_norm, project_stream,
)
from test_integrated_block0_rope_adaln import apply_partial_rope, load_fp16_or_fp32
from test_fl2va_timestep_rope import build_packed_positions, make_rope, interpolate_table, schedule_sigmas

BLOCK_IDS = tuple(range(50))
RANK = 8
TRIM_EVERY_BLOCKS = 4
SCHEDULE_STEPS = 4
SCHEDULE_INDEX = 2  # representative interior denoising iteration
SEED = 20261212


def memory_snapshot() -> str:
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD),
            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
            ("PrivateUsage", ctypes.c_size_t),
        ]

    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(MEMORYSTATUSEX)]
        kernel32.GlobalMemoryStatusEx.restype = wintypes.BOOL
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS_EX), wintypes.DWORD
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        status = MEMORYSTATUSEX()
        status.dwLength = ctypes.sizeof(status)
        if not kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise ctypes.WinError(ctypes.get_last_error())
        counters = PROCESS_MEMORY_COUNTERS_EX()
        counters.cb = ctypes.sizeof(counters)
        if not psapi.GetProcessMemoryInfo(
            kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
        ):
            raise ctypes.WinError(ctypes.get_last_error())
        total = status.ullTotalPhys / 1024**3
        used = total - status.ullAvailPhys / 1024**3
        ws = counters.WorkingSetSize / 1024**3
        private = counters.PrivateUsage / 1024**3
        return f"system={used:.1f}/{total:.1f}GiB proc_ws={ws:.2f}GiB private={private:.2f}GiB"
    except Exception as exc:
        return f"memory_metrics=unavailable({type(exc).__name__})"


def trim_host_working_set() -> bool:
    """Ask Windows to discard clean mapped/file-backed pages after block release."""
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.SetProcessWorkingSetSize.argtypes = [
        wintypes.HANDLE, ctypes.c_size_t, ctypes.c_size_t
    ]
    kernel32.SetProcessWorkingSetSize.restype = wintypes.BOOL
    psapi.EmptyWorkingSet.argtypes = [wintypes.HANDLE]
    psapi.EmptyWorkingSet.restype = wintypes.BOOL
    process = kernel32.GetCurrentProcess()
    set_ok = kernel32.SetProcessWorkingSetSize(
        process, ctypes.c_size_t(-1).value, ctypes.c_size_t(-1).value
    )
    empty_ok = psapi.EmptyWorkingSet(process)
    return bool(set_ok and empty_ok)


def diagnose_stage(
    run_start: float,
    block_id: int,
    stage: str,
    tensor: torch.Tensor,
) -> None:
    """Check finiteness without flooding output with large-but-finite values."""
    torch.cuda.synchronize()
    if not torch.isfinite(tensor).all().item():
        log(run_start, f"NONFINITE B{block_id + 1:02d} stage={stage}")
        raise FloatingPointError(
            f"Block {block_id} {stage}: non-finite tensor"
        )

def rms_value(tensor: torch.Tensor) -> float:
    return float(tensor.float().square().mean().sqrt().item())

def load_modulation(tensor_map, block_id: int, table: torch.Tensor,
                    timestep_video: float, timestep_audio: float,
                    modality: torch.Tensor) -> tuple[torch.Tensor, ...]:
    weight_tensor = tensor_map.get(f"blocks.{block_id}.adaln_proj.linear.weight")
    bias_tensor = tensor_map.get(f"blocks.{block_id}.adaln_proj.linear.bias")
    if weight_tensor is None or bias_tensor is None:
        raise KeyError(f"Block {block_id}: missing rank-8 AdaLN projection")
    weight = load_fp16_or_fp32(
        weight_tensor, (18 * HIDDEN, RANK), f"block {block_id} AdaLN weight"
    )
    bias = load_fp16_or_fp32(
        bias_tensor, (18 * HIDDEN,), f"block {block_id} AdaLN bias"
    )
    curve_v = interpolate_table(table, timestep_video)
    curve_a = interpolate_table(table, timestep_audio)
    mod_v = F.linear(curve_v.unsqueeze(0), weight, bias).reshape(3, 6, HIDDEN)
    mod_a = F.linear(curve_a.unsqueeze(0), weight, bias).reshape(3, 6, HIDDEN)

    # Plain T2VA: text/video use video timestep; stereo audio uses audio timestep.
    selected = torch.empty((SEQ, 6, HIDDEN), device="cuda", dtype=torch.float32)
    selected[modality == 0] = mod_v[0]
    selected[modality == 1] = mod_v[1]
    selected[modality == 2] = mod_a[2]
    result = selected.unbind(dim=1)
    del weight, bias, curve_v, curve_a, mod_v, mod_a, selected
    return result


def execute_block(block_id: int, tensor_map, hidden: torch.Tensor,
                  rope_cos: torch.Tensor, rope_sin: torch.Tensor,
                  table: torch.Tensor, modality: torch.Tensor,
                  timestep_video: float, timestep_audio: float,
                  run_start: float) -> torch.Tensor:
    block_start = time.perf_counter()
    raw_weights: dict[str, np.ndarray] = {}
    for suffix, (out_dim, in_dim) in PROJECTIONS.items():
        name = f"blocks.{block_id}.{suffix}"
        tensor = tensor_map.get(name)
        if tensor is None or tensor.tensor_type != GGMLQuantizationType.Q4_K:
            raise TypeError(f"Missing/non-Q4_K projection: {name}")
        raw = np.asarray(tensor.data).reshape(-1, 144)
        expected = (out_dim * (in_dim // 256), 144)
        if in_dim % 256 or raw.shape != expected:
            raise ValueError(f"{name}: expected {expected}, got {raw.shape}")
        raw_weights[suffix] = raw
        del raw, tensor

    norm1 = load_bf16(tensor_map[f"blocks.{block_id}.norm1.weight"], HIDDEN, "norm1")
    norm2 = load_bf16(tensor_map[f"blocks.{block_id}.norm2.weight"], HIDDEN, "norm2")
    q_norm = load_bf16(tensor_map[f"blocks.{block_id}.attn.q_norm.weight"], HEAD_DIM, "q_norm")
    k_norm = load_bf16(tensor_map[f"blocks.{block_id}.attn.k_norm.weight"], HEAD_DIM, "k_norm")
    shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = load_modulation(
        tensor_map, block_id, table, timestep_video, timestep_audio, modality
    )

    # Compact scale trace: distinguish branch magnitude from gate amplification.
    input_rms = rms_value(hidden)

    # Attention: modality-conditioned norm -> streamed QKV -> Q/K norm + partial RoPE.
    residual = hidden
    normed = rms_norm(hidden, norm1)
    attn_input = normed * (1.0 + scale_a) + shift_a
    qkv = project_stream(
        attn_input, raw_weights["attn.qkv_proj.weight"],
        3 * ATTN, HIDDEN, f"B{block_id:02d}-QKV", run_start, verbose=False
    )
    del normed, attn_input
    # FL2VA reference layout is [tokens, heads, QKV, head_dim], not
    # three contiguous [all-Q | all-K | all-V] sections.
    qkv = qkv.reshape(SEQ, HEADS, 3, HEAD_DIM)
    q = qkv[:, :, 0, :]
    k = qkv[:, :, 1, :]
    v = qkv[:, :, 2, :]
    q = rms_norm(q.float(), q_norm).half()
    k = rms_norm(k.float(), k_norm).half()
    q = apply_partial_rope(q, rope_cos, rope_sin)
    k = apply_partial_rope(k, rope_cos, rope_sin)
    q = q.permute(1, 0, 2).unsqueeze(0)
    k = k.permute(1, 0, 2).unsqueeze(0)
    v = v.permute(1, 0, 2).unsqueeze(0)
    del qkv
    attended = torch.empty_like(q)
    chunk_count = math.ceil(SEQ / QUERY_CHUNK)
    for chunk_id, q0 in enumerate(range(0, SEQ, QUERY_CHUNK), 1):
        q1 = min(q0 + QUERY_CHUNK, SEQ)
        attended[:, :, q0:q1] = F.scaled_dot_product_attention(
            q[:, :, q0:q1], k, v, dropout_p=0.0, is_causal=False
        )
        # Deliberately quiet: report only block summaries and instability diagnostics.
    attended = attended.squeeze(0).transpose(0, 1).reshape(SEQ, ATTN)
    del q, k, v
    attn_out = project_stream(
        attended, raw_weights["attn.out_proj.weight"],
        HIDDEN, ATTN, f"B{block_id:02d}-ATTN-OUT", run_start, verbose=False
    )
    del attended
    diagnose_stage(run_start, block_id, "attn_branch", attn_out)
    diagnose_stage(run_start, block_id, "attn_gate", gate_a)
    attn_branch_rms = rms_value(attn_out)
    attn_gate_rms = rms_value(gate_a)
    attn_delta = gate_a * attn_out.float()
    attn_delta_rms = rms_value(attn_delta)
    hidden = residual + attn_delta
    after_attn_rms = rms_value(hidden)
    diagnose_stage(run_start, block_id, "after_attn_residual", hidden)
    del attn_delta
    del residual, attn_out

    # Gated FFN with real per-block weights and MLP AdaLN.
    residual = hidden
    normed = rms_norm(hidden, norm2)
    mlp_input = normed * (1.0 + scale_m) + shift_m
    del normed
    fc1 = project_stream(
        mlp_input, raw_weights["mlp.fc1.weight"],
        2 * FFN, HIDDEN, f"B{block_id:02d}-MLP-FC1", run_start, verbose=False
    )
    del mlp_input
    gate, up = fc1.chunk(2, dim=-1)
    ff_hidden = (F.silu(gate.float()) * up.float()).half()
    ffn_activation_rms = rms_value(ff_hidden)
    diagnose_stage(run_start, block_id, "ffn_activation", ff_hidden)
    del fc1, gate, up
    ff_out = project_stream(
        ff_hidden, raw_weights["mlp.fc2.weight"],
        HIDDEN, FFN, f"B{block_id:02d}-MLP-FC2", run_start, verbose=False
    )
    del ff_hidden
    diagnose_stage(run_start, block_id, "ffn_branch", ff_out)
    diagnose_stage(run_start, block_id, "ffn_gate", gate_m)
    ffn_branch_rms = rms_value(ff_out)
    ffn_gate_rms = rms_value(gate_m)
    ffn_delta = gate_m * ff_out.float()
    ffn_delta_rms = rms_value(ffn_delta)
    next_hidden = residual + ffn_delta
    output_rms = rms_value(next_hidden)
    diagnose_stage(run_start, block_id, "after_ffn_residual", next_hidden)
    del ffn_delta
    del residual, ff_out, hidden

    torch.cuda.synchronize()
    if next_hidden.shape != (SEQ, HIDDEN) or not torch.isfinite(next_hidden).all().item():
        raise FloatingPointError(f"Block {block_id}: non-finite or invalid hidden state")
    mean_abs = float(next_hidden.abs().mean().item())
    max_abs = float(next_hidden.abs().max().item())
    checksum = float(next_hidden.double().mean().item())
    peak = torch.cuda.max_memory_allocated() / 1024**2
    log(run_start, f"BLOCK {block_id + 1:02d}/50 PASS | {time.perf_counter()-block_start:.1f}s "
                   f"rms={input_rms:.3g}->{after_attn_rms:.3g}->{output_rms:.3g} "
                   f"attn(branch/gate/delta)={attn_branch_rms:.3g}/{attn_gate_rms:.3g}/{attn_delta_rms:.3g} "
                   f"ffn(act/branch/gate/delta)={ffn_activation_rms:.3g}/{ffn_branch_rms:.3g}/"
                   f"{ffn_gate_rms:.3g}/{ffn_delta_rms:.3g} "
                   f"peak_cuda={peak:.0f}MB | {memory_snapshot()}")

    del raw_weights, norm1, norm2, q_norm, k_norm
    del shift_a, scale_a, gate_a, shift_m, scale_m, gate_m
    gc.collect()
    return next_hidden


def main() -> None:
    run_start = time.perf_counter()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(MODEL_PATH)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    log(run_start, f"GPU={torch.cuda.get_device_name(0)} | target=512x288 | "
                   f"frames={FRAMES} | seq={SEQ} | blocks={len(BLOCK_IDS)}")
    log(run_start, "Opening GGUF and indexing tensor metadata...")
    reader = GGUFReader(MODEL_PATH)
    tensor_map = {tensor.name: tensor for tensor in reader.tensors}

    log(run_start, "Building released no-keyframe packing, 3-axis RoPE and modality tags...")
    positions, modality_cpu, audio_pos, seq_len, video_rows, audio_rows = build_packed_positions()
    if seq_len != SEQ or (video_rows, audio_rows) != (4608, 404):
        raise AssertionError(
            f"Unexpected packed target: seq={seq_len} video={video_rows} audio={audio_rows}"
        )
    rope_cos, rope_sin = make_rope(positions, torch.device("cuda"))
    if rope_cos.shape != (SEQ, 96) or rope_sin.shape != (SEQ, 96):
        raise AssertionError("Unexpected partial RoPE shape")
    modality = modality_cpu.to(device="cuda", dtype=torch.long)

    table_tensor = tensor_map.get("adaln_t_table")
    if table_tensor is None:
        raise KeyError("Missing shared rank-8 adaln_t_table")
    table = load_fp16_or_fp32(table_tensor, (1025, RANK), "adaln_t_table")

    sigma_v = schedule_sigmas(SCHEDULE_STEPS, 12.0)
    sigma_a = schedule_sigmas(SCHEDULE_STEPS, 3.0)
    timestep_video = float(1.0 - sigma_v[SCHEDULE_INDEX])
    timestep_audio = float(1.0 - sigma_a[SCHEDULE_INDEX])
    log(run_start, f"Packed PASS | text={TEXT_TOKENS} audio={audio_rows} "
                   f"video={video_rows} seq={SEQ}")
    log(run_start, f"Representative schedule={SCHEDULE_STEPS} index={SCHEDULE_INDEX} "
                   f"t_video={timestep_video:.6f} t_audio={timestep_audio:.6f}")
    log(run_start, f"Starting 50-block integrated stream | {memory_snapshot()}")

    hidden = torch.randn((SEQ, HIDDEN), device="cuda", dtype=torch.float32) * 0.02
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    for index, block_id in enumerate(BLOCK_IDS, 1):
        hidden = execute_block(
            block_id, tensor_map, hidden, rope_cos, rope_sin, table,
            modality, timestep_video, timestep_audio, run_start
        )
        if index % TRIM_EVERY_BLOCKS == 0 or index == len(BLOCK_IDS):
            gc.collect()
            torch.cuda.empty_cache()
            trim_ok = trim_host_working_set()
            # Memory trimming is silent; the next block summary reports current usage.

    torch.cuda.synchronize()
    finite = bool(torch.isfinite(hidden).all().item())
    checksum = float(hidden.double().mean().item())
    peak = torch.cuda.max_memory_allocated() / 1024**2
    if not finite or not math.isfinite(checksum):
        raise FloatingPointError("50-block stream ended with non-finite output")
    log(run_start, f"50-BLOCK STREAM PASS | output={tuple(hidden.shape)} "
                   f"checksum={checksum:.8f} peak_cuda={peak:.1f}MB | {memory_snapshot()}")
    print(
        f"RESULT blocks=50 seq={SEQ} real_q4k=PASS rank8_adaln=PASS "
        f"partial_rope=PASS chunked_attention=PASS ffn=PASS "
        f"peak_cuda_mb={peak:.1f} elapsed_s={time.perf_counter()-run_start:.3f}",
        flush=True,
    )
    print(
        "LIMIT: synthetic initial hidden states and illustrative 256 text rows; "
        "no token-refiner, real text encoder, denoising trajectory, final heads, VAE or media.",
        flush=True,
    )

    del hidden, table, modality, rope_cos, rope_sin, positions
    del reader, tensor_map
    gc.collect()
    torch.cuda.empty_cache()
    log(run_start, "Test cleanup complete")


if __name__ == "__main__":
    main()
