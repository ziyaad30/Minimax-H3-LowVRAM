#!/usr/bin/env python3
"""Run all 50 FL2VA transformer blocks sequentially on real conditioning.

Text comes from the standalone Qwen3-VL/ClipProj encoder and both checkpoint
token refiners. Video/audio latents are seeded synthetic tensors at the
512x288, 121-frame target geometry. Block-0 weights, rank-8 AdaLN and RoPE
come from the real FL2VA GGUF. This validates the complete 50-block transformer stack, not the denoising loop, output heads, VAE or media generation.
"""
from __future__ import annotations

import gc
from ctypes import Structure, c_size_t, WinDLL, CDLL, POINTER, sizeof, byref, WinError, c_int, util as ctypes_util, wintypes
import os
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from gguf import GGUFReader, GGMLQuantizationType
from gguf.quants import Q4_K

from studio.text_encoder import encode_prompt, close_cached_encoder
from studio.text_conditioning import refine_text_embeddings
from studio.packing import build_packed_fl2va, assemble_joint_embeddings, load_fl2va_input_projections
from studio.output_heads import H3OutputHeads

ROOT = Path(__file__).resolve().parents[1]
MODELS = Path(r"C:\Users\User\PycharmProjects\pythonProject\models")
MODEL_PATH = MODELS / "diffusion_models" / "minimax_h3_fl2va_pruned-Q4_K.gguf"
QWEN_PATH = MODELS / "text_encoders" / "Qwen3VL-4B-Instruct-Q4_K_M.gguf"
CLIP_PATH = MODELS / "clip_projections" / "mmh3-4b-ClipProj-v3.1.safetensors"

PROMPT = "A cinematic wide shot of a coastal city at sunrise, waves moving along the shore."
FRAMES, FPS, HEIGHT, WIDTH = 121, 24, 288, 512
HIDDEN, HEADS, HEAD_DIM, FFN = 5376, 56, 128, 14336
INNER = HEADS * HEAD_DIM
RANK = 8
ROW_TILE, QUERY_TILE = 512, 128
VIDEO_T = ((FRAMES - 5) // 17) * 5 + 2
AUDIO_T = round(FRAMES / FPS * 40)
LATENT_SHAPE = (VIDEO_T, HEIGHT // 16, WIDTH // 16)
SEED = 20261212
# Common sigma point for this isolated block test; use the official FL2VA flow shift.
SIGMA_VIDEO = 0.5
SIGMA_SHIFT_VIDEO, SIGMA_SHIFT_AUDIO = 12.0, 3.0
_BASE_SIGMA = SIGMA_VIDEO / (SIGMA_SHIFT_VIDEO + SIGMA_VIDEO * (1.0 - SIGMA_SHIFT_VIDEO))
SIGMA_AUDIO = SIGMA_SHIFT_AUDIO * _BASE_SIGMA / (1.0 + (SIGMA_SHIFT_AUDIO - 1.0) * _BASE_SIGMA)
TIMESTEP_VIDEO, TIMESTEP_AUDIO = 1.0 - SIGMA_VIDEO, 1.0 - SIGMA_AUDIO

PROJECTIONS = {
    "attn.qkv_proj.weight": (3 * INNER, HIDDEN),
    "attn.out_proj.weight": (HIDDEN, INNER),
    "mlp.fc1.weight": (2 * FFN, HIDDEN),
    "mlp.fc2.weight": (HIDDEN, FFN),
}


def log(start: float, message: str) -> None:
    print(f"[{time.perf_counter()-start:6.1f}s] {message}", flush=True)


class PROCESS_MEMORY_COUNTERS_EX(Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", c_size_t),
        ("WorkingSetSize", c_size_t),
        ("QuotaPeakPagedPoolUsage", c_size_t),
        ("QuotaPagedPoolUsage", c_size_t),
        ("QuotaPeakNonPagedPoolUsage", c_size_t),
        ("QuotaNonPagedPoolUsage", c_size_t),
        ("PagefileUsage", c_size_t),
        ("PeakPagefileUsage", c_size_t),
        ("PrivateUsage", c_size_t),
    ]


def process_memory_mb() -> tuple[float, float]:
    """Return current working-set and private-commit usage in MiB."""
    if os.name != "nt":
        return 0.0, 0.0
    kernel32 = WinDLL("kernel32", use_last_error=True)
    psapi = WinDLL("psapi", use_last_error=True)
    process = kernel32.GetCurrentProcess()
    counters = PROCESS_MEMORY_COUNTERS_EX()
    counters.cb = sizeof(counters)
    psapi.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE, POINTER(PROCESS_MEMORY_COUNTERS_EX), wintypes.DWORD
    ]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    if not psapi.GetProcessMemoryInfo(process, byref(counters), counters.cb):
        raise WinError(ctypes_util.get_last_error())
    return counters.WorkingSetSize / 2**20, counters.PrivateUsage / 2**20


def trim_host_memory() -> str:
    """Release free CRT heap pages, compact the process heap, then trim cold pages."""
    gc.collect()
    if os.name == "nt":
        try:
            before_ws, before_private = process_memory_mb()
            kernel32 = WinDLL("kernel32", use_last_error=True)
            psapi = WinDLL("psapi", use_last_error=True)
            process = kernel32.GetCurrentProcess()

            # Return free C-runtime heap pages to Windows where possible.
            heap_results = []
            for runtime_name in ("ucrtbase", "msvcrt"):
                try:
                    runtime = CDLL(runtime_name)
                    heapmin = runtime._heapmin
                    heapmin.restype = c_int
                    heap_results.append(f"{runtime_name}={heapmin()}")
                except (AttributeError, OSError):
                    heap_results.append(f"{runtime_name}=n/a")

            kernel32.GetProcessHeap.restype = wintypes.HANDLE
            kernel32.HeapCompact.argtypes = [wintypes.HANDLE, wintypes.DWORD]
            kernel32.HeapCompact.restype = c_size_t
            compacted = kernel32.HeapCompact(kernel32.GetProcessHeap(), 0)

            psapi.EmptyWorkingSet.argtypes = [wintypes.HANDLE]
            psapi.EmptyWorkingSet.restype = wintypes.BOOL
            ws_ok = bool(psapi.EmptyWorkingSet(process))
            gc.collect()
            after_ws, after_private = process_memory_mb()
            return (
                f"WS={before_ws:.0f}->{after_ws:.0f}MiB "
                f"private={before_private:.0f}->{after_private:.0f}MiB "
                f"heapcompact={compacted} working_set_api={ws_ok} "
                f"crt[{','.join(heap_results)}]"
            )
        except Exception as exc:
            return f"trim-error:{type(exc).__name__}:{exc}"
    try:
        libc_name = ctypes_util.find_library("c")
        if libc_name:
            libc = CDLL(libc_name)
            if hasattr(libc, "malloc_trim"):
                released = libc.malloc_trim(0)
                return f"malloc_trim={released}"
    except Exception as exc:
        return f"trim-error:{type(exc).__name__}"
    return "trim-unavailable"


def check_finite(label: str, tensor: torch.Tensor, block_index: int) -> None:
    if not torch.isfinite(tensor).all().item():
        finite = tensor[torch.isfinite(tensor)]
        if finite.numel():
            detail = f"finite_rms={finite.float().square().mean().sqrt().item():.5g} finite_max={finite.float().abs().max().item():.5g}"
        else:
            detail = "no-finite-values"
        raise FloatingPointError(f"Block-{block_index} first non-finite stage: {label} | shape={tuple(tensor.shape)} | {detail}")


def read_float_tensor(tensor, shape: tuple[int, ...], name: str) -> torch.Tensor:
    raw = np.asarray(tensor.data)
    if raw.dtype == np.uint8:
        values = raw.reshape(-1).view("<f2").astype(np.float32)
    elif raw.dtype == np.uint16:
        values = raw.reshape(-1).view("<f2").astype(np.float32)
    elif raw.dtype in (np.float16, np.float32):
        values = raw.astype(np.float32, copy=False)
    else:
        raise TypeError(f"{name}: unsupported GGUF storage {raw.dtype}")
    if values.size != math.prod(shape):
        raise ValueError(f"{name}: expected {shape}, got {values.size} values")
    return torch.from_numpy(np.array(values.reshape(shape), dtype=np.float32, copy=True)).cuda()


def read_bf16_vector(tensor, size: int, name: str) -> torch.Tensor:
    raw = np.asarray(tensor.data)
    if raw.dtype == np.uint8:
        bits = raw.reshape(-1).view("<u2").copy()
    elif raw.dtype == np.uint16:
        bits = raw.reshape(-1).astype("<u2", copy=True)
    else:
        raise TypeError(f"{name}: expected BF16 storage, got {raw.dtype}")
    if bits.size != size:
        raise ValueError(f"{name}: expected {size}, got {bits.size}")
    return torch.from_numpy(bits).view(torch.bfloat16).to("cuda", dtype=torch.float32)


def rms_norm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.float().square().mean(dim=-1, keepdim=True) + 1e-5) * weight


def project_stream(x: torch.Tensor, raw: np.ndarray, out_features: int,
                   in_features: int, name: str, start: float) -> torch.Tensor:
    if x.ndim != 2 or x.shape[1] != in_features or in_features % 256:
        raise ValueError(f"{name}: invalid activation shape {tuple(x.shape)}")
    blocks_per_row = in_features // 256
    expected = (out_features * blocks_per_row, 144)
    if raw.shape != expected:
        raise ValueError(f"{name}: expected Q4_K payload {expected}, got {raw.shape}")
    output = torch.empty((x.shape[0], out_features), device="cuda", dtype=torch.float32)
    total = math.ceil(out_features / ROW_TILE)
    for tile_id, row0 in enumerate(range(0, out_features, ROW_TILE), 1):
        row1 = min(row0 + ROW_TILE, out_features)
        b0, b1 = row0 * blocks_per_row, row1 * blocks_per_row
        decoded = Q4_K.dequantize_blocks(raw[b0:b1])
        matrix = np.asarray(decoded, dtype=np.float32).reshape(row1-row0, in_features)
        weight = torch.from_numpy(matrix.copy()).to("cuda")
        result = F.linear(x.float(), weight)
        output[:, row0:row1].copy_(result)
        del decoded, matrix, weight, result
        if tile_id == total:
            torch.cuda.synchronize()
            log(start, f"{name} complete | tiles={total} CUDA={torch.cuda.memory_allocated()/2**20:.0f}MiB")
    return output


def make_rope(position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    pos = position_ids.to(device="cuda", dtype=torch.float32)
    steps = torch.arange(16, dtype=torch.float32, device="cuda")
    inv_freq = 1.0 / (10000.0 ** (steps / 16.0))
    per_axis = pos.unsqueeze(-1) * inv_freq.view(1, 1, -1)
    t_freq, h_freq, w_freq = per_axis.unbind(dim=1)
    half = torch.cat((t_freq, h_freq, w_freq), dim=-1)
    frequencies = torch.cat((half, half), dim=-1)
    return torch.cos(frequencies), torch.sin(frequencies)


def apply_partial_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    rotary_dim = cos.shape[-1]
    rotated, passed = x[..., :rotary_dim], x[..., rotary_dim:]
    cos = cos.to(dtype=x.dtype).unsqueeze(1)
    sin = sin.to(dtype=x.dtype).unsqueeze(1)
    first, second = rotated.chunk(2, dim=-1)
    rotate_half = torch.cat((-second, first), dim=-1)
    return torch.cat((rotated * cos + rotate_half * sin, passed), dim=-1)


def interpolate_table(table: torch.Tensor, timestep: float) -> torch.Tensor:
    coordinate = timestep * (table.shape[0] - 1)
    lower = min(int(math.floor(coordinate)), table.shape[0] - 2)
    return torch.lerp(table[lower], table[lower + 1], coordinate - lower)


def build_modulations(tensors, packed: dict, block_index: int = 0) -> tuple[torch.Tensor, ...]:
    table = read_float_tensor(tensors["adaln_t_table"], (1025, RANK), "adaln_t_table")
    weight = read_float_tensor(
        tensors[f"blocks.{block_index}.adaln_proj.linear.weight"], (18 * HIDDEN, RANK), f"block-{block_index} AdaLN weight"
    )
    bias = read_float_tensor(
        tensors[f"blocks.{block_index}.adaln_proj.linear.bias"], (18 * HIDDEN,), f"block-{block_index} AdaLN bias"
    )
    curve_v = interpolate_table(table, TIMESTEP_VIDEO)
    curve_a = interpolate_table(table, TIMESTEP_AUDIO)
    # Official Diffusers reshapes to [rows, 6*hidden] then chunks the six
    # parameters, establishing modality-major output rows: video, text, audio.
    # The pruned rank-8 projection preserves that output-row ordering.
    # The curve replaces the timestep MLP, so do not apply another SiLU.
    mod_v = F.linear(curve_v.unsqueeze(0), weight, bias).reshape(3, 6, HIDDEN)
    mod_a = F.linear(curve_a.unsqueeze(0), weight, bias).reshape(3, 6, HIDDEN)
    tags = packed["token_tags"].to("cuda")
    selected = torch.empty((packed["seq_len"], 6, HIDDEN), device="cuda", dtype=torch.float32)
    video_rows, text_rows, audio_rows = tags == 0, tags == 1, tags == 2
    for parameter_index in range(6):
        selected[video_rows, parameter_index] = mod_v[0, parameter_index]
        selected[text_rows, parameter_index] = mod_v[1, parameter_index]
        selected[audio_rows, parameter_index] = mod_a[2, parameter_index]
    del table, weight, bias, curve_v, curve_a, mod_v, mod_a, tags
    return selected.unbind(dim=1)


@torch.inference_mode()
def main() -> None:
    start = time.perf_counter()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    for path in (MODEL_PATH, QWEN_PATH, CLIP_PATH):
        if not path.is_file():
            raise FileNotFoundError(path)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    log(start, f"GPU={torch.cuda.get_device_name(0)} | target={WIDTH}x{HEIGHT} | frames={FRAMES}")

    log(start, "1/4 Encoding prompt with Qwen3-VL + ClipProj; encoder unloads after encoding")
    text_states = encode_prompt(PROMPT, QWEN_PATH, CLIP_PATH, unload_after_encode=True, n_gpu_layers=-1)
    close_cached_encoder()
    log(start, f"Qwen/ClipProj output={tuple(text_states.shape)}")

    log(start, "2/4 Applying real GGUF condition_proj + both token refiners")
    text_embeddings = refine_text_embeddings(text_states, MODEL_PATH, device="cuda")
    text_len = int(text_embeddings.shape[1])
    log(start, f"Refined text rows={text_len}")

    log(start, "3/4 Building target geometry and projecting synthetic VAE-shaped latents")
    packed = build_packed_fl2va(text_len, LATENT_SHAPE, AUDIO_T, audio_channels=2)
    if (packed["video_rows"], packed["audio_rows"]) != (4608, 404):
        raise AssertionError(f"Target row geometry mismatch: video={packed['video_rows']} audio={packed['audio_rows']}")
    video_latent = torch.randn((1, 24, *LATENT_SHAPE), dtype=torch.float32)
    audio_latent = torch.randn((2, 32, AUDIO_T), dtype=torch.float32)
    video_proj, audio_proj = load_fl2va_input_projections(str(MODEL_PATH), device="cuda")
    hidden = assemble_joint_embeddings(
        text_embeddings, video_latent, audio_latent, packed,
        video_projection=video_proj, audio_projection=audio_proj,
    )
    del text_embeddings, text_states, video_latent, audio_latent, video_proj, audio_proj
    gc.collect()
    torch.cuda.empty_cache()
    seq = packed["seq_len"]
    if hidden.shape != (1, seq, HIDDEN) or not torch.isfinite(hidden).all().item():
        raise AssertionError(f"Invalid joint embeddings: {tuple(hidden.shape)}")
    log(start, f"Joint embeddings ready | text={text_len} audio=404 video=4608 seq={seq}")

    reader = GGUFReader(str(MODEL_PATH), mode="r")
    tensors = {t.name: t for t in reader.tensors}
    x = hidden[0]
    del hidden
    if not torch.isfinite(x).all().item():
        raise FloatingPointError("Joint input embeddings contain NaN or Inf")
    rope_cos, rope_sin = make_rope(packed["position_ids"][0])
    if rope_cos.shape != (seq, 96):
        raise AssertionError(f"Unexpected RoPE shape: {tuple(rope_cos.shape)}")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    # Validate all expected checkpoint blocks before beginning expensive execution.
    for block_index in range(50):
        for suffix in PROJECTIONS:
            name = f"blocks.{block_index}.{suffix}"
            tensor = tensors.get(name)
            if tensor is None or tensor.tensor_type != GGMLQuantizationType.Q4_K:
                raise TypeError(f"Missing/non-Q4_K tensor: {name}")
        for name in (
            f"blocks.{block_index}.norm1.weight",
            f"blocks.{block_index}.norm2.weight",
            f"blocks.{block_index}.attn.q_norm.weight",
            f"blocks.{block_index}.attn.k_norm.weight",
            f"blocks.{block_index}.adaln_proj.linear.weight",
            f"blocks.{block_index}.adaln_proj.linear.bias",
        ):
            if name not in tensors:
                raise KeyError(f"Missing transformer tensor: {name}")

    log(start, "4/4 Running all 50 real transformer blocks; one block resident at a time")
    for block_index in range(50):
        block_start = time.perf_counter()
        raw_weights = {}
        for suffix, (out_dim, in_dim) in PROJECTIONS.items():
            name = f"blocks.{block_index}.{suffix}"
            tensor = tensors.get(name)
            if tensor is None or tensor.tensor_type != GGMLQuantizationType.Q4_K:
                raise TypeError(f"Missing/non-Q4_K tensor: {name}")
            raw_weights[suffix] = np.asarray(tensor.data).reshape(-1, 144)

        norm1 = read_bf16_vector(tensors[f"blocks.{block_index}.norm1.weight"], HIDDEN, "norm1")
        norm2 = read_bf16_vector(tensors[f"blocks.{block_index}.norm2.weight"], HIDDEN, "norm2")
        q_norm = read_bf16_vector(tensors[f"blocks.{block_index}.attn.q_norm.weight"], HEAD_DIM, "q_norm")
        k_norm = read_bf16_vector(tensors[f"blocks.{block_index}.attn.k_norm.weight"], HEAD_DIM, "k_norm")
        shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = build_modulations(tensors, packed, block_index)
        for label, tensor in (("AdaLN shift_msa", shift_a), ("AdaLN scale_msa", scale_a),
                              ("AdaLN gate_msa", gate_a), ("AdaLN shift_mlp", shift_m),
                              ("AdaLN scale_mlp", scale_m), ("AdaLN gate_mlp", gate_m)):
            if not torch.isfinite(tensor).all().item():
                raise FloatingPointError(f"{label} contains NaN or Inf")
        normalized = rms_norm(x, norm1)
        attn_input = normalized * (1.0 + scale_a) + shift_a
        qkv = project_stream(attn_input, raw_weights["attn.qkv_proj.weight"], 3 * INNER, HIDDEN, "QKV", start)
        check_finite("QKV projection", qkv, block_index)
        del normalized, attn_input
        # MiniMax/HF fused QKV is contiguous [all-Q | all-K | all-V].
        q_raw, k_raw, v_raw = qkv.chunk(3, dim=-1)
        q = rms_norm(q_raw.reshape(seq, HEADS, HEAD_DIM).float(), q_norm)
        k = rms_norm(k_raw.reshape(seq, HEADS, HEAD_DIM).float(), k_norm)
        v = v_raw.reshape(seq, HEADS, HEAD_DIM).float()
        del qkv
        check_finite("QK normalization", q, block_index)
        check_finite("QK normalization", k, block_index)
        q = apply_partial_rope(q, rope_cos, rope_sin)
        k = apply_partial_rope(k, rope_cos, rope_sin)
        check_finite("RoPE Q", q, block_index)
        check_finite("RoPE K", k, block_index)
        q, k, v = (z.permute(1, 0, 2).unsqueeze(0) for z in (q, k, v))
        attended = torch.empty_like(q)
        chunks = math.ceil(seq / QUERY_TILE)
        for i, q0 in enumerate(range(0, seq, QUERY_TILE), 1):
            q1 = min(q0 + QUERY_TILE, seq)
            attended[:, :, q0:q1] = F.scaled_dot_product_attention(
                q[:, :, q0:q1], k, v, dropout_p=0.0, is_causal=False,
                scale=HEAD_DIM ** -0.5,
            )
            if i % 8 == 0 or i == chunks:
                torch.cuda.synchronize()
                log(start, f"Attention chunk={i}/{chunks} CUDA={torch.cuda.memory_allocated()/2**20:.0f}MiB")
        attended = attended.squeeze(0).transpose(0, 1).reshape(seq, INNER)
        check_finite("attention", attended, block_index)
        del q, k, v, q_raw, k_raw, v_raw
        attn_out = project_stream(attended, raw_weights["attn.out_proj.weight"], HIDDEN, INNER, "attention output", start)
        del attended
        check_finite("attention output projection", attn_out, block_index)
        x = x + gate_a * attn_out
        check_finite("attention residual", x, block_index)
        del attn_out

        normalized = rms_norm(x, norm2)
        mlp_input = normalized * (1.0 + scale_m) + shift_m
        del normalized
        fc1 = project_stream(mlp_input, raw_weights["mlp.fc1.weight"], 2 * FFN, HIDDEN, "MLP-FC1", start)
        check_finite("MLP-FC1", fc1, block_index)
        del mlp_input
        # Original H3 GGUF stores FC1 halves as [gate, value].
        # Match the working engine: SiLU(gate) * value, in FP32.
        gate, value = fc1.chunk(2, dim=-1)
        mlp_hidden = F.silu(gate.float()) * value.float()
        del fc1, gate, value
        ff_out = project_stream(mlp_hidden, raw_weights["mlp.fc2.weight"], HIDDEN, FFN, "MLP-FC2", start)
        check_finite("MLP-FC2", ff_out, block_index)
        del mlp_hidden
        x = x + gate_m * ff_out
        check_finite("MLP residual", x, block_index)
        del ff_out
        torch.cuda.synchronize()
        check_finite("block output", x, block_index)
        peak = torch.cuda.max_memory_allocated() / 2**20
        rms = x.float().square().mean().sqrt().item()
        block_elapsed = time.perf_counter() - block_start
        log(start, f"BLOCK {block_index + 1:02d}/50 PASS | block={block_elapsed:.1f}s total={time.perf_counter()-start:.1f}s rms={rms:.4g} CUDA={torch.cuda.memory_allocated()/2**20:.0f}MiB peak={peak:.0f}MiB")
        del raw_weights, norm1, norm2, q_norm, k_norm
        del shift_a, scale_a, gate_a, shift_m, scale_m, gate_m
        if (block_index + 1) % 4 == 0:
            gc.collect()
            torch.cuda.empty_cache()
            trim_result = trim_host_memory()
            log(start, f"MEMORY TRIM after block {block_index + 1}/50 | {trim_result} | CUDA={torch.cuda.memory_allocated()/2**20:.0f}MiB")

    peak = torch.cuda.max_memory_allocated() / 2**20
    final_rms = x.float().square().mean().sqrt().item()
    log(start, f"ALL 50 TRANSFORMER BLOCKS PASS | output={tuple(x.shape)} rms={final_rms:.5g} peak_cuda={peak:.0f}MiB")

    # Match the reference target order: audio rows, then video rows; no text rows.
    log(start, "Running final AdaLN and streamed output heads on real transformer states")
    target_hidden = x[text_len:]
    unique_times = sorted({TIMESTEP_AUDIO, TIMESTEP_VIDEO})
    time_lookup = {value: index for index, value in enumerate(unique_times)}
    final_indices = torch.tensor(
        [time_lookup[TIMESTEP_AUDIO]] * packed["audio_rows"]
        + [time_lookup[TIMESTEP_VIDEO]] * packed["video_rows"], dtype=torch.long
    )
    heads = H3OutputHeads(str(MODEL_PATH), row_tile=8)
    try:
        final_table = heads.final_modulation(unique_times)
        final_modulation = final_table.index_select(0, final_indices)
        video_all, audio_all = heads(target_hidden, final_modulation)
        audio_count = packed["audio_rows"]
        audio_prediction = audio_all[:audio_count]
        video_prediction = video_all[audio_count:]
        assert tuple(audio_prediction.shape) == (audio_count, 32)
        assert tuple(video_prediction.shape) == (packed["video_rows"], 96)
        assert torch.isfinite(audio_prediction).all() and torch.isfinite(video_prediction).all()
        log(start, f"FINAL HEADS PASS | audio={tuple(audio_prediction.shape)} video={tuple(video_prediction.shape)}")
    finally:
        heads.close()

    video_count = packed["video_rows"]
    print(f"RESULT blocks=50 final_heads=PASS text_tokens={text_len} audio_rows={audio_count} video_rows={video_count} seq={seq} peak_cuda_mb={peak:.1f} elapsed_s={time.perf_counter()-start:.1f}", flush=True)
    print("LIMIT: latents are synthetic; joint denoising, VAE decode and media generation are not run.", flush=True)
    del x, target_hidden, final_table, final_modulation, audio_prediction, video_prediction, audio_all, video_all
    del tensors, reader, rope_cos, rope_sin
    gc.collect()
    torch.cuda.empty_cache()
    trim_host_memory()


if __name__ == "__main__":
    main()
