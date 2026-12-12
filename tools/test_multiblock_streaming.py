#!/usr/bin/env python3
"""Sequential tile-on-demand streaming diagnostic with real MiniMax-H3 GGUF weights.

Temporary engineering test only. Studio must never import or invoke tools/.
Keeps the live hidden state on CUDA while decoding, executing, and releasing
one block's four Q4_K FP32 host projections before moving to the next block.
"""
from __future__ import annotations

import ctypes
import gc
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from gguf import GGUFReader, GGMLQuantizationType

MODEL_PATH = Path(
    r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models"
    r"\minimax_h3_fl2va_pruned-Q4_K.gguf"
)
BLOCK_IDS = (0, 1, 2, 3, 4, 5, 6, 7)
SEQUENCE_LENGTH = 4096
ROW_CHUNK = 512
DECODE_WORKERS = 1
MAX_PENDING = DECODE_WORKERS
TRIM_EVERY_BLOCKS = 4
HIDDEN_SIZE = 5376
ATTENTION_HEADS = 56
HEAD_DIM = 128
ATTENTION_DIM = ATTENTION_HEADS * HEAD_DIM
FFN_DIM = 14336
NORM_EPS = 1e-5
QK_NORM_EPS = 1e-5
TIMESTEP = 0.37
TARGETS = {
    "attn.qkv_proj.weight": (3 * ATTENTION_DIM, HIDDEN_SIZE),
    "attn.out_proj.weight": (HIDDEN_SIZE, ATTENTION_DIM),
    "mlp.fc1.weight": (2 * FFN_DIM, HIDDEN_SIZE),
    "mlp.fc2.weight": (HIDDEN_SIZE, FFN_DIM),
}


def log(message: str) -> None:
    print(f"[{time.perf_counter() - RUN_START:7.1f}s] {message}", flush=True)


def memory_snapshot() -> str:
    """Reliable Windows system, resident-set, and private-commit snapshot."""
    try:
        from ctypes import wintypes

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
        total = status.ullTotalPhys / 1024**3
        used = total - status.ullAvailPhys / 1024**3

        counters = PROCESS_MEMORY_COUNTERS_EX()
        counters.cb = ctypes.sizeof(counters)
        if not psapi.GetProcessMemoryInfo(
            kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
        ):
            error = ctypes.get_last_error()
            return f"system={used:.1f}/{total:.1f}GiB proc_metrics=error:{error}"
        ws = counters.WorkingSetSize / 1024**3
        private = counters.PrivateUsage / 1024**3
        return f"system={used:.1f}/{total:.1f}GiB proc_ws={ws:.2f}GiB private={private:.2f}GiB"
    except Exception as exc:
        return f"proc_metrics=unavailable({type(exc).__name__})"


def decode_numpy_q4k(raw: np.ndarray) -> np.ndarray:
    if raw.dtype != np.uint8 or raw.ndim != 2 or raw.shape[1] != 144:
        raise ValueError(f"Expected uint8 Q4_K [n,144], got {raw.shape}/{raw.dtype}")
    n = raw.shape[0]
    d = raw[:, 0:2].copy().view("<f2").astype(np.float32).reshape(n, 1, 1)
    dmin = raw[:, 2:4].copy().view("<f2").astype(np.float32).reshape(n, 1, 1)
    packed = raw[:, 4:16].reshape(n, 3, 4)
    s0, s1, s2 = packed[:, 0], packed[:, 1], packed[:, 2]
    scales = np.concatenate((s0 & 0x3F, (s2 & 0x0F) | ((s0 >> 2) & 0x30)), axis=1).astype(np.float32)[:, :, None]
    mins = np.concatenate((s1 & 0x3F, (s2 >> 4) | ((s1 >> 2) & 0x30)), axis=1).astype(np.float32)[:, :, None]
    packed_qs = raw[:, 16:].reshape(n, 4, 32)
    qs = np.stack((packed_qs & 0x0F, packed_qs >> 4), axis=2).reshape(n, 8, 32).astype(np.float32)
    return ((d * scales * qs) - (dmin * mins)).reshape(n, 256)


def validate_q4k_matrix(raw: np.ndarray, out_features: int, in_features: int) -> None:
    blocks_per_row = in_features // 256
    if in_features % 256 or raw.shape != (out_features * blocks_per_row, 144):
        raise ValueError(f"Unexpected Q4_K matrix payload: {raw.shape}")


def decode_q4k_rows(raw: np.ndarray, row_start: int, row_end: int, in_features: int) -> np.ndarray:
    """Decode only the requested output rows; never allocate a full FP32 matrix."""
    blocks_per_row = in_features // 256
    start, end = row_start * blocks_per_row, row_end * blocks_per_row
    return decode_numpy_q4k(raw[start:end]).reshape(row_end - row_start, in_features)


def load_vector(tensor_map, name: str, expected_size: int) -> torch.Tensor:
    tensor = tensor_map.get(name)
    if tensor is None:
        raise KeyError(f"Missing tensor: {name}")
    raw = np.asarray(tensor.data)
    if tensor.tensor_type == GGMLQuantizationType.BF16:
        if raw.dtype == np.uint8:
            if raw.size % 2:
                raise ValueError(f"{name}: odd BF16 byte count")
            bits = raw.reshape(-1).view("<u2").copy()
        elif raw.dtype == np.uint16:
            bits = raw.reshape(-1).astype("<u2", copy=True)
        else:
            raise TypeError(f"{name}: unexpected BF16 storage {raw.dtype}")
        if bits.size != expected_size:
            raise ValueError(f"{name}: {bits.size} BF16 values, expected {expected_size}")
        return torch.from_numpy(bits).view(torch.bfloat16).to(device="cuda", dtype=torch.float32)
    values = np.array(raw, copy=True).reshape(-1)
    if values.size != expected_size:
        raise ValueError(f"{name}: {values.size} values, expected {expected_size}")
    return torch.from_numpy(values.astype(np.float32, copy=False)).to("cuda")


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt(x.float().square().mean(dim=-1, keepdim=True) + eps) * weight


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    rotary_dim = cos.shape[-1]
    rotary, passthrough = x[..., :rotary_dim], x[..., rotary_dim:]
    first, second = rotary.chunk(2, dim=-1)
    rotated = torch.cat((-second, first), dim=-1)
    return torch.cat((rotary * cos.to(x.dtype)[:, None, :] + rotated * sin.to(x.dtype)[:, None, :], passthrough), dim=-1)


def stream_linear(x: torch.Tensor, raw_weight: np.ndarray, out_features: int,
                 in_features: int, label: str) -> torch.Tensor:
    """Decode one Q4_K output-row tile, project it, then discard the FP32 tile."""
    chunks = []
    for row_start in range(0, out_features, ROW_CHUNK):
        row_end = min(row_start + ROW_CHUNK, out_features)
        decoded = decode_q4k_rows(raw_weight, row_start, row_end, in_features)
        tile = torch.from_numpy(decoded).to(device="cuda", dtype=torch.float32)
        chunks.append(F.linear(x, tile))
        del decoded, tile
    output = torch.cat(chunks, dim=-1)
    del chunks
    if output.shape != (x.shape[0], out_features) or not torch.isfinite(output).all():
        raise RuntimeError(f"{label}: invalid streamed projection output")
    return output


def interpolate_table(table: torch.Tensor, timestep: float) -> torch.Tensor:
    position = min(max(float(timestep), 0.0), 1.0) * (table.shape[0] - 1)
    lower = int(math.floor(position))
    upper = min(lower + 1, table.shape[0] - 1)
    return torch.lerp(table[lower], table[upper], position - lower)


def execute_block(block_id: int, tensor_map, hidden: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                  adaln_table: torch.Tensor, adaln_indices: torch.Tensor) -> torch.Tensor:
    weights: dict[str, np.ndarray] = {}

    for index, (suffix, (out_features, in_features)) in enumerate(TARGETS.items(), 1):
        name = f"blocks.{block_id}.{suffix}"
        tensor = tensor_map.get(name)
        if tensor is None or tensor.tensor_type != GGMLQuantizationType.Q4_K:
            raise TypeError(f"Missing or non-Q4_K projection: {name}")
        raw = np.asarray(tensor.data).reshape(-1, 144)
        validate_q4k_matrix(raw, out_features, in_features)
        weights[suffix] = raw

        del raw, tensor



    norm1 = load_vector(tensor_map, f"blocks.{block_id}.norm1.weight", HIDDEN_SIZE)
    norm2 = load_vector(tensor_map, f"blocks.{block_id}.norm2.weight", HIDDEN_SIZE)
    q_norm = load_vector(tensor_map, f"blocks.{block_id}.attn.q_norm.weight", HEAD_DIM)
    k_norm = load_vector(tensor_map, f"blocks.{block_id}.attn.k_norm.weight", HEAD_DIM)
    aw = tensor_map.get(f"blocks.{block_id}.adaln_proj.linear.weight")
    ab = tensor_map.get(f"blocks.{block_id}.adaln_proj.linear.bias")
    if aw is None or ab is None:
        raise KeyError(f"Missing rank-8 AdaLN tensors for block {block_id}")
    adaln_weight = torch.from_numpy(np.array(aw.data, dtype=np.float32, copy=True).reshape(3 * 6 * HIDDEN_SIZE, 8)).cuda()
    adaln_bias = torch.from_numpy(np.array(ab.data, dtype=np.float32, copy=True).reshape(3 * 6 * HIDDEN_SIZE)).cuda()
    projected = F.linear(interpolate_table(adaln_table, TIMESTEP).unsqueeze(0), adaln_weight, adaln_bias)
    modulation = projected.reshape(3, 6, HIDDEN_SIZE)
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = modulation.unbind(dim=1)
    del aw, ab, adaln_weight, adaln_bias, projected

    seq = hidden.shape[0]

    residual = hidden
    h = rms_norm(hidden, norm1, NORM_EPS)
    h = h * (1.0 + scale_msa.index_select(0, adaln_indices)) + shift_msa.index_select(0, adaln_indices)
    qkv = stream_linear(h, weights["attn.qkv_proj.weight"], 3 * ATTENTION_DIM, HIDDEN_SIZE, "qkv")
    q, k, v = qkv.split(ATTENTION_DIM, dim=-1)
    q = rms_norm(q.reshape(seq, ATTENTION_HEADS, HEAD_DIM), q_norm, QK_NORM_EPS)
    k = rms_norm(k.reshape(seq, ATTENTION_HEADS, HEAD_DIM), k_norm, QK_NORM_EPS)
    v = v.reshape(seq, ATTENTION_HEADS, HEAD_DIM)
    q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
    attended = F.scaled_dot_product_attention(q.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0),
                                               v.transpose(0, 1).unsqueeze(0), dropout_p=0.0, is_causal=False)
    attended = attended.squeeze(0).transpose(0, 1).reshape(seq, ATTENTION_DIM)
    attn_output = stream_linear(attended, weights["attn.out_proj.weight"], HIDDEN_SIZE, ATTENTION_DIM, "attention output")
    hidden = residual + gate_msa.index_select(0, adaln_indices) * attn_output
    del residual, h, qkv, q, k, v, attended, attn_output

    residual = hidden
    h = rms_norm(hidden, norm2, NORM_EPS)
    h = h * (1.0 + scale_mlp.index_select(0, adaln_indices)) + shift_mlp.index_select(0, adaln_indices)
    fc1 = stream_linear(h, weights["mlp.fc1.weight"], 2 * FFN_DIM, HIDDEN_SIZE, "mlp fc1")
    gate, up = fc1.chunk(2, dim=-1)
    ff_hidden = F.silu(gate) * up
    ff_output = stream_linear(ff_hidden, weights["mlp.fc2.weight"], HIDDEN_SIZE, FFN_DIM, "mlp fc2")
    next_hidden = residual + gate_mlp.index_select(0, adaln_indices) * ff_output
    del residual, h, fc1, gate, up, ff_hidden, ff_output, hidden
    torch.cuda.synchronize()
    if next_hidden.shape != (seq, HIDDEN_SIZE) or not torch.isfinite(next_hidden).all():
        raise FloatingPointError(f"Block {block_id}: invalid output")
    checksum = float(next_hidden.double().sum().item())
    log(f"block {block_id}: PASS | checksum={checksum:.3f} | cuda_peak={torch.cuda.max_memory_allocated()/1024**2:.0f} MB | {memory_snapshot()}")

    # Release block-local Python references. Windows working-set trimming is
    # deliberately performed by the outer loop every TRIM_EVERY_BLOCKS blocks.
    del weights, norm1, norm2, q_norm, k_norm, modulation
    del shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp
    gc.collect()
    log(f"block {block_id}: released temporaries | {memory_snapshot()}")

    return next_hidden


def main() -> None:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(20261212)
    np.random.seed(20261212)
    torch.cuda.reset_peak_memory_stats()
    log(f"Opening H3 GGUF | blocks={len(BLOCK_IDS)} | seq={SEQUENCE_LENGTH}")
    reader = GGUFReader(MODEL_PATH)
    tensor_map = {tensor.name: tensor for tensor in reader.tensors}

    seq = SEQUENCE_LENGTH
    hidden = torch.randn(seq, HIDDEN_SIZE, device="cuda", dtype=torch.float32) * 0.02
    tags = torch.arange(seq, device="cuda", dtype=torch.long).remainder(3)
    adaln_indices = tags
    positions = torch.stack((torch.arange(seq, device="cuda", dtype=torch.float32) % 128,
                             torch.arange(seq, device="cuda", dtype=torch.float32) // 128,
                             torch.arange(seq, device="cuda", dtype=torch.float32) % 2), dim=-1)
    inv_freq_tensor = tensor_map.get("rope.inv_freq")
    if inv_freq_tensor is None:
        raise KeyError("Missing rope.inv_freq")
    inv_freq = torch.from_numpy(np.array(inv_freq_tensor.data, dtype=np.float32, copy=True).reshape(16)).cuda()
    freqs = positions.unsqueeze(-1) * inv_freq.view(1, 1, -1)
    freqs = torch.cat(tuple(freqs.unbind(dim=1)), dim=-1)
    freqs = torch.cat((freqs, freqs), dim=-1)
    cos, sin = freqs.cos(), freqs.sin()
    table_tensor = tensor_map.get("adaln_t_table")
    if table_tensor is None:
        raise KeyError("Missing adaln_t_table")
    adaln_table = torch.from_numpy(np.array(table_tensor.data, dtype=np.float32, copy=True).reshape(1025, 8)).cuda()

    log(f"Starting sequential stream | {memory_snapshot()}")
    for index, block_id in enumerate(BLOCK_IDS, 1):
        hidden = execute_block(block_id, tensor_map, hidden, cos, sin, adaln_table, adaln_indices)
        if index % TRIM_EVERY_BLOCKS == 0 or index == len(BLOCK_IDS):
            gc.collect()
            trim_ok = False
            trim_error = None
            try:
                from ctypes import wintypes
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
                set_ok = kernel32.SetProcessWorkingSetSize(process, ctypes.c_size_t(-1).value,
                                                            ctypes.c_size_t(-1).value)
                empty_ok = psapi.EmptyWorkingSet(process)
                trim_ok = bool(set_ok and empty_ok)
                if not trim_ok:
                    trim_error = ctypes.get_last_error()
            except Exception as exc:
                trim_error = type(exc).__name__
            log(f"TRIM after block {block_id} | every={TRIM_EVERY_BLOCKS} | "
                f"trim_ok={trim_ok} error={trim_error} | {memory_snapshot()}")
    torch.cuda.synchronize()
    checksum = float(hidden.double().sum().item())
    log(f"STREAM PASS | blocks={BLOCK_IDS} | seq={seq} | output={tuple(hidden.shape)} | checksum={checksum:.3f} | peak_cuda={torch.cuda.max_memory_allocated()/1024**2:.0f}MB | {memory_snapshot()}")
    del reader, tensor_map, hidden, cos, sin, positions, inv_freq, adaln_table, adaln_indices
    gc.collect()
    torch.cuda.empty_cache()
    log("Cleanup complete")


RUN_START = time.perf_counter()

if __name__ == "__main__":
    main()
