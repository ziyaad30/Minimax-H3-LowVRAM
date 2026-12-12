#!/usr/bin/env python3
"""Two-block sequential streaming test with real MiniMax-H3 GGUF weights.

Temporary engineering test only. Studio must never import or invoke tools/.
Keeps the live hidden state on CUDA while decoding, executing, and releasing
one block's four Q4_K FP32 host projections before moving to the next block.
"""
from __future__ import annotations

import ctypes
import gc
import math
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from gguf import GGUFReader, GGMLQuantizationType

MODEL_PATH = Path(
    r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models"
    r"\minimax_h3_fl2va_pruned-Q4_K.gguf"
)
BLOCK_IDS = (0, 1, 2, 3)
SEQUENCE_LENGTH = 4096
ROW_CHUNK = 512
DECODE_WORKERS = 8
MAX_PENDING = DECODE_WORKERS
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
    """Compact Windows system/process memory snapshot; no extra dependency."""
    try:
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]
        status = MEMORYSTATUSEX()
        status.dwLength = ctypes.sizeof(status)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
        total_gb = status.ullTotalPhys / 1024**3
        used_gb = total_gb - status.ullAvailPhys / 1024**3
        return f"system_ram={used_gb:.1f}/{total_gb:.1f} GiB"
    except Exception:
        return "system_ram=unavailable"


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


def decode_matrix(raw: np.ndarray, out_features: int, in_features: int) -> np.ndarray:
    blocks_per_row = in_features // 256
    if in_features % 256 or raw.shape != (out_features * blocks_per_row, 144):
        raise ValueError(f"Unexpected Q4_K matrix payload: {raw.shape}")
    output = np.empty((out_features, in_features), dtype=np.float32)
    pending = deque()
    next_row = 0

    def work(row_start: int, row_end: int):
        start, end = row_start * blocks_per_row, row_end * blocks_per_row
        return row_start, row_end, decode_numpy_q4k(raw[start:end])

    with ThreadPoolExecutor(max_workers=DECODE_WORKERS) as pool:
        while next_row < out_features or pending:
            while next_row < out_features and len(pending) < MAX_PENDING:
                row_end = min(next_row + ROW_CHUNK, out_features)
                pending.append(pool.submit(work, next_row, row_end))
                next_row = row_end
            row_start, row_end, tile = pending.popleft().result()
            output[row_start:row_end] = tile.reshape(row_end - row_start, in_features)
            del tile
    return output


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


def stream_linear(x: torch.Tensor, weight: np.ndarray, label: str) -> torch.Tensor:
    chunks = []
    for row_start in range(0, weight.shape[0], ROW_CHUNK):
        row_end = min(row_start + ROW_CHUNK, weight.shape[0])
        tile = torch.from_numpy(weight[row_start:row_end]).to(device="cuda", dtype=torch.float32)
        chunks.append(F.linear(x, tile))
        del tile
    output = torch.cat(chunks, dim=-1)
    del chunks
    if output.shape != (x.shape[0], weight.shape[0]) or not torch.isfinite(output).all():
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
    decode_start = time.perf_counter()
    log(f"[block {block_id}] decoding four Q4_K matrices | {memory_snapshot()}")
    for index, (suffix, (out_features, in_features)) in enumerate(TARGETS.items(), 1):
        name = f"blocks.{block_id}.{suffix}"
        tensor = tensor_map.get(name)
        if tensor is None or tensor.tensor_type != GGMLQuantizationType.Q4_K:
            raise TypeError(f"Missing or non-Q4_K projection: {name}")
        raw = np.asarray(tensor.data).reshape(-1, 144)
        matrix = decode_matrix(raw, out_features, in_features)
        weights[suffix] = matrix
        log(f"[block {block_id}] decoded {index}/4 {suffix} | cache={sum(v.nbytes for v in weights.values()) / 1024**3:.3f} GiB")
        del raw, tensor, matrix
        gc.collect()
    log(f"[block {block_id}] decode_ms={(time.perf_counter() - decode_start) * 1000:.0f} | {memory_snapshot()}")

    log(f"[block {block_id}] loading norms and rank-8 AdaLN")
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
    log(f"[block {block_id}] attention + FFN | live_hidden_cuda={tuple(hidden.shape)}")
    residual = hidden
    h = rms_norm(hidden, norm1, NORM_EPS)
    h = h * (1.0 + scale_msa.index_select(0, adaln_indices)) + shift_msa.index_select(0, adaln_indices)
    qkv = stream_linear(h, weights["attn.qkv_proj.weight"], "qkv")
    q, k, v = qkv.split(ATTENTION_DIM, dim=-1)
    q = rms_norm(q.reshape(seq, ATTENTION_HEADS, HEAD_DIM), q_norm, QK_NORM_EPS)
    k = rms_norm(k.reshape(seq, ATTENTION_HEADS, HEAD_DIM), k_norm, QK_NORM_EPS)
    v = v.reshape(seq, ATTENTION_HEADS, HEAD_DIM)
    q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
    attended = F.scaled_dot_product_attention(q.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0),
                                               v.transpose(0, 1).unsqueeze(0), dropout_p=0.0, is_causal=False)
    attended = attended.squeeze(0).transpose(0, 1).reshape(seq, ATTENTION_DIM)
    attn_output = stream_linear(attended, weights["attn.out_proj.weight"], "attention output")
    hidden = residual + gate_msa.index_select(0, adaln_indices) * attn_output
    del residual, h, qkv, q, k, v, attended, attn_output

    residual = hidden
    h = rms_norm(hidden, norm2, NORM_EPS)
    h = h * (1.0 + scale_mlp.index_select(0, adaln_indices)) + shift_mlp.index_select(0, adaln_indices)
    fc1 = stream_linear(h, weights["mlp.fc1.weight"], "mlp fc1")
    gate, up = fc1.chunk(2, dim=-1)
    ff_hidden = F.silu(gate) * up
    ff_output = stream_linear(ff_hidden, weights["mlp.fc2.weight"], "mlp fc2")
    next_hidden = residual + gate_mlp.index_select(0, adaln_indices) * ff_output
    del residual, h, fc1, gate, up, ff_hidden, ff_output, hidden
    torch.cuda.synchronize()
    if next_hidden.shape != (seq, HIDDEN_SIZE) or not torch.isfinite(next_hidden).all():
        raise FloatingPointError(f"Block {block_id}: invalid output")
    checksum = float(next_hidden.double().sum().item())
    log(f"[block {block_id}] PASS | checksum={checksum:.6f} | cuda_peak={torch.cuda.max_memory_allocated()/1024**2:.1f} MB | {memory_snapshot()}")

    # Release this block's large host FP32 cache before decoding the next one.
    del weights, norm1, norm2, q_norm, k_norm, modulation
    del shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp
    gc.collect()
    try:
        ctypes.windll.kernel32.SetProcessWorkingSetSize(ctypes.windll.kernel32.GetCurrentProcess(), -1, -1)
    except Exception:
        pass
    log(f"[block {block_id}] released host projection cache | {memory_snapshot()}")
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
    log("[1/5] Opening GGUF and indexing tensors")
    reader = GGUFReader(MODEL_PATH)
    tensor_map = {tensor.name: tensor for tensor in reader.tensors}
    log(f"[2/5] Preparing {SEQUENCE_LENGTH} mixed-modality tokens | {memory_snapshot()}")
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

    log(f"[3/5] Starting sequential block stream: {BLOCK_IDS} | {memory_snapshot()}")
    for index, block_id in enumerate(BLOCK_IDS, 1):
        log(f"[4/5] Executing block {index}/{len(BLOCK_IDS)} ({block_id})")
        hidden = execute_block(block_id, tensor_map, hidden, cos, sin, adaln_table, adaln_indices)
    torch.cuda.synchronize()
    checksum = float(hidden.double().sum().item())
    log(f"[5/5] TWO-BLOCK STREAM PASS | blocks={BLOCK_IDS} | seq={seq} | output={tuple(hidden.shape)} | checksum={checksum:.6f} | peak_cuda={torch.cuda.max_memory_allocated()/1024**2:.1f} MB | {memory_snapshot()}")
    del reader, tensor_map, hidden, cos, sin, positions, inv_freq, adaln_table, adaln_indices
    gc.collect()
    torch.cuda.empty_cache()
    log("Released test allocations")


RUN_START = time.perf_counter()

if __name__ == "__main__":
    main()
