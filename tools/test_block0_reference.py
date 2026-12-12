#!/usr/bin/env python3
"""Small-sequence block-0 execution smoke test using real MiniMax-H3 GGUF weights.

The operation order follows the official Diffusers MiniMax-H3 transformer
implementation. The GGUF's rank-8 AdaLN representation is applied using the
separately audited pruned-checkpoint formula. Large Q4_K matrices stay in FP32
host RAM and are transferred to CUDA in bounded output-row tiles.

Temporary engineering test only. Never imported or invoked by Studio.
"""
from __future__ import annotations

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
BLOCK_ID = 0
SEQUENCE_LENGTH = 6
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
    elapsed = time.perf_counter() - RUN_START
    print(f"[{elapsed:7.1f}s] {message}", flush=True)


def decode_numpy_q4k(raw: np.ndarray) -> np.ndarray:
    """Exact-parity Q4_K decoder: [n,144] bytes -> [n,256] FP32."""
    if raw.dtype != np.uint8 or raw.ndim != 2 or raw.shape[1] != 144:
        raise ValueError(f"Expected uint8 Q4_K [n,144], got {raw.shape}/{raw.dtype}")
    n = raw.shape[0]
    d = raw[:, 0:2].copy().view("<f2").astype(np.float32).reshape(n, 1, 1)
    dmin = raw[:, 2:4].copy().view("<f2").astype(np.float32).reshape(n, 1, 1)
    packed = raw[:, 4:16].reshape(n, 3, 4)
    s0, s1, s2 = packed[:, 0], packed[:, 1], packed[:, 2]
    scales = np.concatenate(
        (s0 & 0x3F, (s2 & 0x0F) | ((s0 >> 2) & 0x30)), axis=1
    ).astype(np.float32)[:, :, None]
    mins = np.concatenate(
        (s1 & 0x3F, (s2 >> 4) | ((s1 >> 2) & 0x30)), axis=1
    ).astype(np.float32)[:, :, None]
    packed_qs = raw[:, 16:].reshape(n, 4, 32)
    qs = np.stack((packed_qs & 0x0F, packed_qs >> 4), axis=2)
    qs = qs.reshape(n, 8, 32).astype(np.float32)
    return ((d * scales * qs) - (dmin * mins)).reshape(n, 256)


def decode_matrix(raw: np.ndarray, out_features: int, in_features: int) -> np.ndarray:
    blocks_per_row = in_features // 256
    if in_features % 256 or raw.shape != (out_features * blocks_per_row, 144):
        raise ValueError(f"Unexpected Q4_K matrix payload: {raw.shape}")

    output = np.empty((out_features, in_features), dtype=np.float32)
    pending = deque()
    next_row = 0

    def work(row_start: int, row_end: int):
        start = row_start * blocks_per_row
        end = row_end * blocks_per_row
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

    # gguf-py exposes BF16 payloads as raw uint8 bytes because NumPy has no
    # native BF16 dtype. Reinterpret pairs of bytes as little-endian uint16
    # bit patterns, then let PyTorch perform the BF16 -> FP32 conversion.
    raw = np.asarray(tensor.data)
    if tensor.tensor_type == GGMLQuantizationType.BF16:
        if raw.dtype == np.uint8:
            if raw.size % 2:
                raise ValueError(f"{name}: odd BF16 byte count {raw.size}")
            bits = raw.reshape(-1).view("<u2").copy()
        elif raw.dtype == np.uint16:
            bits = raw.reshape(-1).astype("<u2", copy=True)
        else:
            raise TypeError(f"{name}: unexpected BF16 storage dtype {raw.dtype}")
        if bits.size != expected_size:
            raise ValueError(
                f"{name}: {bits.size} BF16 values, expected {expected_size}"
            )
        return torch.from_numpy(bits).view(torch.bfloat16).to(
            device="cuda", dtype=torch.float32
        )

    values = np.array(raw, copy=True).reshape(-1)
    if values.size != expected_size:
        raise ValueError(f"{name}: {values.size} values, expected {expected_size}")
    return torch.from_numpy(values.astype(np.float32, copy=False)).to("cuda")


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    variance = x.float().square().mean(dim=-1, keepdim=True)
    return x * torch.rsqrt(variance + eps) * weight


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    rotary_dim = cos.shape[-1]
    rotary = x[..., :rotary_dim]
    passthrough = x[..., rotary_dim:]
    first, second = rotary.chunk(2, dim=-1)
    rotated = torch.cat((-second, first), dim=-1)
    # This test uses [sequence, heads, head_dim] without a batch axis.
    cos = cos.to(x.dtype)[:, None, :]
    sin = sin.to(x.dtype)[:, None, :]
    return torch.cat((rotary * cos + rotated * sin, passthrough), dim=-1)


def stream_linear(x: torch.Tensor, weight: np.ndarray, label: str) -> torch.Tensor:
    """F.linear with bounded 512-output-row CUDA weight transfers."""
    chunks = []
    for row_start in range(0, weight.shape[0], ROW_CHUNK):
        row_end = min(row_start + ROW_CHUNK, weight.shape[0])
        tile_np = weight[row_start:row_end]
        tile = torch.from_numpy(tile_np).to(device="cuda", dtype=torch.float32)
        chunks.append(F.linear(x, tile))
        del tile, tile_np
    output = torch.cat(chunks, dim=-1)
    del chunks
    if output.shape != (x.shape[0], weight.shape[0]):
        raise AssertionError(f"{label}: bad output shape {tuple(output.shape)}")
    if not torch.isfinite(output).all():
        raise FloatingPointError(f"{label}: non-finite output")
    return output


def interpolate_table(table: torch.Tensor, timestep: float) -> torch.Tensor:
    position = min(max(float(timestep), 0.0), 1.0) * (table.shape[0] - 1)
    lower = int(math.floor(position))
    upper = min(lower + 1, table.shape[0] - 1)
    fraction = position - lower
    return torch.lerp(table[lower], table[upper], fraction)


def main() -> None:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the block execution test")

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(20261212)
    np.random.seed(20261212)
    device = torch.device("cuda")
    log("[1/6] Opening GGUF and indexing block-0 tensors")
    reader = GGUFReader(MODEL_PATH)
    tensor_map = {tensor.name: tensor for tensor in reader.tensors}

    weights: dict[str, np.ndarray] = {}
    log("[2/6] Decoding four Q4_K projection matrices into bounded FP32 host cache")
    decode_start = time.perf_counter()
    for index, (suffix, (out_features, in_features)) in enumerate(TARGETS.items(), 1):
        name = f"blocks.{BLOCK_ID}.{suffix}"
        tensor = tensor_map.get(name)
        if tensor is None:
            raise KeyError(f"Missing tensor: {name}")
        if tensor.tensor_type != GGMLQuantizationType.Q4_K:
            raise TypeError(f"{name}: expected Q4_K")

        raw = np.asarray(tensor.data).reshape(-1, 144)
        matrix = decode_matrix(raw, out_features, in_features)
        weights[suffix] = matrix
        log(
            f"  decoded {index}/4 {suffix} | matrix_gb={matrix.nbytes / 1024**3:.3f}"
            f" | cache_gb={sum(v.nbytes for v in weights.values()) / 1024**3:.3f}"
        )
        del raw, tensor, matrix
        gc.collect()
    log(f"  active-block decode_ms={(time.perf_counter() - decode_start) * 1000:.0f}")

    log("[3/6] Loading real BF16 norms and rank-8 AdaLN parameters")
    norm1 = load_vector(tensor_map, f"blocks.{BLOCK_ID}.norm1.weight", HIDDEN_SIZE)
    norm2 = load_vector(tensor_map, f"blocks.{BLOCK_ID}.norm2.weight", HIDDEN_SIZE)
    q_norm = load_vector(tensor_map, f"blocks.{BLOCK_ID}.attn.q_norm.weight", HEAD_DIM)
    k_norm = load_vector(tensor_map, f"blocks.{BLOCK_ID}.attn.k_norm.weight", HEAD_DIM)

    table_tensor = tensor_map.get("adaln_t_table")
    if table_tensor is None:
        raise KeyError("Missing adaln_t_table")
    table = torch.from_numpy(
        np.array(table_tensor.data, dtype=np.float32, copy=True).reshape(1025, 8)
    ).to(device)

    adaln_weight_tensor = tensor_map.get(f"blocks.{BLOCK_ID}.adaln_proj.linear.weight")
    adaln_bias_tensor = tensor_map.get(f"blocks.{BLOCK_ID}.adaln_proj.linear.bias")
    if adaln_weight_tensor is None or adaln_bias_tensor is None:
        raise KeyError("Missing block-0 rank-8 AdaLN projection tensors")
    adaln_weight = torch.from_numpy(
        np.array(adaln_weight_tensor.data, dtype=np.float32, copy=True).reshape(6 * HIDDEN_SIZE * 3, 8)
    ).to(device)
    adaln_bias = torch.from_numpy(
        np.array(adaln_bias_tensor.data, dtype=np.float32, copy=True).reshape(6 * HIDDEN_SIZE * 3)
    ).to(device)

    log("[4/6] Preparing deterministic mixed-modality packed sequence")
    seq = SEQUENCE_LENGTH
    hidden = torch.randn(seq, HIDDEN_SIZE, device=device, dtype=torch.float32) * 0.02
    # Exercise all modality-specific AdaLN rows in a single packed sequence.
    tags = torch.tensor([0, 1, 2, 0, 1, 2][:seq], device=device, dtype=torch.long)
    timestep_indices = torch.zeros(seq, device=device, dtype=torch.long)
    adaln_indices = timestep_indices * 3 + tags
    positions = torch.stack(
        (
            torch.arange(seq, device=device, dtype=torch.float32) % 3,
            torch.arange(seq, device=device, dtype=torch.float32) // 3,
            torch.arange(seq, device=device, dtype=torch.float32) % 2,
        ),
        dim=-1,
    )
    inv_freq_tensor = tensor_map.get("rope.inv_freq")
    if inv_freq_tensor is None:
        raise KeyError("Missing rope.inv_freq")
    inv_freq = torch.from_numpy(
        np.array(inv_freq_tensor.data, dtype=np.float32, copy=True).reshape(16)
    ).to(device)
    freqs = positions.unsqueeze(-1) * inv_freq.view(1, 1, -1)
    freqs = torch.cat(tuple(freqs.unbind(dim=1)), dim=-1)
    freqs = torch.cat((freqs, freqs), dim=-1)
    cos, sin = freqs.cos(), freqs.sin()

    # The GGUF's shared rank-8 table replaces the original full timestep MLP.
    # Its interpolation and per-block projection were independently audited.
    adaln_input = interpolate_table(table, TIMESTEP).to(adaln_weight.dtype)
    projected = F.linear(adaln_input.unsqueeze(0), adaln_weight, adaln_bias)
    modulation = projected.reshape(3, 6, HIDDEN_SIZE)
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = modulation.unbind(dim=1)

    log("[5/6] Executing official block-0 order: RMSNorm -> AdaLN -> QKV -> QK norm -> RoPE -> SDPA")
    residual = hidden
    h = rms_norm(hidden, norm1, NORM_EPS)
    h = h * (1.0 + scale_msa.index_select(0, adaln_indices)) + shift_msa.index_select(0, adaln_indices)

    qkv = stream_linear(h, weights["attn.qkv_proj.weight"], "qkv")
    q, k, v = qkv.split(ATTENTION_DIM, dim=-1)
    q = q.reshape(seq, ATTENTION_HEADS, HEAD_DIM)
    k = k.reshape(seq, ATTENTION_HEADS, HEAD_DIM)
    v = v.reshape(seq, ATTENTION_HEADS, HEAD_DIM)
    q = rms_norm(q, q_norm, QK_NORM_EPS)
    k = rms_norm(k, k_norm, QK_NORM_EPS)
    q = apply_rope(q, cos, sin)
    k = apply_rope(k, cos, sin)

    attended = F.scaled_dot_product_attention(
        q.transpose(0, 1).unsqueeze(0),
        k.transpose(0, 1).unsqueeze(0),
        v.transpose(0, 1).unsqueeze(0),
        dropout_p=0.0,
        is_causal=False,
    )
    attended = attended.squeeze(0).transpose(0, 1).reshape(seq, ATTENTION_DIM)
    attn_output = stream_linear(attended, weights["attn.out_proj.weight"], "attention output")
    hidden = residual + gate_msa.index_select(0, adaln_indices) * attn_output
    del residual, qkv, q, k, v, attended, attn_output

    log("[6/6] Executing gated SwiGLU FFN and validating block output")
    residual = hidden
    h = rms_norm(hidden, norm2, NORM_EPS)
    h = h * (1.0 + scale_mlp.index_select(0, adaln_indices)) + shift_mlp.index_select(0, adaln_indices)
    fc1 = stream_linear(h, weights["mlp.fc1.weight"], "mlp fc1")
    gate, up = fc1.chunk(2, dim=-1)
    ff_hidden = F.silu(gate) * up
    ff_output = stream_linear(ff_hidden, weights["mlp.fc2.weight"], "mlp fc2")
    output = residual + gate_mlp.index_select(0, adaln_indices) * ff_output
    torch.cuda.synchronize()

    if output.shape != (seq, HIDDEN_SIZE):
        raise AssertionError(f"Block output shape mismatch: {tuple(output.shape)}")
    if not torch.isfinite(output).all():
        raise FloatingPointError("Block output contains NaN/Inf")
    checksum = float(output.double().sum().item())
    peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 2)
    log(
        "H3 block-0 real-weight execution: PASS"
        f" | seq={seq} | modalities=video,text,audio"
        f" | output={tuple(output.shape)} | checksum={checksum:.6f}"
        f" | peak_vram_mb={peak_vram:.1f}"
    )
    log(
        f"Resident host FP32 projections={sum(v.nbytes for v in weights.values()) / 1024**3:.3f} GiB"
    )

    del reader, tensor_map, weights, norm1, norm2, q_norm, k_norm
    del table, adaln_weight, adaln_bias, hidden, output, modulation
    gc.collect()
    torch.cuda.empty_cache()
    log("Released block test allocations")


RUN_START = time.perf_counter()


if __name__ == "__main__":
    main()
