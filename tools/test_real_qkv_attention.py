#!/usr/bin/env python3
"""Real block-0 Q4_K QKV projection + chunked SDPA feasibility test.

Temporary engineering tool only. Uses the real H3 block-0 QKV and QK-norm
weights with synthetic hidden states at the 512x288 / 121-frame sequence.
It does not implement RoPE, FL2VA packing, the complete DiT block, or sampling.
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
from gguf.quants import Q4_K

MODEL_PATH = Path(
    r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models"
    r"\minimax_h3_fl2va_pruned-Q4_K.gguf"
)
FRAMES, FPS, HEIGHT, WIDTH = 121, 24, 288, 512
TEXT_TOKENS = 256  # illustrative until real Qwen3-VL conditioning is available
HEADS, HEAD_DIM, HIDDEN = 56, 128, 5376
ATTN_DIM = HEADS * HEAD_DIM
SEQ_LEN = 32 * (HEIGHT // 32) * (WIDTH // 32) + round(FRAMES / FPS * 40) * 2 + TEXT_TOKENS
ROW_CHUNK = 512
QUERY_CHUNK = 128
SEED = 20261212
PROGRESS_EVERY = 4


def log(start: float, message: str) -> None:
    print(f"[{time.perf_counter() - start:7.1f}s] {message}", flush=True)


def load_bf16_vector(tensor, expected: int, label: str) -> torch.Tensor:
    raw = np.asarray(tensor.data)
    if raw.dtype == np.uint8:
        bits = raw.reshape(-1).view("<u2").copy()
    elif raw.dtype == np.uint16:
        bits = raw.reshape(-1).astype("<u2", copy=True)
    else:
        raise TypeError(f"{label}: unsupported BF16 storage {raw.dtype}")
    if bits.size != expected:
        raise ValueError(f"{label}: expected {expected} values, got {bits.size}")
    return torch.from_numpy(bits).view(torch.bfloat16).to(device="cuda", dtype=torch.float32)


def rms_norm_heads(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return (x.float() * torch.rsqrt(x.float().square().mean(dim=-1, keepdim=True) + 1e-5)
            * weight).to(torch.float16)


def main() -> None:
    start = time.perf_counter()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"H3 GGUF not found: {MODEL_PATH}")

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(SEED)
    log(start, f"GPU={torch.cuda.get_device_name(0)} | capability={torch.cuda.get_device_capability(0)}")
    log(start, f"target=512x288 | frames={FRAMES} ({FRAMES/FPS:.3f}s) | sequence={SEQ_LEN}")
    log(start, f"real weights=block 0 Q4_K QKV + BF16 Q/K norm | row_chunk={ROW_CHUNK} | query_chunk={QUERY_CHUNK}")
    log(start, "Opening GGUF and indexing block-0 tensors...")
    reader = GGUFReader(MODEL_PATH)
    tensor_map = {item.name: item for item in reader.tensors}

    qkv_tensor = tensor_map.get("blocks.0.attn.qkv_proj.weight")
    if qkv_tensor is None or qkv_tensor.tensor_type != GGMLQuantizationType.Q4_K:
        raise TypeError("Missing/non-Q4_K block-0 QKV tensor")
    raw = np.asarray(qkv_tensor.data).reshape(-1, 144)
    expected_blocks = (3 * ATTN_DIM) * (HIDDEN // 256)
    if raw.shape != (expected_blocks, 144):
        raise ValueError(f"Unexpected QKV payload shape: {raw.shape}")

    q_norm_tensor = tensor_map.get("blocks.0.attn.q_norm.weight")
    k_norm_tensor = tensor_map.get("blocks.0.attn.k_norm.weight")
    if q_norm_tensor is None or k_norm_tensor is None:
        raise KeyError("Missing block-0 Q/K norm weights")
    q_norm = load_bf16_vector(q_norm_tensor, HEAD_DIM, "q_norm")
    k_norm = load_bf16_vector(k_norm_tensor, HEAD_DIM, "k_norm")
    del qkv_tensor, q_norm_tensor, k_norm_tensor

    generator = torch.Generator(device="cuda").manual_seed(SEED)
    hidden = torch.randn((SEQ_LEN, HIDDEN), device="cuda", dtype=torch.float32,
                         generator=generator) * 0.02
    qkv = torch.empty((SEQ_LEN, 3 * ATTN_DIM), device="cuda", dtype=torch.float16)
    log(start, f"Input ready | hidden={tuple(hidden.shape)} FP32 | QKV buffer={qkv.numel()*2/1024**2:.0f}MB")

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    decode_ms = 0.0
    projection_start = time.perf_counter()
    total_rows = 3 * ATTN_DIM
    tiles = math.ceil(total_rows / ROW_CHUNK)

    for tile_index, row_start in enumerate(range(0, total_rows, ROW_CHUNK), 1):
        row_end = min(row_start + ROW_CHUNK, total_rows)
        block_start = row_start * (HIDDEN // 256)
        block_end = row_end * (HIDDEN // 256)
        decode_start = time.perf_counter()
        decoded = Q4_K.dequantize_blocks(raw[block_start:block_end])
        weight_np = np.asarray(decoded, dtype=np.float32).reshape(row_end - row_start, HIDDEN)
        weight = torch.from_numpy(weight_np.copy()).to(device="cuda")
        decode_ms += (time.perf_counter() - decode_start) * 1000.0
        projected = F.linear(hidden, weight)
        qkv[:, row_start:row_end].copy_(projected.to(torch.float16))
        del decoded, weight_np, weight, projected
        if tile_index % PROGRESS_EVERY == 0 or tile_index == tiles:
            torch.cuda.synchronize()
            log(start, f"QKV tile={tile_index}/{tiles} | rows={row_start}:{row_end} | "
                       f"cuda={torch.cuda.memory_allocated()/1024**2:.0f}MB")
    torch.cuda.synchronize()
    projection_elapsed = time.perf_counter() - projection_start
    log(start, f"QKV projection PASS | elapsed={projection_elapsed:.2f}s | decode_cpu={decode_ms/1000:.2f}s")

    q_flat, k_flat, v_flat = qkv.split(ATTN_DIM, dim=-1)
    q = rms_norm_heads(q_flat.reshape(SEQ_LEN, HEADS, HEAD_DIM), q_norm)
    k = rms_norm_heads(k_flat.reshape(SEQ_LEN, HEADS, HEAD_DIM), k_norm)
    v = v_flat.reshape(SEQ_LEN, HEADS, HEAD_DIM)
    del qkv, q_flat, k_flat, v_flat, hidden, q_norm, k_norm
    q = q.permute(1, 0, 2).unsqueeze(0)
    k = k.permute(1, 0, 2).unsqueeze(0)
    v = v.permute(1, 0, 2).unsqueeze(0)
    attended = torch.empty_like(q)

    torch.cuda.synchronize()
    attention_start = time.perf_counter()
    chunks = math.ceil(SEQ_LEN / QUERY_CHUNK)
    for index, q_start in enumerate(range(0, SEQ_LEN, QUERY_CHUNK), 1):
        q_end = min(q_start + QUERY_CHUNK, SEQ_LEN)
        attended[:, :, q_start:q_end] = F.scaled_dot_product_attention(
            q[:, :, q_start:q_end, :], k, v, dropout_p=0.0, is_causal=False
        )
        if index % 8 == 0 or index == chunks:
            torch.cuda.synchronize()
            log(start, f"SDPA chunk={index}/{chunks} | rows={q_start}:{q_end} | "
                       f"cuda={torch.cuda.memory_allocated()/1024**2:.0f}MB")
    torch.cuda.synchronize()
    attention_elapsed = time.perf_counter() - attention_start
    checksum = float(attended.float().mean().item())
    if not torch.isfinite(attended).all().item() or not math.isfinite(checksum):
        raise FloatingPointError("Non-finite attention output")
    peak = torch.cuda.max_memory_allocated() / 1024**2
    log(start, f"ATTENTION PASS | elapsed={attention_elapsed:.2f}s | checksum={checksum:.6f}")
    print(
        f"RESULT seq={SEQ_LEN} qkv_projection_s={projection_elapsed:.3f} "
        f"qkv_decode_cpu_s={decode_ms/1000:.3f} attention_s={attention_elapsed:.3f} "
        f"peak_cuda_mb={peak:.1f}",
        flush=True,
    )
    print(
        "LIMIT: real block-0 QKV/QK-norm weights; synthetic hidden states; no RoPE, "
        "joint packing validation, output projection, FFN, denoising, VAE, or media.",
        flush=True,
    )
    del q, k, v, attended, raw, reader, tensor_map
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
