#!/usr/bin/env python3
"""Real block-0 projection/attention/FFN workload test at 512x288.

Temporary engineering test only. Loads real block-0 Q4_K projection matrices
and BF16 norm vectors. Hidden states and positional inputs are synthetic.
This is not a complete faithful MiniMax-H3 DiT block: AdaLN modulation,
multimodal RoPE and exact FL2VA packed positions are not applied.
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
TEXT_TOKENS = 256  # illustrative until actual text conditioning is measured
VIDEO_T = ((FRAMES - 5) // 17) * 5 + 2
AUDIO_T = round(FRAMES / FPS * 40)
SEQ = VIDEO_T * (HEIGHT // 32) * (WIDTH // 32) + AUDIO_T * 2 + TEXT_TOKENS
HIDDEN, HEADS, HEAD_DIM, FFN = 5376, 56, 128, 14336
ATTN = HEADS * HEAD_DIM
ROW_CHUNK, QUERY_CHUNK = 512, 128
SEED = 20261212

PROJECTIONS = {
    "attn.qkv_proj.weight": (3 * ATTN, HIDDEN),
    "attn.out_proj.weight": (HIDDEN, ATTN),
    "mlp.fc1.weight": (2 * FFN, HIDDEN),
    "mlp.fc2.weight": (HIDDEN, FFN),
}


def log(start: float, message: str) -> None:
    print(f"[{time.perf_counter() - start:7.1f}s] {message}", flush=True)


def load_bf16(tensor, size: int, name: str) -> torch.Tensor:
    raw = np.asarray(tensor.data)
    if raw.dtype == np.uint8:
        bits = raw.reshape(-1).view("<u2").copy()
    elif raw.dtype == np.uint16:
        bits = raw.reshape(-1).astype("<u2", copy=True)
    else:
        raise TypeError(f"{name}: unsupported BF16 storage {raw.dtype}")
    if bits.size != size:
        raise ValueError(f"{name}: expected {size} values, got {bits.size}")
    return torch.from_numpy(bits).view(torch.bfloat16).to("cuda", dtype=torch.float32)


def rms_norm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1e-5) * weight


def project_stream(x: torch.Tensor, raw: np.ndarray, out_features: int,
                   in_features: int, name: str, start: float,
                   verbose: bool = True) -> torch.Tensor:
    blocks_per_row = in_features // 256
    if in_features % 256 or raw.shape != (out_features * blocks_per_row, 144):
        raise ValueError(f"{name}: invalid Q4_K matrix payload {raw.shape}")
    output = torch.empty((SEQ, out_features), device="cuda", dtype=torch.float16)
    total_tiles = math.ceil(out_features / ROW_CHUNK)
    decode_s = 0.0
    for tile_id, row_start in enumerate(range(0, out_features, ROW_CHUNK), 1):
        row_end = min(row_start + ROW_CHUNK, out_features)
        b0, b1 = row_start * blocks_per_row, row_end * blocks_per_row
        t0 = time.perf_counter()
        decoded = Q4_K.dequantize_blocks(raw[b0:b1])
        matrix = np.asarray(decoded, dtype=np.float32).reshape(row_end-row_start, in_features)
        weight = torch.from_numpy(matrix.copy()).to("cuda")
        decode_s += time.perf_counter() - t0
        result = F.linear(x.float(), weight)
        output[:, row_start:row_end].copy_(result.to(torch.float16))
        del decoded, matrix, weight, result
        if verbose and (tile_id == total_tiles or tile_id % 16 == 0):
            torch.cuda.synchronize()
            log(start, f"{name} tile={tile_id}/{total_tiles} | cuda={torch.cuda.memory_allocated()/1024**2:.0f}MB")
    if verbose:
        log(start, f"{name} complete | CPU_decode={decode_s:.2f}s")
    return output


def main() -> None:
    start = time.perf_counter()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    log(start, f"GPU={torch.cuda.get_device_name(0)} | target=512x288 | frames={FRAMES} | seq={SEQ}")
    log(start, "Opening GGUF and validating block-0 projection/norm tensors...")
    reader = GGUFReader(MODEL_PATH)
    tensors = {t.name: t for t in reader.tensors}
    raw_weights = {}
    for suffix, (out_dim, in_dim) in PROJECTIONS.items():
        name = f"blocks.0.{suffix}"
        tensor = tensors.get(name)
        if tensor is None or tensor.tensor_type != GGMLQuantizationType.Q4_K:
            raise TypeError(f"Missing/non-Q4_K tensor: {name}")
        raw = np.asarray(tensor.data).reshape(-1, 144)
        expected = out_dim * (in_dim // 256)
        if in_dim % 256 or raw.shape != (expected, 144):
            raise ValueError(f"{name}: unexpected payload {raw.shape}")
        raw_weights[suffix] = raw

    norm1 = load_bf16(tensors["blocks.0.norm1.weight"], HIDDEN, "norm1")
    norm2 = load_bf16(tensors["blocks.0.norm2.weight"], HIDDEN, "norm2")
    q_norm = load_bf16(tensors["blocks.0.attn.q_norm.weight"], HEAD_DIM, "q_norm")
    k_norm = load_bf16(tensors["blocks.0.attn.k_norm.weight"], HEAD_DIM, "k_norm")
    hidden = torch.randn((SEQ, HIDDEN), device="cuda", dtype=torch.float32) * 0.02
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    log(start, f"Starting block-0 synthetic-hidden-state pass | {SEQ} rows")

    # Attention sublayer: real QKV, real Q/K norms, SDPA, real output projection.
    normalized = rms_norm(hidden, norm1)
    qkv = project_stream(normalized, raw_weights["attn.qkv_proj.weight"],
                         3 * ATTN, HIDDEN, "QKV", start)
    del normalized
    q, k, v = qkv.split(ATTN, dim=-1)
    q = rms_norm(q.reshape(SEQ, HEADS, HEAD_DIM).float(), q_norm).half()
    k = rms_norm(k.reshape(SEQ, HEADS, HEAD_DIM).float(), k_norm).half()
    v = v.reshape(SEQ, HEADS, HEAD_DIM)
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
            log(start, f"SDPA chunk={i}/{chunks} | cuda={torch.cuda.memory_allocated()/1024**2:.0f}MB")
    attended = attended.squeeze(0).transpose(0, 1).reshape(SEQ, ATTN)
    del q, k, v
    attn_out = project_stream(attended, raw_weights["attn.out_proj.weight"],
                              HIDDEN, ATTN, "attention-output", start)
    del attended
    hidden = hidden + attn_out.float()
    del attn_out
    log(start, "Attention sublayer PASS | residual state finite")

    # FFN sublayer: real norm and both real Q4_K projections.
    normalized = rms_norm(hidden, norm2)
    fc1 = project_stream(normalized, raw_weights["mlp.fc1.weight"],
                         2 * FFN, HIDDEN, "MLP-FC1", start)
    del normalized
    gate, up = fc1.chunk(2, dim=-1)
    ff_hidden = (F.silu(gate.float()) * up.float()).half()
    del fc1, gate, up
    ff_out = project_stream(ff_hidden, raw_weights["mlp.fc2.weight"],
                            HIDDEN, FFN, "MLP-FC2", start)
    del ff_hidden
    hidden = hidden + ff_out.float()
    del ff_out
    torch.cuda.synchronize()

    finite = bool(torch.isfinite(hidden).all().item())
    checksum = float(hidden.double().mean().item())
    peak = torch.cuda.max_memory_allocated() / 1024**2
    if not finite or not math.isfinite(checksum):
        raise FloatingPointError("Block-0 synthetic pass produced non-finite values")
    log(start, f"BLOCK-0 COMPONENT PASS | checksum={checksum:.8f} | peak_cuda={peak:.1f}MB")
    print(
        f"RESULT seq={SEQ} attention_and_output_projection=PASS "
        f"ffn=PASS peak_cuda_mb={peak:.1f} elapsed_s={time.perf_counter()-start:.3f}",
        flush=True,
    )
    print(
        "LIMIT: synthetic hidden states; no AdaLN modulation, multimodal RoPE, "
        "exact FL2VA packing, timestep conditioning, denoising, VAE or media.",
        flush=True,
    )
    del hidden, raw_weights, tensors, reader
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
