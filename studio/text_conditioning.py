"""Standalone FL2VA text conditioning: condition_proj + two token refiners.

Consumes CPU FP32 [1, tokens, 5120] from studio.text_encoder.encode_prompt.
GGUF tensor payloads remain memory-mapped; Q4_K matrices are dequantized one
output-row tile at a time and immediately projected. No intermediate files.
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

HIDDEN = 5376
TEXT_WIDTH = 5120
HEADS = 56
HEAD_DIM = 128
INNER = HEADS * HEAD_DIM
FFN = 14336
Q4_BLOCK_BYTES = 144
Q4_BLOCK_VALUES = 256
ROW_TILE = 256
QUERY_TILE = 128
EPS = 1e-5


def _log(start: float, message: str) -> None:
    print(f"[{time.perf_counter()-start:6.1f}s] {message}", flush=True)


def _bf16_vector(tensor, size: int, name: str, device: torch.device) -> torch.Tensor:
    raw = np.asarray(tensor.data)
    if raw.dtype == np.uint8:
        bits = raw.reshape(-1).view("<u2").copy()
    elif raw.dtype == np.uint16:
        bits = raw.reshape(-1).astype("<u2", copy=True)
    else:
        raise TypeError(f"{name}: expected BF16 storage, got {raw.dtype}")
    if bits.size != size:
        raise ValueError(f"{name}: expected {size} elements, got {bits.size}")
    return torch.from_numpy(bits).view(torch.bfloat16).to(device=device, dtype=torch.float32)


def _bf16_matrix(tensor, rows: int, cols: int, name: str, device: torch.device) -> torch.Tensor:
    raw = np.asarray(tensor.data)
    if raw.dtype == np.uint8:
        bits = raw.reshape(-1).view("<u2").copy()
    elif raw.dtype == np.uint16:
        bits = raw.reshape(-1).astype("<u2", copy=True)
    else:
        raise TypeError(f"{name}: expected BF16 storage, got {raw.dtype}")
    if bits.size != rows * cols:
        raise ValueError(f"{name}: expected {rows*cols} elements, got {bits.size}")
    return torch.from_numpy(bits).view(torch.bfloat16).reshape(rows, cols).to(device=device, dtype=torch.float32)


def _rms_norm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.float().square().mean(dim=-1, keepdim=True) + EPS) * weight


def _checkpoint_swiglu(x: torch.Tensor) -> torch.Tensor:
    """MiniMax-H3 GGUF FC1 order is [gate, value], unlike Diffusers."""
    if x.shape[-1] % 2:
        raise ValueError("SwiGLU input width must be divisible by two")
    gate, value = x.chunk(2, dim=-1)
    return F.silu(gate.float()) * value.float()


def _q4_payload(tensor, out_features: int, in_features: int, name: str) -> np.ndarray:
    if tensor.tensor_type != GGMLQuantizationType.Q4_K:
        raise TypeError(f"{name}: expected Q4_K, got {tensor.tensor_type}")
    if in_features % Q4_BLOCK_VALUES:
        raise ValueError(f"{name}: input width is not Q4_K block aligned")
    raw = np.asarray(tensor.data).reshape(-1, Q4_BLOCK_BYTES)
    expected = (out_features * (in_features // Q4_BLOCK_VALUES), Q4_BLOCK_BYTES)
    if raw.shape != expected:
        raise ValueError(f"{name}: expected packed shape {expected}, got {raw.shape}")
    return raw


def _q4_linear(x: torch.Tensor, raw: np.ndarray, out_features: int,
               in_features: int, name: str, start: float) -> torch.Tensor:
    """Q4_K [out,in] linear; bounded host decode and bounded CUDA weight tile."""
    if x.ndim != 2 or x.shape[1] != in_features:
        raise ValueError(f"{name}: activation shape mismatch {tuple(x.shape)}")
    blocks_per_row = in_features // Q4_BLOCK_VALUES
    output = torch.empty((x.shape[0], out_features), device=x.device, dtype=torch.float16)
    tiles = math.ceil(out_features / ROW_TILE)
    for tile, row0 in enumerate(range(0, out_features, ROW_TILE), 1):
        row1 = min(row0 + ROW_TILE, out_features)
        b0, b1 = row0 * blocks_per_row, row1 * blocks_per_row
        decoded = Q4_K.dequantize_blocks(raw[b0:b1])
        matrix = np.asarray(decoded, dtype=np.float32).reshape(row1-row0, in_features)
        weight = torch.from_numpy(matrix.copy()).to(device=x.device, dtype=torch.float32)
        result = F.linear(x.float(), weight)
        output[:, row0:row1].copy_(result.to(torch.float16))
        del decoded, matrix, weight, result
        if tile == tiles:
            torch.cuda.synchronize(x.device)
            _log(start, f"{name}: output tile {tile}/{tiles} | CUDA={torch.cuda.memory_allocated(x.device)/2**20:.0f} MiB")
    return output


def _attention(qkv: torch.Tensor, q_norm: torch.Tensor, k_norm: torch.Tensor,
               tokens: int, start: float) -> torch.Tensor:
    # MiniMax/HF fused QKV is contiguous [all-Q | all-K | all-V].
    q_raw, k_raw, v_raw = qkv.chunk(3, dim=-1)
    q = _rms_norm(q_raw.reshape(tokens, HEADS, HEAD_DIM).float(), q_norm).to(torch.float16)
    k = _rms_norm(k_raw.reshape(tokens, HEADS, HEAD_DIM).float(), k_norm).to(torch.float16)
    v = v_raw.reshape(tokens, HEADS, HEAD_DIM).to(torch.float16)
    q, k, v = (t.transpose(0, 1).unsqueeze(0) for t in (q, k, v))
    out = torch.empty_like(q)
    for q0 in range(0, tokens, QUERY_TILE):
        q1 = min(q0 + QUERY_TILE, tokens)
        out[:, :, q0:q1] = F.scaled_dot_product_attention(
            q[:, :, q0:q1], k, v, dropout_p=0.0, is_causal=False,
            scale=HEAD_DIM ** -0.5,
        )
    return out.squeeze(0).transpose(0, 1).reshape(tokens, INNER)


@torch.inference_mode()
def refine_text_embeddings(
    text_states: torch.Tensor,
    gguf_path: str | Path,
    *,
    device: str | torch.device = "cuda",
    progress: bool = True,
) -> torch.Tensor:
    """Apply FL2VA condition_proj, two token-refiner blocks and final RMSNorm.

    Input: CPU FP32 [1, tokens, 5120] from studio.text_encoder.
    Output: CPU FP32 [1, tokens, 5376], ready for the FL2VA DiT text sequence.
    """
    start = time.perf_counter()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the current Q4_K projection path")
    if text_states.ndim != 3 or text_states.shape[0] != 1 or text_states.shape[-1] != TEXT_WIDTH:
        raise ValueError(f"Expected [1, tokens, {TEXT_WIDTH}], got {tuple(text_states.shape)}")
    if text_states.shape[1] < 1 or text_states.shape[1] > 512:
        raise ValueError(f"Token count must be 1–512, got {text_states.shape[1]}")
    if not torch.isfinite(text_states).all().item():
        raise FloatingPointError("Input text conditioning contains NaN or Inf")

    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("The current Q4_K streaming implementation requires a CUDA device")
    gguf_path = Path(gguf_path)
    if not gguf_path.is_file():
        raise FileNotFoundError(gguf_path)
    _log(start, f"Opening FL2VA GGUF conditioning tensors | tokens={text_states.shape[1]} | device={device}")
    reader = GGUFReader(str(gguf_path), mode="r")
    tensors = {t.name: t for t in reader.tensors}
    needed = ["condition_proj.weight", "condition_proj.bias", "token_refiner.final_norm.weight"]
    for i in range(2):
        prefix = f"token_refiner.blocks.{i}."
        needed.extend(prefix + suffix for suffix in (
            "norm1.weight", "norm2.weight", "attn.q_norm.weight", "attn.k_norm.weight",
            "attn.qkv_proj.weight", "attn.out_proj.weight", "mlp.fc1.weight", "mlp.fc2.weight",
        ))
    missing = [name for name in needed if name not in tensors]
    if missing:
        raise KeyError(f"GGUF is missing conditioning tensors: {missing}")

    tokens = text_states.shape[1]
    x = text_states[0].to(device=device, dtype=torch.float32, non_blocking=False)
    del text_states
    # GGUF BF16 matrix dimensions are reversed from logical [out,in].
    cond_weight = _bf16_matrix(tensors["condition_proj.weight"], HIDDEN, TEXT_WIDTH,
                               "condition_proj.weight", device)
    cond_bias = _bf16_vector(tensors["condition_proj.bias"], HIDDEN, "condition_proj.bias", device)
    x = F.linear(x.float(), cond_weight, cond_bias)
    del cond_weight, cond_bias
    _log(start, f"condition_proj complete | shape={tuple(x.shape)}")

    for block in range(2):
        prefix = f"token_refiner.blocks.{block}."
        _log(start, f"Token refiner {block+1}/2: loading norms and Q4_K projections")
        norm1 = _bf16_vector(tensors[prefix+"norm1.weight"], HIDDEN, prefix+"norm1.weight", device)
        norm2 = _bf16_vector(tensors[prefix+"norm2.weight"], HIDDEN, prefix+"norm2.weight", device)
        q_norm = _bf16_vector(tensors[prefix+"attn.q_norm.weight"], HEAD_DIM, prefix+"attn.q_norm.weight", device)
        k_norm = _bf16_vector(tensors[prefix+"attn.k_norm.weight"], HEAD_DIM, prefix+"attn.k_norm.weight", device)

        qkv_raw = _q4_payload(tensors[prefix+"attn.qkv_proj.weight"], 3*INNER, HIDDEN, prefix+"attn.qkv_proj.weight")
        out_raw = _q4_payload(tensors[prefix+"attn.out_proj.weight"], HIDDEN, INNER, prefix+"attn.out_proj.weight")
        fc1_raw = _q4_payload(tensors[prefix+"mlp.fc1.weight"], 2*FFN, HIDDEN, prefix+"mlp.fc1.weight")
        fc2_raw = _q4_payload(tensors[prefix+"mlp.fc2.weight"], HIDDEN, FFN, prefix+"mlp.fc2.weight")

        residual = x
        normalized = _rms_norm(x, norm1)
        qkv = _q4_linear(normalized, qkv_raw, 3*INNER, HIDDEN, f"refiner{block}.qkv", start)
        attended = _attention(qkv, q_norm, k_norm, tokens, start)
        attn_out = _q4_linear(attended, out_raw, HIDDEN, INNER, f"refiner{block}.out", start)
        x = residual + attn_out.float()
        del residual, normalized, qkv, attended, attn_out

        residual = x
        normalized = _rms_norm(x, norm2)
        fc1 = _q4_linear(normalized, fc1_raw, 2*FFN, HIDDEN, f"refiner{block}.fc1", start)
        mlp_hidden = _checkpoint_swiglu(fc1).to(torch.float16)
        ff_out = _q4_linear(mlp_hidden, fc2_raw, HIDDEN, FFN, f"refiner{block}.fc2", start)
        x = residual + ff_out.float()
        del residual, normalized, fc1, mlp_hidden, ff_out
        del norm1, norm2, q_norm, k_norm, qkv_raw, out_raw, fc1_raw, fc2_raw
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        _log(start, f"Token refiner {block+1}/2 complete | activation_rms={x.square().mean().sqrt().item():.5g}")

    final_norm = _bf16_vector(tensors["token_refiner.final_norm.weight"], HIDDEN,
                              "token_refiner.final_norm.weight", device)
    x = _rms_norm(x, final_norm)
    if not torch.isfinite(x).all().item():
        raise FloatingPointError("Refined text embeddings contain NaN or Inf")
    result = x.unsqueeze(0).to(device="cpu", dtype=torch.float32).contiguous()
    _log(start, f"TEXT CONDITIONING PASS | output={tuple(result.shape)} | elapsed={time.perf_counter()-start:.1f}s")
    del x, final_norm, tensors, reader
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


__all__ = ["refine_text_embeddings"]
