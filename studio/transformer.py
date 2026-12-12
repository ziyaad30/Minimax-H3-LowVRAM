"""Standalone streamed MiniMax-H3 FL2VA 50-block transformer.

This is the production counterpart of the real-GGUF block test. It consumes
already assembled joint embeddings and packed positional metadata, streams one
Q4_K transformer block at a time, and returns final hidden states. Final
video/audio output projections are deliberately kept in output_heads.py.
"""
from __future__ import annotations

import gc
import math
import os
import time
from ctypes import (
    Structure, c_size_t, WinDLL, CDLL, POINTER, sizeof, byref,
    WinError, c_int, util as ctypes_util, wintypes,
)
from pathlib import Path
from typing import Callable

from .adaln_cache import AdaLNPlanCache, PLAN_BYTES

try:
    from .kernels.rmsnorm_adaln import rmsnorm_adaln as _fused_rmsnorm_adaln
except ImportError:
    _fused_rmsnorm_adaln = None

import numpy as np
import torch
import torch.nn.functional as F
from gguf import GGUFReader, GGMLQuantizationType
from gguf.quants import Q4_K

from management.settings import (
    TRANSFORMER_ROW_TILE, ATTENTION_QUERY_TILE, TRANSFORMER_CLEANUP_INTERVAL,
    ADALN_CACHE_MAX_MIB, FUSED_RMSNORM_ADALN,
)

HIDDEN = 5376

NUM_BLOCKS = 50
HEADS = 56
HEAD_DIM = 128
INNER = HEADS * HEAD_DIM
FFN = 14336
RANK = 8
DEFAULT_ROW_TILE = TRANSFORMER_ROW_TILE
DEFAULT_QUERY_TILE = ATTENTION_QUERY_TILE
NORM_EPS = 1e-5
_ADALN_PLAN_CACHE = AdaLNPlanCache(ADALN_CACHE_MAX_MIB * 2**20)


class _PROCESS_MEMORY_COUNTERS_EX(Structure):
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


def _process_memory_mb() -> tuple[float, float]:
    """Return current process working-set and private-commit usage in MiB."""
    if os.name != "nt":
        return 0.0, 0.0
    kernel32 = WinDLL("kernel32", use_last_error=True)
    psapi = WinDLL("psapi", use_last_error=True)
    process = kernel32.GetCurrentProcess()
    counters = _PROCESS_MEMORY_COUNTERS_EX()
    counters.cb = sizeof(counters)
    psapi.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE, POINTER(_PROCESS_MEMORY_COUNTERS_EX), wintypes.DWORD
    ]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    if not psapi.GetProcessMemoryInfo(process, byref(counters), counters.cb):
        raise WinError(ctypes_util.get_last_error())
    return counters.WorkingSetSize / 2**20, counters.PrivateUsage / 2**20


def _trim_host_memory() -> str:
    """Release free CRT heap pages and trim cold process pages every few blocks."""
    gc.collect()
    if os.name == "nt":
        try:
            before_ws, before_private = _process_memory_mb()
            kernel32 = WinDLL("kernel32", use_last_error=True)
            psapi = WinDLL("psapi", use_last_error=True)
            process = kernel32.GetCurrentProcess()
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
            after_ws, after_private = _process_memory_mb()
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
                return f"malloc_trim={libc.malloc_trim(0)}"
    except Exception as exc:
        return f"trim-error:{type(exc).__name__}"
    return "trim-unavailable"


def _emit(callback, event: dict) -> None:
    if callback is not None:
        if callback(event) is False:
            raise InterruptedError("Transformer execution cancelled")
    else:
        print(
            f"[transformer] block {event['block']}/{NUM_BLOCKS} "
            f"elapsed={event['elapsed_s']:.1f}s "
            f"cuda={event['cuda_mib']:.0f}MiB",
            flush=True,
        )


def _read_fp16_or_fp32(tensor, shape: tuple[int, ...], name: str) -> torch.Tensor:
    raw = np.asarray(tensor.data)
    if raw.dtype == np.uint8:
        if raw.size % 2:
            raise TypeError(f"{name}: odd byte count for 16-bit tensor")
        values = raw.reshape(-1).view("<f2").astype(np.float32)
    elif raw.dtype == np.uint16:
        values = raw.reshape(-1).view("<f2").astype(np.float32)
    elif raw.dtype in (np.float16, np.float32):
        values = raw.astype(np.float32, copy=False)
    else:
        raise TypeError(f"{name}: unsupported floating storage {raw.dtype}")
    if values.size != math.prod(shape):
        raise ValueError(f"{name}: expected shape {shape}, got {values.size} values")
    return torch.from_numpy(np.array(values.reshape(shape), dtype=np.float32, copy=True)).to("cuda")


def _read_bf16_vector(tensor, size: int, name: str) -> torch.Tensor:
    raw = np.asarray(tensor.data)
    if raw.dtype == np.uint8:
        if raw.size % 2:
            raise TypeError(f"{name}: odd byte count for BF16 tensor")
        bits = raw.reshape(-1).view("<u2").copy()
    elif raw.dtype == np.uint16:
        bits = raw.reshape(-1).astype("<u2", copy=True)
    else:
        raise TypeError(f"{name}: expected BF16 storage, got {raw.dtype}")
    if bits.size != size:
        raise ValueError(f"{name}: expected {size}, got {bits.size}")
    return torch.from_numpy(bits).view(torch.bfloat16).to("cuda", dtype=torch.float32)


def _rms_norm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.float().square().mean(dim=-1, keepdim=True) + NORM_EPS) * weight


def _rms_norm_with_adaln(
    x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor
) -> torch.Tensor:
    if _fused_rmsnorm_adaln is None:
        raise RuntimeError(
            "H3_FUSED_RMSNORM_ADALN is enabled, but Triton is unavailable."
        )
    return _fused_rmsnorm_adaln(x.contiguous(), weight.contiguous(), scale.contiguous(), shift.contiguous())


def _make_rope(position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    pos = position_ids.to(device="cuda", dtype=torch.float32)
    steps = torch.arange(16, dtype=torch.float32, device="cuda")
    inv_freq = 1.0 / (10000.0 ** (steps / 16.0))
    per_axis = pos.unsqueeze(-1) * inv_freq.view(1, 1, -1)
    t_freq, h_freq, w_freq = per_axis.unbind(dim=1)
    half = torch.cat((t_freq, h_freq, w_freq), dim=-1)
    frequencies = torch.cat((half, half), dim=-1)
    return torch.cos(frequencies), torch.sin(frequencies)


def _apply_partial_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    rotary_dim = cos.shape[-1]
    rotated, passed = x[..., :rotary_dim], x[..., rotary_dim:]
    cos = cos.to(dtype=x.dtype).unsqueeze(1)
    sin = sin.to(dtype=x.dtype).unsqueeze(1)
    first, second = rotated.chunk(2, dim=-1)
    rotate_half = torch.cat((-second, first), dim=-1)
    return torch.cat((rotated * cos + rotate_half * sin, passed), dim=-1)


@torch.inference_mode()
def _decode_q4k_cuda(raw_blocks: np.ndarray, row_count: int, input_width: int) -> torch.Tensor:
    """Decode a streamed Q4_K row tile on CUDA; never expand weights on the CPU."""
    if input_width % 256:
        raise ValueError(f"Q4_K input width is not block-aligned: {input_width}")
    block_count = row_count * (input_width // 256)
    raw_array = np.asarray(raw_blocks, dtype=np.uint8).reshape(-1)
    expected = block_count * 144
    if raw_array.size != expected:
        raise ValueError(f"Q4_K tile byte count mismatch: {raw_array.size} != {expected}")

    # GGUFReader exposes a read-only mmap view. Copy only the compact 144-byte
    # quantized blocks to CUDA; dequantization and expanded FP32 storage stay there.
    packed = torch.from_numpy(raw_array.copy()).to(device="cuda")
    blocks = packed.view(block_count, 144)
    factors = blocks[:, :4].contiguous().view(torch.float16).to(torch.float32)
    d, dmin = factors[:, 0:1], factors[:, 1:2]
    scales = blocks[:, 4:16].to(torch.int32)
    quants = blocks[:, 16:144].to(torch.int32)

    parts = []
    for group in range(4):
        q = quants[:, group * 32:(group + 1) * 32]
        for half in range(2):
            index = group * 2 + half
            if index < 4:
                scale = scales[:, index] & 63
                minimum = scales[:, index + 4] & 63
            else:
                scale = (scales[:, index + 4] & 15) | ((scales[:, index - 4] >> 6) << 4)
                minimum = (scales[:, index + 4] >> 4) | ((scales[:, index] >> 6) << 4)
            q_values = (q & 15) if half == 0 else (q >> 4)
            parts.append(
                (d * scale[:, None].to(torch.float32)) * q_values.to(torch.float32)
                - (dmin * minimum[:, None].to(torch.float32))
            )
    return torch.cat(parts, dim=1).reshape(row_count, input_width)


def _project_q4k(
    x: torch.Tensor,
    tensor,
    out_features: int,
    in_features: int,
    name: str,
    row_tile: int,
) -> torch.Tensor:
    if x.ndim != 2 or x.shape[1] != in_features or in_features % 256:
        raise ValueError(f"{name}: invalid activation shape {tuple(x.shape)}")
    if tensor.tensor_type != GGMLQuantizationType.Q4_K:
        raise TypeError(f"{name}: expected Q4_K, got {tensor.tensor_type}")
    raw = np.asarray(tensor.data).reshape(-1, 144)
    blocks_per_row = in_features // 256
    expected = (out_features * blocks_per_row, 144)
    if raw.shape != expected:
        raise ValueError(f"{name}: expected Q4_K payload {expected}, got {raw.shape}")

    output = torch.empty((x.shape[0], out_features), device="cuda", dtype=torch.float32)
    activation = x.float()
    for row0 in range(0, out_features, row_tile):
        row1 = min(row0 + row_tile, out_features)
        b0, b1 = row0 * blocks_per_row, row1 * blocks_per_row
        weight = _decode_q4k_cuda(raw[b0:b1], row1 - row0, in_features)
        projected = F.linear(activation, weight)
        output[:, row0:row1].copy_(projected)
        del projected
        del weight
    if not bool(torch.isfinite(output).all()):
        raise FloatingPointError(f"{name} produced NaN/Inf")
    return output

def _interpolate_table(table: torch.Tensor, timestep: float) -> torch.Tensor:
    coordinate = float(timestep) * (table.shape[0] - 1)
    if not math.isfinite(coordinate) or not 0.0 <= coordinate <= table.shape[0] - 1:
        raise ValueError(f"timestep must be in [0,1], got {timestep}")
    lower = min(int(math.floor(coordinate)), table.shape[0] - 2)
    return torch.lerp(table[lower], table[lower + 1], coordinate - lower)


def _block_modulations(
    tensors: dict,
    table: torch.Tensor,
    token_tags: torch.Tensor,
    block_index: int,
    timestep_video: float,
    timestep_audio: float,
    cache_key: tuple,
) -> tuple[torch.Tensor, ...]:
    cache_enabled = _ADALN_PLAN_CACHE.max_bytes >= PLAN_BYTES
    cached = _ADALN_PLAN_CACHE.get(cache_key, block_index) if cache_enabled else None
    if cached is not None:
        video_mod, text_mod, audio_mod = cached.unbind(dim=0)
        del cached
    else:
        prefix = f"blocks.{block_index}.adaln_proj.linear"
        weight = _read_fp16_or_fp32(
            tensors[prefix + ".weight"], (18 * HIDDEN, RANK), prefix + ".weight"
        )
        bias = _read_fp16_or_fp32(
            tensors[prefix + ".bias"], (18 * HIDDEN,), prefix + ".bias"
        )
        curve_v = _interpolate_table(table, timestep_video)
        curve_a = _interpolate_table(table, timestep_audio)
        mod_v = F.linear(curve_v.unsqueeze(0), weight, bias).reshape(3, 6, HIDDEN)
        mod_a = F.linear(curve_a.unsqueeze(0), weight, bias).reshape(3, 6, HIDDEN)
        video_mod, text_mod, audio_mod = mod_v[0], mod_v[1], mod_a[2]
        if cache_enabled:
            _ADALN_PLAN_CACHE.put(
                cache_key, block_index, video_mod, text_mod, audio_mod
            )
        del weight, bias, curve_v, curve_a, mod_v, mod_a

    tags = token_tags.to("cuda")
    selected = torch.empty(
        (tags.numel(), 6, HIDDEN), device="cuda", dtype=torch.float32
    )
    video_rows, text_rows, audio_rows = tags == 0, tags == 1, tags == 2
    for parameter_index in range(6):
        selected[video_rows, parameter_index] = video_mod[parameter_index]
        selected[text_rows, parameter_index] = text_mod[parameter_index]
        selected[audio_rows, parameter_index] = audio_mod[parameter_index]
    result = selected.unbind(dim=1)
    del video_mod, text_mod, audio_mod, tags, selected
    return result


def _chunked_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    query_tile: int,
) -> torch.Tensor:
    # Inputs are [sequence, heads, head_dim].
    q, k, v = (value.permute(1, 0, 2).unsqueeze(0) for value in (q, k, v))
    attended = torch.empty_like(q)
    sequence = q.shape[2]
    for chunk_index, q0 in enumerate(range(0, sequence, query_tile), 1):
        q1 = min(q0 + query_tile, sequence)
        attended[:, :, q0:q1] = F.scaled_dot_product_attention(
            q[:, :, q0:q1], k, v, dropout_p=0.0, is_causal=False,
            scale=HEAD_DIM ** -0.5,
        )
        if chunk_index % 8 == 0:
            torch.cuda.synchronize()
    torch.cuda.synchronize()
    return attended.squeeze(0).transpose(0, 1).reshape(sequence, INNER)


class H3Transformer:
    """Persistent GGUF-backed 50-block transformer with bounded CUDA residency."""

    def __init__(
        self,
        gguf_path: str | Path,
        *,
        row_tile: int = DEFAULT_ROW_TILE,
        query_tile: int = DEFAULT_QUERY_TILE,
        cleanup_interval: int = TRANSFORMER_CLEANUP_INTERVAL,
    ) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("H3Transformer requires CUDA")
        self.path = Path(gguf_path)
        self._adaln_cache_start = _ADALN_PLAN_CACHE.stats()
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        self.row_tile = int(row_tile)
        self.query_tile = int(query_tile)
        self.cleanup_interval = int(cleanup_interval)
        if self.row_tile < 1 or self.query_tile < 1 or self.cleanup_interval < 0:
            raise ValueError("Tile sizes must be positive and cleanup_interval non-negative")

        self._reader = GGUFReader(str(self.path), mode="r")
        self.tensors = {tensor.name: tensor for tensor in self._reader.tensors}
        self._validate_checkpoint()
        self.adaln_table = _read_fp16_or_fp32(
            self.tensors["adaln_t_table"], (1025, RANK), "adaln_t_table"
        )

    def _validate_checkpoint(self) -> None:
        required = ("adaln_t_table",)
        for name in required:
            if name not in self.tensors:
                raise KeyError(f"Missing GGUF tensor: {name}")
        for block in range(NUM_BLOCKS):
            for suffix in (
                "attn.qkv_proj.weight", "attn.out_proj.weight",
                "mlp.fc1.weight", "mlp.fc2.weight",
            ):
                name = f"blocks.{block}.{suffix}"
                tensor = self.tensors.get(name)
                if tensor is None or tensor.tensor_type != GGMLQuantizationType.Q4_K:
                    raise TypeError(f"Missing/non-Q4_K transformer projection: {name}")
            for suffix in (
                "norm1.weight", "norm2.weight", "attn.q_norm.weight",
                "attn.k_norm.weight", "adaln_proj.linear.weight",
                "adaln_proj.linear.bias",
            ):
                name = f"blocks.{block}.{suffix}"
                if name not in self.tensors:
                    raise KeyError(f"Missing transformer tensor: {name}")

    @torch.inference_mode()
    def forward(
        self,
        hidden: torch.Tensor,
        packed: dict,
        *,
        sigma_video: float,
        sigma_audio: float,
        progress_callback: Callable[[dict], object] | None = None,
    ) -> torch.Tensor:
        if hidden.ndim == 3:
            if hidden.shape[0] != 1:
                raise ValueError("Only batch size 1 is supported")
            hidden = hidden[0]
        if hidden.ndim != 2 or hidden.shape[1] != HIDDEN:
            raise ValueError(f"Expected hidden [sequence,{HIDDEN}], got {tuple(hidden.shape)}")
        if hidden.shape[0] != int(packed["seq_len"]):
            raise ValueError("Hidden sequence length does not match packed metadata")
        if not 0.0 <= float(sigma_video) <= 1.0 or not 0.0 <= float(sigma_audio) <= 1.0:
            raise ValueError("Video/audio sigma must be in [0,1]")

        x = hidden.to(device="cuda", dtype=torch.float32).contiguous()
        position_ids = packed["position_ids"][0]
        rope_cos, rope_sin = _make_rope(position_ids)
        timestep_video = 1.0 - float(sigma_video)
        timestep_audio = 1.0 - float(sigma_audio)
        stat = self.path.stat()
        adaln_cache_key = (
            str(self.path.resolve()), stat.st_size, stat.st_mtime_ns,
            timestep_video.hex(), timestep_audio.hex(),
            bool(torch.backends.cuda.matmul.allow_tf32),
            torch.get_float32_matmul_precision(),
        )
        token_tags = packed["token_tags"]
        total_start = time.perf_counter()

        for block_index in range(NUM_BLOCKS):
            block_start = time.perf_counter()
            prefix = f"blocks.{block_index}."
            raw = {
                suffix: self.tensors[prefix + suffix]
                for suffix in (
                    "attn.qkv_proj.weight", "attn.out_proj.weight",
                    "mlp.fc1.weight", "mlp.fc2.weight",
                )
            }
            norm1 = _read_bf16_vector(self.tensors[prefix + "norm1.weight"], HIDDEN, "norm1")
            norm2 = _read_bf16_vector(self.tensors[prefix + "norm2.weight"], HIDDEN, "norm2")
            q_norm = _read_bf16_vector(self.tensors[prefix + "attn.q_norm.weight"], HEAD_DIM, "q_norm")
            k_norm = _read_bf16_vector(self.tensors[prefix + "attn.k_norm.weight"], HEAD_DIM, "k_norm")
            shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = _block_modulations(
                self.tensors, self.adaln_table, token_tags, block_index,
                timestep_video, timestep_audio, adaln_cache_key,
            )

            if FUSED_RMSNORM_ADALN:
                attn_input = _rms_norm_with_adaln(x, norm1, scale_a, shift_a)
            else:
                normalized = _rms_norm(x, norm1)
                attn_input = normalized * (1.0 + scale_a) + shift_a
                del normalized
            qkv = _project_q4k(
                attn_input, raw["attn.qkv_proj.weight"], 3 * INNER, HIDDEN,
                "QKV", self.row_tile,
            )
            del attn_input
            q_raw, k_raw, v_raw = qkv.chunk(3, dim=-1)
            q = _rms_norm(q_raw.reshape(-1, HEADS, HEAD_DIM), q_norm)
            k = _rms_norm(k_raw.reshape(-1, HEADS, HEAD_DIM), k_norm)
            v = v_raw.reshape(-1, HEADS, HEAD_DIM).float()
            del qkv, q_raw, k_raw, v_raw
            q = _apply_partial_rope(q, rope_cos, rope_sin)
            k = _apply_partial_rope(k, rope_cos, rope_sin)
            attended = _chunked_attention(q, k, v, self.query_tile)
            del q, k, v
            attn_out = _project_q4k(
                attended, raw["attn.out_proj.weight"], HIDDEN, INNER,
                "attention output", self.row_tile,
            )
            del attended
            x = x + gate_a * attn_out
            del attn_out

            if FUSED_RMSNORM_ADALN:
                mlp_input = _rms_norm_with_adaln(x, norm2, scale_m, shift_m)
            else:
                normalized = _rms_norm(x, norm2)
                mlp_input = normalized * (1.0 + scale_m) + shift_m
                del normalized
            fc1 = _project_q4k(
                mlp_input, raw["mlp.fc1.weight"], 2 * FFN, HIDDEN,
                "MLP-FC1", self.row_tile,
            )
            del mlp_input
            gate, value = fc1.chunk(2, dim=-1)
            mlp_hidden = F.silu(gate.float()) * value.float()
            del fc1, gate, value
            ff_out = _project_q4k(
                mlp_hidden, raw["mlp.fc2.weight"], HIDDEN, FFN,
                "MLP-FC2", self.row_tile,
            )
            del mlp_hidden
            x = x + gate_m * ff_out
            del ff_out, raw, norm1, norm2, q_norm, k_norm
            del shift_a, scale_a, gate_a, shift_m, scale_m, gate_m

            if not bool(torch.isfinite(x).all()):
                raise FloatingPointError(f"Transformer block {block_index + 1} produced NaN/Inf")
            if self.cleanup_interval and (block_index + 1) % self.cleanup_interval == 0:
                gc.collect()
                torch.cuda.empty_cache()
                trim_report = _trim_host_memory()
                _emit(progress_callback, {
                    "stage": "memory_trim",
                    "block": block_index + 1,
                    "blocks": NUM_BLOCKS,
                    "report": trim_report,
                    "cuda_mib": torch.cuda.memory_allocated() / 2**20,
                })

            torch.cuda.synchronize()
            _emit(progress_callback, {
                "stage": "transformer_block",
                "block": block_index + 1,
                "blocks": NUM_BLOCKS,
                "elapsed_s": __import__("time").perf_counter() - block_start,
                "total_elapsed_s": __import__("time").perf_counter() - total_start,
                "cuda_mib": torch.cuda.memory_allocated() / 2**20,
                "peak_cuda_mib": torch.cuda.max_memory_allocated() / 2**20,
            })

        del rope_cos, rope_sin, position_ids, token_tags
        return x

    def close(self) -> None:
        cache_start = getattr(self, "_adaln_cache_start", None)
        if cache_start is not None:
            cache_now = _ADALN_PLAN_CACHE.stats()
            print(
                "[transformer] AdaLN cache "
                f"hits={cache_now['hits'] - cache_start['hits']} "
                f"misses={cache_now['misses'] - cache_start['misses']} "
                f"plans={cache_now['plans']} "
                f"host={cache_now['resident_mib']:.0f}MiB",
                flush=True,
            )
            self._adaln_cache_start = None
        self.adaln_table = None
        self.tensors.clear()
        self._reader = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def __enter__(self) -> "H3Transformer":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()


__all__ = ["H3Transformer", "NUM_BLOCKS", "HEADS", "HEAD_DIM", "INNER", "FFN"]
