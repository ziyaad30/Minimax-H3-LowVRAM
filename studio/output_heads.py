"""Streamed MiniMax-H3 final video/audio output heads.

Loads only the small final AdaLN tensors in RAM. Large output projections are
dequantized a few output rows at a time and never resident on CUDA.
"""
from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn.functional as F
from gguf import GGUFReader, GGMLQuantizationType
from gguf.quants import Q4_K

HIDDEN = 5376
VIDEO_WIDTH = 96
AUDIO_WIDTH = 32
RANK = 8


def _raw_float(tensor, name: str) -> np.ndarray:
    raw = np.asarray(tensor.data)
    if tensor.tensor_type == GGMLQuantizationType.BF16:
        if raw.dtype == np.uint8:
            if raw.size % 2:
                raise TypeError(f"{name}: odd byte count for BF16 tensor")
            bits = raw.reshape(-1).view("<u2")
        elif raw.dtype == np.uint16:
            bits = raw.reshape(-1)
        else:
            raise TypeError(f"{name}: unsupported BF16 storage {raw.dtype}")
        packed = np.array(bits, dtype=np.uint16, copy=True)
        return torch.from_numpy(packed).view(torch.bfloat16).float().numpy()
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
    return values

def _read_vector(tensors, name: str, size: int) -> torch.Tensor:
    if name not in tensors:
        raise KeyError(f"Missing GGUF tensor: {name}")
    values = _raw_float(tensors[name], name)
    if values.size != size:
        raise ValueError(f"{name}: expected {size} values, got {values.size}")
    return torch.from_numpy(np.array(values, dtype=np.float32, copy=True))


class _StreamedLinear:
    def __init__(self, tensor, name: str, in_features: int, out_features: int,
                 row_tile: int = 8):
        self.tensor, self.name = tensor, name
        self.in_features, self.out_features = in_features, out_features
        self.row_tile = max(1, int(row_tile))
        self.kind = tensor.tensor_type
        if self.kind not in (GGMLQuantizationType.Q4_K, GGMLQuantizationType.F32,
                             GGMLQuantizationType.F16, GGMLQuantizationType.BF16):
            raise TypeError(f"{name}: unsupported output projection type {self.kind}")
        raw = np.asarray(tensor.data)
        self.raw = raw
        if self.kind == GGMLQuantizationType.Q4_K:
            if in_features % 256:
                raise ValueError(f"{name}: Q4_K input width must be divisible by 256")
            expected = (out_features * (in_features // 256), 144)
            if raw.shape != expected:
                raise ValueError(f"{name}: expected Q4_K payload {expected}, got {raw.shape}")
        else:
            if raw.size != in_features * out_features:
                raise ValueError(f"{name}: expected {in_features*out_features} values, got {raw.size}")

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        x = x.detach().to(device="cpu", dtype=torch.float32)
        if x.ndim != 2 or x.shape[1] != self.in_features:
            raise ValueError(f"{self.name}: expected [N,{self.in_features}], got {tuple(x.shape)}")
        result = torch.empty((x.shape[0], self.out_features), dtype=torch.float32)
        if self.kind == GGMLQuantizationType.Q4_K:
            blocks_per_row = self.in_features // 256
            for row0 in range(0, self.out_features, self.row_tile):
                row1 = min(row0 + self.row_tile, self.out_features)
                b0, b1 = row0 * blocks_per_row, row1 * blocks_per_row
                decoded = Q4_K.dequantize_blocks(self.raw[b0:b1])
                weight = torch.from_numpy(np.asarray(decoded, dtype=np.float32).reshape(
                    row1-row0, self.in_features).copy())
                result[:, row0:row1] = F.linear(x, weight)
                del decoded, weight
        else:
            values = _raw_float(self.tensor, self.name)
            weight = torch.from_numpy(np.array(values.reshape(
                self.out_features, self.in_features), dtype=np.float32, copy=True))
            for row0 in range(0, self.out_features, self.row_tile):
                row1 = min(row0 + self.row_tile, self.out_features)
                result[:, row0:row1] = F.linear(x, weight[row0:row1])
            del values, weight
        if not bool(torch.isfinite(result).all()):
            raise FloatingPointError(f"{self.name} produced non-finite output")
        return result


def _interpolate_table(table: torch.Tensor, timestep: float) -> torch.Tensor:
    coordinate = float(timestep) * (table.shape[0] - 1)
    if not math.isfinite(coordinate) or coordinate < 0 or coordinate > table.shape[0] - 1:
        raise ValueError(f"timestep must be in [0,1], got {timestep}")
    lower = min(int(math.floor(coordinate)), table.shape[0] - 2)
    return torch.lerp(table[lower], table[lower + 1], coordinate - lower)


class H3OutputHeads:
    """Reference-aligned final norm/modulation and streamed modality projections.

    Final modulation is shared across modalities: [N,2,5376], shift then scale.
    Returns video [N,96] and audio [N,32] denoised patch predictions.
    """
    def __init__(self, gguf_path: str, *, row_tile: int = 8):
        reader = GGUFReader(str(gguf_path), mode="r")
        self._reader = reader
        tensors = {t.name: t for t in reader.tensors}
        self.norm = _read_vector(tensors, "final_layer.norm.weight", HIDDEN)
        # The table is [1025,8]; retain its actual shape after validating it.
        table_name = "adaln_t_table"
        if table_name not in tensors:
            raise KeyError(f"Missing GGUF tensor: {table_name}")
        table_values = _raw_float(tensors[table_name], table_name)
        if table_values.size != 1025 * RANK:
            raise ValueError(f"{table_name}: expected {1025*RANK} values, got {table_values.size}")
        self.adaln_table = torch.from_numpy(np.array(table_values.reshape(1025, RANK), dtype=np.float32, copy=True))
        prefix = "final_layer.adaln_proj.linear"
        if prefix + ".weight" not in tensors or prefix + ".bias" not in tensors:
            raise KeyError(f"Missing final AdaLN projection tensors under {prefix}")
        self.adaln_weight = _raw_float(tensors[prefix + ".weight"], prefix + ".weight")
        self.adaln_bias = _raw_float(tensors[prefix + ".bias"], prefix + ".bias")
        if self.adaln_weight.size != 2 * HIDDEN * RANK or self.adaln_bias.size != 2 * HIDDEN:
            raise ValueError("Final AdaLN projection tensor dimensions do not match [2*5376,8]")
        self.adaln_weight = torch.from_numpy(np.array(self.adaln_weight.reshape(2*HIDDEN, RANK), dtype=np.float32, copy=True))
        self.adaln_bias = torch.from_numpy(np.array(self.adaln_bias, dtype=np.float32, copy=True))
        self.video = _StreamedLinear(tensors["final_layer.video_out.weight"],
                                     "final_layer.video_out.weight", HIDDEN, VIDEO_WIDTH, row_tile)
        self.audio = _StreamedLinear(tensors["final_layer.audio_out.weight"],
                                     "final_layer.audio_out.weight", HIDDEN, AUDIO_WIDTH, row_tile)
        self.video_bias = _read_vector(tensors, "final_layer.video_out.bias", VIDEO_WIDTH)
        self.audio_bias = _read_vector(tensors, "final_layer.audio_out.bias", AUDIO_WIDTH)

    def final_modulation(self, timesteps: torch.Tensor | list[float]) -> torch.Tensor:
        times = torch.as_tensor(timesteps, dtype=torch.float32).reshape(-1)
        curves = torch.stack([_interpolate_table(self.adaln_table, float(t)) for t in times])
        projected = F.linear(curves, self.adaln_weight, self.adaln_bias)
        return projected.reshape(-1, 2, HIDDEN)

    @torch.inference_mode()
    def __call__(self, hidden: torch.Tensor, modulation: torch.Tensor):
        hidden = hidden.detach().to(device="cpu", dtype=torch.float32)
        modulation = modulation.detach().to(device="cpu", dtype=torch.float32)
        if hidden.ndim != 2 or hidden.shape[1] != HIDDEN:
            raise ValueError(f"Expected hidden [N,{HIDDEN}], got {tuple(hidden.shape)}")
        if modulation.shape == (1, 2, HIDDEN):
            modulation = modulation.expand(hidden.shape[0], -1, -1)
        if tuple(modulation.shape) != (hidden.shape[0], 2, HIDDEN):
            raise ValueError(f"Expected modulation {(hidden.shape[0],2,HIDDEN)}, got {tuple(modulation.shape)}")
        variance = hidden.square().mean(dim=-1, keepdim=True)
        normalized = hidden * torch.rsqrt(variance + 1e-5) * self.norm
        conditioned = normalized * (1.0 + modulation[:, 1]) + modulation[:, 0]
        video = self.video(conditioned) + self.video_bias
        audio = self.audio(conditioned) + self.audio_bias
        return video, audio

    def close(self):
        reader = getattr(self, "_reader", None)
        if reader is not None:
            del self._reader
            self._reader = None
