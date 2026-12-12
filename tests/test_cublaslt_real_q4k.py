"""Real-checkpoint Q4_K projection comparison for the optional cuBLASLt backend.

Run directly from PyCharm. Tests decoded weights from the configured H3 GGUF;
production transformer behavior is not changed by this test.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from gguf import GGUFReader, GGMLQuantizationType

from management.settings import DIFFUSION_MODEL_PATH
from studio.transformer import _decode_q4k_cuda
from studio.kernels import cublaslt_fp32


TOKEN_COUNT = 7000
ROW_TILE = 512
CASES = (
    ("blocks.0.attn.qkv_proj.weight", 3 * 7168, 5376),
    ("blocks.0.attn.out_proj.weight", 5376, 7168),
    ("blocks.0.mlp.fc1.weight", 2 * 14336, 5376),
    ("blocks.0.mlp.fc2.weight", 5376, 14336),
)


def median_time(fn, repeats=3):
    samples = []
    result = None
    for _ in range(repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = fn()
        torch.cuda.synchronize()
        samples.append(time.perf_counter() - start)
    return sorted(samples)[len(samples) // 2], result


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if not DIFFUSION_MODEL_PATH.is_file():
        raise FileNotFoundError(DIFFUSION_MODEL_PATH)

    print(
        f"CONFIG | {torch.cuda.get_device_name()} | real Q4_K checkpoint "
        f"| tokens={TOKEN_COUNT} | rows={ROW_TILE}",
        flush=True,
    )
    reader = GGUFReader(str(DIFFUSION_MODEL_PATH), mode="r")
    tensors = {item.name: item for item in reader.tensors}

    for name, out_features, in_features in CASES:
        tensor = tensors.get(name)
        if tensor is None or tensor.tensor_type != GGMLQuantizationType.Q4_K:
            raise TypeError(f"Missing/non-Q4_K tensor: {name}")
        blocks_per_row = in_features // 256
        raw = np.asarray(tensor.data).reshape(-1, 144)
        row_count = min(ROW_TILE, out_features)
        packed = raw[:row_count * blocks_per_row]
        weight = _decode_q4k_cuda(packed, row_count, in_features)
        x = torch.randn(TOKEN_COUNT, in_features, device="cuda", dtype=torch.float32)

        try:
            ref_time, reference = median_time(lambda: F.linear(x, weight))
            new_time, candidate = median_time(lambda: cublaslt_fp32.linear(x, weight))
            error = (reference - candidate).abs()
            max_error = float(error.max().item())
            mean_error = float(error.mean().item())
            ratio = ref_time / new_time if new_time else 0.0
            print(
                f"CASE | {name} | linear={ref_time:.3f}s "
                f"| cublaslt={new_time:.3f}s | speedup={ratio:.2f}x "
                f"| max={max_error:.4g} mean={mean_error:.4g}",
                flush=True,
            )
            del reference, candidate, error
        finally:
            del x, weight
            torch.cuda.empty_cache()

    print("RESULT | real-checkpoint Q4_K projection comparison complete", flush=True)


if __name__ == "__main__":
    main()
