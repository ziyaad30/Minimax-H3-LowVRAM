#!/usr/bin/env python3
"""Check the production CUDA Q4_K tile decoder against gguf's reference decoder."""
from pathlib import Path

import numpy as np
import torch
from gguf import GGUFReader, GGMLQuantizationType
from gguf.quants import Q4_K

from management.settings import DIFFUSION_MODEL_PATH
from studio.transformer import _decode_q4k_cuda

TENSOR_NAME = "blocks.0.attn.out_proj.weight"
INPUT_WIDTH = 7168
OUTPUT_ROWS = 5376
TEST_ROWS = 128


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    path = Path(DIFFUSION_MODEL_PATH)
    if not path.is_file():
        raise FileNotFoundError(path)

    reader = GGUFReader(str(path), mode="r")
    try:
        tensor = next((item for item in reader.tensors if item.name == TENSOR_NAME), None)
        if tensor is None or tensor.tensor_type != GGMLQuantizationType.Q4_K:
            raise TypeError(f"Missing Q4_K tensor: {TENSOR_NAME}")
        raw = np.asarray(tensor.data).reshape(-1, 144)
        blocks_per_row = INPUT_WIDTH // 256
        expected_shape = (OUTPUT_ROWS * blocks_per_row, 144)
        if raw.shape != expected_shape:
            raise ValueError(f"Unexpected tensor payload shape: {raw.shape}")

        tile = raw[:TEST_ROWS * blocks_per_row]
        reference = np.asarray(Q4_K.dequantize_blocks(tile.copy()), dtype=np.float32)
        reference = reference.reshape(TEST_ROWS, INPUT_WIDTH)
        actual = _decode_q4k_cuda(tile, TEST_ROWS, INPUT_WIDTH).cpu().numpy()
        error = np.abs(actual - reference)
        max_error = float(error.max())
        mean_error = float(error.mean())
        if not np.allclose(actual, reference, rtol=1e-5, atol=1e-5):
            raise AssertionError(
                f"CUDA Q4_K decoder mismatch: max_abs={max_error:.8g}, "
                f"mean_abs={mean_error:.8g}"
            )
        print(
            f"PASS | CUDA Q4_K real-checkpoint parity | rows={TEST_ROWS} "
            f"| max_abs={max_error:.3g} | mean_abs={mean_error:.3g}"
        )
    finally:
        del reader
        torch.cuda.synchronize()


if __name__ == "__main__":
    main()
