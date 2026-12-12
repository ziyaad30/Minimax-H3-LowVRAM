"""Optional FP32 cuBLASLt backend for H3 Q4_K projections.

The extension is compiled on first use and cached by PyTorch's extension loader.
If compilation or algorithm selection fails, callers should retain F.linear.
"""
from __future__ import annotations

import threading
from pathlib import Path

import torch

_EXTENSION = None
_LOCK = threading.Lock()


def _load():
    global _EXTENSION
    if _EXTENSION is not None:
        return _EXTENSION
    with _LOCK:
        if _EXTENSION is not None:
            return _EXTENSION
        from torch.utils.cpp_extension import load, library_paths

        source = Path(__file__).with_name("cublaslt_fp32.cpp")
        if not source.is_file():
            raise FileNotFoundError(source)
        _EXTENSION = load(
            name="h3_cublaslt_fp32",
            sources=[str(source)],
            extra_cflags=["/O2"] if __import__("os").name == "nt" else ["-O3"],
            extra_ldflags=["cublasLt.lib"] if __import__("os").name == "nt" else ["-lcublasLt"],
            with_cuda=True,
            verbose=False,
        )
    return _EXTENSION


def available() -> bool:
    """Return whether CUDA is available; compilation is deferred until first use."""
    return torch.cuda.is_available()


def linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Compute x @ weight.T in FP32 using a cached cuBLASLt heuristic algorithm."""
    if not torch.cuda.is_available():
        raise RuntimeError("cuBLASLt backend requires CUDA")
    return _load().matmul(x.contiguous().float(), weight.contiguous().float())
