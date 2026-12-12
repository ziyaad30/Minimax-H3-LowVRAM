"""Optional FP32 cuBLASLt backend for H3 Q4_K projections.

The extension is compiled on first use and cached by PyTorch's extension loader.
On Windows, initialize the installed Visual Studio Build Tools environment from
Python so launching the test directly from PyCharm works too.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import threading
from pathlib import Path

import torch

_EXTENSION = None
_LOCK = threading.Lock()


def _initialize_msvc_environment() -> None:
    """Load the x64 MSVC environment using the same distutils helper as PyTorch."""
    if os.name != "nt" or shutil.which("cl.exe") or shutil.which("cl"):
        return

    # PyTorch's cpp_extension uses this setuptools helper on Windows to
    # initialize MSVC for Ninja builds. Avoid spawning cmd.exe and parsing
    # `set` output: that handoff was the source of repeated failures.
    try:
        try:
            from setuptools._distutils import _msvccompiler
        except ImportError:
            from distutils import _msvccompiler

        vc_env = _msvccompiler._get_vc_env("x86_amd64")
    except Exception as exc:
        raise RuntimeError(
            "Could not initialize the x64 MSVC environment using the same "
            "setuptools helper used by PyTorch. "
            f"Underlying error: {type(exc).__name__}: {exc}"
        ) from exc

    # _get_vc_env returns the complete compiler environment. Merge it
    # without discarding Python/Conda variables already present.
    normalized = {str(k).upper(): str(v) for k, v in vc_env.items()}
    for key, value in os.environ.items():
        normalized.setdefault(key.upper(), value)
    os.environ.update(normalized)

    if not (shutil.which("cl.exe") or shutil.which("cl")):
        compiler_path = next((v for k, v in normalized.items() if k == "PATH"), "")
        compiler = shutil.which("cl.exe", path=compiler_path) or shutil.which("cl", path=compiler_path)
        if compiler:
            os.environ["PATH"] = compiler_path
        else:
            raise RuntimeError("MSVC helper returned an environment but cl.exe is still not discoverable.")

def _load():
    global _EXTENSION
    if _EXTENSION is not None:
        return _EXTENSION
    with _LOCK:
        if _EXTENSION is not None:
            return _EXTENSION
        _initialize_msvc_environment()
        from torch.utils.cpp_extension import load

        source = Path(__file__).with_name("cublaslt_fp32.cpp")
        if not source.is_file():
            raise FileNotFoundError(source)
        _EXTENSION = load(
            name="h3_cublaslt_fp32",
            sources=[str(source)],
            extra_cflags=["/O2"] if os.name == "nt" else ["-O3"],
            extra_ldflags=["cublasLt.lib"] if os.name == "nt" else ["-lcublasLt"],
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
