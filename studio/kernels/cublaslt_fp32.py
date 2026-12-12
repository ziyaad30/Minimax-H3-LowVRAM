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
    """Populate this process with the x64 MSVC environment when cl.exe isn't on PATH."""
    if os.name != "nt" or shutil.which("cl.exe") or shutil.which("cl"):
        return

    candidates = []
    vs_install = os.environ.get("VSINSTALLDIR")
    if vs_install:
        candidates.append(Path(vs_install))

    vswhere = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    if vswhere.is_file():
        result = subprocess.run(
            [str(vswhere), "-latest", "-products", "*", "-requires",
             "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"],
            capture_output=True, text=True, check=False,
        )
        if result.returncode == 0 and result.stdout.strip():
            candidates.insert(0, Path(result.stdout.strip().splitlines()[-1]))

    for edition in ("BuildTools", "Community", "Professional", "Enterprise"):
        candidates.append(Path(r"C:\Program Files (x86)\Microsoft Visual Studio\2022") / edition)

    for install in candidates:
        vcvars = install / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
        if not vcvars.is_file():
            continue
        command = f'call "{vcvars}" >nul && set'
        result = subprocess.run(
            ["cmd.exe", "/d", "/s", "/c", command],
            capture_output=True, text=True, errors="replace", check=False,
        )
        if result.returncode != 0:
            continue
        for line in result.stdout.splitlines():
            if "=" in line:
                key, value = line.split("=", 1)
                if key:
                    os.environ[key] = value
        if shutil.which("cl.exe") or shutil.which("cl"):
            return

    raise RuntimeError(
        "MSVC cl.exe was not found. Visual Studio Build Tools are installed, "
        "but their x64 environment could not be initialized automatically."
    )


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
