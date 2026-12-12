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
    """Import the x64 MSVC environment into this Python process."""
    if os.name != "nt" or shutil.which("cl.exe") or shutil.which("cl"):
        return

    roots = []
    program_files_x86 = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
    vswhere = program_files_x86 / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    if vswhere.is_file():
        result = subprocess.run(
            [str(vswhere), "-latest", "-products", "*", "-property", "installationPath"],
            capture_output=True, text=True, errors="replace", check=False,
        )
        if result.returncode == 0:
            roots.extend(Path(line.strip()) for line in result.stdout.splitlines() if line.strip())

    if os.environ.get("VSINSTALLDIR"):
        roots.insert(0, Path(os.environ["VSINSTALLDIR"]))
    roots.extend(
        program_files_x86 / "Microsoft Visual Studio" / "2022" / edition
        for edition in ("BuildTools", "Community", "Professional", "Enterprise")
    )

    attempted = []
    diagnostics = []
    for root in dict.fromkeys(roots):
        vcvars = root / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
        if not vcvars.is_file():
            continue
        attempted.append(str(vcvars))
        # cmd.exe /s /c needs the complete command wrapped in outer quotes.
        # Keep vcvars output visible to Python so the resulting environment can
        # be imported and validated in this process.
        command = f'"call "{vcvars}" && set"'
        result = subprocess.run(
            ["cmd.exe", "/d", "/s", "/c", command],
            capture_output=True, text=True, errors="replace", check=False,
        )
        if result.returncode != 0:
            diagnostics.append(
                f"{vcvars}: exit={result.returncode}; "
                f"{(result.stderr.strip() or result.stdout.strip())[-500:]}"
            )
            continue

        imported = {}
        for line in result.stdout.splitlines():
            if "=" in line and not line.startswith("="):
                key, value = line.split("=", 1)
                imported[key] = value
        path_value = next((v for k, v in imported.items() if k.upper() == "PATH"), "")
        compiler = shutil.which("cl.exe", path=path_value) or shutil.which("cl", path=path_value)
        if not compiler:
            diagnostics.append(
                f"{vcvars}: vcvars ran but cl.exe was not found in captured PATH; "
                f"VCToolsInstallDir={imported.get('VCToolsInstallDir', '<missing>')}"
            )
            continue

        os.environ.update(imported)
        if shutil.which("cl.exe") or shutil.which("cl"):
            return

    tried = "; ".join(attempted) if attempted else "no vcvars64.bat found"
    raise RuntimeError(
        "Could not initialize MSVC automatically from PyCharm. "
        f"Checked: {tried}. {' | '.join(diagnostics)}"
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
