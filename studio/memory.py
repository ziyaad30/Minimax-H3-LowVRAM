"""Small, explicit host and CUDA memory snapshots."""
from __future__ import annotations

from typing import Any


def cuda_memory_snapshot(*, reset_peak: bool = False) -> dict[str, Any]:
    try:
        import torch
    except Exception:
        return {"available": False}
    if not torch.cuda.is_available():
        return {"available": False}
    torch.cuda.synchronize()
    if reset_peak:
        torch.cuda.reset_peak_memory_stats()
    mib = 1024 * 1024
    return {
        "available": True,
        "allocated_bytes": int(torch.cuda.memory_allocated()),
        "reserved_bytes": int(torch.cuda.memory_reserved()),
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        "allocated_mib": round(torch.cuda.memory_allocated() / mib, 2),
        "reserved_mib": round(torch.cuda.memory_reserved() / mib, 2),
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / mib, 2),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / mib, 2),
    }


def host_memory_snapshot() -> dict[str, Any]:
    try:
        import psutil
        process = psutil.Process()
        vm = psutil.virtual_memory()
        mib = 1024 * 1024
        return {
            "available": True,
            "process_rss_bytes": int(process.memory_info().rss),
            "system_available_bytes": int(vm.available),
            "system_total_bytes": int(vm.total),
            "system_used_bytes": int(vm.total - vm.available),
            "process_rss_mib": round(process.memory_info().rss / mib, 2),
            "system_available_mib": round(vm.available / mib, 2),
            "system_total_mib": round(vm.total / mib, 2),
            "system_used_mib": round((vm.total - vm.available) / mib, 2),
        }
    except Exception as exc:
        return {"available": False, "error": f"{type(exc).__name__}: {exc}"}
