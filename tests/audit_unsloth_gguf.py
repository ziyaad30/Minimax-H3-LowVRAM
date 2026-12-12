"""Read-only audit of the configured MiniMax-H3 Unsloth GGUF.

Run from the repository root:
    python tests/audit_unsloth_gguf.py

Inspects GGUF tensor types, physical/logical dimensions and Q4_K byte counts.
If CUDA is available, separately times one real Q4_K decode tile and its FP32 GEMM.
Does not modify the checkpoint or production code.
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from gguf import GGUFReader, GGMLQuantizationType

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from management.settings import DIFFUSION_MODEL_PATH

HIDDEN = 5376
INNER = 56 * 128
FFN = 14336
RANK = 8
BLOCKS = 50
Q4_BYTES = 144
Q4_VALUES = 256

PROJECTIONS = {
    "attn.qkv_proj.weight": (3 * INNER, HIDDEN),
    "attn.out_proj.weight": (HIDDEN, INNER),
    "mlp.fc1.weight": (2 * FFN, HIDDEN),
    "mlp.fc2.weight": (HIDDEN, FFN),
}


def kind_name(value) -> str:
    return getattr(value, "name", str(value))


def logical_shape(tensor) -> tuple[int, ...]:
    # GGUF stores dimensions in reversed PyTorch/logical order.
    return tuple(reversed(tuple(int(v) for v in tensor.shape)))


def tensor_record(tensor) -> dict:
    raw = np.asarray(tensor.data)
    physical = tuple(int(v) for v in tensor.shape)
    logical = tuple(reversed(physical))
    result = {
        "type": kind_name(tensor.tensor_type),
        "physical": physical,
        "logical": logical,
        "storage_dtype": str(raw.dtype),
        "storage_shape": tuple(int(v) for v in raw.shape),
        "bytes": int(raw.nbytes),
    }
    if tensor.tensor_type == GGMLQuantizationType.Q4_K:
        values = int(np.prod(logical, dtype=np.int64))
        result["q4k_expected_bytes"] = (values // Q4_VALUES) * Q4_BYTES
        result["q4k_byte_count_ok"] = (
            values % Q4_VALUES == 0 and raw.nbytes == result["q4k_expected_bytes"]
        )
    return result


def inspect_checkpoint(path: Path) -> tuple[GGUFReader, dict, list[str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Configured GGUF does not exist: {path}")
    reader = GGUFReader(str(path), mode="r")
    tensors = {t.name: t for t in reader.tensors}
    types = Counter(kind_name(t.tensor_type) for t in reader.tensors)
    issues: list[str] = []

    for suffix, expected in PROJECTIONS.items():
        name = f"blocks.0.{suffix}"
        tensor = tensors.get(name)
        if tensor is None:
            issues.append(f"missing:{name}")
            continue
        record = tensor_record(tensor)
        if record["type"] != "Q4_K":
            issues.append(f"type:{name}:{record['type']}")
        if record["logical"] != expected:
            issues.append(f"shape:{name}:{record['logical']}!= {expected}")
        if not record.get("q4k_byte_count_ok", False):
            issues.append(f"bytes:{name}")

    expected_float = {
        "adaln_t_table": (1025, RANK),
        "blocks.0.adaln_proj.linear.weight": (18 * HIDDEN, RANK),
        "blocks.0.adaln_proj.linear.bias": (18 * HIDDEN,),
        "blocks.0.norm1.weight": (HIDDEN,),
        "blocks.0.norm2.weight": (HIDDEN,),
        "blocks.0.attn.q_norm.weight": (128,),
        "blocks.0.attn.k_norm.weight": (128,),
    }
    for name, expected in expected_float.items():
        tensor = tensors.get(name)
        if tensor is None:
            issues.append(f"missing:{name}")
            continue
        actual = logical_shape(tensor)
        if actual != expected:
            issues.append(f"shape:{name}:{actual}!={expected}")

    # Check every block has the expected Q4_K projection tensors and AdaLN tensors.
    for block in range(BLOCKS):
        prefix = f"blocks.{block}."
        for suffix, expected in PROJECTIONS.items():
            name = prefix + suffix
            tensor = tensors.get(name)
            if tensor is None:
                issues.append(f"missing:{name}")
                continue
            rec = tensor_record(tensor)
            if rec["type"] != "Q4_K" or rec["logical"] != expected or not rec.get("q4k_byte_count_ok", False):
                issues.append(f"projection_mismatch:{name}")
        for suffix, expected in (
            ("adaln_proj.linear.weight", (18 * HIDDEN, RANK)),
            ("adaln_proj.linear.bias", (18 * HIDDEN,)),
        ):
            name = prefix + suffix
            tensor = tensors.get(name)
            if tensor is None:
                issues.append(f"missing:{name}")
            elif logical_shape(tensor) != expected:
                issues.append(f"shape:{name}:{logical_shape(tensor)}!={expected}")

    interesting = {}
    for name in (
        "adaln_t_table",
        "blocks.0.adaln_proj.linear.weight",
        "blocks.0.adaln_proj.linear.bias",
        "blocks.0.norm1.weight",
        "blocks.0.norm2.weight",
        "blocks.0.attn.q_norm.weight",
        "blocks.0.attn.k_norm.weight",
        "blocks.0.attn.qkv_proj.weight",
        "blocks.0.attn.out_proj.weight",
        "blocks.0.mlp.fc1.weight",
        "blocks.0.mlp.fc2.weight",
        "condition_proj.weight",
        "condition_proj.bias",
        "video_patch_proj.weight",
        "audio_patch_proj.weight",
    ):
        if name in tensors:
            interesting[name] = tensor_record(tensors[name])

    report = {
        "file": str(path),
        "file_bytes": path.stat().st_size,
        "tensor_count": len(reader.tensors),
        "type_counts": dict(types),
        "interesting_tensors": interesting,
        "condition_proj_tensors": {
            name: tensor_record(tensor)
            for name, tensor in tensors.items()
            if name.startswith("condition_proj")
        },
        "q4k_projection_count": sum(
            1 for name, tensor in tensors.items()
            if name.startswith("blocks.") and name.endswith(".weight")
            and tensor.tensor_type == GGMLQuantizationType.Q4_K
        ),
    }
    return reader, report, issues


def benchmark_real_q4k(tensor, *, row_tile: int = 512, tokens: int = 64) -> dict:
    import torch
    import torch.nn.functional as F
    from studio.transformer import _decode_q4k_cuda

    if not torch.cuda.is_available():
        return {"status": "skipped", "reason": "CUDA unavailable"}

    out_features, in_features = logical_shape(tensor)
    if in_features % Q4_VALUES:
        return {"status": "skipped", "reason": "input width is not Q4_K aligned"}

    raw = np.asarray(tensor.data).reshape(-1, Q4_BYTES)
    blocks_per_row = in_features // Q4_VALUES
    tile_rows = min(row_tile, out_features)
    tile_raw = raw[:tile_rows * blocks_per_row]

    torch.manual_seed(1234)
    x = torch.randn((tokens, in_features), device="cuda", dtype=torch.float32)
    decode_ms, gemm_ms = [], []
    last_weight = None

    # One warm-up, then three measured repetitions. Decode timing includes the
    # compact GGUF tile copy to CUDA; GEMM timing excludes decode and allocation.
    for iteration in range(4):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        weight = _decode_q4k_cuda(tile_raw, tile_rows, in_features)
        end.record()
        end.synchronize()
        d_ms = start.elapsed_time(end)

        start2 = torch.cuda.Event(enable_timing=True)
        end2 = torch.cuda.Event(enable_timing=True)
        start2.record()
        result = F.linear(x, weight)
        end2.record()
        end2.synchronize()
        g_ms = start2.elapsed_time(end2)

        if iteration:
            decode_ms.append(d_ms)
            gemm_ms.append(g_ms)
        last_weight = weight
        del result

    output = {
        "status": "measured",
        "tensor": "blocks.0.attn.qkv_proj.weight",
        "tile_rows": tile_rows,
        "input_width": in_features,
        "activation_tokens": tokens,
        "decoded_weight_mib": round(tile_rows * in_features * 4 / 2**20, 2),
        "decode_median_ms": round(statistics.median(decode_ms), 3),
        "fp32_gemm_median_ms": round(statistics.median(gemm_ms), 3),
        "decode_to_gemm_ratio": round(statistics.median(decode_ms) / max(statistics.median(gemm_ms), 1e-9), 3),
        "note": "Decode includes compact host-to-CUDA copy; GEMM excludes decode.",
    }
    del last_weight, x
    torch.cuda.empty_cache()
    return output


def main() -> int:
    print("H3_GGUF_AUDIT | starting")
    reader = None
    try:
        reader, report, issues = inspect_checkpoint(DIFFUSION_MODEL_PATH)
        print("H3_GGUF_METADATA | " + json.dumps(report, separators=(",", ":"), default=list))
        print("H3_GGUF_CHECKS | " + ("PASS" if not issues else "FAIL") +
              f" | issues={len(issues)}")
        for issue in issues[:12]:
            print("  " + issue)
        if len(issues) > 12:
            print(f"  ... {len(issues) - 12} more")

        tensor = next(
            (t for t in reader.tensors if t.name == "blocks.0.attn.qkv_proj.weight"),
            None,
        )
        if tensor is not None and tensor.tensor_type == GGMLQuantizationType.Q4_K:
            timing = benchmark_real_q4k(tensor)
        else:
            timing = {"status": "skipped", "reason": "representative Q4_K tensor missing/wrong type"}
        print("H3_Q4K_TIMING | " + json.dumps(timing, separators=(",", ":")))
        return 0 if not issues else 2
    finally:
        if reader is not None:
            del reader


if __name__ == "__main__":
    raise SystemExit(main())
