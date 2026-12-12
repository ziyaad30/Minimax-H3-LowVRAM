#!/usr/bin/env python3
"""Compact, read-only GGUF structural audit. Does not load tensor payloads into RAM."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from gguf import GGUFReader


DEFAULT_GGUF = Path(
    r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models\minimax_h3_fl2va_pruned-Q4_K.gguf"
)

PATTERNS = re.compile(
    r"(blocks?\.0\.|layers?\.0\.|adaln|time_embed|qkv|to_[qkv]|rope|"
    r"patch|audio|video|final_layer|output)",
    re.IGNORECASE,
)


def enum_name(value: object) -> str:
    return getattr(value, "name", str(value))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "gguf",
        type=Path,
        nargs="?",
        default=DEFAULT_GGUF,
        help="Path to the FL2VA GGUF file (defaults to the configured local model)",
    )
    parser.add_argument("--max-tensors", type=int, default=80)
    args = parser.parse_args()

    if not args.gguf.is_file():
        raise SystemExit(f"GGUF not found: {args.gguf}")

    # GGUFReader memory-maps the file; this audit never accesses tensor.data.
    reader = GGUFReader(str(args.gguf), mode="r")
    tensors = reader.tensors

    type_counts = Counter(enum_name(t.tensor_type) for t in tensors)
    layer_ids: set[int] = set()
    selected = []

    for tensor in tensors:
        name = tensor.name
        match = re.search(r"(?:blocks?|layers?)\.(\d+)\.", name, re.IGNORECASE)
        if match:
            layer_ids.add(int(match.group(1)))

        if PATTERNS.search(name):
            selected.append(
                {
                    "name": name,
                    "shape": [int(dim) for dim in tensor.shape],
                    "type": enum_name(tensor.tensor_type),
                    "bytes": int(tensor.n_bytes),
                }
            )

    report = {
        "file": args.gguf.name,
        "file_bytes": args.gguf.stat().st_size,
        "tensor_count": len(tensors),
        "detected_layer_count": len(layer_ids),
        "layer_id_min_max": [min(layer_ids), max(layer_ids)] if layer_ids else None,
        "quant_type_counts": dict(sorted(type_counts.items())),
        "metadata_key_count": len(reader.fields),
        "metadata_keys": sorted(reader.fields.keys()),
        "selected_tensor_count": len(selected),
        "selected_tensors": selected[: max(0, args.max_tensors)],
        "selected_tensors_truncated": len(selected) > max(0, args.max_tensors),
    }
    print(json.dumps(report, separators=(",", ":"), ensure_ascii=False))


if __name__ == "__main__":
    main()
