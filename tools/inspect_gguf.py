#!/usr/bin/env python3
"""Audit a GGUF checkpoint without reading tensor payloads into memory."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from gguf import GGUFReader


DEFAULT_GGUF = Path(
    r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models\minimax_h3_fl2va_pruned-Q4_K.gguf"
)
BLOCK_RE = re.compile(r"^(.*?)(?:blocks?|layers?)\.(\d+)\.(.+)$", re.IGNORECASE)


def type_name(value: object) -> str:
    return getattr(value, "name", str(value))


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gguf", type=Path, nargs="?", default=DEFAULT_GGUF)
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args()

    if not args.gguf.is_file():
        raise SystemExit(f"GGUF not found: {args.gguf}")

    # GGUFReader memory-maps the file. Never access tensor.data in this audit.
    reader = GGUFReader(str(args.gguf), mode="r")
    tensors = []
    blocks: dict[int, list[dict]] = defaultdict(list)
    globals_: list[dict] = []

    for tensor in reader.tensors:
        name = tensor.name
        item = {
            "name": name,
            "shape_gguf_order": [int(dim) for dim in tensor.shape],
            "type": type_name(tensor.tensor_type),
            "bytes": int(tensor.n_bytes),
        }
        tensors.append(item)
        match = BLOCK_RE.match(name)
        if match:
            blocks[int(match.group(2))].append(
                {
                    **item,
                    "block_prefix": match.group(1),
                    "block_tensor_name": match.group(3),
                }
            )
        else:
            globals_.append(item)

    type_counts = Counter(item["type"] for item in tensors)
    block_ids = sorted(blocks)
    block_signatures: dict[tuple, list[int]] = defaultdict(list)
    for block_id, items in blocks.items():
        signature = tuple(
            sorted(
                (
                    item["block_prefix"],
                    item["block_tensor_name"],
                    tuple(item["shape_gguf_order"]),
                    item["type"],
                )
                for item in items
            )
        )
        block_signatures[signature].append(block_id)

    signature_groups = []
    for signature, ids in sorted(block_signatures.items(), key=lambda pair: min(pair[1])):
        signature_groups.append(
            {
                "block_ids": sorted(ids),
                "blocks_in_group": len(ids),
                "tensors_per_block": len(signature),
                "tensor_signature": [
                    {
                        "name": name,
                        "shape_gguf_order": list(shape),
                        "type": qtype,
                    }
                    for _, name, shape, qtype in signature
                ],
            }
        )

    report = {
        "file": args.gguf.name,
        "file_bytes": args.gguf.stat().st_size,
        "tensor_count": len(tensors),
        "quant_type_counts": dict(sorted(type_counts.items())),
        "metadata": {
            key: {
                "field_type": type_name(field.types[0]) if getattr(field, "types", None) else None,
            }
            for key, field in reader.fields.items()
        },
        "block_count": len(block_ids),
        "block_ids": block_ids,
        "missing_block_ids_between_min_max": (
            sorted(set(range(block_ids[0], block_ids[-1] + 1)) - set(block_ids))
            if block_ids else []
        ),
        "global_tensors": globals_,
        "block_signature_groups": signature_groups,
        "all_tensors": tensors,
    }

    report_path = args.report or (Path("reports") / f"{args.gguf.stem}_audit.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Keep the Run console output short enough to paste into chat.
    summary = {
        "file": report["file"],
        "file_bytes": report["file_bytes"],
        "tensor_count": report["tensor_count"],
        "quant_type_counts": report["quant_type_counts"],
        "metadata_keys": sorted(reader.fields),
        "block_count": report["block_count"],
        "block_ids": block_ids,
        "missing_block_ids": report["missing_block_ids_between_min_max"],
        "global_tensor_count": len(globals_),
        "global_tensors": [
            {
                "name": item["name"],
                "shape": item["shape_gguf_order"],
                "type": item["type"],
            }
            for item in globals_
        ],
        "block_signature_groups": [
            {
                "block_ids": group["block_ids"],
                "blocks_in_group": group["blocks_in_group"],
                "tensors_per_block": group["tensors_per_block"],
                "tensor_signature": group["tensor_signature"],
            }
            for group in signature_groups
        ],
        "full_inventory_report": str(report_path),
    }
    print(json.dumps(summary, separators=(",", ":"), ensure_ascii=False))


if __name__ == "__main__":
    main()
