#!/usr/bin/env python3
"""Audit GGUF tensor names and block families without reading tensor payloads."""

from __future__ import annotations

import argparse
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gguf", type=Path, nargs="?", default=DEFAULT_GGUF)
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args()

    if not args.gguf.is_file():
        raise SystemExit(f"GGUF not found: {args.gguf}")

    # Memory-mapped structural read only. Never access tensor.data.
    reader = GGUFReader(str(args.gguf), mode="r")
    all_tensors: list[dict] = []
    block_families: dict[str, dict[int, list[dict]]] = defaultdict(lambda: defaultdict(list))
    globals_: list[dict] = []

    for tensor in reader.tensors:
        item = {
            "name": tensor.name,
            "shape_gguf_order": [int(dim) for dim in tensor.shape],
            "type": type_name(tensor.tensor_type),
            "bytes": int(tensor.n_bytes),
        }
        all_tensors.append(item)
        match = BLOCK_RE.match(tensor.name)
        if match:
            family = (match.group(1) + match.group(0)[:0]).strip(".")
            # Retain the actual namespace (e.g. double_blocks vs single_blocks).
            family = re.sub(r"(?:blocks?|layers?)$", "", family, flags=re.IGNORECASE).strip(".")
            block_families[family][int(match.group(2))].append(
                {**item, "tensor_name": match.group(3)}
            )
        else:
            globals_.append(item)

    family_reports = []
    for family, block_map in sorted(block_families.items()):
        ids = sorted(block_map)
        signatures: dict[tuple, list[int]] = defaultdict(list)
        for block_id, items in block_map.items():
            signature = tuple(sorted(
                (item["tensor_name"], tuple(item["shape_gguf_order"]), item["type"])
                for item in items
            ))
            signatures[signature].append(block_id)

        groups = []
        for signature, group_ids in sorted(signatures.items(), key=lambda pair: min(pair[1])):
            groups.append({
                "block_ids": sorted(group_ids),
                "blocks_in_group": len(group_ids),
                "tensors_per_block": len(signature),
                "tensor_signature": [
                    {"name": name, "shape": list(shape), "type": qtype}
                    for name, shape, qtype in signature
                ],
            })

        family_reports.append({
            "family": family or "(root)",
            "block_count": len(ids),
            "block_ids": ids,
            "missing_block_ids": sorted(set(range(ids[0], ids[-1] + 1)) - set(ids)) if ids else [],
            "signature_groups": groups,
        })

    report = {
        "file": args.gguf.name,
        "file_bytes": args.gguf.stat().st_size,
        "tensor_count": len(all_tensors),
        "quant_type_counts": dict(sorted(Counter(t["type"] for t in all_tensors).items())),
        "metadata_keys": sorted(reader.fields),
        "global_tensors": globals_,
        "block_families": family_reports,
        "all_tensors": all_tensors,
    }
    report_path = args.report or Path("reports") / f"{args.gguf.stem}_audit.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    summary = {
        "file": report["file"],
        "tensor_count": report["tensor_count"],
        "quant_type_counts": report["quant_type_counts"],
        "metadata_keys": report["metadata_keys"],
        "global_tensor_count": len(globals_),
        "global_tensors": [
            {"name": t["name"], "shape": t["shape_gguf_order"], "type": t["type"]}
            for t in globals_
        ],
        "block_families": family_reports,
        "full_inventory_report": str(report_path),
    }
    print(json.dumps(summary, separators=(",", ":"), ensure_ascii=False))


if __name__ == "__main__":
    main()
