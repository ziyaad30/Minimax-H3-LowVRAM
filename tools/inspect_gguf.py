#!/usr/bin/env python3
"""Audit GGUF tensor names and block families without reading tensor payloads."""

from __future__ import annotations

import argparse
import json
import re
from urllib.request import Request, urlopen
from collections import Counter, defaultdict
from pathlib import Path

from gguf import GGUFReader


OFFICIAL_INDEX_URL = (
    "https://raw.githubusercontent.com/MiniMax-AI/MiniMax-H3/main/"
    "FL2VA/transformer/model.safetensors.index.json"
)
DEFAULT_GGUF = Path(
    r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models\minimax_h3_fl2va_pruned-Q4_K.gguf"
)
BLOCK_RE = re.compile(r"^(.*?)(?:blocks?|layers?)\.(\d+)\.(.+)$", re.IGNORECASE)


def type_name(value: object) -> str:
    return getattr(value, "name", str(value))


def compare_official_index(gguf_names: set[str]) -> dict:
    """Compare GGUF tensor names with the official Diffusers safetensors index."""
    request = Request(OFFICIAL_INDEX_URL, headers={"User-Agent": "MiniMax-H3-LowVRAM-audit"})
    try:
        with urlopen(request, timeout=20) as response:
            official = json.loads(response.read().decode("utf-8"))
        weight_map = official["weight_map"]
        official_names = set(weight_map)
    except Exception as exc:
        return {"status": "unavailable", "source": OFFICIAL_INDEX_URL, "error": str(exc)}

    missing_from_gguf = sorted(official_names - gguf_names)
    additional_in_gguf = sorted(gguf_names - official_names)
    expected_time_keys = {
        "time_embedder.proj_in.weight", "time_embedder.proj_in.bias",
        "time_embedder.proj_out.weight", "time_embedder.proj_out.bias",
    }
    pruned_rank8 = expected_time_keys.issubset(set(missing_from_gguf)) and "adaln_t_table" in additional_in_gguf
    return {
        "status": "compared",
        "source": OFFICIAL_INDEX_URL,
        "official_tensor_count": len(official_names),
        "gguf_tensor_count": len(gguf_names),
        "name_matches": len(official_names & gguf_names),
        "missing_from_gguf": missing_from_gguf,
        "additional_in_gguf": additional_in_gguf,
        "count_delta_official_minus_gguf": len(official_names) - len(gguf_names),
        "format_detection": "pruned_rank8_adaln" if pruned_rank8 else "unclassified",
        "pruning_explanation": (
            "Four full time_embedder tensors are replaced by adaln_t_table; per-layer AdaLN projection weights are rank-8 compressed. Net tensor-count change: -3."
            if pruned_rank8 else None
        ),
        "note": "Name comparison plus local GGUF shape audit; no tensor payloads are read.",
    }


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

    official_comparison = compare_official_index({t["name"] for t in all_tensors})

    tensor_by_name = {item["name"]: item for item in all_tensors}
    block_rank8 = {
        block_id: tensor_by_name.get(f"blocks.{block_id}.adaln_proj.linear.weight", {}).get("shape_gguf_order")
        for block_id in range(50)
    }
    table_shape = tensor_by_name.get("adaln_t_table", {}).get("shape_gguf_order")
    final_shape = tensor_by_name.get("final_layer.adaln_proj.linear.weight", {}).get("shape_gguf_order")
    block_rank8_ok = all(shape == [8, 96768] for shape in block_rank8.values())
    adaln_audit = {
        "table_shape_gguf_order": table_shape,
        "expected_logical_table_shape": [1025, 8],
        "block_projection_count": len(block_rank8),
        "block_projection_rank8_valid": block_rank8_ok,
        "invalid_block_projection_ids": [i for i, shape in block_rank8.items() if shape != [8, 96768]],
        "final_projection_weight_shape_gguf_order": final_shape,
        "expected_logical_final_projection_shape": [10752, 8],
        "final_projection_rank8_valid": final_shape == [8, 10752],
        "status": "rank8_pruned_layout" if (
            table_shape == [8, 1025] and block_rank8_ok and final_shape == [8, 10752]
        ) else "shape_unverified",
        "note": "GGUF dimensions are reversed relative to logical PyTorch shapes.",
    }

    report = {
        "file": args.gguf.name,
        "file_bytes": args.gguf.stat().st_size,
        "tensor_count": len(all_tensors),
        "quant_type_counts": dict(sorted(Counter(t["type"] for t in all_tensors).items())),
        "metadata_keys": sorted(reader.fields),
        "global_tensors": globals_,
        "block_families": family_reports,
        "all_tensors": all_tensors,
        "official_index_comparison": official_comparison,
        "adaln_format_audit": adaln_audit,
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
        "official_index_comparison": official_comparison,
        "adaln_format_audit": report["adaln_format_audit"],
        "full_inventory_report": str(report_path),
    }
    print(json.dumps(summary, separators=(",", ":"), ensure_ascii=False))


if __name__ == "__main__":
    main()
