#!/usr/bin/env python3
"""Audit installed MiniMax-H3 VAE checkpoint headers without loading tensor payloads.

Run directly from PyCharm. Searches the configured models directory, reports
candidate video/audio VAE files, safetensors metadata, tensor counts, key
prefixes, and representative tensor shapes. Does not allocate CUDA memory or
write files.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from safetensors import safe_open

MODELS = Path(r"C:\Users\User\PycharmProjects\pythonProject\models")
MAX_EXAMPLES = 18


def classify(path: Path) -> str:
    name = path.name.lower()
    if "video" in name or "temporal" in name:
        return "video-candidate"
    if "audio" in name:
        return "audio-candidate"
    return "vae-candidate"


def audit(path: Path) -> None:
    print(f"\nFILE {path.name} | size_gb={path.stat().st_size / (1024**3):.3f} | {classify(path)}")
    with safe_open(str(path), framework="pt", device="cpu") as f:
        metadata = f.metadata() or {}
        keys = list(f.keys())
        prefixes = Counter(k.split(".", 1)[0] for k in keys)
        print(f"  tensors={len(keys)} metadata_keys={len(metadata)}")
        for key, value in list(metadata.items())[:8]:
            print(f"  meta {key}={value}")
        print("  prefixes=" + ", ".join(f"{k}:{v}" for k, v in prefixes.most_common(10)))
        shown = 0
        for key in keys:
            if any(term in key.lower() for term in (
                "conv_in", "conv_out", "quant_conv", "post_quant",
                "encoder", "decoder", "latent", "projection", "scale",
            )):
                print(f"  {key} | shape={tuple(f.get_slice(key).get_shape())}")
                shown += 1
                if shown >= MAX_EXAMPLES:
                    break
        if shown == 0:
            for key in keys[:MAX_EXAMPLES]:
                print(f"  {key} | shape={tuple(f.get_slice(key).get_shape())}")


def main() -> None:
    if not MODELS.is_dir():
        raise FileNotFoundError(f"Models directory not found: {MODELS}")
    candidates = sorted(
        p for p in MODELS.rglob("*.safetensors")
        if "vae" in str(p).lower() or "autoencoder" in str(p).lower()
    )
    if not candidates:
        print(f"NO VAE SAFETENSORS FOUND under {MODELS}")
        print("Set MODELS at the top of this test to the folder containing the H3 VAE files.")
        return
    print(f"FOUND {len(candidates)} VAE/autoencoder safetensors file(s) | header-only audit")
    for path in candidates:
        try:
            audit(path)
        except Exception as exc:
            print(f"ERROR {path.name}: {type(exc).__name__}: {exc}")
    configs = sorted(
        p for p in MODELS.rglob("*.json")
        if "vae" in str(p).lower() or "autoencoder" in str(p).lower()
    )
    for path in configs[:12]:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            print(f"CONFIG {path} | keys={list(data)[:24]}")
        except Exception as exc:
            print(f"CONFIG_ERROR {path.name}: {type(exc).__name__}: {exc}")
    print("\nAUDIT COMPLETE | header-only; no model weights were loaded")


if __name__ == "__main__":
    main()
