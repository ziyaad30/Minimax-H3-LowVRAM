#!/usr/bin/env python3
"""Audit and execute the real MiniMax-H3 final output heads from the GGUF.

The hidden input is deliberately synthetic: this isolates the final norm,
shared final AdaLN modulation, and streamed video/audio output projections.
It does not claim to validate transformer-to-head integration.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from gguf import GGUFReader

from studio.output_heads import H3OutputHeads

DEFAULT_MODEL = (
    Path(r"C:\Users\User\PycharmProjects\pythonProject\models")
    / "diffusion_models"
    / "minimax_h3_fl2va_pruned-Q4_K.gguf"
)

REQUIRED = (
    "final_layer.norm.weight",
    "final_layer.adaln_proj.linear.weight",
    "final_layer.adaln_proj.linear.bias",
    "adaln_t_table",
    "final_layer.video_out.weight",
    "final_layer.video_out.bias",
    "final_layer.audio_out.weight",
    "final_layer.audio_out.bias",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--rows", type=int, default=4)
    args = parser.parse_args()
    if args.rows < 1:
        raise ValueError("--rows must be positive")
    if not args.model.is_file():
        raise FileNotFoundError(args.model)

    print("H3 REAL OUTPUT-HEAD GGUF TEST", flush=True)
    reader = GGUFReader(str(args.model), mode="r")
    tensors = {tensor.name: tensor for tensor in reader.tensors}
    missing = [name for name in REQUIRED if name not in tensors]
    if missing:
        raise KeyError("Missing output-head tensors: " + ", ".join(missing))
    for name in REQUIRED:
        tensor = tensors[name]
        print(
            f"TENSOR {name} | type={str(tensor.tensor_type)} "
            f"dims={tuple(int(x) for x in tensor.shape)}",
            flush=True,
        )
    del tensors, reader

    heads = H3OutputHeads(str(args.model), row_tile=8)
    try:
        hidden = torch.randn(args.rows, 5376, dtype=torch.float32)
        modulation = heads.final_modulation([0.5])
        assert tuple(modulation.shape) == (1, 2, 5376)
        video, audio = heads(hidden, modulation)
        assert tuple(video.shape) == (args.rows, 96)
        assert tuple(audio.shape) == (args.rows, 32)
        assert bool(torch.isfinite(video).all())
        assert bool(torch.isfinite(audio).all())
        print(
            f"PASS final modulation={tuple(modulation.shape)} "
            f"video={tuple(video.shape)} audio={tuple(audio.shape)} finite=True",
            flush=True,
        )
        print("LIMIT: hidden input is synthetic; transformer integration is not tested.", flush=True)
    finally:
        heads.close()


if __name__ == "__main__":
    main()
