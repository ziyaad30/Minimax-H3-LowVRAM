"""Single-script preflight for the MiniMax-H3 FL2V Turbo LoRA.

Validates the ComfyUI fused-projection checkpoint against this repository's
50-block Q4_K transformer, checks low-rank arithmetic, then applies block 0's
real adapter factors to real Q4_K projections. No production files are changed,
no full LoRA state-dict is loaded, and no intermediate files are written.
"""
from __future__ import annotations

import argparse
import gc
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from management.settings import DIFFUSION_MODEL_PATH
from studio.transformer import (
    HIDDEN, INNER, FFN, NUM_BLOCKS, H3Transformer, _project_q4k,
)

DEFAULT_LORA = Path(
    r"C:\Users\User\PycharmProjects\pythonProject\models\loras"
    r"\minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors"
)

# Exact fused target layout used by the proven older H3 ComfyUI LoRA loader.
TARGETS = {
    "attn.qkv_proj": (HIDDEN, INNER * 3, "attn.qkv_proj.weight"),
    "attn.out_proj": (INNER, HIDDEN, "attn.out_proj.weight"),
    "mlp.fc1": (HIDDEN, FFN * 2, "mlp.fc1.weight"),
    "mlp.fc2": (FFN, HIDDEN, "mlp.fc2.weight"),
}
SCOPES = (("blocks", NUM_BLOCKS), ("token_refiner.blocks", 2))


def log(message: str) -> None:
    print(f"[Turbo LoRA] {message}", flush=True)


def expected_inventory() -> set[str]:
    keys: set[str] = set()
    for scope, count in SCOPES:
        for index in range(count):
            prefix = f"diffusion_model.{scope}.{index}"
            for target in TARGETS:
                base = f"{prefix}.{target}"
                keys.update((
                    f"{base}.lora_A.weight",
                    f"{base}.lora_B.weight",
                    f"{base}.alpha",
                ))
    return keys


def validate_checkpoint(path: Path) -> tuple[dict[int, int], dict]:
    expected = expected_inventory()
    rank_counts: dict[int, int] = {}
    with safe_open(str(path), framework="pt", device="cpu") as file:
        actual = set(file.keys())
        missing = sorted(expected - actual)
        unexpected = sorted(actual - expected)
        if missing or unexpected:
            raise ValueError(
                "Checkpoint tensor inventory mismatch: "
                f"expected {len(expected)} tensors, found {len(actual)}; "
                f"missing={missing[:8]}, unexpected={unexpected[:8]}"
            )

        checked = 0
        for scope, count in SCOPES:
            for index in range(count):
                prefix = f"diffusion_model.{scope}.{index}"
                for target, (in_width, out_width, _) in TARGETS.items():
                    base = f"{prefix}.{target}"
                    a_key, b_key, alpha_key = (
                        f"{base}.lora_A.weight",
                        f"{base}.lora_B.weight",
                        f"{base}.alpha",
                    )
                    a_shape = tuple(file.get_slice(a_key).get_shape())
                    b_shape = tuple(file.get_slice(b_key).get_shape())
                    alpha_shape = tuple(file.get_slice(alpha_key).get_shape())
                    if len(a_shape) != 2 or a_shape[1] != in_width:
                        raise ValueError(
                            f"{a_key}: shape {a_shape}; expected [rank,{in_width}]"
                        )
                    if b_shape != (out_width, a_shape[0]):
                        raise ValueError(
                            f"{b_key}: shape {b_shape}; expected {(out_width, a_shape[0])}"
                        )
                    if alpha_shape not in ((), (1,)):
                        raise ValueError(
                            f"{alpha_key}: expected scalar alpha, got {alpha_shape}"
                        )
                    alpha = float(file.get_tensor(alpha_key).float().item())
                    if not math.isfinite(alpha) or alpha <= 0:
                        raise ValueError(f"{alpha_key}: invalid alpha {alpha}")
                    rank_counts[a_shape[0]] = rank_counts.get(a_shape[0], 0) + 1
                    checked += 1

        metadata = file.metadata() or {}

    if not rank_counts or any(rank < 1 for rank in rank_counts):
        raise ValueError(f"Invalid LoRA rank inventory: {rank_counts}")
    # ComfyUI checkpoints may use different ranks for different projections.
    # Scaling is per adapter pair: alpha / that pair's own rank.
    return rank_counts, {"pairs": checked, "tensors": len(expected), "metadata": metadata}


@torch.inference_mode()
def test_low_rank_arithmetic(device: torch.device) -> float:
    """Compare A/B execution with the equivalent dense delta on small matrices."""
    torch.manual_seed(1234)
    x = torch.randn(7, 19, device=device, dtype=torch.float32)
    a = torch.randn(5, 19, device=device, dtype=torch.float32)
    b = torch.randn(13, 5, device=device, dtype=torch.float32)
    scale = 8.0 / 5.0
    streamed = F.linear(F.linear(x, a), b) * scale
    dense = F.linear(x, b @ a) * scale
    error = float((streamed - dense).abs().max().item())
    if not torch.allclose(streamed, dense, rtol=2e-5, atol=2e-5):
        raise AssertionError(f"Low-rank arithmetic mismatch; max_abs={error:.6g}")
    return error


@torch.inference_mode()
def test_real_block(path: Path, transformer: H3Transformer, device: torch.device) -> None:
    """Apply block 0 adapter deltas to the real Q4_K projection outputs."""
    prefix = "diffusion_model.blocks.0"
    block_prefix = "blocks.0."
    tested = 0

    with safe_open(str(path), framework="pt", device="cpu") as file:
        for target, (in_width, out_width, gguf_suffix) in TARGETS.items():
            base = f"{prefix}.{target}"
            a = file.get_tensor(f"{base}.lora_A.weight").to(
                device=device, dtype=torch.float32
            ).contiguous()
            b = file.get_tensor(f"{base}.lora_B.weight").to(
                device=device, dtype=torch.float32
            ).contiguous()
            alpha = float(file.get_tensor(f"{base}.alpha").float().item())
            scale = alpha / a.shape[0]

            x = torch.randn(2, in_width, device=device, dtype=torch.float32)
            gguf_name = block_prefix + gguf_suffix
            base_output = _project_q4k(
                x, transformer.tensors[gguf_name], out_width, in_width,
                f"Turbo test {target}", transformer.row_tile,
            )

            if target == "attn.qkv_proj":
                if b.shape[0] != INNER * 3:
                    raise ValueError(f"Fused QKV adapter has invalid B rows: {b.shape[0]}")
                deltas = [
                    F.linear(F.linear(x, a), part) * scale
                    for part in b.split(INNER, dim=0)
                ]
                delta = torch.cat(deltas, dim=-1)
                deltas.clear()
            else:
                delta = F.linear(F.linear(x, a), b) * scale

            if tuple(delta.shape) != tuple(base_output.shape):
                raise RuntimeError(
                    f"{target}: adapter output {tuple(delta.shape)} "
                    f"does not match base projection {tuple(base_output.shape)}"
                )
            if not bool(torch.isfinite(delta).all()):
                raise FloatingPointError(f"{target}: adapter produced NaN/Inf")
            delta_rms = float(delta.square().mean().sqrt().item())
            base_rms = float(base_output.square().mean().sqrt().item())
            if delta_rms == 0.0:
                raise RuntimeError(f"{target}: adapter contribution is identically zero")
            combined = base_output + delta
            if not bool(torch.isfinite(combined).all()):
                raise FloatingPointError(f"{target}: combined projection is NaN/Inf")

            log(
                f"BLOCK 1 {target} PASS | shape={tuple(combined.shape)} "
                f"base_rms={base_rms:.4g} lora_rms={delta_rms:.4g}"
            )
            tested += 1
            del a, b, x, base_output, delta, combined
            gc.collect()
            torch.cuda.empty_cache()

    if tested != len(TARGETS):
        raise RuntimeError(f"Expected {len(TARGETS)} real projection tests, got {tested}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validate and exercise the H3 FL2V Turbo LoRA in one script."
    )
    parser.add_argument("--lora", type=Path, default=DEFAULT_LORA)
    parser.add_argument("--model", type=Path, default=DIFFUSION_MODEL_PATH)
    args = parser.parse_args()

    started = time.perf_counter()
    log(f"LoRA: {args.lora}")
    log(f"Base:  {args.model}")
    for label, path in (("LoRA", args.lora), ("Q4_K model", args.model)):
        if not path.is_file():
            raise FileNotFoundError(f"{label} not found: {path}")

    size_gib = args.lora.stat().st_size / 2**30
    log(f"Checkpoint size={size_gib:.2f} GiB; validating safetensors on CPU")
    rank_counts, inventory = validate_checkpoint(args.lora)
    rank_summary = ", ".join(
        f"rank {rank}: {count} pairs" for rank, count in sorted(rank_counts.items())
    )
    log(
        f"INVENTORY PASS | {inventory['pairs']} projection pairs "
        f"({NUM_BLOCKS} DiT + 2 token-refiner blocks), {rank_summary}, "
        f"tensors={inventory['tensors']}"
    )
    log(f"Metadata: {inventory['metadata'] or 'none'}")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the real Q4_K projection test.")
    device = torch.device("cuda")
    log(
        f"CUDA={torch.cuda.get_device_name(0)} "
        f"free/total={torch.cuda.mem_get_info()[0] // 2**20}/"
        f"{torch.cuda.mem_get_info()[1] // 2**20} MiB"
    )

    error = test_low_rank_arithmetic(device)
    log(f"LOW-RANK ARITHMETIC PASS | dense-reference max_abs={error:.3g}")

    transformer = None
    try:
        log("Opening Q4_K transformer checkpoint (no denoising)")
        transformer = H3Transformer(args.model)
        log("Testing block 1 against actual Q4_K projection tensors")
        test_real_block(args.lora, transformer, device)
    finally:
        if transformer is not None:
            transformer.close()
            transformer = None
        gc.collect()
        torch.cuda.empty_cache()

    elapsed = time.perf_counter() - started
    log(
        f"PASS | schema={inventory['pairs']} pairs ({rank_summary}); "
        f"real_block=4/4 projections; elapsed={elapsed:.1f}s"
    )
    log(
        "SCOPE: adapter compatibility and block-1 projection arithmetic only; "
        "no full 50-block denoising, FL2V conditioning, or production integration."
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        log(f"FAIL | {type(exc).__name__}: {exc}")
        raise SystemExit(1)
