"""Optional, streamed ComfyUI-format H3 FL2V Turbo LoRA runtime.

The adapter is validated on CPU, then only the active DiT block's factors are
moved to CUDA. Projection deltas are injected into the existing Q4_K projection
path without changing the base checkpoint or retaining the full adapter.
"""
from __future__ import annotations

import gc
import math
import threading
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

from management.settings import TURBO_LORA_PATH

HIDDEN = 5376
INNER = 7168
FFN = 14336
NUM_BLOCKS = 50
DEFAULT_PATH = TURBO_LORA_PATH

TARGETS = {
    "attn.qkv_proj": (HIDDEN, INNER * 3),
    "attn.out_proj": (INNER, HIDDEN),
    "mlp.fc1": (HIDDEN, FFN * 2),
    "mlp.fc2": (FFN, HIDDEN),
}
_PATCH_LOCK = threading.RLock()


class H3ComfyTurboLoRA:
    """Validated adapter with one-block-at-a-time factor residency."""

    def __init__(self, path: str | Path = DEFAULT_PATH, strength: float = 1.0):
        self.path = Path(path).expanduser().resolve()
        self.strength = float(strength)
        if not self.path.is_file():
            raise FileNotFoundError(f"Turbo LoRA not found: {self.path}")
        if not math.isfinite(self.strength) or not 0.0 <= self.strength <= 2.0:
            raise ValueError("Turbo LoRA strength must be between 0 and 2.")
        self.ranks: set[int] = set()
        self.metadata: dict = {}
        self._validate()

    def _validate(self):
        expected = set()
        for block in range(NUM_BLOCKS):
            prefix = f"diffusion_model.blocks.{block}"
            for target in TARGETS:
                base = f"{prefix}.{target}"
                expected.update((
                    f"{base}.lora_A.weight",
                    f"{base}.lora_B.weight",
                    f"{base}.alpha",
                ))
        # The checkpoint also contains two token-refiner blocks. The current
        # standalone H3ModelForward has no token-refiner execution path.
        for block in range(2):
            prefix = f"diffusion_model.token_refiner.blocks.{block}"
            for target in TARGETS:
                base = f"{prefix}.{target}"
                expected.update((
                    f"{base}.lora_A.weight",
                    f"{base}.lora_B.weight",
                    f"{base}.alpha",
                ))
        with safe_open(str(self.path), framework="pt", device="cpu") as f:
            actual = set(f.keys())
            if actual != expected:
                raise ValueError(
                    "Turbo LoRA inventory mismatch: "
                    f"missing={sorted(expected-actual)[:6]}, "
                    f"unexpected={sorted(actual-expected)[:6]}"
                )
            pairs = 0
            for scope, count in (("blocks", NUM_BLOCKS), ("token_refiner.blocks", 2)):
                for index in range(count):
                    prefix = f"diffusion_model.{scope}.{index}"
                    for target, (in_width, out_width) in TARGETS.items():
                        base = f"{prefix}.{target}"
                        a_shape = tuple(f.get_slice(base + ".lora_A.weight").get_shape())
                        b_shape = tuple(f.get_slice(base + ".lora_B.weight").get_shape())
                        alpha_shape = tuple(f.get_slice(base + ".alpha").get_shape())
                        if len(a_shape) != 2 or a_shape[0] < 1 or a_shape[1] != in_width:
                            raise ValueError(f"{base}: invalid A shape {a_shape}")
                        if b_shape != (out_width, a_shape[0]):
                            raise ValueError(f"{base}: invalid B shape {b_shape}")
                        if alpha_shape not in ((), (1,)):
                            raise ValueError(f"{base}: invalid alpha shape {alpha_shape}")
                        alpha = float(f.get_tensor(base + ".alpha").float().item())
                        if not math.isfinite(alpha) or alpha <= 0:
                            raise ValueError(f"{base}: invalid alpha {alpha}")
                        self.ranks.add(a_shape[0])
                        pairs += 1
            self.metadata = f.metadata() or {}
        print(
            f"[H3 Turbo LoRA] validated {pairs} pairs; ranks={sorted(self.ranks)}; "
            f"strength={self.strength:g}; streaming 50 DiT blocks",
            flush=True,
        )

    def load_block(self, index: int, device: torch.device) -> dict:
        if not 0 <= index < NUM_BLOCKS:
            raise IndexError(f"DiT LoRA block out of range: {index}")
        prefix = f"diffusion_model.blocks.{index}"
        loaded = {}
        with safe_open(str(self.path), framework="pt", device="cpu") as f:
            for target in TARGETS:
                base = f"{prefix}.{target}"
                a = f.get_tensor(base + ".lora_A.weight").to(
                    device=device, dtype=torch.float32
                ).contiguous()
                b = f.get_tensor(base + ".lora_B.weight").to(
                    device=device, dtype=torch.float32
                ).contiguous()
                alpha = float(f.get_tensor(base + ".alpha").float().item())
                if not bool(torch.isfinite(a).all()) or not bool(torch.isfinite(b).all()):
                    raise FloatingPointError(f"Non-finite Turbo LoRA factors in {base}")
                loaded[target] = (a, b, alpha / a.shape[0] * self.strength)
        return loaded

    @staticmethod
    def _linear_delta(x: torch.Tensor, factors, b_override=None):
        a, b, scale = factors
        if b_override is not None:
            b = b_override
        hidden = F.linear(x, a)
        return F.linear(hidden, b) * scale

    @contextmanager
    def inject(self):
        """Temporarily hook the real Q4_K projection function for one model pass."""
        from studio import transformer as transformer_module

        with _PATCH_LOCK:
            original = transformer_module._project_q4k
            state = {"block": 0, "factors": None, "calls": 0}

            def hooked(x, tensor, out_features, in_features, name, row_tile):
                output = original(x, tensor, out_features, in_features, name, row_tile)
                if name == "QKV":
                    if state["factors"] is not None:
                        raise RuntimeError("Turbo LoRA block was not fully consumed.")
                    state["factors"] = self.load_block(state["block"], x.device)
                    a, b, scale = state["factors"]["attn.qkv_proj"]
                    if b.shape[0] != 3 * INNER:
                        raise ValueError("Turbo LoRA fused QKV B has invalid dimensions.")
                    low_rank = F.linear(x, a)
                    for part_index, part in enumerate(b.split(INNER, dim=0)):
                        delta = F.linear(low_rank, part) * scale
                        output[:, part_index * INNER:(part_index + 1) * INNER].add_(delta)
                        del delta
                    del low_rank
                else:
                    factors = state["factors"]
                    if factors is None:
                        raise RuntimeError(f"Turbo LoRA factors missing before {name}.")
                    mapping = {
                        "attention output": "attn.out_proj",
                        "MLP-FC1": "mlp.fc1",
                        "MLP-FC2": "mlp.fc2",
                    }
                    target = mapping.get(name)
                    if target is None:
                        raise RuntimeError(f"Unexpected transformer projection hook: {name}")
                    delta = self._linear_delta(x, factors[target])
                    if delta.shape != output.shape:
                        raise RuntimeError(
                            f"{target} LoRA shape {tuple(delta.shape)} != {tuple(output.shape)}"
                        )
                    output.add_(delta)
                    del delta
                    if name == "MLP-FC2":
                        for a, b, _scale in factors.values():
                            del a, b
                        state["factors"] = None
                        state["block"] += 1
                        state["calls"] += 1
                        del factors
                        if state["block"] % 4 == 0:
                            gc.collect()
                return output

            transformer_module._project_q4k = hooked
            try:
                yield
                if state["block"] != NUM_BLOCKS or state["factors"] is not None:
                    raise RuntimeError(
                        f"Turbo LoRA applied to {state['block']}/{NUM_BLOCKS} DiT blocks."
                    )
            finally:
                transformer_module._project_q4k = original
                if state["factors"] is not None:
                    state["factors"].clear()
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()


__all__ = ["H3ComfyTurboLoRA", "DEFAULT_PATH"]
