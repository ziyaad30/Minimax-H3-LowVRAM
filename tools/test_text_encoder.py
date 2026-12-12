"""PyCharm smoke test for the standalone H3 Qwen3-VL + ClipProj encoder."""
from pathlib import Path
import time
import torch

from studio.text_encoder import encode_prompt, close_cached_encoder

ROOT = Path(__file__).resolve().parents[1]
MODELS = Path(r"C:\Users\User\PycharmProjects\pythonProject\models")
QWEN_PATH = MODELS / "text_encoders" / "Qwen3VL-4B-Instruct-Q4_K_M.gguf"
CLIP_PROJECTION_PATH = MODELS / "clip_projections" / "mmh3-4b-ClipProj-v3.1.safetensors"
PROMPT = "A cinematic wide shot of a coastal city at sunrise, waves moving along the shore."

def main():
    started = time.perf_counter()
    print("[0.0s] Loading proven Qwen3-VL + ClipProj conditioning path...", flush=True)
    conditioning = encode_prompt(
        PROMPT,
        QWEN_PATH,
        CLIP_PROJECTION_PATH,
        unload_after_encode=True,
        n_gpu_layers=-1,
    )
    elapsed = time.perf_counter() - started
    if conditioning.ndim != 3 or conditioning.shape[0] != 1 or conditioning.shape[-1] != 5120:
        raise AssertionError(f"Unexpected conditioning shape: {tuple(conditioning.shape)}")
    if conditioning.device.type != "cpu" or conditioning.dtype != torch.float32:
        raise AssertionError(f"Expected CPU FP32 output, got {conditioning.device}/{conditioning.dtype}")
    if not torch.isfinite(conditioning).all().item():
        raise FloatingPointError("Conditioning contains NaN or Inf.")
    print(
        f"[{elapsed:.1f}s] TEXT ENCODER PASS | shape={tuple(conditioning.shape)} "
        f"dtype={conditioning.dtype} device={conditioning.device} "
        f"rms={conditioning.square().mean().sqrt().item():.5g} "
        f"max_abs={conditioning.abs().max().item():.5g}",
        flush=True,
    )
    del conditioning
    close_cached_encoder()

if __name__ == "__main__":
    main()
