"""End-to-end text conditioning smoke test for PyCharm.

Runs the proven Qwen3-VL + ClipProj encoder, unloads Qwen, then applies the
current FL2VA GGUF condition_proj and both token-refiner blocks.
"""
from pathlib import Path
import time
import torch

from studio.text_encoder import encode_prompt
from studio.text_conditioning import refine_text_embeddings

MODELS = Path(r"C:\Users\User\PycharmProjects\pythonProject\models")
QWEN_PATH = MODELS / "text_encoders" / "Qwen3VL-4B-Instruct-Q4_K_M.gguf"
CLIP_PROJECTION_PATH = MODELS / "clip_projections" / "mmh3-4b-ClipProj-v3.1.safetensors"
H3_GGUF_PATH = MODELS / "diffusion_models" / "minimax_h3_fl2va_pruned-Q4_K.gguf"
PROMPT = "A cinematic wide shot of a coastal city at sunrise, waves moving along the shore."

def main():
    start = time.perf_counter()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required.")
    print(f"[0.0s] GPU={torch.cuda.get_device_name(0)} | FL2VA text-conditioning test", flush=True)

    print("[...] Stage 1/2: Qwen3-VL + learned ClipProj; unload encoder after encoding.", flush=True)
    encoded = encode_prompt(
        PROMPT, QWEN_PATH, CLIP_PROJECTION_PATH,
        unload_after_encode=True, n_gpu_layers=-1,
    )
    print(f"[{time.perf_counter()-start:.1f}s] Encoder output={tuple(encoded.shape)}", flush=True)

    print(f"[{time.perf_counter()-start:.1f}s] Stage 2/2: condition_proj + two GGUF token refiners.", flush=True)
    refined = refine_text_embeddings(encoded, H3_GGUF_PATH, device="cuda")
    if refined.ndim != 3 or refined.shape[0] != 1 or refined.shape[-1] != 5376:
        raise AssertionError(f"Unexpected refined output shape: {tuple(refined.shape)}")
    if refined.device.type != "cpu" or refined.dtype != torch.float32:
        raise AssertionError(f"Expected CPU FP32, got {refined.device}/{refined.dtype}")
    if not torch.isfinite(refined).all().item():
        raise FloatingPointError("Refined conditioning contains NaN or Inf.")
    print(
        f"[{time.perf_counter()-start:.1f}s] FULL TEXT-CONDITIONING PASS | "
        f"shape={tuple(refined.shape)} rms={refined.square().mean().sqrt().item():.5g} "
        f"max_abs={refined.abs().max().item():.5g}",
        flush=True,
    )

if __name__ == "__main__":
    main()
