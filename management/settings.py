"""Central configuration for MiniMax-H3 FL2VA models and generation defaults.

Override any path with its matching environment variable. Keep model assets
outside this repository; no checkpoint is downloaded or copied automatically.
"""
from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

# Root containing the user's shared model folders.
MODELS_DIR = Path(os.getenv(
    "H3_MODELS_DIR",
    r"C:\Users\User\PycharmProjects\pythonProject\models",
)).expanduser()

# Primary pruned FL2VA diffusion checkpoint.
DIFFUSION_MODEL_PATH = Path(os.getenv(
    "H3_DIFFUSION_MODEL",
    str(MODELS_DIR / "diffusion_models" / "minimax_h3_fl2va_pruned-Q4_K.gguf"),
)).expanduser()

# Optional four-step FL2V Turbo LoRA.
TURBO_LORA_PATH = Path(os.getenv(
    "H3_TURBO_LORA",
    str(MODELS_DIR / "loras" / "minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors"),
)).expanduser()

# Prompt encoder and projection.
TEXT_ENCODER_PATH = Path(os.getenv(
    "H3_TEXT_ENCODER",
    str(MODELS_DIR / "text_encoders" / "Qwen3VL-4B-Instruct-Q4_K_M.gguf"),
)).expanduser()
CLIP_PROJECTION_PATH = Path(os.getenv(
    "H3_CLIP_PROJECTION",
    str(MODELS_DIR / "clip_projections" / "mmh3-4b-ClipProj-v3.1.safetensors"),
)).expanduser()

# Proven checkpoint filenames from the working reference repository.
# Environment overrides remain available for alternate model locations.
VIDEO_VAE_PATH = Path(os.getenv(
    "H3_VIDEO_VAE",
    str(MODELS_DIR / "vae" / "minimax_h3_lightvae_lite_vae_int8_convrot.safetensors"),
)).expanduser()
AUDIO_VAE_PATH = Path(os.getenv(
    "H3_AUDIO_VAE",
    str(MODELS_DIR / "vae" / "minimax_h3_audio_vae_fp32.safetensors"),
)).expanduser()

OUTPUT_DIR = Path(os.getenv(
    "H3_OUTPUT_DIR",
    str(Path(__file__).resolve().parents[1] / "outputs"),
)).expanduser()

# ---------------------------------------------------------------------------
# Generation defaults (defaults only; callers can override per generation)
# ---------------------------------------------------------------------------

DEFAULT_WIDTH = 512
DEFAULT_HEIGHT = 288
DEFAULT_FPS = 24
DEFAULT_FRAMES = 124
DEFAULT_DURATION_SECONDS = 5
MIN_DURATION_SECONDS = 1
MAX_DURATION_SECONDS = 20
DEFAULT_STEPS = 8
MIN_STEPS = 1
MAX_STEPS = 20
DEFAULT_SAMPLER = "res_multistep"
SUPPORTED_SAMPLERS = ("res_multistep", "euler")

VIDEO_FLOW_SHIFT = 12.0
AUDIO_FLOW_SHIFT = 3.0
AUDIO_SAMPLE_RATE = 32_000
AUDIO_LATENT_RATE = 40

# Streaming/memory defaults. These are tunable, not architecture limits.
TRANSFORMER_ROW_TILE = 512
ATTENTION_QUERY_TILE = 128
TRANSFORMER_CLEANUP_INTERVAL = 4
OUTPUT_HEAD_ROW_TILE = 8
# Experimental host-side AdaLN cache is opt-in until real-generation speed is demonstrated.
ADALN_CACHE_MAX_MIB = max(0, int(os.getenv("H3_ADALN_CACHE_MIB", "0")))
# Experimental fused FP32 RMSNorm + AdaLN kernel; keep disabled until GPU parity/speed tests pass.
FUSED_RMSNORM_ADALN = os.getenv("H3_FUSED_RMSNORM_ADALN", "0").strip().lower() in ("1", "true", "yes", "on")


def validate_steps(steps: int) -> int:
    """Validate the agreed user-configurable denoising range."""
    if isinstance(steps, bool) or not isinstance(steps, int):
        raise TypeError("steps must be an integer")
    if not MIN_STEPS <= steps <= MAX_STEPS:
        raise ValueError(f"steps must be from {MIN_STEPS} through {MAX_STEPS}")
    return steps


def validate_sampler(sampler: str) -> str:
    """Normalize and validate a scheduler selection."""
    name = str(sampler).strip().lower()
    if name not in SUPPORTED_SAMPLERS:
        raise ValueError(f"sampler must be one of {SUPPORTED_SAMPLERS}")
    return name


def validate_model_paths(*, require_vae: bool = False) -> dict[str, Path]:
    """Return configured paths and fail clearly for missing required assets."""
    required = {
        "diffusion_model": DIFFUSION_MODEL_PATH,
        "text_encoder": TEXT_ENCODER_PATH,
        "clip_projection": CLIP_PROJECTION_PATH,
    }
    if require_vae:
        required.update({
            "video_vae": VIDEO_VAE_PATH,
            "audio_vae": AUDIO_VAE_PATH,
        })
    missing = {name: path for name, path in required.items() if not path.is_file()}
    if missing:
        details = "\n".join(f"  {name}: {path}" for name, path in missing.items())
        raise FileNotFoundError(f"Missing MiniMax-H3 model files:\n{details}")
    return required


__all__ = [
    "MODELS_DIR", "DIFFUSION_MODEL_PATH", "TURBO_LORA_PATH", "TEXT_ENCODER_PATH",
    "CLIP_PROJECTION_PATH", "VIDEO_VAE_PATH", "AUDIO_VAE_PATH",
    "OUTPUT_DIR", "DEFAULT_WIDTH", "DEFAULT_HEIGHT", "DEFAULT_FPS",
    "DEFAULT_FRAMES", "DEFAULT_DURATION_SECONDS", "MIN_DURATION_SECONDS", "MAX_DURATION_SECONDS",
    "DEFAULT_STEPS", "MIN_STEPS", "MAX_STEPS",
    "DEFAULT_SAMPLER", "SUPPORTED_SAMPLERS", "VIDEO_FLOW_SHIFT",
    "AUDIO_FLOW_SHIFT", "AUDIO_SAMPLE_RATE", "AUDIO_LATENT_RATE",
    "TRANSFORMER_ROW_TILE", "ATTENTION_QUERY_TILE",
    "TRANSFORMER_CLEANUP_INTERVAL", "OUTPUT_HEAD_ROW_TILE", "ADALN_CACHE_MAX_MIB",
    "FUSED_RMSNORM_ADALN",
    "validate_steps", "validate_sampler", "validate_model_paths",
]
