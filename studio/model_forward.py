"""Production single-evaluation joint FL2VA model forward.

Connects packed latent projections, the streamed 50-block transformer, final
AdaLN/output heads, and latent unpacking. Intended as JointFlowSampler's
model_forward callback; no ComfyUI dependencies or intermediate files.
"""
from __future__ import annotations

import gc
from pathlib import Path
from typing import Callable

import torch

from management.settings import (
    DIFFUSION_MODEL_PATH,
    TRANSFORMER_ROW_TILE,
    ATTENTION_QUERY_TILE,
    OUTPUT_HEAD_ROW_TILE,
    TRANSFORMER_CLEANUP_INTERVAL,
    TRANSFORMER_CUBLASLT_PROJECTIONS,
)
from .packing import (
    build_packed_fl2va,
    assemble_joint_embeddings,
    load_fl2va_input_projections,
    unpatchify_video,
    unpack_audio,
)
from .transformer import H3Transformer
from .output_heads import H3OutputHeads


ProgressCallback = Callable[[dict], object]


class H3ModelForward:
    """Own the GGUF-backed modules and execute one coupled video/audio pass."""

    def __init__(
        self,
        text_embeddings: torch.Tensor,
        video_shape: tuple[int, int, int, int, int],
        audio_shape: tuple[int, int, int],
        *,
        model_path: str | Path = DIFFUSION_MODEL_PATH,
        device: str | torch.device = "cuda",
        progress_callback: ProgressCallback | None = None,
    ) -> None:
        if not torch.cuda.is_available() and torch.device(device).type == "cuda":
            raise RuntimeError("H3ModelForward requires CUDA")
        if text_embeddings.ndim != 3 or text_embeddings.shape[0] != 1:
            raise ValueError("text_embeddings must have shape [1,tokens,5376]")
        if text_embeddings.shape[1] < 1 or text_embeddings.shape[2] != 5376:
            raise ValueError("text_embeddings must contain 1+ tokens of width 5376")
        if not bool(torch.isfinite(text_embeddings).all()):
            raise FloatingPointError("Text embeddings contain NaN/Inf")
        if len(video_shape) != 5 or video_shape[0:2] != (1, 24):
            raise ValueError("video_shape must be [1,24,T,H,W]")
        if len(audio_shape) != 3 or audio_shape[0:2] != (2, 32):
            raise ValueError("audio_shape must be [2,32,T]")
        if video_shape[2] < 1 or video_shape[3] < 2 or video_shape[4] < 2:
            raise ValueError("Invalid video latent geometry")
        if video_shape[3] % 2 or video_shape[4] % 2 or audio_shape[2] < 1:
            raise ValueError("Video H/W must be even and audio T must be positive")

        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(self.model_path)
        self.device = torch.device(device)
        self.text_embeddings = text_embeddings.detach().to(
            device="cpu", dtype=torch.float32
        ).contiguous()
        self.video_shape = tuple(map(int, video_shape))
        self.audio_shape = tuple(map(int, audio_shape))
        self.progress_callback = progress_callback
        self.packed = build_packed_fl2va(
            int(self.text_embeddings.shape[1]),
            self.video_shape[2:],
            self.audio_shape[2],
            audio_channels=self.audio_shape[0],
        )
        self.video_projection = None
        self.audio_projection = None
        self.transformer = None
        self.output_heads = None
        try:
            self.video_projection, self.audio_projection = load_fl2va_input_projections(
                str(self.model_path), device=self.device
            )
            self.transformer = H3Transformer(
                self.model_path,
                row_tile=TRANSFORMER_ROW_TILE,
                query_tile=ATTENTION_QUERY_TILE,
                cleanup_interval=TRANSFORMER_CLEANUP_INTERVAL,
                cublaslt_projections=TRANSFORMER_CUBLASLT_PROJECTIONS,
            )
            self.output_heads = H3OutputHeads(
                str(self.model_path), row_tile=OUTPUT_HEAD_ROW_TILE
            )
        except Exception:
            self.close()
            raise

    @torch.inference_mode()
    def __call__(
        self,
        video_latent: torch.Tensor,
        audio_latent: torch.Tensor,
        sigma_video: float,
        sigma_audio: float,
        step_index: int = 0,
        total_steps: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if tuple(video_latent.shape) != self.video_shape:
            raise ValueError(
                f"Video latent shape changed: expected {self.video_shape}, "
                f"got {tuple(video_latent.shape)}"
            )
        if tuple(audio_latent.shape) != self.audio_shape:
            raise ValueError(
                f"Audio latent shape changed: expected {self.audio_shape}, "
                f"got {tuple(audio_latent.shape)}"
            )
        for name, sigma in (("video", sigma_video), ("audio", sigma_audio)):
            if not 0.0 <= float(sigma) <= 1.0:
                raise ValueError(f"{name} sigma must be in [0,1]")

        hidden = assemble_joint_embeddings(
            self.text_embeddings,
            video_latent,
            audio_latent,
            self.packed,
            video_projection=self.video_projection,
            audio_projection=self.audio_projection,
        )
        def report_step_progress(event: dict):
            if self.progress_callback is None:
                return None
            enriched = dict(event)
            if event.get("stage") in ("transformer_block", "memory_trim"):
                enriched["step"] = int(step_index) + 1
                enriched["steps"] = int(total_steps)
            return self.progress_callback(enriched)

        hidden_out = self.transformer.forward(
            hidden,
            self.packed,
            sigma_video=float(sigma_video),
            sigma_audio=float(sigma_audio),
            progress_callback=report_step_progress if self.progress_callback else None,
        )
        del hidden

        text_len = self.packed["text_len"]
        target_hidden = hidden_out[text_len:]
        timestep_video = 1.0 - float(sigma_video)
        timestep_audio = 1.0 - float(sigma_audio)
        unique_times = sorted({timestep_video, timestep_audio})
        lookup = {value: index for index, value in enumerate(unique_times)}
        audio_rows = self.packed["audio_rows"]
        video_rows = self.packed["video_rows"]
        final_indices = torch.tensor(
            [lookup[timestep_audio]] * audio_rows
            + [lookup[timestep_video]] * video_rows,
            dtype=torch.long,
        )
        final_table = self.output_heads.final_modulation(unique_times)
        final_modulation = final_table.index_select(0, final_indices)
        video_all, audio_all = self.output_heads(target_hidden, final_modulation)

        audio_prediction = unpack_audio(
            audio_all[:audio_rows],
            self.audio_shape[0],
            self.audio_shape[2],
        )
        video_prediction = unpatchify_video(
            video_all[audio_rows:],
            self.video_shape[2:],
        )
        if tuple(video_prediction.shape) != self.video_shape:
            raise RuntimeError("Unpacked video prediction shape mismatch")
        if tuple(audio_prediction.shape) != self.audio_shape:
            raise RuntimeError("Unpacked audio prediction shape mismatch")
        if not bool(torch.isfinite(video_prediction).all()) or not bool(
            torch.isfinite(audio_prediction).all()
        ):
            raise FloatingPointError("Joint model forward produced NaN/Inf")

        if self.progress_callback is not None:
            self.progress_callback({
                "stage": "model_forward_complete",
                "step": int(step_index) + 1,
                "steps": int(total_steps),
                "video_shape": tuple(video_prediction.shape),
                "audio_shape": tuple(audio_prediction.shape),
            })
        del hidden_out, target_hidden, final_table, final_modulation
        del video_all, audio_all
        return video_prediction, audio_prediction

    def close(self) -> None:
        if self.transformer is not None:
            self.transformer.close()
            self.transformer = None
        if self.output_heads is not None:
            self.output_heads.close()
            self.output_heads = None
        self.video_projection = None
        self.audio_projection = None
        self.text_embeddings = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def __enter__(self) -> "H3ModelForward":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()


__all__ = ["H3ModelForward", "ProgressCallback"]
