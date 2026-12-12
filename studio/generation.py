"""Real MiniMax-H3 FL2VA generation and media assembly.

VAEs are imported and loaded only after joint denoising and transformer close.
No intermediate latent files are written.
"""
from __future__ import annotations

import gc
import secrets
import shutil
import subprocess
import threading
import time
import wave
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from management.settings import (
    DIFFUSION_MODEL_PATH, TEXT_ENCODER_PATH, CLIP_PROJECTION_PATH,
    VIDEO_VAE_PATH, AUDIO_VAE_PATH, OUTPUT_DIR, DEFAULT_WIDTH, DEFAULT_HEIGHT,
    DEFAULT_FPS, DEFAULT_DURATION_SECONDS, DEFAULT_STEPS, DEFAULT_SAMPLER,
    MIN_DURATION_SECONDS, MAX_DURATION_SECONDS, AUDIO_LATENT_RATE,
    VIDEO_FLOW_SHIFT, AUDIO_FLOW_SHIFT, validate_steps, validate_sampler,
)
from studio.memory import host_memory_snapshot, cuda_memory_snapshot


def _check_cancel(cancel: threading.Event) -> None:
    if cancel.is_set():
        raise InterruptedError("Generation cancelled")


def _emit(callback: Callable[[dict], object] | None, event: dict) -> None:
    if callback is not None:
        callback(event)


def _validate_request(request: dict) -> dict:
    prompt = str(request.get("prompt", "")).strip()
    if not prompt:
        raise ValueError("Enter a prompt before generating.")
    if len(prompt) > 12000:
        raise ValueError("Prompt is too long (maximum 12,000 characters).")

    def integer(name: str, default: int) -> int:
        value = request.get(name, default)
        if isinstance(value, bool):
            raise ValueError(f"{name} must be a whole number.")
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            raise ValueError(f"{name} must be a whole number.") from None
        if str(value).strip() not in (str(parsed), f"{parsed}.0"):
            raise ValueError(f"{name} must be a whole number.")
        return parsed

    width = integer("width", DEFAULT_WIDTH)
    height = integer("height", DEFAULT_HEIGHT)
    fps = integer("fps", DEFAULT_FPS)
    duration = integer("duration", DEFAULT_DURATION_SECONDS)
    steps = validate_steps(integer("steps", DEFAULT_STEPS))
    sampler = validate_sampler(request.get("sampler", DEFAULT_SAMPLER))
    seed = integer("seed", -1)

    if width < 64 or height < 64 or width % 32 or height % 32:
        raise ValueError("Width and height must be at least 64 and multiples of 32.")
    if not MIN_DURATION_SECONDS <= duration <= MAX_DURATION_SECONDS:
        raise ValueError(f"Duration must be from {MIN_DURATION_SECONDS} through {MAX_DURATION_SECONDS} seconds.")
    if fps != DEFAULT_FPS:
        raise ValueError(f"This build currently supports {DEFAULT_FPS} FPS.")
    if seed < -1 or seed > 2**31 - 1:
        raise ValueError("Seed must be -1 (random) or a value from 0 to 2147483647.")

    return {
        "prompt": prompt, "width": width, "height": height, "fps": fps,
        "duration": duration, "steps": steps, "sampler": sampler, "seed": seed,
    }


def _write_video_pipe(video: torch.Tensor, path: Path, width: int, height: int, fps: int,
                      cancel: threading.Event) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("FFmpeg was not found. Install FFmpeg and add it to PATH.")
    if tuple(video.shape[1:]) != (height, width, 3):
        raise RuntimeError(f"Decoded video dimensions are unexpected: {tuple(video.shape)}")
    command = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
        "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264",
        "-preset", "ultrafast", "-crf", "18", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(path),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL)
    try:
        assert process.stdin is not None
        for index in range(video.shape[0]):
            _check_cancel(cancel)
            frame = (video[index].clamp(0, 1).mul(255).round()
                     .to(torch.uint8).contiguous().numpy())
            process.stdin.write(frame.tobytes())
            del frame
        process.stdin.close()
        code = process.wait()
        if code:
            raise RuntimeError(f"FFmpeg video encoding failed (exit code {code}).")
    except Exception:
        if process.poll() is None:
            process.kill()
            process.wait()
        raise
    finally:
        if process.stdin and not process.stdin.closed:
            process.stdin.close()


def generate_video(request: dict, cancel: threading.Event,
                   progress: Callable[[dict], object] | None = None) -> dict:
    """Run the complete Qwen → joint FL2VA → Video/Audio VAE → MP4 pipeline."""
    cfg = _validate_request(request)
    started = time.perf_counter()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for MiniMax-H3 generation.")
    if not shutil.which("ffmpeg"):
        raise RuntimeError("FFmpeg was not found. Install FFmpeg and add it to PATH.")
    required = {
        "diffusion model": DIFFUSION_MODEL_PATH,
        "Qwen text encoder": TEXT_ENCODER_PATH,
        "ClipProj": CLIP_PROJECTION_PATH,
        "Video VAE": VIDEO_VAE_PATH,
        "Audio VAE": AUDIO_VAE_PATH,
    }
    missing = [f"{name}: {path}" for name, path in required.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing model files:\n" + "\n".join(missing))
    _check_cancel(cancel)

    from studio.h3_native.vae import TemporalPlan, snap_frames

    requested_frames = cfg["duration"] * cfg["fps"]
    actual_target_frames = snap_frames(requested_frames, upward=False)
    plan = TemporalPlan.of_frames(actual_target_frames)
    actual_target_frames = plan.frames
    video_shape = (1, 24, plan.latent_t, cfg["height"] // 16, cfg["width"] // 16)
    audio_t = max(1, round(actual_target_frames / cfg["fps"] * AUDIO_LATENT_RATE))
    audio_shape = (2, 32, audio_t)
    seed = cfg["seed"] if cfg["seed"] >= 0 else secrets.randbelow(2**31)
    cfg["resolved_seed"] = seed

    def report(stage: str, message: str, percent: int, **extra) -> None:
        _emit(progress, {
            "stage": stage, "message": message, "percent": max(0, min(99, percent)),
            "elapsed": time.perf_counter() - started, **extra,
        })

    report("validate", "Preparing model and video geometry", 1,
           requested_frames=requested_frames, planned_frames=actual_target_frames,
           actual_seconds=round(actual_target_frames / cfg["fps"], 3),
           latent_t=plan.latent_t, seed=seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(seed)
    np.random.seed(seed)
    generator = torch.Generator(device="cpu").manual_seed(seed)

    _check_cancel(cancel)
    report("text", "Encoding prompt with Qwen3-VL + ClipProj", 2)
    from studio.text_encoder import encode_prompt, close_cached_encoder
    text_states = encode_prompt(
        cfg["prompt"], TEXT_ENCODER_PATH, CLIP_PROJECTION_PATH,
        unload_after_encode=True, n_gpu_layers=-1,
    )
    close_cached_encoder()
    gc.collect()
    _emit(progress, {"stage": "memory", "message": "Qwen encoder closed",
                     "memory": host_memory_snapshot(), "cuda": cuda_memory_snapshot()})

    _check_cancel(cancel)
    report("conditioning", "Applying H3 conditioning projection", 4)
    from studio.text_conditioning import refine_text_embeddings
    text_embeddings = refine_text_embeddings(text_states, DIFFUSION_MODEL_PATH, device="cuda")
    del text_states
    gc.collect()
    torch.cuda.empty_cache()

    video_noise = torch.randn(video_shape, generator=generator)
    audio_noise = torch.randn(audio_shape, generator=generator)
    torch.cuda.reset_peak_memory_stats()

    total_blocks = cfg["steps"] * 50
    accumulated_forward_seconds = 0.0
    current_progress_step = 0
    current_step_elapsed = 0.0

    def model_progress(event: dict):
        nonlocal accumulated_forward_seconds, current_progress_step, current_step_elapsed
        if cancel.is_set():
            return False
        stage = event.get("stage")
        if stage == "memory_trim":
            block = int(event.get("block", 0))
            step = int(event.get("step", 1))
            completed = (step - 1) * 50 + block
            report("trim", f"Memory trim after step {step}/{cfg['steps']} block {block}/50",
                   5 + int(completed / total_blocks * 70),
                   step=step, steps=cfg["steps"], block=block, blocks=50,
                   completed_blocks=completed, total_blocks=total_blocks,
                   detail=event.get("report", ""))
        elif stage == "transformer_block":
            block = int(event.get("block", 0))
            step = int(event.get("step", 1))
            if step > current_progress_step:
                if current_progress_step and current_step_elapsed > 0:
                    accumulated_forward_seconds += current_step_elapsed
                current_progress_step = step
                current_step_elapsed = 0.0
            current_step_elapsed = max(
                current_step_elapsed, float(event.get("total_elapsed_s") or 0.0)
            )
            completed = min(total_blocks, (step - 1) * 50 + block)
            elapsed_blocks = accumulated_forward_seconds + current_step_elapsed
            average_block_seconds = elapsed_blocks / max(1, completed)
            eta_seconds = max(0.0, (total_blocks - completed) * average_block_seconds)
            report("transformer",
                   f"Step {step}/{cfg['steps']} · transformer block {block}/50",
                   5 + int(completed / total_blocks * 70),
                   step=step, steps=cfg["steps"], block=block, blocks=50,
                   completed_blocks=completed, total_blocks=total_blocks,
                   eta_seconds=round(eta_seconds),
                   block_elapsed=event.get("elapsed_s"),
                   total_elapsed=round(elapsed_blocks, 2),
                   cuda_allocated_mib=event.get("cuda_mib"))
        elif stage == "model_forward_complete":
            step = int(event.get("step", 0))
            completed = min(total_blocks, step * 50)
            report("denoise", f"Denoising step {step}/{cfg['steps']} complete",
                   5 + int(completed / total_blocks * 70),
                   step=step, steps=cfg["steps"], block=50, blocks=50,
                   completed_blocks=completed, total_blocks=total_blocks)
        return True

    report("denoise", "Starting joint video + audio denoising", 5,
           step=0, steps=cfg["steps"])
    model = None
    try:
        from studio.model_forward import H3ModelForward
        from studio.sampler import JointFlowSampler
        with H3ModelForward(
            text_embeddings, video_shape, audio_shape,
            model_path=DIFFUSION_MODEL_PATH, progress_callback=model_progress,
        ) as model:
            del text_embeddings
            gc.collect()
            torch.cuda.empty_cache()
            result = JointFlowSampler(
                video_shift=VIDEO_FLOW_SHIFT, audio_shift=AUDIO_FLOW_SHIFT,
            ).sample(
                video_noise, audio_noise, model, steps=cfg["steps"],
                sampler=cfg["sampler"], progress_callback=lambda event: (
                    False if cancel.is_set() else (
                        report("denoise",
                               f"Step {event.get('step')}/{event.get('steps')} complete",
                               5 + int(min(total_blocks, int(event.get("step", 0)) * 50) / total_blocks * 70),
                               step=event.get("step"), steps=event.get("steps"),
                               block=50, blocks=50,
                               completed_blocks=min(total_blocks, int(event.get("step", 0)) * 50),
                               total_blocks=total_blocks)
                        if event.get("stage") == "step_complete" else True
                    )
                ),
            )
    finally:
        model = None
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    del video_noise, audio_noise
    gc.collect()
    torch.cuda.empty_cache()
    _check_cancel(cancel)
    _emit(progress, {"stage": "memory", "message": "Transformer closed before VAE load",
                     "memory": host_memory_snapshot(), "cuda": cuda_memory_snapshot()})

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = f"h3_{stamp}_{seed}"
    silent_path = OUTPUT_DIR / f".{stem}_silent.mp4"
    wav_path = OUTPUT_DIR / f".{stem}.wav"
    final_path = OUTPUT_DIR / f"{stem}.mp4"

    video_frames = None
    waveform = None
    try:
        _check_cancel(cancel)
        report("video_vae", "Loading Video VAE and decoding frames", 77)
        from studio.video_vae import H3VideoDecoder
        video_decoder = H3VideoDecoder(VIDEO_VAE_PATH)
        try:
            video_frames = video_decoder.decode(result.video)
            decoded_count = int(video_frames.shape[0])
            _check_cancel(cancel)
            report("encode_video", f"Encoding {decoded_count} decoded frames", 84,
                   decoded_frames=decoded_count)
            _write_video_pipe(video_frames, silent_path, cfg["width"], cfg["height"],
                              cfg["fps"], cancel)
        finally:
            video_decoder.close()
            del video_decoder
            gc.collect()
            torch.cuda.empty_cache()
        del video_frames
        video_frames = None
        gc.collect()

        _check_cancel(cancel)
        report("audio_vae", "Loading Audio VAE and decoding stereo audio", 90)
        from studio.audio_vae import H3AudioDecoder, SAMPLE_RATE
        audio_decoder = H3AudioDecoder(AUDIO_VAE_PATH)
        try:
            audio_input = result.audio.permute(1, 0, 2).unsqueeze(0).contiguous()
            waveform = audio_decoder.decode(audio_input)
            audio_decoder.save_wav(waveform, wav_path)
            audio_samples = int(waveform.shape[-1])
        finally:
            audio_decoder.close()
            del audio_decoder
            gc.collect()
        del audio_input, waveform
        waveform = None
        gc.collect()

        _check_cancel(cancel)
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError("FFmpeg was not found. Install FFmpeg and add it to PATH.")
        report("mux", "Joining generated video and stereo audio", 96)
        command = [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(silent_path), "-i", str(wav_path),
            "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
            "-c:a", "aac", "-b:a", "192k", "-shortest",
            "-movflags", "+faststart", str(final_path),
        ]
        completed = subprocess.run(command, stdout=subprocess.DEVNULL,
                                   stderr=subprocess.PIPE, text=True)
        if completed.returncode:
            raise RuntimeError("FFmpeg audio/video mux failed: " +
                               (completed.stderr or "unknown error")[-1200:])
        silent_path.unlink(missing_ok=True)
        wav_path.unlink(missing_ok=True)
        result_info = {
            "output": str(final_path), "filename": final_path.name,
            "url": f"/outputs/{final_path.name}", "seed": seed,
            "requested_seconds": cfg["duration"],
            "requested_frames": requested_frames,
            "planned_frames": actual_target_frames,
            "planned_seconds": round(actual_target_frames / cfg["fps"], 3),
            "decoded_frames": decoded_count,
            "decoded_seconds": decoded_count / cfg["fps"],
            "audio_samples": audio_samples, "audio_seconds": audio_samples / SAMPLE_RATE,
            "width": cfg["width"], "height": cfg["height"], "fps": cfg["fps"],
            "steps": cfg["steps"], "sampler": cfg["sampler"],
            "elapsed": time.perf_counter() - started,
        }
        report("complete", "Generation complete — MP4 includes stereo audio", 100,
               result=result_info)
        return result_info
    except Exception:
        silent_path.unlink(missing_ok=True)
        wav_path.unlink(missing_ok=True)
        final_path.unlink(missing_ok=True)
        raise
    finally:
        if video_frames is not None:
            del video_frames
        if waveform is not None:
            del waveform
        if "result" in locals():
            del result
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


__all__ = ["generate_video"]
