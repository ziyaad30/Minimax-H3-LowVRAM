"""Standalone low-VRAM MiniMax H3 INT8 ConvRot video decoder."""
from __future__ import annotations
import gc
import types
from pathlib import Path
import numpy as np
import torch
from .h3_native.vae import load_h3_video_vae, token_ids, unpatch_rows
from .memory import cuda_memory_snapshot, host_memory_snapshot

DTYPE = torch.float16

def _streaming_decoder_forward(self, x, full_dims=None, offset=None):
    """Run with CPU-resident weights, staging one transformer block on CUDA.

    full_dims/offset keep tiled decoder RoPE coordinates aligned to the full latent grid.
    """
    batch, _, frames, height, width = x.shape
    device = torch.device("cuda:0")
    x = x.to(device=device, dtype=DTYPE)
    self.x_embedder.to(device=device)
    try:
        hidden = self.x_embedder(x.flatten(2).transpose(1, 2))
    finally:
        self.x_embedder.to(device="cpu")
    num_patches = hidden.shape[1]
    registers = self.register_tokens.to(device=device, dtype=hidden.dtype).expand(batch, -1, -1)
    hidden = torch.cat([hidden, registers, torch.zeros_like(hidden[:, :1, :])], dim=1)
    del registers
    self.pos_embed.to(device=device)
    try:
        # Match ViTDecoder.forward exactly: this H3 decoder uses 2D
        # spatial RoPE, not temporal+spatial coordinates. Including the
        # singleton temporal axis corrupts the rotary positions and produces
        # a visibly tiled/repeated image.
        axes = self.pos_embed.axes
        dims = (frames, height, width)[-axes:]
        rope_full_dims = None if full_dims is None else tuple(full_dims[-axes:])
        rope_offset = None if offset is None else tuple(offset[-axes:])
        ids = token_ids(dims, device, torch.float32,
                        full_dims=rope_full_dims, offset=rope_offset)
        suffix = torch.zeros(1 + self.num_register_tokens, axes, device=device, dtype=ids.dtype)
        rope = self.pos_embed(torch.cat([ids, suffix], dim=0))
    finally:
        self.pos_embed.to(device="cpu")
    del ids, suffix
    total = len(self.transformer_blocks)
    for index, block in enumerate(self.transformer_blocks):
        print(f"\r[H3 VAE] Decoder block {index + 1}/{total}", end="", flush=True)
        block.to(device=device)
        try:
            hidden = block(hidden, rope)
        finally:
            block.to(device="cpu")
    print(flush=True)
    del rope
    self.norm_out.to(device=device)
    try:
        hidden = self.norm_out(hidden)
    finally:
        self.norm_out.to(device="cpu")
    self.proj_out.to(device=device)
    try:
        rows = self.proj_out(hidden)[:, :num_patches]
    finally:
        self.proj_out.to(device="cpu")
    del hidden
    return unpatch_rows(rows, frames, height, width, self.out_channels,
                        self.patch_size_t, self.patch_size)

def _streaming_decode_pixels(self, z, full_dims=None, offset=None):
    device = torch.device("cuda:0")
    self.post_quant_conv.to(device=device)
    try:
        z = self.post_quant_conv(z.to(device=device, dtype=DTYPE))
    finally:
        self.post_quant_conv.to(device="cpu")
    return self.decoder(z, full_dims=full_dims, offset=offset)

class H3VideoDecoder:
    """CPU-resident H3 VAE; stage only the active transformer block on CUDA."""
    def __init__(self, checkpoint: str | Path):
        if not torch.cuda.is_available():
            raise RuntimeError("H3 video VAE decoding requires CUDA.")
        self.checkpoint = Path(checkpoint).expanduser().resolve()
        if not self.checkpoint.is_file():
            raise FileNotFoundError(f"H3 video VAE checkpoint not found: {self.checkpoint}")
        print(f"[H3 VAE] Loading INT8 ConvRot decoder: {self.checkpoint}", flush=True)
        # Keep the complete checkpoint-backed decoder resident in system RAM.
        # During inference, stage one already-loaded transformer block at a time
        # to CUDA, matching the original CPU-resident VAE execution strategy.
        self.model = load_h3_video_vae(str(self.checkpoint), device="cpu", dtype=DTYPE)
        self.model.decoder.forward = types.MethodType(_streaming_decoder_forward, self.model.decoder)
        self.model._decode_pixels = types.MethodType(_streaming_decode_pixels, self.model)
        self._closed = False
        self.last_cuda_memory = {"available": False}
        self.last_host_memory = {"available": False}
        print(
            f"[H3 VAE] Ready; {len(self.model.decoder.transformer_blocks)} transformer "
            "blocks are CPU-resident and will be staged to CUDA one at a time.",
            flush=True,
        )

    @torch.inference_mode()
    def decode(self, video_latent: torch.Tensor) -> torch.Tensor:
        if self._closed: raise RuntimeError("H3 video decoder is closed.")
        if video_latent.ndim != 5 or video_latent.shape[0] != 1 or video_latent.shape[1] != 24:
            raise ValueError(f"Expected video latent [1,24,T,H,W], got {tuple(video_latent.shape)}")
        if not bool(torch.isfinite(video_latent).all().item()):
            raise ValueError("Video latent contains NaN or Inf.")
        expected = self.model.decode_output_shape(tuple(video_latent.shape))
        latent_cpu = video_latent.detach().to(device="cpu", dtype=torch.float32)
        cuda_memory_snapshot(reset_peak=True)
        frames = []
        for decoded in self.model.decode_to_pixel_frames(latent_cpu):
            chunk = decoded[0].detach().to(device="cpu", dtype=torch.float32)
            chunk = ((chunk.permute(1, 2, 3, 0) + 1.0) * 0.5).clamp_(0.0, 1.0)
            frames.append(chunk)
            del chunk, decoded
        torch.cuda.synchronize()
        video = torch.cat(frames, dim=0)
        self.last_cuda_memory = cuda_memory_snapshot()
        self.last_host_memory = host_memory_snapshot()
        wanted = (expected[2], expected[3], expected[4], 3)
        if tuple(video.shape) != wanted:
            raise RuntimeError(f"Unexpected H3 VAE output {tuple(video.shape)}; expected {wanted}.")
        if not bool(torch.isfinite(video).all().item()):
            raise RuntimeError("Decoded H3 video contains NaN or Inf.")
        del latent_cpu, frames
        gc.collect()
        torch.cuda.empty_cache()
        return video

    def close(self):
        if self._closed: return
        self._closed = True
        self.model = None
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()


