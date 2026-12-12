# MiniMax-H3 FL2VA — Architecture and Engineering Baseline

## Project rule

This repository is a clean-room inference implementation for MiniMax-H3 FL2VA, designed for low-VRAM Windows systems.

- Do not migrate or reuse the previous LowVRAM-MiniMax-H3 generation pipeline.
- Do not treat previous Q3_K implementations, Q3_K benchmarks, or old engine decisions as the starting point.
- Primary DiT checkpoint target: `minimax_h3_fl2va_pruned-Q4_K.gguf`.
- The GGUF is an external model asset; never commit model weights.
- Preserve joint video/audio denoising and output synchronization.
- No arbitrary hardcoded step limits; reject zero/invalid steps only.
- No intermediate latent/debug writes to disk.
- Keep `main` as the clean baseline. Development happens on `dev/fl2va-from-scratch`.
- No unrequested CI/workflows or unrelated repository infrastructure.

## Verified official FL2VA configuration

Source: MiniMax-AI/MiniMax-H3, `FL2VA/transformer/config.json` and `FL2VA/model_index.json`.

| Property | Value |
|---|---:|
| Transformer class | `MiniMaxH3DiTModel` |
| Transformer blocks | 50 |
| Token-refiner blocks | 2 |
| Hidden size | 5,376 |
| Attention heads | 56 |
| Head dimension | 128 |
| Attention inner width | 7,168 |
| FFN hidden size | 14,336 |
| Video latent channels | 24 |
| Audio latent channels | 32 |
| Video patch size (T,H,W) | (1,2,2) |
| Text conditioning dimension | 5,120 |
| Timestep input dimension | 256 |
| Time embedding hidden size | 5,376 |
| Time embedding dimension | 2,688 |
| AdaLN output features | 96,768 |
| Final AdaLN output features | 10,752 |
| RoPE inverse-frequency length | 16 |
| Norm epsilon | 1e-5 |
| QK norm epsilon | 1e-5 |
| Final norm epsilon | 1e-5 |

Important: attention projection width is 56 × 128 = 7,168, which differs from the 5,376 residual/hidden width. Do not assume standard square Q/K/V projections.

## FL2VA task contract

Official FL2VA partition supports:
- Text-to-audio-video (T2VA), with no image input.
- First/last-frame-to-audio-video (FL2VA), with optional first frame, last frame, or both.
- Joint video and audio output.

Official pipeline metadata specifies independent sigma/flow-shift scales:
- Video: 12.0
- Audio: 3.0

Audio VAE metadata:
- 32 latent channels.
- Stereo output (2 channels).
- 32,000 Hz sample rate.

Video VAE metadata:
- 24 latent channels.
- VAE clip length: 17.
- Spatial tile size: 256.
- Minimum tile overlap: 64.

These values are architectural references, not permission to hardcode runtime limits. Validate all runtime details against the exact checkpoint and official implementation.

## Engineering approach

1. Independently inspect the exact Q4_K GGUF: metadata, tensor names, dimensions, quant types, tensor ordering, and pruned block layout.
2. Reconcile GGUF tensors against the official FL2VA safetensors index/config. Record mappings and intentional omissions.
3. Build small numerical reference tests for quantized tensor decoding and linear operations before building the full model.
4. Implement the DiT block from the verified architecture: normalization, Q/K/V and output projections, QK normalization, multimodal RoPE, joint attention, modality-specific conditioning/AdaLN, and FFN.
5. Preserve the packed/joint video-audio token semantics and the exact scheduler update for each modality.
6. Profile the real execution path before selecting tile sizes, caching policies, block streaming, memory trimming, or attention kernels.
7. Implement text conditioning and both VAEs as independently testable components; orchestrate memory residency deliberately.
8. Add a complete generation path only after component-level parity tests pass.

## Optimization principles

Lessons to apply from Krea 2, without blindly copying its implementation parameters:

- Keep latent and intermediate tensors on the GPU when practical.
- Avoid per-step CPU/NumPy/GPU round-trips.
- Keep file readers and tensor indexes persistent.
- Stream/dequantize large matrices in measured bounded tiles.
- Avoid unnecessary device synchronization and per-block cache clearing.
- Reuse allocations and invariant computations only when profiling proves value and parity is verified.
- Make host-memory trimming configurable and measurable.
- Distinguish host dispatch time from actual GPU execution time.
- Preserve visible progress, elapsed time, ETA, and cancellation in the eventual app.

Do not assume Krea's tile size, quant decoder, cache policy, or memory-trim interval is optimal for H3.

## Initial milestone

**Architecture and checkpoint audit — no generation pipeline yet.**

Deliverables:
- Exact GGUF metadata and tensor inventory.
- Official-to-GGUF tensor mapping report.
- Shape/layout notes for every major DiT submodule.
- Explicit list of unresolved architecture questions.
- Minimal CPU reference tests for Q4_K decoding and representative matrix operations.

No production engine code should be written until the checkpoint audit is complete.
