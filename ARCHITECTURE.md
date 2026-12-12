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
- Develop directly on `main`; do not create development branches unless explicitly requested.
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

## First Q4_K GGUF audit — observed facts

Audit target: `minimax_h3_fl2va_pruned-Q4_K.gguf`.

- File size: 11,420,663,904 bytes (approximately 11.42 GB decimal).
- Tensor count: 532.
- Detected transformer blocks: 50, numbered 0–49.
- Quantization counts: 208 Q4_K, 212 BF16, 102 F16, and 10 F32 tensors.
- The inspected GGUF exposes only three metadata keys: `GGUF.kv_count`, `GGUF.tensor_count`, and `GGUF.version`. The original architecture/configuration must therefore be sourced independently and reconciled by tensor structure.
- Block 0 contains fused `attn.qkv_proj.weight` with GGUF dimensions [5376, 21504]. The output width 21,504 equals 3 × 7,168, consistent with fused Q/K/V over 56 heads × 128 dimensions. Confirm the reader's dimension-order convention before translating every GGUF shape into PyTorch matrix orientation.
- Block 0 `attn.out_proj.weight` is Q4_K with GGUF dimensions [7168, 5376].
- Block 0 FFN weights are Q4_K: `mlp.fc1.weight` [5376, 28672] and `mlp.fc2.weight` [14336, 5376] in GGUF dimension order.
- Block 0 AdaLN projection weight/bias are F16, with dimensions [8, 96768] and [96768].
- The audio patch projection is present: weight [32, 5376] and bias [5376] in GGUF dimension order.

These are observations from the first compact audit, not yet a complete official-to-GGUF mapping. The selected-tensor listing was truncated at 80 entries; do not infer absent tensors from that partial listing. The reported 532 GGUF tensors versus 535 official safetensors index keys is a count difference only, not proof that exactly three parameters were removed: naming, packing, and conversion must be reconciled first.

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

## Confirmed Q4_K checkpoint format: rank-8 pruned AdaLN

The official FL2VA index has 535 tensor names; the audited GGUF has 532. This is explained by the pruned AdaLN representation:

- Four full-format tensors are absent: `time_embedder.proj_in.weight`, `time_embedder.proj_in.bias`, `time_embedder.proj_out.weight`, and `time_embedder.proj_out.bias`.
- They are replaced by `adaln_t_table`, logical shape `[1025, 8]` (GGUF dimension order `[8, 1025]`).
- AdaLN projection weights retain their names but are rank-8 compressed. Block 0 has logical shape `[96768, 8]` (GGUF order `[8, 96768]`).
- The conversion folds the time-embedding curve into the shared table and compresses each per-layer AdaLN projection into the 8-dimensional basis. The runtime interpolates the table over normalized timesteps before applying each layer's projection.

Thus: 535 - 4 + 1 = 532. This is a recognized pruned-rank8 layout, not three unexplained missing tensors. The runtime must implement table interpolation and rank-8 AdaLN; it must not expect the four full-format time-embedding tensors.

Reference for the transformation mechanics: [Wan2GP prune_checkpoint.py](https://github.com/deepbeepmeep/Wan2GP/blob/main/models/minimax_h3/prune_checkpoint.py). This is architecture research only; this project remains a fresh standalone implementation.


## Temporary engineering tools — cleanup required

Everything under `tools/` is development-only. These scripts are for audits, parity checks, and benchmarks; none may be imported, bundled, or invoked by the final Studio application. Before the final app milestone, remove the temporary scripts and retain only any explicitly approved standalone maintenance utility. Current temporary files:

- `tools/inspect_gguf.py`
- `tools/test_adaln_rank8.py`
- `tools/test_q4_k.py`
- `tools/test_q4_k_model.py`
- `tools/test_q4_k_matmul.py`
- `tools/test_q4_k_triton.py`
- `tools/bench_q4_k_fp32.py`
- `tools/bench_q4_k_fp32_chunks.py`
- `tools/bench_block_fp32_residency.py`
- `tools/bench_q4_k_decode_stream.py`
- `tools/bench_q4_k_decoder_numpy.py`
- `tools/bench_q4_k_decoder_direct.py`

The Triton prototype is experimental only and is not part of the selected FP32-first optimization path. Row-chunked decoding did not materially reduce decode time on block 0 (approximately 1.8 seconds for all four Q4_K matrices). A bounded-tile vectorized NumPy decoder achieved exact parity and reduced block-0 four-projection decode time from 1,822 ms to 1,647 ms at 512 output rows (about 9.6%). The next experiment writes unpacked groups directly into the final FP32 output buffer to reduce intermediate allocations. Do not select a decoder until measured on the target machine. Do not select a decoder until measured on the target machine.
