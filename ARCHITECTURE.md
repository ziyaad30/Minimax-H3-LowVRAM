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


## Development test tools

The `tools/` directory is temporary development support only. It is not imported by the standalone engine or final Studio application. Keep this directory deliberately small; add a test only when it protects a current, verified component.

Retained PyCharm-run tests:
- `tools/test_real_embeddings_block0.py` — integrated real text conditioning, real modality input projections and real block-0 weights/AdaLN/RoPE; video/audio latent values remain synthetic.
- `tools/test_text_encoder.py` — isolated Qwen3-VL + ClipProj smoke test.
- `tools/test_fl2va_packing.py` — CPU patchification/packing round-trip and shape test.
- `tools/test_q4_k.py` — independent Q4_K decoder parity reference.
- `tools/test_q4_k_model.py` — sampled real-checkpoint Q4_K decode parity.
- `tools/test_q4_k_matmul.py` — sampled real-checkpoint Q4_K projection parity.

One-off benchmark, tensor-inspection, superseded component-test, and invalid synthetic-stack scripts are removed once their findings are recorded here. Do not recreate them unless a specific unresolved engineering question requires a focused test. Never import, bundle, or invoke these scripts from the production app.

## Q4_K decoder benchmark findings — block 0

All timings below were measured on the target Windows/GTX 1650 system against the four real block-0 Q4_K projection matrices (QKV, output, FFN FC1, FFN FC2). These are decoder microbenchmarks, not full-model or end-to-end generation timings.

### Decoder parity and single-worker baselines

- The independent Q4_K decoder matches `gguf-py` exactly on tested samples and representative matrix operations (maximum absolute error 0).
- Vectorized NumPy bounded-tile decoding at 512 output rows: **1,647 ms** total for the four matrices versus **1,822 ms** for `gguf-py`; exact parity. This remains the best single-worker NumPy result recorded.
- Direct-output NumPy decoding at 512 rows: **2,146 ms** total versus **1,914 ms** for `gguf-py`; exact parity. Writing directly into the final FP32 output buffer was slower and is not selected.
- Earlier streamed Q4_K-to-FP32 tests showed approximately 1.8 seconds of decode time for the four matrices. Changing row tile sizes did not materially reduce decode time.

### Parallel CPU decoding

Latest test: `tools/bench_q4_k_decoder_parallel.py`, four block-0 matrices, 512-row tiles.

| CPU workers | Total decode time |
|---:|---:|
| 1 | 1,904 ms |
| 2 | 1,101 ms |
| 4 | 801 ms |
| 8 | 701 ms |

The test reported identical checksum (`-1.20438`) for all worker counts, exact four-tensor parity, and a finite checksum.

Observed scaling:
- 2 workers: about 1.73× faster than 1 worker.
- 4 workers: about 2.38× faster.
- 8 workers: about 2.72× faster.
- 8 workers is the fastest measured setting so far, but the gain from 4 to 8 workers is smaller than the gain from 1 to 4.

**Current direction:** parallel CPU decoding is the strongest measured path so far. Keep the vectorized NumPy decoder as the verified single-worker reference, and investigate parallelizing its independent output tiles/tensors without changing Q4_K unpacking semantics. Preserve exact parity checks. Benchmark worker counts on the target machine; do not hardcode 8 workers as universally optimal. The direct-output decoder is not selected.

These results support an FP32-first execution experiment: decode quantized tiles on CPU, transfer FP32 tiles for dense CUDA linear operations, and measure the complete projection path including decode, transfer, and compute. They do not yet establish that repeatedly decoding all 50 blocks per denoising step is fast enough. Avoid claiming end-to-end performance from these four-matrix block-0 measurements.


### Parallel decode feeding dense CUDA projections — next measurement

Added `tools/bench_parallel_fp32_projection.py` as the next temporary experiment. It validates the vectorized NumPy decoder against `gguf-py` on a real tile from each of the four block-0 matrices, then sweeps 1/2/4/8 CPU workers while feeding decoded FP32 row tiles into actual CUDA `F.linear` operations. It tests token counts 4 and 64 and reports combined wall time plus a checksum.

The benchmark bounds queued decode work to at most twice the worker count, avoiding an unbounded queue of decoded FP32 tiles. CUDA checksum accumulation is kept on-device and synchronized once per case, rather than forcing a CPU/GPU synchronization for every tile. This measurement is intended to establish whether the CPU decode speedup survives when transfer and dense CUDA compute are included. It remains a block-0 projection benchmark, not a complete transformer-block or generation benchmark.


### Parallel Q4_K decode plus FP32 CUDA projection — measured result

User benchmark: `tools/bench_parallel_fp32_projection.py`, block 0, four real Q4_K matrices, 512 output rows per tile. The decoder passed exact parity against `gguf-py`; peak CUDA allocation was 39.8 MB.

| Tokens | Workers | Combined decode + FP32 CUDA projection |
|---:|---:|---:|
| 4 | 1 | 1,893 ms |
| 4 | 2 | 1,248 ms |
| 4 | 4 | 939 ms |
| 4 | 8 | 846 ms |
| 64 | 1 | 1,839 ms |
| 64 | 2 | 1,303 ms |
| 64 | 4 | 967 ms |
| 64 | 8 | 850 ms |

Checksums were identical across worker counts for each token count (179.05836 at 4 tokens; 16.24637 at 64 tokens). This confirms consistent projection outputs for the tested worker configurations.

Interpretation:
- The CPU decode speedup survives when FP32 transfers and CUDA matrix operations are included.
- At 8 workers, the combined path is about 2.24× faster than 1 worker for 4 tokens and 2.16× faster for 64 tokens.
- Increasing from 4 to 8 workers improves combined time by a further ~10% (939→846 ms at 4 tokens; 967→850 ms at 64 tokens).
- CUDA memory remains very low for this projection-only test (39.8 MB peak).
- These timings cover four projections in one transformer block only. They do not include attention, norms, AdaLN, token refinement, VAEs, conditioning, or all 50 blocks, and must not be extrapolated as full-generation timings.

**Updated optimization decision:** retain vectorized NumPy Q4_K decoding with bounded tiles and parallel CPU workers as the leading measured candidate; 8 workers is the current fastest tested setting on this machine, not a universal hardcoded default. Next, profile/implement the full transformer-block operations around these projections and verify intermediate tensor parity before attempting full generation.


### Follow-on: combined projection benchmark confirmed parallel speedup

The combined CPU-decode + FP32 CUDA projection benchmark passed for both 4 and 64 input tokens. Exact decoder parity passed; per-token-count checksums matched across all worker counts.

| Tokens | 1 worker | 2 workers | 4 workers | 8 workers |
|---:|---:|---:|---:|---:|
| 4 | 1,893 ms | 1,248 ms | 939 ms | **846 ms** |
| 64 | 1,839 ms | 1,303 ms | 967 ms | **850 ms** |

Eight workers delivered approximately 2.24× speedup at 4 tokens and 2.16× at 64 tokens compared with one worker. The 4→8 worker improvement was approximately 9.9% and 12.1%, respectively. Peak CUDA allocation was 39.8 MB. This is strong evidence for parallel CPU decode feeding dense FP32 CUDA projections, but remains limited to four block-0 projections.


### Next correctness gate: complete streamed projection output parity

Added `tools/test_parallel_fp32_projection_parity.py`. It checks every output element from the streamed FP32 CUDA projection path against a NumPy FP32 matrix multiplication reference using the same independently decoded Q4_K tile. It covers all four block-0 projections and both 4-token and 64-token inputs, with an 8-worker decode pool. It reports maximum absolute and relative error and enforces `allclose` tolerances of 2e-4 absolute and relative.

This is a stronger correctness gate than comparing a single aggregate checksum. It validates the complete streamed projection outputs, but does not yet validate the attention/transformer-block composition.


### Complete streamed FP32 projection output parity — passed

User ran `tools/test_parallel_fp32_projection_parity.py` on the four real block-0 Q4_K projections at 4 and 64 tokens using 8 CPU workers.

- All 8 projection/token combinations passed.
- 4,143,104 output values were compared.
- Maximum absolute error: `9.536743e-05`.
- Maximum relative error: `1.877546` (large relative error can occur near zero; the test's absolute+relative `allclose` criterion passed for every output).
- QKV, attention output, FFN FC1, and FFN FC2 all passed.

This validates the streamed FP32 CUDA linear results against NumPy FP32 matrix multiplication for the tested block-0 matrices. It does not validate the complete DiT block or the full model.

### Whole-checkpoint decode benchmark — memory-safety correction

The first all-Q4_K benchmark was stopped by the user when Windows system memory reached approximately 15/15.9 GB. It did not complete, so there are no valid whole-checkpoint throughput results.

The initial design retained a list of NumPy views for every Q4_K tensor and used `Executor.map`, which can eagerly submit the complete tile iterator. Although decoded FP32 outputs were short-lived, this did not provide a sufficiently strict bound on queued work and retained tensor views. Do not rerun that version.

The replacement `tools/bench_all_q4_k_parallel.py` is deliberately memory-bounded:
- Processes one Q4_K tensor at a time instead of retaining a list of every tensor's raw view.
- Uses an explicit bounded-future queue with at most 2 × worker-count tile jobs in flight; it does not use eager `Executor.map`.
- Validates one tile at a time against gguf-py.
- Runs garbage collection and, on Windows, requests process working-set trimming after every 8 tensors and between worker sweeps.
- Never materializes or retains a full FP32 matrix.

This is the H3 adaptation of the Krea 2 periodic block-trimming lesson. The trim interval is a benchmark safety setting, not a final engine policy. For the eventual inference engine, memory trimming should occur at deliberate block boundaries every configurable N blocks, releasing references to temporary host buffers and GPU allocations without disrupting live tensors. Measure RAM before/after trimming; do not blindly clear caches every block.



### Whole-checkpoint Q4_K decode — completed successfully

User ran `tools/bench_all_q4_k_parallel.py` against the complete GGUF on the target Windows system. The benchmark indexed and processed all 208 Q4_K tensors, representing 10.497 GB of quantized data and 20,038,287,360 decoded values. The theoretical expanded FP32 size is 74.648 GB; this was not resident simultaneously.

Correctness:
- All 208 tensors passed the one-tile parity check against gguf-py.
- Maximum absolute decoder error: 0.
- Every worker sweep decoded the same number of values and produced the same checksum: `-18.74870`.
- The run completed in 5.2 minutes without the earlier memory-exhaustion failure.

| CPU workers | Whole-checkpoint decode | Speedup vs 1 worker |
|---:|---:|---:|
| 1 | 123,680 ms | 1.00× |
| 2 | 76,565 ms | 1.62× |
| 4 | 54,155 ms | 2.28× |
| 8 | **48,036 ms** | **2.57×** |

Interpretation:
- Eight workers remain the fastest measured setting on this machine.
- Scaling is sublinear: moving from 4 to 8 workers improves total time by about 11.3%, much less than the gains from 1 to 4 workers.
- The result establishes the full-checkpoint CPU decode cost and proves the bounded benchmark can process all Q4_K data without materializing the 74.648 GB FP32 expansion.
- This remains a decoder throughput benchmark. It does not establish per-step inference time, full-block correctness, or the best runtime scheduling strategy.

**Updated next direction:** stop expanding decoder-only benchmarks. The next engineering gate should measure a realistic block execution schedule: keep the active block's FP32 weights/buffers bounded, overlap CPU decoding with CUDA projection only where safe, and test periodic host-memory trimming at configurable block intervals. Include the non-Q4_K tensors and the attention/norm/AdaLN operations in the eventual block reference path. Do not extrapolate 48 seconds into a generation estimate or decode all 50 blocks afresh on every denoising step without first evaluating caching/residency.


### Next experiment: active-block FP32 cache schedule

Added `tools/bench_block_cache_schedule.py` as the next temporary benchmark. Run it directly in PyCharm on the target Windows/GTX 1650 machine.

It measures a more realistic cache boundary than the earlier single-pass block-residency test:

- Opens the GGUF and locates the four Q4_K projection matrices in block 0.
- Validates one real tile from each matrix against gguf-py before decoding.
- Decodes each matrix into a resident FP32 host array using the exact-parity vectorized NumPy decoder.
- Uses a bounded number of in-flight decode tiles (at most one per worker) and reports Windows working-set and process commit usage after each matrix.
- Sweeps 1/2/4/8 CPU workers, releases the active block between sweeps, and trims host memory before continuing.
- Reloads the block with the fastest measured worker count, then repeats the CUDA projection pass using the same resident FP32 host weights. Each CUDA operation transfers only a 512-row weight tile, keeping GPU residency bounded.
- Reports decode time, resident FP32 bytes, cached projection-pass time for 4 and 64 tokens, peak CUDA allocation, process memory, and elapsed time.

The benchmark is deliberately limited to the four large Q4_K projections. It does not yet execute attention, QK normalization, RoPE, joint video/audio attention, AdaLN, FFN residual composition, or the complete DiT block. Repeated projection passes are a cache-reuse microbenchmark, not denoising steps and not a generation-time estimate. The other block tensors (BF16/F16 norms and rank-8 AdaLN parameters) still need to be integrated into a later reference-block test.

Safety note: the active four-matrix FP32 working set is approximately 1.44 GiB, plus bounded temporary decode tiles and the GGUF mapping. The script releases each worker-sweep allocation before starting the next and reports process memory; stop it if Windows system memory approaches exhaustion. The test is designed to avoid ever expanding the full checkpoint.

**Decision gate:** use this run to determine whether decoding one active block and retaining its FP32 weights is practical, and whether the CPU worker setting remains beneficial at block scale. Do not treat the fastest worker count or cache policy as a final default until the full block path is measured.


### Active-block FP32 cache schedule — measured

User ran `tools/bench_block_cache_schedule.py` successfully on the target GTX 1650 / 16 GB Windows system.

| CPU workers | Decode all four block-0 Q4_K projections |
|---:|---:|
| 1 | 3,224 ms |
| 2 | 1,638 ms |
| 4 | 1,171 ms |
| 8 | **1,092 ms** |

Final reload with 8 workers measured 1,040 ms. Four matrices occupy 1.436 GiB as FP32 host arrays. The bounded tile decoder completed without memory exhaustion.

Resident-weight CUDA projection reuse (three passes averaged):
- 4 tokens: 173 ms per pass
- 64 tokens: 195 ms per pass
- Peak CUDA allocation: 44.5 MiB

Memory observations:
- At full four-matrix residency during worker sweeps, process working set was approximately 1.69–2.19 GiB depending on worker count and allocator/page residency; process commit approximately 2.47 GiB.
- Releasing each sweep allocation and trimming reduced working set to approximately 2 MiB, while process commit remained around 1.0 GiB. This illustrates that Windows working-set trimming does not necessarily release all committed/virtual allocations.
- During final projection reuse: working set 1,835 MiB; process commit 2,772 MiB.
- The active four-matrix FP32 cache is practical on this machine in isolation, but this benchmark does not include Gemma/text conditioning, VAE, video/audio activations, or other model buffers. Full-pipeline memory headroom is not yet established.

Interpretation:
- 8 workers are fastest, but only about 6.7% faster than 4 workers for this block decode. Keep worker count configurable; do not hardcode 8 as universally optimal.
- Reusing resident host weights avoids repeating the approximately 1.04 s decode for every projection pass. The measured projection pass is approximately 0.17–0.20 s for the tested token counts.
- CUDA residency stays tiny because only one 512-row weight tile is transferred at a time.
- This validates decode/cache/projection scheduling for the four large matrices only. It is not a complete transformer block and does not yet validate attention, RoPE, QK normalization, joint video/audio attention, AdaLN, FFN residual composition, or denoising.

**Next engineering gate:** implement a CPU reference for the complete block's non-quantized operations and tensor-shape flow, then integrate the four quantized projections into that reference block with parity tests. Before optimizing whole-model scheduling, determine the exact block operation order and layouts from a trustworthy implementation/checkpoint conversion source. Avoid inventing attention or residual semantics from tensor names alone.


### Authoritative transformer implementation located

The official Hugging Face Diffusers implementation is available at:

- `huggingface/diffusers/src/diffusers/models/transformers/transformer_minimax_h3.py`
- Source URL: https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/transformers/transformer_minimax_h3.py
- Official model configuration: https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/FL2VA/transformer/config.json

The official implementation removes the need to infer block semantics from GGUF tensor names. Its documented architecture and forward path establish:

**Packed sequence**
- One packed sequence contains video, text and audio rows.
- Modality tags are 0=video, 1=text, 2=audio.
- Each row has a timestep index and a 3-axis (t,h,w) rotary position.
- Main transformer attention is full, non-causal self-attention over the packed sequence. There is no cross-attention and no separate per-modality transformer stack.
- Modality-specific behavior comes from input projections, per-row AdaLN selection and separate final video/audio output heads.

**Exact main-block order**
1. Compute six AdaLN modulation tensors: `shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp`.
2. `norm1 = RMSNorm(hidden_states)`.
3. Apply attention modulation: `norm1 * (1 + scale_msa[row]) + shift_msa[row]`.
4. Fused QKV projection; split Q, K and V.
5. Reshape each to [sequence, 56 heads, 128 channels].
6. Apply per-head RMSNorm to Q and K (epsilon 1e-5).
7. Apply 3-axis RoPE to Q and K. The official implementation rotates 96 channels per head (16 frequencies × 3 axes × 2); the remaining 32 head channels pass through unchanged.
8. Full non-causal self-attention over the packed sequence.
9. Flatten heads and apply attention output projection.
10. First gated residual: `x = residual + gate_msa[row] * attention_output`.
11. `norm2 = RMSNorm(x)`, then apply `scale_mlp` and `shift_mlp`.
12. SwiGLU FFN: one fused projection to 2 × 14336; split as `up, gate`, compute `up * SiLU(gate)`, then project 14336 → 5376 (MiniMax/HF Diffusers `SwiGLU.forward`).
13. Second gated residual: `x = residual + gate_mlp[row] * ff_output`.

The block's norm eps and QK norm eps are both 1e-5. Attention inner width is 56 × 128 = 7168, larger than the 5376 residual width. The official source's FFN uses SwiGLU and bias-free projection layers.

**Official top-level forward order**
1. Project video, audio and text input rows independently.
2. Run the two plain pre-norm token-refiner blocks on text, then final text RMSNorm.
3. Scatter text/video/audio embeddings into the packed sequence using their respective index arrays.
4. Build timestep embeddings and row-wise AdaLN indices: `timestep_indices * 3 + token_tags`.
5. Compute 3-axis rotary frequencies/cos/sin from position IDs.
6. Run the 50 shared transformer blocks.
7. Apply final RMSNorm + timestep modulation and separate video/audio output heads.

**Important checkpoint-format distinction**
The official Diffusers class represents the original unpruned AdaLN/time-embedding parameterization. Our GGUF omits the four full `time_embedder.*` tensors and instead uses the already-audited shared rank-8 `adaln_t_table` plus per-block rank-8 projection matrices. The block's six modulation meanings and ordering are established by the official implementation, but the pruned table lookup/projection must use the independently verified conversion logic; do not load the GGUF rank-8 weights as if they were full Diffusers linear weights.

An independent implementation was also located in `thu-ml/TurboDiffusion/turbodiffusion/h3/dit/model.py`; use it only as a secondary cross-check. MiniMax/HF Diffusers is the authority for fused projection semantics and SwiGLU half ordering.

**Next implementation gate**
Create a small-sequence block-0 reference test using the exact official operation order, actual block-0 GGUF tensors and the rank-8 AdaLN path. Validate intermediate shapes, finite values and numerical parity of each projection/attention/FFN stage. Keep sequence length deliberately small for the GTX 1650, but exercise mixed modality tags and positions. This test must remain a temporary `tools/` script and must not be imported by Studio. Do not begin full 50-block inference until block-0 reference behavior passes.


### Real-weight block-0 reference smoke test added

Added `tools/test_block0_reference.py` as a temporary test-only implementation of one real transformer block. It follows the official Diffusers block operation order and uses the already-verified pruned rank-8 AdaLN interpolation/projection path.

The test:
- Loads the real block-0 Q4_K matrices and decodes them into bounded FP32 host arrays using 8 CPU workers and 512-row tiles.
- Loads the actual block-0 RMSNorm and per-head Q/K RMSNorm weights, plus the real `rope.inv_freq`.
- Loads `adaln_t_table` and the block-0 rank-8 AdaLN projection/bias, interpolates at normalized timestep 0.37, and produces the six modality-specific modulation rows.
- Builds a deterministic six-row packed sequence with video, text and audio tags, and distinct 3-axis rotary positions.
- Executes RMSNorm, AdaLN modulation, fused QKV, per-head Q/K RMSNorm, 3-axis RoPE, full non-causal SDPA, attention output projection, gated residual, SwiGLU FC1/FC2, and the second gated residual.
- Streams each large projection to CUDA in 512-output-row tiles; the full FP32 matrices remain in host RAM.
- Checks all major projection outputs and the final block output for expected shapes and finite values, then reports checksum and peak CUDA allocation.

Run this file in PyCharm to perform the first actual block-0 execution using the user's GGUF weights.

**Scope and limitations:** this is a small-sequence real-weight smoke test (6 packed rows), not a comparison against a full BF16 Diffusers checkpoint and not yet a full independent numerical parity proof. It validates that the real GGUF tensors can be assembled into the documented block operations and produce finite outputs. It does not test token refinement, top-level input packing, the 50-block loop, final output heads, VAE, or generation. If it fails, preserve the concise error and stop before implementing the next layer.

The official reference is Hugging Face Diffusers `transformer_minimax_h3.py` (Apache-2.0); an independent TurboDiffusion implementation is used as a structural cross-check. The GGUF rank-8 AdaLN path remains sourced from the previously audited pruning conversion and must not be replaced with the original full time-embedding MLP.


### Block-0 reference test — BF16 loader correction

The first run decoded all four block-0 Q4_K matrices successfully (1.181 s; 1.436 GiB resident FP32 cache), then stopped while loading `blocks.0.norm1.weight`. The loader reported 10,752 elements where 5,376 were expected.

Diagnosis: gguf-py exposes BF16 tensor payloads as raw uint8 storage in this reader path. The previous helper counted each byte as a value, doubling the apparent element count. The tensor shape itself is consistent with the audited 5,376-element RMSNorm vector.

Updated `tools/test_block0_reference.py`:
- Detects BF16 tensors explicitly.
- Reinterprets pairs of little-endian bytes as uint16 BF16 bit patterns.
- Uses a PyTorch BF16 view and converts the values to FP32 on CUDA.
- Checks the decoded BF16 element count before returning.
- Retains the generic path for non-BF16 vector tensors.

This corrects the loader rather than changing the expected model shape. The block-0 reference test has **not yet passed**; rerun it in PyCharm. The next run will also exercise the other BF16 norm vectors, so any additional storage-layout issue will be exposed before proceeding.


### Block-0 real-weight execution — PASS

The corrected `tools/test_block0_reference.py` completed all six phases successfully using the real GGUF block-0 parameters.

User-run result:
```text
active-block decode_ms=1080
H3 block-0 real-weight execution: PASS | seq=6 | modalities=video,text,audio | output=(6, 5376) | checksum=-12574.620167 | peak_vram_mb=42.2
Resident host FP32 projections=1.436 GiB
```

Confirmed in this reference test:
- Four real Q4_K projection matrices decoded into a resident FP32 host cache.
- Real BF16 norm parameters and rank-8 AdaLN parameters loaded successfully.
- Deterministic packed mixed-modality sequence containing video, text and audio tokens.
- Block execution order: RMSNorm -> AdaLN -> QKV -> QK normalization -> RoPE -> scaled dot-product attention.
- Gated SwiGLU FFN executed.
- Output shape `(6, 5376)`, finite output and stable checksum.
- Peak CUDA allocation reported as 42.2 MiB; projection weights remained in 1.436 GiB host FP32 cache.
- Test allocations released at completion.

Scope: this validates the implemented block-0 reference path on a tiny deterministic sequence. It does not yet establish full-model correctness, all 50 blocks, production sequence lengths, token-refiner/final-layer correctness, or end-to-end FL2VA generation.

Next engineering milestone: validate the block implementation against an independent trusted reference where possible, then scale sequence length and modality layout while measuring attention memory, host working set, decode/cache costs and CUDA peak. Keep all temporary validation under `tools/`; do not make the final Studio app depend on these scripts.


### Next validation step — increase mixed-modality sequence length

After the six-token real-weight block-0 smoke test passed, the temporary test was scaled to 64 tokens. The modality tags now use a repeating video/text/audio pattern for arbitrary sequence lengths rather than a six-element hardcoded list. The synthetic position grid was widened to eight columns to avoid repeating the original tiny test layout immediately.

Run `tools/test_block0_reference.py` in PyCharm. This remains a single-block synthetic-input validation; it measures whether attention and streamed projections remain finite at a more meaningful sequence length. Record runtime, peak CUDA VRAM, host working set and checksum. Do not interpret a pass as full FL2VA generation correctness.


### Block-0 sequence scaling — 64 tokens PASS

User-run result for the 64-token mixed video/text/audio sequence:
```text
active-block decode_ms=963
H3 block-0 real-weight execution: PASS | seq=64 | modalities=video,text,audio | output=(64, 5376) | checksum=-140873.414783 | peak_vram_mb=55.3
Resident host FP32 projections=1.436 GiB
```

The six-token and 64-token tests both pass with the same real block-0 Q4_K projection matrices, BF16 norms, rank-8 AdaLN parameters, QK norms, RoPE and gated SwiGLU path. The 64-token run completed in 1.5 seconds total with 55.3 MiB peak CUDA allocation. This remains deterministic synthetic input and is not a full-model correctness result.

Next test increases the packed sequence to 512 tokens to measure attention/activation scaling on the target 4 GB GPU.


### Next block-0 test — 512-token mixed-modality sequence

The temporary reference test is now configured for 512 packed tokens. Modality tags continue cycling video/text/audio, and the synthetic spatial position grid uses 32 columns. The same bounded Q4_K-to-FP32 host cache and real block-0 parameters are retained.

Run `tools/test_block0_reference.py` in PyCharm. Monitor whether SDPA selects a viable CUDA path, peak VRAM, working set and total time. If it fails, capture the exact exception and memory figures; do not reduce model dimensions or silently fall back to a different attention algorithm.


### Block-0 sequence scaling — 512 tokens PASS

User-run result:
```text
active-block decode_ms=924
H3 block-0 real-weight execution: PASS | seq=512 | modalities=video,text,audio | output=(512, 5376) | checksum=-1034605.322983 | peak_vram_mb=188.5
Resident host FP32 projections=1.436 GiB
```

The 512-token real-weight block-0 execution completed in 1.6 seconds total. Peak CUDA allocation was 188.5 MiB, with the same 1.436 GiB active-block FP32 host projection cache. The test still uses deterministic synthetic packed inputs and proves only this isolated block path, not full-model generation.

Next scaling target: 2048 mixed-modality tokens. This provides a stronger attention/activation scaling check while remaining a single-block test.


### Next block-0 test — 2048-token mixed-modality sequence

The temporary reference test is configured for 2048 packed tokens, with video/text/audio modality tags cycling and a 64-column synthetic spatial position grid. It retains the same real block-0 weights, Q4_K-to-FP32 active-block cache, and execution sequence.

Run `tools/test_block0_reference.py` in PyCharm. Record total elapsed time, active-block decode time, peak CUDA allocation, host working set if available, and whether the output remains finite. Stop the run if system memory approaches exhaustion; do not change the sequence length or algorithm during the run.


### Block-0 sequence scaling — 2048 tokens PASS

User-run result:
```text
active-block decode_ms=923
H3 block-0 real-weight execution: PASS | seq=2048 | modalities=video,text,audio | output=(2048, 5376) | checksum=-3981680.202344 | peak_vram_mb=715.2
Resident host FP32 projections=1.436 GiB
```

The 2048-token mixed-modality real-weight block-0 test completed in 2.5 seconds total. Peak CUDA allocation was 715.2 MiB, while the active-block FP32 host projection cache remained 1.436 GiB. Output validation passed. This is still a single isolated transformer block with deterministic synthetic inputs, not full FL2VA inference.

Next scaling target: 4096 tokens. This is a more substantial attention-memory test; watch the GTX 1650's 4 GB VRAM and system RAM. Do not change the attention implementation or silently reduce sequence length if it fails.


### Next block-0 test — 4096-token mixed-modality sequence

The temporary reference test is configured for 4096 packed tokens, with video/text/audio modality tags cycling and a 128-column synthetic spatial position grid. It retains the same real block-0 weights, Q4_K-to-FP32 active-block cache and execution sequence.

Run `tools/test_block0_reference.py` in PyCharm. Monitor CUDA VRAM and system RAM closely. Stop if the run approaches the machine's memory limits; report the final phase and error if it does not complete. Do not reduce the sequence length or substitute a different attention path during the test.


### Block-0 sequence scaling — 4096 tokens PASS

User-run result:
```text
active-block decode_ms=933
H3 block-0 real-weight execution: PASS | seq=4096 | modalities=video,text,audio | output=(4096, 5376) | checksum=-7708977.779591 | peak_vram_mb=1417.5
Resident host FP32 projections=1.436 GiB
```

The 4096-token mixed-modality real-weight block-0 test completed in 3.9 seconds total. Peak CUDA allocation was 1417.5 MiB; active-block FP32 host projections remained 1.436 GiB. The run passed output validation. This remains an isolated block test with deterministic synthetic packed inputs.

Peak VRAM has risen substantially from 715.2 MiB at 2048 tokens to 1417.5 MiB at 4096. Because the target GPU has 4 GiB VRAM, do not jump directly to 8192 tokens. Next use 5120 tokens as a cautious intermediate scaling point.


### Next block-0 test — 5120-token mixed-modality sequence

The temporary reference test is configured for 5120 packed tokens, with video/text/audio modality tags cycling and a 160-column synthetic spatial position grid. All real block-0 weights and the same Q4_K-to-FP32 cache and attention path are retained.

This is deliberately a smaller increment after the 4096-token run reached 1417.5 MiB peak CUDA allocation. Run `tools/test_block0_reference.py` in PyCharm and watch GPU memory and system RAM. Stop if VRAM approaches the 4 GiB device limit or Windows begins paging heavily. Do not change the sequence length or substitute a different attention path during the run.


### Block-0 sequence scaling — 5120 tokens PASS

User-run result:
```text
active-block decode_ms=913
H3 block-0 real-weight execution: PASS | seq=5120 | modalities=video,text,audio | output=(5120, 5376) | checksum=-9581193.303106 | peak_vram_mb=1770.7
Resident host FP32 projections=1.436 GiB
```

The 5120-token mixed-modality real-weight block-0 test completed in 5.0 seconds total. Peak CUDA allocation was 1770.7 MiB, while the active-block FP32 host projection cache remained 1.436 GiB. Output validation passed. This remains an isolated block test with deterministic synthetic inputs, not end-to-end model inference.

Peak CUDA allocation continues to rise with sequence length: 1417.5 MiB at 4096 tokens and 1770.7 MiB at 5120 tokens. Next target is 6144 tokens, a 20% increment. Continue monitoring total GPU use, not only this test's PyTorch peak, because the desktop and CUDA context also consume VRAM.


### Next block-0 test — 6144-token mixed-modality sequence

The temporary reference test is configured for 6144 packed tokens, with video/text/audio modality tags cycling and a 192-column synthetic spatial position grid. It retains the same real block-0 weights, Q4_K-to-FP32 active-block cache and attention implementation.

This is a 20% increment over the 5120-token pass (1770.7 MiB peak CUDA allocation). Run `tools/test_block0_reference.py` in PyCharm. Check total GPU memory in Task Manager or `nvidia-smi` before starting; stop if total use approaches 3.5 GiB, leaving headroom below the 4 GiB device limit. Also watch system RAM and paging.


### Block-0 sequence scaling — 6144 tokens PASS

User-run result:
```text
active-block decode_ms=936
H3 block-0 real-weight execution: PASS | seq=6144 | modalities=video,text,audio | output=(6144, 5376) | checksum=-11077553.902614 | peak_vram_mb=2119.9
Resident host FP32 projections=1.436 GiB
```

The 6144-token mixed-modality real-weight block-0 test completed in 5.2 seconds total. Peak CUDA allocation was 2119.9 MiB; active-block FP32 host projections remained 1.436 GiB. Output validation passed. This is still a single-block test with deterministic synthetic inputs, not full-model inference.

Next target: 7168 tokens (about a 16.7% increment). At this point the measured PyTorch peak is already 2.12 GiB, so the run must be stopped if total device usage approaches 3.5 GiB. Leave room for desktop display and CUDA context allocations.


### Next block-0 test — 7168-token mixed-modality sequence

The temporary reference test is configured for 7168 packed tokens, with video/text/audio modality tags cycling and a 224-column synthetic spatial position grid. It retains the same real block-0 weights, Q4_K-to-FP32 active-block cache and attention implementation.

The previous 6144-token run reached 2119.9 MiB PyTorch peak CUDA allocation. Before running, check total device memory (including desktop and CUDA context); stop if total use approaches 3.5 GiB. Also watch system RAM and paging. Do not change sequence length or attention implementation during the test.


### Block-0 sequence scaling — 7168 tokens PASS

User-run result:
```text
active-block decode_ms=976
H3 block-0 real-weight execution: PASS | seq=7168 | modalities=video,text,audio | output=(7168, 5376) | checksum=-13118084.767738 | peak_vram_mb=2473.0
Resident host FP32 projections=1.436 GiB
```

The 7168-token mixed-modality real-weight block-0 test completed in 7.8 seconds total. Peak CUDA allocation was 2473.0 MiB; active-block FP32 host projections remained 1.436 GiB. Output validation passed. This remains a single isolated block test with deterministic synthetic inputs, not full-model inference.

Next target: 7680 tokens, a small increment from 7168. Peak PyTorch CUDA allocation is now about 2.42 GiB, so monitor total device usage and stop if it approaches 3.5 GiB.


### Next block-0 test — 7680-token mixed-modality sequence

The temporary reference test is configured for 7680 packed tokens, with video/text/audio modality tags cycling and a 240-column synthetic spatial position grid. It retains the same real block-0 weights, Q4_K-to-FP32 active-block cache and attention implementation.

The 7168-token pass reached 2473.0 MiB PyTorch peak CUDA allocation. This next step is intentionally modest. Before running, check total device memory (including display/desktop use); stop if total use approaches 3.5 GiB. Watch system RAM and paging as well.


### Block-0 sequence scaling — 7680 tokens PASS

User-run result:
```text
active-block decode_ms=951
H3 block-0 real-weight execution: PASS | seq=7680 | modalities=video,text,audio | output=(7680, 5376) | checksum=-13778441.568716 | peak_vram_mb=2648.1
Resident host FP32 projections=1.436 GiB
```

The 7680-token mixed-modality real-weight block-0 test completed in 7.4 seconds total. Peak CUDA allocation was 2648.1 MiB; active-block FP32 host projections remained 1.436 GiB. Output validation passed. This is still isolated block-0 execution with deterministic synthetic inputs, not full-model inference.

Next target: 8192 tokens. This is a larger step (+512) to characterize a common sequence-size boundary. Monitor total device memory and stop if it approaches 3.5 GiB; PyTorch peak allocation alone does not include all display/driver allocations.

### Block-0 sequence scaling — 8192 tokens PASS

User-run result:
```text
active-block decode_ms=917
H3 block-0 real-weight execution: PASS | seq=8192 | modalities=video,text,audio | output=(8192, 5376) | checksum=-14961771.800070 | peak_vram_mb=2822.2
Resident host FP32 projections=1.436 GiB
```

The 8192-token mixed-modality real-weight block-0 test completed in 6.3 seconds total. Peak PyTorch CUDA allocation was 2822.2 MiB; the active-block FP32 host projection cache remained 1.436 GiB. Output validation passed. This is still an isolated block-0 test with deterministic synthetic inputs, not full-model inference.

Compared with 7680 tokens, peak CUDA allocation increased by 174.1 MiB for 512 additional tokens. The next test is a modest 8704-token increment. The estimated memory trend suggests this should remain below the previous 3.5 GiB stop threshold, but actual total device use must be monitored. Stop if total GPU use approaches 3.5 GiB; PyTorch's peak allocation does not include every driver/display allocation.

### Block-0 sequence scaling — 8704 tokens PASS; host-memory warning

User-run result:
```text
active-block decode_ms=968
H3 block-0 real-weight execution: PASS | seq=8704 | modalities=video,text,audio | output=(8704, 5376) | checksum=-15853544.886207 | peak_vram_mb=2997.8
Resident host FP32 projections=1.436 GiB
```

The 8704-token mixed-modality real-weight block-0 test completed in 7.3 seconds total. Peak PyTorch CUDA allocation was 2997.8 MiB; the active-block FP32 host projection cache remained 1.436 GiB. Output validation passed. This remains an isolated block-0 test with deterministic synthetic inputs, not full-model inference.

**Important system-RAM observation:** during this run, Windows system memory reached approximately 14/15.9 GiB. This is close to the physical limit and creates paging/desktop-stability risk even though the test completed. Do not increase sequence length further. Treat 8704 as a stress-test ceiling, not a recommended operating sequence length. For future tests, prioritize bounded host working sets and multi-block streaming/cache correctness rather than larger synthetic sequences. Any multi-block test must load/decode one block at a time, release its FP32 host weights at a safe block boundary, and preserve the live hidden-state tensor on CUDA. Measure system RAM throughout, not just the final resident cache size.

## Next validation: sequential multi-block host-cache streaming

The 8704-token single-block stress test passed but drove Windows system RAM to approximately 14/15.9 GiB. Do not increase sequence length further. The next engineering gate is sequential execution across two real-weight blocks at a reduced 4096-token sequence.

Temporary test: `tools/test_multiblock_streaming.py`.

Design:
- Uses blocks 0 and 1 from the same audited GGUF.
- Keeps one synthetic mixed-modality hidden-state tensor on CUDA between blocks.
- Decodes only the current block's four Q4_K projection matrices into a bounded 1.436 GiB FP32 host cache.
- Executes the block's attention and gated FFN, then releases that block's host projections and requests Windows working-set trimming before decoding the next block.
- Reuses the shared rank-8 AdaLN table and RoPE tensors; loads each block's own norms and rank-8 AdaLN projection.
- Logs elapsed time, per-block decode time, CUDA peak, and Windows system RAM after each phase.

Success means both blocks execute sequentially with finite correctly shaped outputs and without retaining both blocks' FP32 projection caches at once. This remains a synthetic-input engineering test, not a full-model correctness or generation test. The initial sequence is intentionally 4096 to reduce memory pressure. Monitor Windows RAM and total GPU use; stop if system RAM approaches 14 GiB or total GPU use approaches 3.5 GiB.

## Two-block sequential streaming result (4096 tokens)

User-run result: PASS for blocks 0 and 1 in sequence, using one live CUDA hidden state of shape [4096, 5376].

- Block 0 Q4_K FP32 decode: 1033 ms; block 1: 1100 ms.
- Each block's four FP32 projection matrices occupy 1.436 GiB.
- Block 0 CUDA peak: 1498.1 MB; block 1 did not exceed that peak.
- System RAM started at 11.7 GiB, reached 13.8 GiB during block 1 decode/execution, then fell to 12.4 GiB after release.
- Windows working-set trim reduced system RAM from 13.6 to 12.1 GiB after block 0 and from 13.8 to 12.4 GiB after block 1.
- Both blocks produced finite outputs with the expected shape; final checksum -5922842.166066.
- Total elapsed time: 8.2 seconds.

This confirms the tested two-block cache lifecycle: block 0's FP32 projection cache was released before block 1's cache was decoded, while the CUDA hidden state remained live. It does not establish full 50-block model correctness or generation.

Next gate: repeat the same sequential lifecycle across four blocks (0–3) at 4096 tokens. This checks that host memory does not accumulate across more cache-release cycles. The run should be stopped if system RAM approaches 14 GiB.

## Four-block sequential streaming result (4096 tokens)

User-run result: PASS for blocks 0, 1, 2, and 3 in sequence. The same CUDA hidden state remained live throughout, and each block's FP32 projection cache was released before the next block was decoded.

- All four blocks produced finite outputs with shape [4096, 5376].
- Per-block Q4_K decode times: 960, 945, 1112, and 1132 ms.
- CUDA peak remained 1498.1 MB.
- System RAM began at 11.6 GiB; reached 14.2 GiB during block 3 decode; fell to 12.4 GiB after cache release and final cleanup.
- Each block cache was 1.436 GiB; memory returned to approximately 12.2–12.5 GiB after each block.
- Total elapsed time: 16.0 seconds.
- Final synthetic hidden-state checksum: 9245472.321334.

Conclusion: repeated block-cache release is working across four sequential blocks; no progressive per-block host-cache accumulation was observed. However, the 14.2 GiB peak is too close to the 15.9 GiB physical limit. Do not increase the block count or sequence length at the current eight-worker decode setting.

Next adjustment: reduce decode workers and bounded pending tiles from eight to four. Earlier whole-checkpoint measurements showed four workers were only modestly slower than eight, while reducing concurrent decode working memory. Retest the same four blocks and 4096-token sequence; compare peak system RAM before considering a longer stream.

## Four-block streaming retest: four decode workers

User reran blocks 0–3 at 4096 tokens with decode workers reduced from eight to four.

- PASS: all four sequential blocks produced finite [4096, 5376] outputs.
- Decode times: 1038, 1062, 1023, and 1024 ms.
- CUDA peak remained 1498.1 MB.
- System RAM began at 11.5 GiB, peaked at 14.1 GiB, and returned to 12.5 GiB after final cleanup.
- Per-block cache release remained effective; RAM returned to 12.1–12.5 GiB between blocks.
- Total elapsed time: 16.1 seconds.

Compared with the eight-worker run, peak system RAM improved only slightly (14.2 -> 14.1 GiB), while decode latency remained similar. Four workers are therefore not enough to materially change peak memory. Do not scale block count yet.

Next controlled test: reduce decode workers to two, keeping the same four blocks and 4096-token sequence. This isolates whether the concurrent tile-decode working set materially contributes to peak RAM. Continue stopping at approximately 14 GiB system RAM.

## Two-worker four-block result and tile-on-demand decode experiment

The four-block rerun with two decode workers passed:
- Per-block decode times: 1389, 1379, 1371, 1333 ms.
- CUDA peak: 1498.1 MB.
- System RAM peak: 14.0 GiB; final 12.6 GiB.
- Total elapsed: 17.4 seconds.

Reducing workers from four to two lowered peak RAM only from 14.1 to 14.0 GiB and increased decode time. Concurrent worker count is not the dominant memory cost.

Next experiment changes the cache strategy rather than worker count: retain mapped Q4_K payload views and decode each FP32 output-row tile immediately before its CUDA projection. Discard each decoded tile immediately after projection. This avoids materializing the four full FP32 matrices (1.436 GiB per block) on the host. It deliberately trades potential extra CPU decode time for a much smaller live FP32 host working set. The same four blocks and 4096-token synthetic sequence are retained for an apples-to-apples memory test. The script is temporary and is not production inference code.

## Tile-on-demand Q4_K streaming result: four blocks, 4096 tokens

User-run result: PASS for blocks 0–3 using tile-on-demand FP32 decoding.

- All four blocks produced finite [4096, 5376] outputs.
- Each block indexes only 0.202 GiB of mapped Q4_K projection payloads rather than materializing a 1.436 GiB FP32 cache.
- System RAM: 11.6 GiB initially; 12.8 GiB peak/final. It increased gradually from 12.2 to 12.8 GiB across the four blocks, without the previous 14 GiB pressure.
- CUDA peak remained 1498.1 MB.
- Total elapsed time: 12.5 seconds, versus 17.4 seconds for the prior two-worker full-FP32-cache test and 16.1 seconds for the four-worker cache test.
- All four per-block checksums match the earlier full-FP32-cache run; final checksum 9245472.321334.

This is the best measured host-memory and runtime profile so far. The improvement comes from retaining mapped Q4_K payloads and decoding only one FP32 row tile immediately before its CUDA projection. The full FP32 matrices are no longer resident in host RAM.

Next validation: extend the same tile-on-demand path to eight sequential blocks (0–7), keeping sequence length at 4096 and decode workers at one. This checks additional cache/mapping cycles without increasing activation memory. Monitor RAM; stop if it approaches 14 GiB. This remains synthetic-input block execution, not full-model parity or generation.

## Eight-block tile-on-demand streaming result (4096 tokens)

User-run result: PASS for blocks 0–7, sequentially, using one live CUDA hidden state.

- All eight blocks produced finite outputs of shape [4096, 5376].
- Runtime: 25.1 seconds total, approximately 3.1 seconds per block.
- CUDA peak: 1498.1 MB throughout.
- System RAM rose gradually from 11.5 GiB at startup to 13.5 GiB after block 7; it did not return to its initial level between blocks.
- Per-block checksums were finite; final checksum: -24253905.994059.
- This confirms eight sequential synthetic block executions, but not full FL2VA correctness or generation.

Memory is trending upward by roughly 0.2 GiB per block in this run. Since the eight-block endpoint is already 13.5 GiB on a 15.9 GiB system, do not extend to 16 or 50 blocks at this sequence length. The mapped GGUF pages and/or process working set are accumulating despite releasing each block's Python references. Next investigate mapping/page-cache residency and measure process working set separately from system RAM before increasing the stream length.

The temporary test's console output is now intentionally compact: one PASS line per block plus a final summary. It retains visible per-block progress, checksums, elapsed time, CUDA peak, and system RAM.

## Eight-block RAM diagnostic is next

The eight-block tile-on-demand run passed in 25.1 seconds, but system RAM climbed from 11.5 to 13.5 GiB. Before extending beyond eight blocks, the next run instruments Windows process memory separately: system-wide physical RAM, this Python process working set (resident pages), and process private commit. After each block, it explicitly requests a working-set trim and EmptyWorkingSet, then logs the measurements. This distinguishes resident mapped GGUF pages from private allocations that are not being released. Keep the same eight blocks, 4096-token sequence, and tile-on-demand decode; do not increase the workload until the RAM trend is understood.


## Windows process-memory instrumentation correction

The first eight-block diagnostic printed `proc_metrics=unavailable` on every line, so it did not distinguish Python memory from system file-cache residency. The original ctypes call relied on implicit Windows API signatures; the failure was swallowed by a broad exception handler.

The diagnostic now declares explicit 64-bit-safe Windows API argument and return types for `GlobalMemoryStatusEx` and `GetProcessMemoryInfo`, and reports the exception/error code instead of silently hiding the cause. Each snapshot reports:
- System physical RAM in use.
- This Python process's resident working set.
- This process's private committed memory.

Retest the same eight blocks at 4096 tokens. Compare the three values from startup, each block's PASS/release lines, and final cleanup. Do not increase the block count until the process metrics are available and the source of the system-RAM rise is understood.


## Eight-block process-memory diagnosis and four-block trim cadence

The corrected Windows metrics are now available from the eight-block, 4096-token tile-on-demand run:

- System RAM: 11.6 -> 13.4 GiB.
- Python process working set: 0.68 -> 2.55 GiB, increasing by about 0.2 GiB per block.
- Python private committed memory: remained at 3.86 GiB for every block.
- CUDA peak: 1498 MB.

The stable private-memory figure, alongside the steadily increasing working set, strongly indicates that the rise is resident mapped GGUF file pages rather than accumulating private Python allocations. This is consistent with sequentially touching new regions of the memory-mapped checkpoint. It is not yet proven which Windows cache/mapping mechanism retains the pages.

Apply the user's Krea 2 memory-management cadence: perform explicit GC and Windows working-set trim every four completed blocks, not after every block. The test now logs a trim result and its error code at each four-block boundary. Keep block count and sequence length unchanged for this diagnostic. Compare working-set/system-RAM values immediately before and after each trim. The cadence is a configurable engineering policy, not a fixed production-engine assumption.


## Four-block Windows working-set trim — confirmed

User reran the eight-block tile-on-demand test at 4096 tokens with explicit GC and Windows working-set trimming every four completed blocks.

Observed:
- First boundary, after block 3: system RAM 12.7 -> 11.5 GiB; process working set 1.74 -> 0.00 GiB.
- Second boundary, after block 7: system RAM 12.1 -> 11.3 GiB; process working set 0.90 -> 0.00 GiB.
- Private committed memory remained 3.86 GiB throughout both trims.
- All eight synthetic block executions passed; final checksum remained -24253905.994059.
- CUDA peak remained 1498 MB.
- Total elapsed time: 24.9 seconds.

This validates the Krea 2-style four-block trim cadence for this H3 test: resident working-set pages are reclaimed while private committed memory and the live CUDA hidden state remain available. Do not interpret a 0.00 GiB working-set reading as the process having no live allocations; it is the immediate post-trim resident working set rounded to two decimals.

Next controlled scale test: extend to 16 sequential blocks (0–15), retain sequence length 4096, tile-on-demand Q4_K projection, and trim every four blocks. Keep compact progress output. Stop if system RAM approaches 14 GiB or the trim fails. This is still synthetic-input block execution, not full FL2VA generation or full-model correctness.


## Sixteen-block streaming validation — passed

User ran the tile-on-demand sequential stream across transformer blocks 0–15 at sequence length 4096, with a working-set trim every four blocks.

Results:
- All 16 block executions passed with finite outputs of shape [4096, 5376].
- Four trim calls succeeded (after blocks 3, 7, 11, 15).
- System RAM after trims: 11.5, 11.2, 11.2, 11.1 GiB respectively; final system RAM 11.1/15.9 GiB.
- Process working set fell to 0.00 GiB at each trim and ended at 0.01 GiB (rounded).
- Private committed memory stayed at 3.86 GiB.
- CUDA peak stayed at 1498 MB.
- Runtime 51.1 seconds; final synthetic-stream checksum -19759740.411.
- Memory remained stable over twice the previously tested block count. This supports retaining configurable four-block trimming in the eventual engine.

Next controlled scale test: blocks 0–31, still sequence length 4096, tile-on-demand Q4_K, and trim every four blocks. Keep a hard stop if system RAM reaches 14 GiB or any trim fails. This validates streaming/memory lifecycle only; inputs are synthetic and this does not establish complete FL2VA inference correctness.


## Full 50-block streaming test queued

The sequential tile-on-demand test has been configured to execute all 50 transformer blocks (0–49) in one run at sequence length 4096, retaining the proven four-block working-set trim cadence. This is a synthetic-input streaming/memory-lifecycle test, not a complete FL2VA generation test. Monitor RAM throughout; stop at 14 GiB or on any failed trim/block.


## Full 50-block sequential stream — passed

User completed the full 50-block tile-on-demand streaming test (blocks 0–49), sequence length 4096, with working-set trimming every four blocks.

Observed:
- All 50 blocks passed; every output was finite and shaped [4096, 5376].
- All 13 trim calls succeeded (after blocks 3, 7, ..., 47, and final block 49).
- System RAM ended at 11.1/15.9 GiB; it remained approximately 10.8–12.6 GiB during the run.
- Process working set dropped to 0.00 GiB (rounded) at every trim and ended at 0.01 GiB.
- Private committed memory stayed at 3.86 GiB.
- CUDA peak stayed at 1498 MB.
- Runtime 160.3 seconds; final synthetic-stream checksum 349830577.670.
- This validates the full 50-block sequential execution and memory-trim lifecycle for the synthetic test path. It does not validate end-to-end FL2VA generation, conditioning, token-refiner, VAE, or model output quality.

Next controlled capacity test: retain all 50 blocks and four-block trimming, raise sequence length from 4096 to 5120. Keep a hard stop at 14 GiB system RAM or 3.5 GiB CUDA allocation/peak. This is still a synthetic-input capacity test.


## Five-second widescreen workload target

The project target is a usable five-second video with a proper widescreen composition, not an arbitrary synthetic token length. H3 operates at 24 FPS and its video VAE accepts frame counts of the form 17n + 5. The nearest legal frame count at or above five seconds is 124 frames (17 × 7 + 5), or approximately 5.167 seconds.

Initial exact-16:9 engineering target: 512 × 288 pixels, 124 frames.

Shape calculation:
- Video VAE spatial compression: 16×; transformer patch size: 1 × 2 × 2.
- Video latent grid: 32 × 18 spatially, with 37 temporal latent frames for 124 input frames.
- Transformer video grid per latent frame: 16 × 9 = 144 tokens.
- Video tokens: 37 × 144 = 5,328.
- Audio latent rate: 40 steps/second per channel. At 124/24 seconds, this is approximately 207 steps per channel; stereo contributes approximately 414 audio tokens.
- Joint video/audio transformer sequence: approximately 5,742 tokens, before any implementation-specific padding/packing.

The FL2VA transformer jointly flattens video and audio latents into one sequence; text conditioning is provided separately as conditioning states. Therefore the 5,742 estimate is the relevant first-order self-attention sequence target, not video tokens alone. Sources: H3 VAE and frame-layout documentation; AMD's H3 architecture overview.

The 512 × 288 target is an initial feasibility point, not a claim that it is final production quality. Higher exact-16:9 multiples of 32 (for example 1024 × 576) increase the video token count by 4× to 21,312, before audio, and are likely beyond the GTX 1650's dense-attention memory budget. We must measure the lower target first and keep resolution/quality tradeoffs explicit.

## 6,144-token full-stream capacity test

The previous 5,120-token, 50-block synthetic stream passed:
- All 50 blocks completed.
- Runtime: 209.7 seconds.
- Peak CUDA: 1,872 MB.
- Final system RAM: 11.7/15.9 GiB.
- Private committed memory remained 4.42 GiB.
- Four-block working-set trims succeeded throughout.

Next test is set to 6,144 tokens, preserving all 50 blocks, tile-on-demand Q4_K projection, and four-block trimming. This gives headroom over the estimated 5,742-token 512 × 288 / 124-frame joint video-audio workload. It remains a synthetic hidden-state capacity test; it does not yet include the real modality packing, text-conditioning path, token-refiner, VAE, or denoising loop.

## Real five-second FL2VA workload estimator

Added `tools/analyze_fl2va_workload.py` to replace arbitrary sequence-length sweeps with a resolution-driven estimate. It reports the requested and aligned spatial canvas, video token count, stereo-audio token estimate, joint sequence length, and the dense-attention area ratio relative to the 6,144-token synthetic test.

Current assumptions are explicitly printed and must be checked against the official VAE/tokenizer implementation before being treated as exact:
- 24 FPS and the next legal H3 VAE frame count in the documented 17n+5 layout (124 frames, approximately 5.167 seconds).
- 37 temporal video latent frames for that layout.
- 16x video spatial VAE downsampling followed by 2x2 transformer patching (32-pixel input alignment).
- 40 audio latent steps/second/channel, stereo.
- Text conditioning is not added to the self-attention sequence estimate; verify its actual attention path.

The calculator is an estimate only. It does not run H3, predict ETA, or claim that a candidate fits the GTX 1650. In particular, the attention-area ratio is a theoretical dense-sequence comparison, not an estimate of PyTorch SDPA's actual memory use. Candidate 16:9 dimensions that are not multiples of 32 are rounded up for the token grid; the output crop/pad implications are printed. The next correctness task after running this calculator is to reconcile these assumptions with the official H3 VAE and FL2VA packing implementation, then build a representative real-shape attention/projection benchmark.

## Corrected FL2VA packed-sequence calculation

The initial workload calculator used an assumed 124-frame legal duration and rounded non-aligned dimensions upward. That is not the released inference path. The public FL2VA inference implementation directly allocates:
- `video_latent_t = ((num_frames - 5) // 17) * 5 + 2`
- `audio_latent_t = round(num_frames / 24.0 * 40.0)`
- Video latent spatial dimensions `height // 16`, `width // 16`.
- Video patchification uses `1 x 2 x 2`, so video rows are `latent_t * (latent_h // 2) * (latent_w // 2)`.
- Audio packing is channel-major: `audio_channel * audio_t` rows (two channels for stereo).
- FL2VA packed sequence length is `text_len + cond_rows + audio_rows + video_rows`; each keyframe condition adds one spatial video patch grid.

The VAE processor aligns spatial dimensions by cropping down to a multiple of `latent_patch_size * vae_ratio` (32 pixels for this checkpoint), not by rounding dimensions upward. The revised calculator mirrors these formulas, uses 121 frames as the user's previously cited five-second workload, includes a clearly labeled illustrative 256 text-token length, and allows 0/1/2 keyframes via constants. Replace the illustrative text length with the actual Qwen3-VL prompt embedding length before treating the packed total as exact.

For 121 frames: video latent T=32; audio latent T=202 per channel / 404 stereo rows. At 768x432, the VAE-aligned canvas is 768x416, video rows=9,984, and video+audio+illustrative text sequence=10,644 with no keyframe condition. One keyframe adds 312 condition rows. This is a much more faithful shape target than the earlier 12,846-token estimate.

Architecture source cross-checks:
- Official H3 README documents 16x spatial and 4x temporal visual compression, 1x2x2 patching, 40 Hz audio latents per channel, and that the initial public release uses full attention while sparse attention is not yet released.
- Official FL2VA VAE config sets `vae_clip_length=17`, `vae_token_drop=3`.
- Independent public inference implementation and packed-sequence builder expose the exact latent allocation and packed-row formulas above:
  `ByteDance-Seed/VeOmni/veomni/models/diffusers/minimax_h3/inference.py`,
  `.../minimax_h3_core/minimax_h3_dit.py`,
  `.../minimax_h3_core/packed_sequence.py`.

## 512x288 five-second synthetic attention benchmark

User ran `tools/bench_fl2va_attention.py` on the GTX 1650 (compute capability 7.5) using 121 frames at 24 FPS, a 512x288 canvas, 32 video latent frames, 4,608 video patch tokens, 404 stereo-audio rows, and an illustrative 256 text rows. The resulting synthetic attention sequence was 5,268 tokens, with 56 heads × 128 dimensions and FP16 Q/K/V.

All exact query-chunked SDPA configurations passed:

| Query chunk | Elapsed | Peak CUDA allocation |
|---:|---:|---:|
| 64 | 1.309 s | 289.0 MB |
| 128 | 1.263 s | 290.1 MB |
| 256 | 1.263 s | 291.6 MB |

Initial engineering default: query chunk 128. It matched the fastest measured time while using less peak memory than 256. There is no meaningful speed benefit to the larger chunk in this measurement.

This is a useful feasibility result: the isolated FP16 SDPA operation at the estimated 512x288 packed sequence fits comfortably in GPU memory. It is not a real model attention pass. Q/K/V were random synthetic tensors; no GGUF weights, QKV projection, QK normalization, multimodal RoPE, denoising block, text encoder, VAE, or generation loop was loaded. The 256 text rows remain illustrative and must be replaced by the actual conditioning length once the encoder path is implemented.

The older preliminary five-second workload estimate above used a different 124-frame / 37-video-latent assumption and should not be used for the current target. The current controlled target is 121 frames (approximately 5.042 seconds) and the corrected packed-shape formulas documented later in this file. Keep all follow-up tests at 512x288 and 121 frames until this target is validated with real checkpoint projections and model operations.


## Next gate: real block-0 QKV projection plus chunked attention

Added `tools/test_real_qkv_attention.py` as the next controlled test at the unchanged 512x288 / 121-frame / 5.042-second target (5,268 estimated rows). Unlike the synthetic attention benchmark, it loads the real block-0 Q4_K fused QKV matrix and real BF16 Q/K RMS-normalization vectors from the user's GGUF. It decodes QKV output rows in bounded 512-row tiles, projects a synthetic FP32 hidden state, stores Q/K/V in FP16, applies the checkpoint Q/K norm weights, and runs full noncausal SDPA in query chunks of 128.

Run this temporary test in PyCharm: `tools/test_real_qkv_attention.py`.

The test reports QKV projection wall time, CPU decode time, attention time, CUDA peak, and finite-output checksum. It intentionally does not yet apply multimodal RoPE, validate actual FL2VA packed token ordering, run the attention output projection or FFN, or execute a denoising step. Its hidden state is synthetic, and the 256 text rows remain illustrative. A pass would establish that the real quantized QKV projection and QK normalization can feed the measured attention path at the target sequence length; it would still not prove complete block or end-to-end generation correctness.

## Real block-0 QKV + Q/K normalization + attention — passed

User ran `tools/test_real_qkv_attention.py` on the GTX 1650 at the fixed 512x288 / 121-frame target. It loaded the real block-0 Q4_K fused QKV matrix and BF16 Q/K normalization vectors from the GGUF, decoded the QKV matrix in 512-row tiles, projected a synthetic FP32 hidden state, converted Q/K/V to FP16, and ran chunked full SDPA at query chunk 128.

Measured:
- Sequence length: 5,268 (includes the still-illustrative 256 text rows).
- QKV projection wall time: 1.106 s.
- CPU Q4_K decode portion: 0.812 s.
- SDPA attention: 1.286 s.
- Peak CUDA allocation: 836.4 MB.
- Finite attention output; checksum: 0.000028.
- All projection tiles and all 42 attention chunks completed.

This confirms that the real block-0 QKV weights and Q/K norm weights can feed the full attention operation at the target sequence length within the GTX 1650's VRAM budget. It is still a component test: hidden states are synthetic, and multimodal RoPE, real FL2VA token ordering, attention output projection, FFN, full DiT residual/AdaLN semantics, denoising, conditioning, VAE, and generated media remain untested.

Next engineering gate: extend the real-weight component test through block 0's attention output projection and both FFN projections, preserving bounded Q4_K row-tile decoding and the 512x288 / 5,268-row workload. Do not increase resolution or frame count. Keep the result explicitly labeled as a synthetic-hidden-state block computation until the exact RoPE and packed-modality path is validated.

## Next test: real block-0 projections, attention output, and FFN

Added `tools/test_real_block0_components.py`. Run it in PyCharm at the same 512x288 / 121-frame / 5,268-row workload.

This test extends the successful real-QKV/attention test by loading all four block-0 Q4_K projection matrices (QKV, attention output, MLP FC1, MLP FC2) and the real BF16 norm vectors. It performs bounded 512-row weight decoding, chunked SDPA at query chunk 128, the attention output projection, and both FFN projections with the SiLU-gated activation. Projection outputs are stored in FP16 to keep activation residency bounded; residual hidden state and dense linear computation are FP32.

Important limitations are printed by the test and must remain explicit: hidden states are synthetic; AdaLN modulation is not applied; multimodal RoPE and exact FL2VA packed positions are not applied; timestep conditioning, denoising, VAEs, and media generation are absent. Therefore a pass validates a larger real-weight component workload and its memory footprint, not an architecturally complete DiT block.

The next result should be used to decide whether the real projection/attention/FFN working set remains safe on 4 GB VRAM. Keep resolution and frame count unchanged. Do not start a 50-block or denoising test based solely on this component pass.

## Real block-0 projection + attention + FFN component test — passed

User ran `tools/test_real_block0_components.py` on the GTX 1650 at the fixed 512x288 / 121-frame / 5,268-row workload.

Measured:
- Total elapsed: 4.924 s.
- QKV Q4_K CPU decode: 0.86 s.
- Attention output Q4_K CPU decode: 0.33 s.
- MLP FC1 Q4_K CPU decode: 1.27 s.
- MLP FC2 Q4_K CPU decode: 0.58 s.
- Chunked SDPA completed all 42 chunks.
- Attention output projection and both FFN projections completed.
- Residual state passed finite-value validation.
- Peak CUDA allocation: 1,268.6 MB.
- Final synthetic hidden-state mean checksum: 1.07498979.

This is the broadest real-weight block-0 component test so far and shows that all four large Q4_K projection matrices plus chunked attention/FFN can be executed in a bounded VRAM footprint at the target sequence length. It remains a synthetic-hidden-state test, not a faithful MiniMax-H3 transformer block. The script explicitly omits AdaLN modulation, multimodal RoPE, true FL2VA packed positions/order, timestep conditioning, denoising, text encoder, VAE, and media output. The measured 4.924 seconds is one synthetic component pass, not per-step or per-frame generation speed.

Next: validate the missing block semantics using the pinned public VeOmni MiniMax-H3 implementation and the GGUF's rank-8 AdaLN representation. In particular, derive exact AdaLN modulation ordering/shapes and exact multimodal RoPE position construction before integrating them. Do not infer these semantics from tensor names or the current synthetic test. Keep the same 512x288 / 121-frame target; no resolution increase.

## Rank-8 AdaLN runtime semantics and next validation

The public Wan2GP pruning implementation confirms the rank-8 representation used by this GGUF. It builds the 1,025-row curve from `silu(time_embedder(t))`, factorizes that curve, folds the curve mean into each projection bias, and stores a shared table plus per-layer compressed projection weights/biases. Therefore runtime must linearly interpolate the table and apply the compressed projection directly; it must NOT apply another SiLU to the table coordinates. The exact derivation is in the public `deepbeepmeep/Wan2GP` `models/minimax_h3/prune_checkpoint.py` implementation.

The pinned VeOmni MiniMax-H3 DiT source defines the six per-modality modulation chunks in this order: `shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp`. Its packed FL2VA token tags use video=0, text=1, audio=2, and the packed row order is `[text | condition | audio | video]`. The no-keyframe target therefore uses `[text | audio | video]`. Source files inspected at pinned commit `1f557cba23191bba15b28728f3e201e96083b3fa`: `minimax_h3_core/minimax_h3_dit.py` and `minimax_h3_core/packed_sequence.py`.

Added `tools/test_real_adaln_rank8.py` to validate the actual GGUF table, block-0 rank-8 weight/bias, table interpolation, six-way reshape, and modality-indexed scale/shift/gate selection at the fixed 512x288 / 121-frame / 5,268-row target. Run it in PyCharm. It uses a synthetic normalized timestep (0.37) and synthetic hidden states; it does not validate scheduler-specific per-modality timesteps or run a full DiT block. A correction was made before use so the raw GGUF projection payload is reshaped directly into its logical PyTorch [out_features, 8] layout (GGUF metadata dimensions are reversed). The script must pass before AdaLN is integrated into the block-0 component test.

Keep the target resolution and duration unchanged. The real block-0 component test above remains a synthetic-hidden-state computation and must not be treated as a faithful transformer block until AdaLN, 3-axis multimodal RoPE, packed token positions, and actual per-modality timestep handling are validated.

## Real GGUF rank-8 AdaLN validation — passed

User ran `tools/test_real_adaln_rank8.py` on the GTX 1650 at 512x288 / 121 frames / 5,268 packed rows.

Actual tensors loaded:
- `adaln_t_table`: [1025, 8]
- `blocks.0.adaln_proj.linear.weight`: logical [96768, 8]
- `blocks.0.adaln_proj.linear.bias`: [96768]

At normalized test timestep 0.370, interpolation and projection produced [3, 6, 5376] modulation values. The test split the six chunks and selected scale/shift/gate vectors for the 256 illustrative text rows, 404 stereo audio rows, and 4,608 video rows. All selected/modulated tensors were finite; checksum 0.00019959. This validates the compressed AdaLN tensor layout, interpolation, six-way split and modality indexing. It does not establish the actual per-modality timestep values used by inference, nor a complete block.

Next gate: inspect the pinned VeOmni implementation's exact scheduler-to-DiT timestep plumbing, timestep normalization, video/audio packed segment tags, RoPE axes and positions. Do not invent a common timestep or infer RoPE coordinates from the sequence length. Then build a narrowly scoped real-tensor validation for those values before integrating into block-0. Continue at 512x288 / 121 frames; no resolution increase.

## Exact inference timestep routing and multimodal RoPE — implementation inspected

Inspected the pinned VeOmni MiniMax-H3 sources at commit `1f557cba23191bba15b28728f3e201e96083b3fa`:
- `minimax_h3_core/flow_match_scheduler.py`
- `minimax_h3_core/packed_sequence.py`
- `minimax_h3_core/minimax_h3_dit.py`
- `inference.py`

Confirmed inference semantics:
- Video scheduler shift is 12.0; audio scheduler shift is 3.0.
- For each denoising iteration, the normalized model timesteps are `t_video = 1 - sigma_video[index]` and `t_audio = 1 - sigma_audio[index]`.
- In plain T2VA with no keyframes/references, the full packed timestep vector starts as `t_video`; audio positions are overwritten with `t_audio`. Thus text and video rows use the video timestep; stereo audio rows use the audio timestep.
- The vector is deduplicated with sorted `torch.unique`; each row's AdaLN selection index is `inverse_timestep_index * 3 + token_tag`.
- Token tags: video=0, text=1, audio=2. Six AdaLN chunks are ordered shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp.
- Plain no-keyframe packed layout is `[text | audio | video]` (the general builder supports `[text | condition | audio | video]`).
- 3-axis RoPE uses temporal, height, width coordinates; each axis has 16 inverse frequencies. The three 16-wide axes are concatenated and duplicated, producing 96 rotary dimensions (partial RoPE within the 128-wide attention head).
- Video temporal positions use the five-token span pattern `(1,4,4,4,4) * 5/3`; spatial coordinates use the square-area-normalized grids scaled by 32. Audio temporal positions begin at text length; stereo channels are separated by the first/last width-grid coordinates.
- For the illustrative 256 text-token target, the packed rows remain 256 text + 404 audio + 4,608 video = 5,268. Actual text length and text token tags must come from the Qwen3-VL encoder at runtime.

Added `tools/test_fl2va_timestep_rope.py`. It constructs the no-keyframe 512x288/121-frame metadata using the released formulas, builds 3-axis RoPE cos/sin, loads the actual GGUF rank-8 AdaLN table and block-0 projection, and validates separate video/audio scheduler timestep routing and combined modality/timestep selection across representative 2, 4, 8 and 16-step schedules. The script uses synthetic hidden states and an illustrative text length; it is not a transformer-block or generation test. Run it in PyCharm.

Important distinction: the released full checkpoint's AdaLN path applies SiLU to the time embedding before its linear projection. The pruned GGUF table represents the already-SiLU-transformed time curve, so the rank-8 runtime must interpolate the table and project directly without applying a second SiLU. The earlier standalone rank-8 test passed this representation check at t=0.37.

Next validation: run `tools/test_fl2va_timestep_rope.py`. If it passes, integrate these verified timestep indices, modulation order and RoPE positions into the real block-0 component test, preserving the same 512x288 target. Do not increase resolution.


## FL2VA packed positions, 3-axis RoPE and scheduler/AdaLN routing — passed

User ran `tools/test_fl2va_timestep_rope.py` on the GTX 1650 at the fixed 512x288 / 121-frame target. The test built the no-keyframe packed metadata (256 illustrative text + 404 stereo audio + 4,608 video rows = 5,268), generated the 3-axis RoPE frequency tensor, loaded the real rank-8 AdaLN table and block-0 projection, and exercised 2-, 4-, 8- and 16-step shifted video/audio schedules.

Measured:
- Packed layout: 5,268 rows; video=4,608, audio=404, illustrative text=256.
- RoPE frequency shape: [5,268, 96], composed from temporal, height and width axes with 16 inverse frequencies per axis and duplicated half frequencies.
- Real GGUF AdaLN table [1,025, 8] and block-0 projection [96,768, 8] loaded successfully.
- Per-modality timestep routing and combined timestep/modality indexing passed for 2, 4, 8 and 16 steps.
- Peak CUDA allocation: 1,962.7 MB; elapsed: 1.594 s; checksum: -0.00033105.

Interpretation of the reported `unique_t=2`: this is the number of distinct modality timesteps in the final loop iteration, not the number of unique timesteps over the entire schedule. At the first iteration both shifted schedules start at sigma=1 and therefore t=0; at later iterations the video and audio shifts generally produce two distinct values. The test checks routing inside every iteration. The count alone does not establish the complete scheduler trajectory against a reference implementation.

Important limitations: the text length is illustrative; hidden states are synthetic; the test computes RoPE frequencies but does not apply rotary embedding to real projected Q/K; it does not run the Q4_K attention/FFN projections, complete block, denoising loop, VAE, or media generation.

Next correctness gate: inspect and reproduce the pinned implementation's exact partial-RoPE operator convention (rotation layout, frequency broadcasting and dtype) before combining it with the already-passing real Q4_K block-0 projections and rank-8 AdaLN. Then run one integrated block-0 pass with real weights, packed token tags, per-modality AdaLN, applied multimodal RoPE, chunked SDPA and FFN. Keep 512x288 / 121 frames; do not increase resolution or claim end-to-end feasibility from the current metadata pass.


## Integrated block-0 RoPE + rank-8 AdaLN test added

Added temporary PyCharm test `tools/test_integrated_block0_rope_adaln.py` on main. It combines the previously separate real block-0 component test with the released partial-RoPE operator convention and real rank-8 AdaLN tensors:
- Uses actual block-0 Q4_K QKV, attention-output, MLP-FC1 and MLP-FC2 matrices.
- Uses actual BF16 block-0 RMSNorm and Q/K norm vectors.
- Loads actual `adaln_t_table`, block-0 rank-8 AdaLN weight and bias; selects video/text/audio modulation rows using the released modality order (video=0, text=1, audio=2) and separate illustrative video/audio timesteps.
- Builds the existing no-keyframe packed positions and 3-axis RoPE frequencies for the fixed 5,268-row workload.
- Applies exact VeOmni partial RoPE convention: rotate only the first 96 channels of each 128-dimension head; split that prefix into two 48-channel halves; rotate with [-second, first]; pass the final 32 channels through unchanged. RoPE tables are cast to Q/K activation dtype before applying.
- Runs chunked SDPA, attention output projection, gated residual, modality-conditioned MLP input, real gated FFN projections and gated residual.

The test deliberately uses synthetic hidden states and illustrative 256 text rows. It is an integration correctness/performance gate for one block, not a complete model or generation proof. It does not run token refinement, all 50 blocks, denoising, final output heads, VAE or media generation. Keep the target at 512x288 / 121 frames. Run the test and record its actual VRAM/runtime before proceeding.


## Integrated block-0 test result — real weights + AdaLN + partial RoPE

User ran `tools/test_integrated_block0_rope_adaln.py` on NVIDIA GTX 1650 at 512x288, 121 frames, sequence length 5,268.

PASS details:
- Real block-0 Q4_K QKV, attention output, MLP-FC1 and MLP-FC2 projections.
- Real BF16 norm1/norm2 and Q/K normalization vectors.
- Real rank-8 AdaLN table, block-0 projection/bias, per-modality selection (separate illustrative video/audio timesteps).
- Packed text/audio/video modality rows and 3-axis RoPE.
- Partial RoPE applied to first 96 channels of each 128-dim head, leaving 32 channels unchanged.
- Chunked SDPA, attention output projection, gated attention residual, gated FFN and MLP residual all finite.

Measured: elapsed 4.546s; peak CUDA allocation 1,925.8 MB; QKV decode 0.78s; attention-output decode 0.28s; FC1 decode 0.99s; FC2 decode 0.54s; checksum 0.07275054.

This is a single integrated transformer block with synthetic hidden states and illustrative text length. It does not validate the two token-refiner blocks, real Qwen3-VL embeddings, 50-block denoising, final heads, sampler trajectory, VAE, or generated media. It does not establish end-to-end VRAM feasibility.

Next gate: integrate the full 50-block streaming pass at sequence 5,268 using synthetic hidden states but real weights, real AdaLN, modality timestep routing and partial RoPE. Keep one block's Q4_K row tiles streamed from GGUF, trim host memory at the already-validated cadence, and do not retain all block weights. Measure peak VRAM, system RAM, per-block progress, elapsed time and finite output. Do not increase resolution or start VAE/media work until this passes.


## Inference memory lifecycle requirement — user-specified

The eventual inference application must run heavyweight model stages sequentially and explicitly unload each stage before loading the next, releasing its host RAM and device allocations:
- Text-to-audio/video (T2VA): text encoder encode -> close/unload text encoder and release RAM -> transformer denoising -> close/unload transformer and release RAM -> VAE decode.
- First-frame-conditioned FL2VA (future scope only): image VAE encode -> close/unload image VAE and release RAM -> text encoder encode -> close/unload text encoder and release RAM -> transformer denoising -> close/unload transformer and release RAM -> VAE decode.
- First-frame conditioning is not part of the current implementation or tests. The ordering above is a required future architecture constraint, not permission to start I2V work now.
- Do not keep the text encoder, transformer, and VAE resident together. Implement explicit stage ownership, teardown, garbage collection and allocator cleanup at stage boundaries, while preserving only the conditioning/latent tensors required by the next stage.

## Integrated 50-block FL2VA streaming test added

Added temporary PyCharm test `tools/test_integrated_50_blocks.py` on main. It extends the passing integrated block-0 test across all 50 transformer blocks while keeping the target fixed at 512x288, 121 frames and 5,268 packed rows (256 illustrative text + 404 stereo audio + 4,608 video).

The test:
- Uses real Q4_K weights for each block's QKV, attention-output, MLP-FC1 and MLP-FC2 projections, decoded on demand in 512-row tiles; it does not expand or cache all 50 blocks in FP32.
- Uses each block's real BF16 norm and Q/K norm vectors and its real rank-8 AdaLN weight/bias with the shared GGUF `adaln_t_table`.
- Uses the released no-keyframe packed modality order and separate video/text versus audio timestep values from a representative interior iteration of the shifted 4-step video/audio schedules.
- Applies the 3-axis partial RoPE to Q/K, chunked SDPA with query chunk 128, attention output projection, gated residual and gated FFN.
- Carries the hidden state through blocks 0–49; releases block-local weights/activations after each block and asks Windows to trim mapped pages every four blocks.
- Emits progress during projection tiles and attention chunks, per-block finite/range/checksum diagnostics, CUDA peak, Windows system/process memory and elapsed time.

The input hidden state remains synthetic, and text length remains an illustrative 256 rows. This is a transformer-stack streaming feasibility/integration test, not denoising or media generation. It does not run token-refiner blocks, Qwen3-VL, scheduler iteration over multiple denoising steps, final heads, or either VAE. Run in PyCharm: `tools/test_integrated_50_blocks.py`. Keep the target at 512x288; do not raise resolution until this test passes and its memory/runtime are reviewed.


## Integrated 50-block run — numerical stability failure (not a memory failure)

The first full-stack synthetic-hidden-state run reached block 47 and failed the finite-value check in block 48. The measured host/device memory remained within the target machine's limits:
- System RAM at the failure window: approximately 11.8–12.6 / 15.9 GiB before the scheduled trim; trim returned system use to 11.8 GiB.
- CUDA peak reported through the late blocks: approximately 2,030 MB.
- No CUDA out-of-memory or host allocation failure occurred.
- Late-block hidden-state magnitudes were already growing: block 45 mean absolute value 1,765 (max 107,060); block 46 mean 2,121 (max 101,950); block 47 mean 2,893 (max 146,640). Block 48 produced a non-finite or invalid hidden state.

Interpretation: this is a numerical/activation-stability failure in the synthetic stack test, not evidence that the target sequence exceeds VRAM/RAM. Because the initial hidden state is random synthetic data and does not come from the real video/audio patch projections, text encoder and token refiner, the failure does not establish that real H3 inference will diverge. It does mean the 50-block integration test has NOT passed and no end-to-end feasibility claim is justified.

The test now emits stage-level diagnostics for attention branch output/gate, post-attention residual, gated FFN activation/output/gate, and post-FFN residual. It stops at the first non-finite stage and reports mean/max absolute values when magnitudes become large. Use this to locate the first unstable operation before changing arithmetic, adding clamps, changing precision, or relaxing checks. Preserve the exact 512x288 / 121-frame target.


### Diagnostic console output adjustment

The integrated 50-block test now runs in quiet mode: streamed Q4_K projection tile messages and per-chunk SDPA progress are suppressed. It prints one compact summary per completed block with block duration, activation magnitude, peak CUDA allocation and host/process memory. Stage-level diagnostics are emitted only when a tensor becomes non-finite or its maximum absolute value exceeds 10,000. Periodic memory trims remain enabled but silent. The shared development projection helper retains verbose output by default, so other individual component tests are unchanged.


## AdaLN gate-distribution diagnostic — 2026-12-12

User ran `tools/inspect_adaln_activation_scale.py` at the representative 4-step interior schedule (`t_video=0.076923`, `t_audio=0.25`) using the real rank-8 GGUF projections for all 50 blocks.

Observed mean-absolute modulation values (direct pruned-table projection):
- Attention gate rises from 0.0582 at block 1 to 0.733 at block 30, 1.97 at block 40, 3.29 at block 48, and 2.61 at block 50.
- MLP gate rises from 0.123 at block 1 to 0.291 at block 30, 0.455 at block 40, 0.660 at block 48, and 0.466 at block 50.
- Attention scale mean reaches 1.62 at block 49; MLP scale mean reaches 0.577 at block 49.
- The direct and extra-SiLU interpretations were already close in the preceding all-block comparison; this component breakdown does not justify changing the pruned AdaLN interpretation.

Interpretation: later blocks have materially larger learned attention gates, so gate-amplified residual contributions deserve measurement. The statistics alone do not establish an error: they are learned per-layer values, and the test does not compare them with a full-precision official checkpoint output. Do not clamp gates, apply an extra SiLU, or alter the modulation ordering based on these magnitudes.

Next diagnostic: rerun the integrated 50-block synthetic test with the new compact branch/gate RMS trace. It now reports, per completed block, input/after-attention/output RMS plus attention and FFN branch, gate, and gated-delta RMS. Large-but-finite values no longer produce repeated stage spam; non-finite values still fail immediately. This should identify whether growth is driven mainly by branch outputs, learned gates, or residual accumulation. The input remains synthetic, so this is still a diagnostic—not an inference correctness or generation test. Keep 512x288 / 121 frames.


## 2026-12-12 — Superseded QKV/SwiGLU interpretation corrected

The previous development note claiming an interleaved per-head QKV layout was wrong. It came from relying on VeOmni rather than the MiniMax/Hugging Face-authored Diffusers implementation. The official MiniMax-H3 attention processor does `to_qkv(...).chunk(3, dim=-1)`, then unflattens each Q/K/V tensor into heads. The correct fused layout is contiguous `[all-Q | all-K | all-V]`, not `[head, Q/K/V, head_dim]`.

The official Diffusers `SwiGLU.forward` also splits the fused FC1 output as `hidden_states, gate = chunk(2)` and returns `hidden_states * SiLU(gate)`. The previous local `SiLU(first_half) * second_half` ordering was reversed.

Corrected both locations:
- `studio/text_conditioning.py`: token-refiner QKV split and SwiGLU order.
- `tools/test_real_embeddings_block0.py`: main DiT block QKV split and SwiGLU order.

The prior real-text-conditioning and block-0 PASS output was produced with incorrect token-refiner QKV/SwiGLU semantics and incorrect main-block QKV/SwiGLU semantics. It must be treated as an invalid implementation-conformance result, not as evidence that these paths were correct. The script must be rerun once after this correction. Do not rerun the removed synthetic 50-block test.

Authoritative source inspected: `huggingface/diffusers/src/diffusers/models/transformers/transformer_minimax_h3.py`:
- `MiniMaxH3AttnProcessor.__call__`: contiguous fused QKV `chunk(3, dim=-1)`, then per-stream head unflatten.
- `MiniMaxH3TransformerBlock.forward`: block operation order and gated residuals.
- `FeedForward(..., activation_fn="swiglu")`; `diffusers/models/activations.py::SwiGLU.forward`: first half multiplied by SiLU of second half.
The H3-specific Comfy implementation independently agrees with contiguous QKV splitting.

## 2026-12-12 — Single-block FL2VA reference-equation gate

Added temporary PyCharm test `tools/test_fl2va_block_reference.py`. It is deliberately separate from the 50-block synthetic stack test. At the fixed 512x288 / 5,268-row workload it:
- Loads actual block-0 FL2VA Q4_K projection tensors, BF16 norm vectors, and the pruned rank-8 AdaLN tensors.
- Compares each tiled Q4_K projection against a canonical full-matrix Q4_K dequantization followed by one PyTorch linear operation, using the same input and output dtype.
- Executes exactly one block in the MiniMax/HF Diffusers order: RMSNorm, scale/shift, contiguous Q/K/V split, per-head Q/K norm, partial RoPE, attention, output projection, gated residual, SwiGLU with first-half × SiLU(second-half), and gated residual.
- Stops on projection mismatch or non-finite output and reports concise per-projection parity metrics.

This is an implementation-conformance test for the local streaming projections and the reference block equations. Its hidden input is normalized synthetic data; it does NOT establish rank-8 AdaLN conversion parity against an unpruned checkpoint, real encoder/token-refiner/patch embedding correctness, or 50-block inference stability. Do not use it to claim those milestones. Run in PyCharm: `tools/test_fl2va_block_reference.py`.

The earlier 50-block synthetic-stack test is not the current validation gate. Do not ask the user to rerun it while the one-block reference-equation gate is being established.


## 2026-12-12 — Proven Qwen3-VL + ClipProj encoder port

Added `studio/text_encoder.py`, an isolated port of the user's proven `LowVRAM-MiniMax-H3/engine/text_encoder.py` conditioning implementation. The new project does not import the old repository or its generation pipeline.

Verified source behavior carried over:
- Custom `llama-cpp-python` binding must expose `llama_get_layer_output`.
- Qwen3-VL 4B GGUF produces 2,560-wide layer output, retrieved directly from the llama context.
- Learned ClipProj safetensors contain `W`, `mean_in`, `std_in`, `mean_out`, `std_out`, and `sink_out`.
- ClipProj maps 2,560 → 5,120, applies the learned input/output statistics, and replaces the first token row with `sink_out`.
- Output contract is CPU FP32 `[1, token_count, 5120]`.
- Supports unloading Qwen after encoding (default) or retaining a cached encoder instance.
- Includes strict file, tensor-shape, token-count, hidden-width, and finite-value checks.

Added `tools/test_text_encoder.py` as a PyCharm smoke test using the known model paths:
`models/text_encoders/Qwen3VL-4B-Instruct-Q4_K_M.gguf` and
`models/clip_projections/mmh3-4b-ClipProj-v3.1.safetensors`.

The next conditioning stages are not claimed implemented yet. The authoritative FL2VA reference establishes:
1. `condition_proj: 5120 → 5376`.
2. Two token-refiner blocks, each with RMSNorm → full non-causal self-attention → residual, then RMSNorm → SwiGLU MLP → residual.
3. `token_refiner.final_norm`.

Official tensor names are `condition_proj.{weight,bias}`, `token_refiner.blocks.{0,1}.*`, and `token_refiner.final_norm.weight`. Before implementing their GGUF readers/kernels, inspect the actual local GGUF tensor types, dimension order, and quantization for these exact names; do not infer them from the official safetensors index. Reference implementation: VeOmni commit `1f557cba23191bba15b28728f3e201e96083b3fa`, `minimax_h3_dit.py`.


## 2026-12-12 — FL2VA text-conditioning bridge implemented

Added `studio/text_conditioning.py`:
- Accepts the standalone encoder's CPU FP32 `[1, tokens, 5120]` result.
- Applies actual GGUF `condition_proj` (BF16 source weights/bias, logical `[5376,5120]`) in FP32 on CUDA. FP32 compute avoids relying on native BF16 support on the target GTX 1650 (sm75).
- Implements both token-refiner blocks using MiniMax/HF Diffusers semantics: RMSNorm → contiguous fused QKV split → per-head Q/K RMSNorm → non-causal SDPA → output projection → residual; then RMSNorm → SwiGLU (first half × SiLU(second half)) → FC2 → residual.
- Applies `token_refiner.final_norm`.
- Reads BF16 norms and Q4_K projections directly from the GGUF. Q4_K matrices are dequantized in bounded 256-output-row CPU tiles, projected, and discarded; no full FP32 matrix or intermediate tensor file is written.
- Attention query chunk is 128; refiner sequence is limited to 512 tokens, matching the proven encoder's maximum.
- Returns CPU FP32 `[1, tokens, 5376]`.

Added `tools/test_full_text_conditioning.py`: runs the proven Qwen3-VL/ClipProj encoder with unload-after-encode, then the actual GGUF conditioning bridge. This validates real prompt conditioning through both refiners when run locally, but does not yet compare outputs against an unquantized official checkpoint or prove full 50-block generation.

Important target-specific precision choice: GTX 1650 is compute capability 7.5; the BF16 checkpoint values are expanded to FP32 for `condition_proj` and norms, while Q4_K projection outputs use FP16 for the supported CUDA execution path. Refiner residual activations are accumulated in FP32. Numerical comparison against the official BF16 reference remains a future validation task.


## FL2VA latent row packing — implemented, pending local run

Reference: VeOmni pinned to `1f557cba23191bba15b28728f3e201e96083b3fa`, files `minimax_h3_core/minimax_h3_dit.py` and `minimax_h3_core/packed_sequence.py`.

- Video patchification is `[1,24,T,H,W] -> [T*(H/2)*(W/2),96]`, with channel/patch order `T,H/2,W/2,C,1,2,2`.
- Audio packing is channel-major: `[channels,32,audio_t] -> [channels*audio_t,32]`.
- Joint sequence layout is `[text | condition | audio | video]`.
- RoPE metadata is three-axis (t,h,w), FP64 at construction; token tags are video=0, text=1, audio=2.
- Input projections are applied per modality before scattering to packed row indices. Text passed here is already the output of GGUF condition_proj + both token refiners; do not apply them twice.
- `studio/packing.py` currently supports T2VA assembly (no keyframe condition rows). FL2VA keyframe position metadata is represented by the builder, but actual keyframe latent insertion remains a separate next step.
- Synthetic geometry test uses latent shape (32,18,32), audio_t=202, and 17 text tokens. These are test shapes, not proof that the video VAE maps 121 source frames to exactly 32 latent frames. The 121-frame VAE temporal compatibility must be verified against the actual video VAE before end-to-end generation.
- This is input-row/metadata validation only; no DiT block or denoising step is claimed.



## FL2VA real input projections — implementation added, pending local test

The local GGUF metadata confirms both modality patch projections are F32:
- `video_patch_proj.weight`: GGUF shape (96, 5376), logical PyTorch [5376, 96]; bias [5376].
- `audio_patch_proj.weight`: GGUF shape (32, 5376), logical PyTorch [5376, 32]; bias [5376].

Added `load_fl2va_input_projections` in `studio/packing.py`. It reads only these four small F32 tensors, reshapes their payloads into logical PyTorch [out,in] layout, and loads two FP32 linear modules. The existing `assemble_joint_embeddings` now has a compatible loader for the real GGUF projections; it patchifies video latents, packs audio latents, projects each modality, and scatters text/audio/video rows into the established packed sequence.

Added `tools/test_fl2va_input_projections.py`. It uses small synthetic latent tensors and the actual GGUF projection weights to verify finite projected rows, modality shapes, text-row preservation and packed output shape. This does not validate VAE latents, 121-frame temporal mapping, exact RoPE application, transformer blocks or generation. The test intentionally uses a small sequence to isolate input projections.


## Real text + modality embeddings into block 0 — test added

Added `tools/test_real_embeddings_block0.py` as the next integration test. It executes the full front-end chain:
1. Proven Qwen3-VL + ClipProj text encoder, with encoder unload after encoding.
2. Actual GGUF `condition_proj`, both token-refiner blocks and final norm.
3. Actual F32 video/audio patch projections.
4. Full target token geometry for 512x288 / 121 frames: video latent geometry (32,18,32), 4,608 video patch rows and 404 stereo audio rows. Text length is measured from the real prompt at runtime.
5. Real block-0 Q4_K projections, BF16 norms, rank-8 AdaLN and packed 3-axis RoPE.

The video and audio latent *values* remain seeded synthetic tensors; only their target shapes/row counts are real at this stage. This test is therefore the first integrated real-text/real-checkpoint-block execution, not a VAE or generation test. It does not validate all 50 blocks, final heads or decoding. It reports actual text token count, total sequence length, CUDA peak and elapsed time.


## Reference authority and AdaLN correction (2026-12-12)

- Primary transformer semantics are checked against the MiniMax/Hugging Face-authored MiniMax-H3 implementation in Hugging Face Diffusers: `src/diffusers/models/transformers/transformer_minimax_h3.py`. The official MiniMax-H3 repository's FL2VA model index identifies the FL2VA transformer class as `MiniMaxH3DiTModel`. VeOmni is not the authority for implementation decisions; it may be consulted only as a secondary cross-check.
- For the pruned `adaln_t_table` checkpoint form, cross-check the curve path against the H3-specific pruned implementation in Comfy-Org/ComfyUI and InvokeAI. The curve table replaces the full timestep MLP and is interpolated directly; the pruned AdaLN projection is SiLU-free.
- **Correct AdaLN output layout:** the official MiniMax/Hugging Face Diffusers implementation projects to 18 × hidden outputs, reshapes to `(-1, 6 * hidden_size)`, then chunks the six parameters. This establishes modality-major output rows: `[video:6 params, text:6 params, audio:6 params]`. The pruned rank-8 projection preserves this output-row order. Reshape to `[3, 6, hidden]`, not `[6, 3, hidden]`. This supersedes the earlier incorrect parameter-major interpretation.
- The isolated test now derives audio timestep from the official separate video/audio flow-shift mapping (video shift 12, audio shift 3) at a common video sigma, rather than using unrelated arbitrary timesteps. This remains a single-block engineering test, not proof of full inference.

## Performance objective — Krea 2 Turbo class

The engineering objective is to make standalone MiniMax-H3 FL2VA perform as close as practical to the user's Krea 2 Turbo low-VRAM implementation on the same GTX 1650 4GB / 16GB RAM machine. Performance is a first-class acceptance criterion, not a later polish task. Every major implementation choice must be measured on this hardware for wall time, peak VRAM, system RAM, disk traffic and output parity. Prefer bounded-memory streaming, fused/compiled kernels only when measured faster, and aggressive model-stage unloading. Do not accept an implementation merely because a synthetic component test passes. Keep the initial 512x288, 121-frame (~5-second) target unchanged until a correct end-to-end path exists.


## 2026-12-12 — Current block-0 validation status

The user's latest `REAL-EMBEDDINGS BLOCK-0 PASS` was generated before the QKV and SwiGLU corrections above. Its measured timings and memory remain useful only as rough workload observations; its numerical output is not a valid reference-conformance result. Re-run `tools/test_real_embeddings_block0.py` after pulling the corrected token-refiner and DiT implementations. If it passes, it will validate real text conditioning and the corrected block-0 path with synthetic video/audio latent values. It still will not validate the VAE, 50-block denoising trajectory, final output heads or media generation.


## 2026-12-12 — AdaLN modality ordering corrected against official forward

The official MiniMax/Hugging Face Diffusers implementation calls the AdaLN projection, reshapes its output to `(-1, 6 * hidden_size)`, then chunks the last dimension into six parameters. Because the projection has 18 * hidden output rows, this establishes three consecutive modality rows, each carrying six parameters: video, text, audio. The pruned rank-8 projection retains the same output-row ordering. The block-0 test now reshapes each projection result to `[3, 6, hidden]` and selects `[modality, parameter]`. This supersedes the earlier incorrect parameter-major `[6, 3, hidden]` note. The user's previous PASS used the incorrect ordering and must not be treated as a valid block-0 numerical result. The test needs one rerun after this correction.

## Proven reference components — preserve and reuse

The user's working reference implementation is `https://github.com/ziyaad30/LowVRAM-MiniMax-H3`. Its video and audio VAEs are confirmed by the user to work flawlessly and are the reference implementations for this project. Before implementing VAE stages, inspect and adapt the relevant standalone code from that repository rather than replacing it with a new decoder or guessed implementation:

- `engine/video_vae.py` and `engine/h3_native/vae.py`
- `engine/audio_vae.py`
- Reference generation integration: `engine/pipeline.py`

The reference project's image resizing dependency is **Scalerack** (`scalerack>=0.3.1,<0.4.0` in its requirements). Preserve this dependency and inspect its actual resize API/behavior before implementing image sizing or first-frame conditioning. Do not substitute a generic Pillow resize or claim equivalent quality without validation.

These are known-good reference components, not permission to import the reference repository as a runtime dependency. Keep this project standalone and adapt only the required implementation, with its licenses/notices respected. Validate VAE encode/decode and image-resize parity independently before integrating them into full generation.


## Verified real transformer and production sampler modules

The real 50-block + final-output-head test has passed on the target GTX 1650:
- Packed hidden sequence: 5,029 rows × 5,376 features.
- Real GGUF transformer: all 50 blocks passed.
- Real final heads: audio (404, 32), video (4,608, 96).
- Peak CUDA allocation: approximately 2,353 MiB.
- Input video/audio latents were synthetic; this was not a denoising or media-generation test.

Production modules now being assembled:
- `studio/transformer.py`: persistent GGUF reader, one-block-at-a-time Q4_K streaming, rank-8 AdaLN, multimodal RoPE, chunked joint attention, SwiGLU, and block progress callbacks. It returns final hidden states; it does not own prompt encoding or final output projections.
- `studio/output_heads.py`: final AdaLN and streamed video/audio output projections.
- `studio/scheduler.py`: independent Euler and RES Multistep schedule construction plus synchronized video/audio updates.
- `studio/sampler.py`: reusable joint denoising loop. It calls the model once per step and accepts a model-forward callback, keeping scheduler choice separate from transformer execution.
- `studio/packing.py`: latent patchification, packed sequence metadata, and modality input projections.

Supported sampler names are `euler` and `res_multistep`. The configured step range is 1–20; 8 is the recommended starting point for the pruned checkpoint without Turbo LoRA, not a fixed setting. Euler uses the shifted `steps+1` linear sigma grid from the reference H3 flow scheduler. RES Multistep uses the reference 1000-entry sigma table and its second-order update with Euler boundary behavior. Video/audio shifts default to 12.0/3.0.

Current tests:
- `tools/test_scheduler_options.py`: both schedules and coupled updates across every step count 1–20.
- `tools/test_joint_sampler.py`: production sampler loop with a deterministic tiny model.
- `tools/test_real_50_block_stream.py`: production `H3Transformer` plus real final heads, with synthetic latents.

The remaining critical integration is the real denoising callback: pack current video/audio latents, assemble joint embeddings, run `H3Transformer`, apply `H3OutputHeads`, then unpatchify/unpack predictions before returning them to `JointFlowSampler`. After that, decode with the proven reference video/audio VAEs and mux the synchronized output. Do not rewrite those VAEs.


## Central configuration

All model and runtime paths are centralized in `management/settings.py`. Do not hardcode model locations in tests, engine modules, or the eventual app.

Configured paths:
- `DIFFUSION_MODEL_PATH`: pruned Q4_K FL2VA GGUF.
- `TEXT_ENCODER_PATH`: Qwen3-VL GGUF.
- `CLIP_PROJECTION_PATH`: ClipProj safetensors.
- `VIDEO_VAE_PATH`: `minimax_h3_lightvae_lite_vae_int8_convrot.safetensors`.
- `AUDIO_VAE_PATH`: `minimax_h3_audio_vae_fp32.safetensors`.
- `OUTPUT_DIR`: generated media destination.

The video/audio VAE filenames above are taken from the working reference repository's `management/settings.py`. Every path can be overridden through its corresponding `H3_...` environment variable. The model root can be changed once with `H3_MODELS_DIR`.

The same settings module owns generation defaults (512×288, 24 FPS, 121 frames, 8 recommended steps, RES Multistep default), valid step range (1–20), scheduler choices (RES Multistep/Euler), flow shifts, and measured streaming tile defaults. These are defaults, not fixed generation restrictions. Per-generation values remain overrideable.
