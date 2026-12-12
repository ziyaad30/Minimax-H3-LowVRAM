# Project Notes — Non-Negotiable Requirements

These notes are persistent project constraints. Read them before changing, refactoring, or moving code. Update them when the user establishes a new project requirement. Do not remove or weaken existing requirements unless the user explicitly asks.

## Memory management — preserve block trimming

- The production 50-block transformer MUST retain host-memory trimming every 4 transformer blocks.
- Do not remove, bypass, reduce the frequency of, or silently replace this trimming during refactors, module extraction, optimization, or test-to-production migrations.
- The trim operation must preserve the tested Windows behavior:
  - Python garbage collection.
  - CUDA cache cleanup.
  - CRT heap release attempts for UCRT and MSVCRT via `_heapmin`.
  - Windows process heap compaction via `HeapCompact`.
  - Cold working-set page trimming via `EmptyWorkingSet`.
  - Before/after reporting of working-set and private-commit memory.
- Keep the trim interval configurable through central settings, with a default of 4 blocks. A setting must not silently disable trimming in the production pipeline.
- Emit a progress event/log at each trim so the user can see when it runs and what memory measurements changed.
- Working-set reduction and private-commit reduction are different measurements. Never claim private memory was released merely because working set decreased.

## Refactoring and regression prevention

- Moving code from tests into production modules must preserve all working behavior and operational safeguards, not just numerical output.
- Before replacing or extracting a working implementation, compare the complete source and carry over its memory management, cleanup cadence, progress reporting, cancellation behavior, validation, and error handling.
- Do not delete a working feature merely because it appears unused or because a new abstraction has been introduced.
- Tests should exercise the production implementation. Do not let a production refactor silently remove functionality previously covered by a working test.
- After a refactor, inspect the diff specifically for removed functionality and run the relevant regression tests before declaring success.


## VAE load ordering and denoising isolation

- Do not construct, preload, or load either Video VAE or Audio VAE before joint transformer denoising has completed and the transformer has been closed/offloaded.
- The Video VAE may load only after denoising; close and release it before loading the Audio VAE.
- Keep VAE decoder imports lazy in end-to-end tests where practical, so VAE modules are not initialized during text encoding or denoising.
- File-existence checks do not count as model loading; do not read checkpoint weights or instantiate decoder objects before the decode stage.
- Memory investigations must report process RSS/system available memory and CUDA allocated/reserved memory immediately after Qwen/Llama closes, after conditioning refinement, after transformer construction, and after transformer close. Do not infer successful offload from a close call alone.

## H3 Studio mock UI decisions

- The sidebar must be wide enough for a readable H3 Studio wordmark; on narrow screens it may collapse to a compact H3 mark.
- Keep the sidebar free of decorative navigation icons or controls that do not perform a real function. The local-engine status indicator is informational.
- The video player owns its playback and fullscreen controls. Do not add duplicate fit/fullscreen buttons around the preview.
- Generated audio is joined/muxed with the video output. Do not add a separate audio player or standalone audio playback panel; label the video output as including audio.

## Aspect ratio and duration controls

- The creation UI must offer a visible 9:16 portrait preset (288x512 at the current 32-pixel-aligned preview dimensions), suitable for vertical short-form video.
- The preview stage must follow the selected width/height aspect ratio rather than remaining fixed at 16:9.
- Duration must be user-editable, not restricted to a small fixed list. The UI accepts whole-second requests from 1 through 20 seconds at the current 24 FPS default, including 1, 2, 3, and 4 seconds.
- Show requested duration and requested frame count clearly. The production engine must pass the request through the VAE temporal planner and report the actual supported decoded frame count; do not assume requested frames always equal decoded frames.

## Generation requirements

- The FL2VA pipeline must support both Euler and RES Multistep schedulers.
- Step count is user-configurable from 1 through 20. Eight steps is a recommendation for the pruned model without Turbo LoRA, not a hardcoded limit or forced default behavior.
- Video and audio remain jointly denoised with their respective sigma schedules.
- Do not add Turbo LoRA until standard generation works end-to-end.
- Reuse the proven video/audio VAE implementation from the reference project rather than rewriting it without explicit need.
- Keep model paths and shared runtime defaults centralized in `management/settings.py`.

## Environment and implementation constraints

- Target environment: NVIDIA GTX 1650 4 GB VRAM and 16 GB system RAM.
- Keep the engine standalone; do not introduce ComfyUI imports.
- Do not write intermediate latent/debug `.pt` files.
- Keep logs concise and useful: stage/block progress, elapsed time, RAM/VRAM measurements, and actionable failures. Avoid per-tile log spam.


## 2026-12-12 — Proven reference VAE decoder ports added

Ported the known-good standalone MiniMax-H3 decoder implementation from `ziyaad30/LowVRAM-MiniMax-H3` into this repository:
- `studio/video_vae.py`: CPU-resident INT8 ConvRot video decoder, staging one transformer block at a time to CUDA; original temporal frame streaming and output normalization retained.
- `studio/audio_vae.py`: original FP32 stereo BigVGAN decoder, decoding left/right channels sequentially on CPU.
- `studio/h3_native/`: native VAE architecture, safetensors/INT8 loader, quantized linear, attention, normalization and RoPE helpers.
- `studio/memory.py`: VAE memory snapshots.

The image-conditioning encoder was intentionally not ported in this decoder-only step. No ComfyUI runtime imports are used. The `comfy-kitchen` package is retained only for its quantized tensor/layout primitives used by the INT8 checkpoint loader; see `requirements-vae.txt`. Third-party attribution and Apache-2.0 license text are included.

Added `tools/test_real_vae_decoders.py`. It loads the configured real checkpoints and independently decodes deterministic zero latents at the production 512x288 / 124-frame geometry, checking video frame shape, stereo audio sample count, and finite outputs. This is a decoder/checkpoint smoke test, not yet a decode of sampler-produced latents or an end-to-end generation test. Run locally with `python tools/test_real_vae_decoders.py`.


## 2026-12-12 — Default video duration aligned to VAE temporal ladder

- The default output is 512x288 at 24 FPS for 124 frames. The video VAE temporal plan cannot emit exactly 121 frames; 124 is the next supported frame count above that request.
- VAE smoke-test latent time is derived from `TemporalPlan.of_frames(DEFAULT_FRAMES)` rather than duplicating the codec's temporal arithmetic. Audio latent length continues to derive from the configured frame count and FPS.


## 2026-12-12 — Duration and frame-count targets

- Do not treat the current 124-frame smoke-test default as a maximum duration or as the final duration target.
- Diffusers examples demonstrate up to 15 seconds, but MiniMax's own demonstrations show H3 generating up to 20 seconds. Keep 20 seconds as the project capability target; do not impose a 15-second cap based only on Diffusers examples.
- At the current default 24 FPS, the nominal frame budgets are:
  - 15 seconds: 360 frames.
  - 20 seconds: 480 frames.
- These are requested timeline frame counts, not permission to bypass the H3 VAE's temporal geometry. Use `TemporalPlan.of_frames()` / the codec's supported temporal ladder to determine latent T and the exact decoded frame count. Keep audio latent duration aligned to the same requested duration and FPS.
- When documenting or testing a duration, report requested seconds/FPS/frame count, planned latent T, actual decoded video frames, and audio sample count. Do not silently round a 15- or 20-second request down to the current 124-frame default.
- Before claiming 15- or 20-second generation works, validate the complete joint FL2VA path and both VAEs at the corresponding geometry on the target low-VRAM hardware.


## 2026-12-12 — First production H3 Studio application

- `app.py` is the local browser UI based on `mock_app.py`; Generate and Cancel call the real local generation manager rather than simulating progress.
- `studio/generation.py` wires Qwen3-VL/ClipProj conditioning, the production joint FL2VA sampler and 50-block transformer, then the proven Video VAE and Audio VAE decoders, and FFmpeg MP4/audio mux.
- Video VAE and Audio VAE imports/weights remain deferred until joint denoising completes and the transformer has closed. Video VAE closes before Audio VAE loads.
- The app provides 16:9, 9:16 and 1:1 presets, editable dimensions, whole-second duration from 1–20 seconds, 1–20 denoising steps, Euler/RES Multistep, and random or fixed seed.
- Requested duration/frame count and actual VAE-decoded frame count are shown separately. The VAE temporal ladder is authoritative; the app does not claim exact frame counts unsupported by the codec.
- The player uses the browser's native video controls; generated stereo audio is muxed into the MP4. No separate audio player is provided.
- FFmpeg must be installed and available on PATH. No intermediate latent/debug `.pt` files are written.
- The production app has been committed but still requires local end-to-end validation on the target GTX 1650 / 16 GB RAM machine. Do not claim full generation is verified until the user runs it.


## 2026-12-12 — Duration display follows H3 temporal ladder

- H3 video frame counts follow the codec's `17k + 5` ladder at 24 FPS: `k = max(0, round((seconds * fps - 5) / 17))`, `frames = 17k + 5`.
- The backend continues to use the authoritative `snap_frames()` and `TemporalPlan` from `studio/h3_native/vae.py`; the browser uses the equivalent small calculation only for immediate UI feedback.
- Duration readout now displays codec-valid frame count and actual duration, not the raw requested `seconds * 24` frame count. The generation result separately reports requested frames, planned frames/duration, and decoded frames/duration.
- Audio latent length is based on the planned codec duration so muxed audio follows the actual generated video timeline.


## 2026-12-12 — Live system and GPU memory telemetry

- H3 Studio samples host RAM and GPU memory on a dedicated background thread every 750 ms while generation is running; sampling does not depend on transformer block or denoising progress callbacks.
- The UI reports total system RAM used/total and available memory, with process RSS as supporting detail.
- GPU reporting uses device-wide used/free/total memory plus PyTorch allocated/reserved values. CUDA telemetry is sampled only after the CUDA context is initialized, avoiding an unnecessary context initialization just to paint an idle dashboard.
- Telemetry is observational and does not call CUDA synchronize; it must not interfere with the production block-trimming cadence or VAE load ordering.


## 2026-12-12 — Activity and portrait preset corrections

- Removed the ETA field; H3 Studio does not have a reliable generation-time estimate yet and must not display a misleading placeholder.
- Initialize the active generation step at 1 of N immediately when generation starts. The UI also guards against rendering step zero as a dash while the first progress callback is pending.
- Keep the 16:9 landscape, 9:16 portrait, and 1:1 square presets as three equal-width buttons in one row/grid; use the same dimensions and visual treatment for all three, with only the selected state highlighted. The 9:16 preset selects 288×512.


## 2026-12-12 — Block-level denoising ETA

- Denoising progress is measured across the full transformer workload: `steps × 50 blocks`.
- Every completed transformer block reports its denoising step, global completed-block count, and total-block count. The UI updates block progress and the denoising ETA on each block callback, without waiting for a full denoising step.
- ETA uses the average transformer-forward time per completed block, accumulated across completed steps, multiplied by the remaining block count. It is explicitly a denoising ETA; later VAE decode, video encoding, audio decode, and mux time are not included.
- Overall denoising percentage advances across all steps rather than resetting to the same 50-block percentage on each step. The existing four-block memory trim cadence and trim reporting remain intact.


## 2026-12-12 — Keep progress bar on global block scale

- Every denoising progress event uses the same global completed-block fraction: `completed_blocks / (steps × 50)`.
- The model-forward-complete and sampler step-complete callbacks report the completed step as `step × 50` blocks; they must not publish a separate step-based percentage that can move the bar backwards or reset its scale.
- Progress percentage remains monotonic throughout the complete transformer workload. The UI's progress bar and ETA share the same global block accounting.


## 2026-12-12 — Fix embedded HTML Python syntax

- The portrait preset CSS pseudo-element must escape its double quotes inside the Python double-quoted PAGE string (`content:\"↕ \"`).
- Keep the embedded page assignment as a single `PAGE = ...` assignment. Run a Python syntax compilation check on `app.py` before pushing UI string changes.


## 2026-12-12 — Embed H3 Studio page safely

- The HTML/JavaScript page spans multiple physical source lines. It must use a triple-quoted Python string, not a single-line double-quoted string.
- Keep CSS/HTML attribute quotes valid without relying on a fragile single-line escape sequence. Run `python -m py_compile app.py` before pushing UI changes.


## 2026-12-12 — Flask Studio web application

- H3 Studio uses Flask, following the established Krea 2 application structure: `app.py`, `templates/index.html`, and `static/style.css` / `static/app.js`.
- Do not replace Flask with `http.server`, `BaseHTTPRequestHandler`, or a custom HTTP server.
- Keep generation orchestration in the existing `GenerationManager` and FL2VA implementation in `studio/generation.py`; the Flask layer only serves the UI and JSON/file routes.
- Routes: `/`, `/api/status`, `/api/generate`, `/api/cancel`, and `/outputs/<filename>`.
- MP4 output delivery must preserve browser byte-range requests for seeking and playback.
- Keep the 16:9, 9:16, and 1:1 aspect-ratio presets visually consistent: three equal-width buttons in one grid, with the active preset highlighted. Do not make portrait a full-width special-case button.
- Keep CSS and JavaScript out of Python source. Use Flask `render_template()` and `url_for('static', ...)`.
- Validate Python syntax and Flask route/template behavior before pushing app-layer changes; do not claim local GPU generation is tested by a web-layer smoke test.


## 2026-12-12 — Four aspect-ratio presets

- The creation UI has four equal-width aspect preset buttons, in this order: Landscape 16:9 (512x288), Portrait 4:5 (512x640), Square 1:1 (512x512), and Vertical 9:16 (288x512).
- All preset dimensions remain multiples of 32. Exactly one preset is visibly active and exposes `aria-pressed=true`; selecting a preset updates the editable width and height fields and preview aspect.
- Keep all four buttons equal width; do not make the vertical preset span the row.


## 2026-12-12 — Single-script Turbo LoRA compatibility test

- Use only `tools/test_turbo_lora.py` for the initial FL2V Turbo LoRA preflight; do not proliferate separate test scripts.
- The test validates the ComfyUI fused-projection safetensors inventory and dimensions against the standalone 50-block Q4_K transformer, including fused QKV, attention output, MLP FC1/FC2, alpha and rank. Rank is recorded per projection pair; different targets may legitimately use different ranks (for example, 128 and 384). Scaling is calculated as alpha divided by that pair's own rank.
- It validates low-rank arithmetic against a small dense reference, then applies block 1's adapter factors to actual Q4_K projection outputs. It does not load the full LoRA state-dict or write intermediate files.
- This is a compatibility/projection test only. It does not establish FL2V conditioning support, full 50-block Turbo denoising, four-step quality, or production integration. Do not add the adapter to production until those are separately established.
- Run from the project root with `python tools/test_turbo_lora.py`. Optional `--lora` and `--model` arguments override the configured checkpoint paths.


## 2026-12-12 — Optional FL2V Turbo LoRA in H3 Studio

- H3 Studio exposes an opt-in Turbo LoRA checkbox and strength control (0–2, default 1.0). The default remains disabled; standard generation is unchanged when unchecked.
- The configured adapter is `models/loras/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors`; override with `H3_TURBO_LORA`.
- `studio/turbo_lora.py` validates the complete 624-tensor ComfyUI inventory, including per-pair ranks and alpha. It streams only one of the 50 DiT blocks' factors to CUDA at a time and injects low-rank deltas into the existing Q4_K QKV, attention output, MLP FC1 and FC2 projection outputs.
- Preserve the checkpoint's native ComfyUI FC1 [gate; value] order. QKV B is split into its three 7168-row Q/K/V sections; each target uses its own alpha/rank scale.
- The checkpoint contains two token-refiner adapter blocks, but the current standalone `H3ModelForward` does not implement token-refiner execution. Those tensors are validated but not applied. Do not claim full 208-pair application.
- The adapter is trained as a four-step FL2V Turbo LoRA. The UI leaves step count user-configurable; quality outside its trained four-step setup is not established.
- This integration has not yet been run on the target GTX 1650. Validate Flask startup, the unmodified standard-generation path, and then one four-step Turbo generation locally before treating it as production-verified. Do not change the base GGUF or the existing four-block host-memory trim cadence.
