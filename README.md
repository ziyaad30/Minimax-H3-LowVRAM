# MiniMax-H3-LowVRAM

A from-scratch, low-VRAM inference engine for MiniMax-H3 FL2VA: joint video and audio generation.

**Active DiT target:** `minimax_h3_fl2va_pruned-Q4_K.gguf`

This project is a clean implementation. It does not migrate or reuse the previous LowVRAM-MiniMax-H3 generation pipeline.

## Development

- Stable baseline: `main`
- Active development: `dev/fl2va-from-scratch`
- Target environment: Windows, NVIDIA GTX 1650 4GB VRAM, 16GB system RAM.
- Runtime and optimization decisions will be based on inspecting the exact checkpoint and measuring the new implementation.

See [ARCHITECTURE.md](ARCHITECTURE.md) for verified FL2VA architecture facts, engineering constraints, and the first milestone.

## Core principles

- Preserve joint video/audio denoising and synchronization.
- No arbitrary hardcoded step limits.
- No intermediate latent/debug files written to disk.
- Minimize unnecessary CPU/GPU transfers and synchronization.
- Measure before optimizing; verify numerical parity after every kernel or execution-path change.
- No unrequested CI workflows or unrelated infrastructure.
