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
