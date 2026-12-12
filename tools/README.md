# Development tests

These are temporary PyCharm-run verification scripts, not production modules.

## Retained tests

| Script | Purpose |
|---|---|
| `test_real_embeddings_block0.py` | Real text conditioning + real modality projections + real block-0 weights. Video/audio latent values are synthetic. |
| `test_text_encoder.py` | Qwen3-VL + ClipProj smoke test. |
| `test_fl2va_packing.py` | CPU packing and patchification round-trip. |
| `test_q4_k.py` | Independent Q4_K decoder parity reference. |
| `test_q4_k_model.py` | Sampled real-GGUF Q4_K decoder parity. |
| `test_q4_k_matmul.py` | Sampled real-GGUF Q4_K projection parity. |
| `test_h3_hotpath.py` | Diagnostic benchmark for Q4_K row tiles and chunked-attention synchronization; no production imports. |
| `test_refiner_swiglu.py` | Regression test for the original H3 GGUF `[gate, value]` SwiGLU ordering. |

Run these directly from PyCharm. The Q4_K model and matmul tests import the helper in `test_q4_k.py`.

## Housekeeping rule

Keep this folder small. Keep focused parity tests and the current hot-path benchmark; remove one-off inspection scripts, completed benchmark scripts, superseded tests and invalid experiments after recording durable findings in `ARCHITECTURE.md`. Nothing in this folder may be imported or launched by the production application.
