# Third-party notices

The standalone H3 VAE architecture and temporal/spatial decode implementation in
`engine/h3_native/vae.py`, plus the adapted normalization and RoPE helpers, are
derived from **thenoise** by Lemonade Community:

- Source: https://github.com/lemonade-sdk/thenoise
- Pinned source revision: `d89366c181b677fa12966d4a099f9a8fd9ce8547`
- License: Apache License 2.0
- Local modifications: ComfyUI-free safetensors loading, separate post-quant convolution,
  INT8 ConvRot tensor reconstruction, and CPU-resident decoder-block streaming.

The full Apache-2.0 license text is in `licenses/THENOISE-APACHE-2.0.txt`.
