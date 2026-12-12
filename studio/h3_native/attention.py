"""Small SDPA adapter for the standalone H3 VAE."""
from __future__ import annotations
import torch.nn.functional as F
def attention(query, key, value):
    out = F.scaled_dot_product_attention(query, key, value, dropout_p=0.0, is_causal=False)
    return out.transpose(1, 2).reshape(query.shape[0], query.shape[2], -1)
