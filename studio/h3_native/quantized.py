"""Minimal INT8 ConvRot Linear used by the standalone H3 VAE."""
from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F
from comfy_kitchen.tensor import QuantizedTensor
class QuantizedLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        if bias: self.bias = nn.Parameter(torch.empty(out_features))
        else: self.register_parameter("bias", None)
    def load_quantized(self, qt: QuantizedTensor):
        del self.weight
        self.register_buffer("weight", qt)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)
