#!/usr/bin/env python3
"""CPU reference tests for MiniMax-H3's rank-8 pruned AdaLN representation."""
from __future__ import annotations
import torch


def interpolate_adaln_table(table: torch.Tensor, timestep: torch.Tensor | float) -> torch.Tensor:
    """Linearly interpolate [grid, 8] table rows for normalized t in [0, 1]."""
    if table.ndim != 2 or table.shape[1] != 8:
        raise ValueError(f"Expected table [grid, 8], got {tuple(table.shape)}")
    if table.shape[0] < 2:
        raise ValueError("AdaLN table must contain at least two rows")
    t = torch.as_tensor(timestep, device=table.device, dtype=torch.float32).clamp(0.0, 1.0)
    position = t * (table.shape[0] - 1)
    lower = position.floor().long()
    upper = (lower + 1).clamp_max(table.shape[0] - 1)
    fraction = (position - lower).to(dtype=table.dtype).unsqueeze(-1)
    return torch.lerp(table[lower], table[upper], fraction)


def project_rank8_adaln(table: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor,
                        timestep: torch.Tensor | float) -> torch.Tensor:
    """Apply logical compressed weight [out, 8] to interpolated table rows."""
    if weight.ndim != 2 or weight.shape[1] != 8:
        raise ValueError(f"Expected logical weight [out, 8], got {tuple(weight.shape)}")
    if bias.shape != (weight.shape[0],):
        raise ValueError(f"Expected bias [{weight.shape[0]}], got {tuple(bias.shape)}")
    return torch.nn.functional.linear(interpolate_adaln_table(table, timestep).to(weight.dtype), weight, bias)


def run_tests() -> None:
    table = torch.arange(40, dtype=torch.float32).reshape(5, 8)
    assert torch.equal(interpolate_adaln_table(table, 0.0), table[0])
    assert torch.equal(interpolate_adaln_table(table, 1.0), table[-1])
    assert torch.allclose(interpolate_adaln_table(table, 0.125), (table[0] + table[1]) * 0.5)
    assert torch.equal(interpolate_adaln_table(table, -1.0), table[0])
    assert torch.equal(interpolate_adaln_table(table, 2.0), table[-1])
    weight = torch.arange(24, dtype=torch.float32).reshape(3, 8) / 10
    bias = torch.tensor([0.5, -0.5, 1.0])
    result = project_rank8_adaln(table, weight, bias, torch.tensor([0.0, 0.5, 1.0]))
    expected = torch.nn.functional.linear(table[[0, 2, 4]], weight, bias)
    assert result.shape == (3, 3) and torch.isfinite(result).all()
    assert torch.allclose(result, expected)
    print("AdaLN rank-8 reference: PASS | interpolation | projection | batch/shape/finite")


if __name__ == "__main__":
    run_tests()
