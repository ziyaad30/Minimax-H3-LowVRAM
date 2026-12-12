"""Regression test for MiniMax-H3 token-refiner SwiGLU checkpoint ordering."""
import torch
import torch.nn.functional as F

from studio.text_conditioning import _checkpoint_swiglu


def main():
    # Deliberately asymmetric halves: swapping them must produce a different result.
    gate = torch.tensor([[-2.0, 0.5, 3.0]], dtype=torch.float32)
    value = torch.tensor([[4.0, -1.5, 0.25]], dtype=torch.float32)
    fused = torch.cat((gate, value), dim=-1)

    actual = _checkpoint_swiglu(fused)
    expected = F.silu(gate) * value
    wrong_diffusers_order = F.silu(value) * gate

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert not torch.allclose(actual, wrong_diffusers_order)
    print("PASS | H3 GGUF SwiGLU order is [gate,value] -> SiLU(gate)*value")


if __name__ == "__main__":
    main()
