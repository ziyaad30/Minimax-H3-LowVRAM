"""Optional fused VAE kernels are disabled; use the PyTorch path."""
def fused_available(device, dtype):
    return False
def pad_conv3d(*args, **kwargs):
    raise RuntimeError("The optional fused Conv3D path is disabled in the standalone H3 VAE.")
