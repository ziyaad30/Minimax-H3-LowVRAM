"""Run real GGUF FL2VA input projections on synthetic modality latents."""
from pathlib import Path
import torch

from studio.packing import build_packed_fl2va, assemble_joint_embeddings, load_fl2va_input_projections

MODEL_PATH = Path(
    r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models"
    r"\minimax_h3_fl2va_pruned-Q4_K.gguf"
)

def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this test")
    device = torch.device("cuda")
    torch.manual_seed(23)

    # Small synthetic latent geometry keeps this an input-projection test,
    # not a VAE or 5-second generation test.
    video = torch.randn(1, 24, 2, 4, 6, dtype=torch.float32)
    audio = torch.randn(2, 32, 5, dtype=torch.float32)
    text = torch.randn(1, 7, 5376, dtype=torch.float32)
    packed = build_packed_fl2va(7, (2, 4, 6), 5, audio_channels=2)

    print("Loading actual F32 video/audio patch projections from GGUF...", flush=True)
    video_proj, audio_proj = load_fl2va_input_projections(str(MODEL_PATH), device=device)
    print("Projecting synthetic video/audio latents and assembling joint sequence...", flush=True)
    hidden = assemble_joint_embeddings(
        text, video, audio, packed,
        video_projection=video_proj, audio_projection=audio_proj,
    )
    torch.cuda.synchronize(device)

    expected = (1, packed["seq_len"], 5376)
    if tuple(hidden.shape) != expected:
        raise AssertionError(f"Expected {expected}, got {tuple(hidden.shape)}")
    if not torch.isfinite(hidden).all().item():
        raise FloatingPointError("Joint input embeddings contain NaN or Inf")
    text_rows = hidden[0, packed["text_pos"].to(device)]
    audio_rows = hidden[0, packed["audio_pos"].to(device)]
    video_rows = hidden[0, packed["video_pos"].to(device)]
    if not torch.equal(text_rows, text[0].to(device)):
        raise AssertionError("Text rows changed during sequence assembly")
    if audio_rows.shape != (10, 5376) or video_rows.shape != (12, 5376):
        raise AssertionError(f"Unexpected modality output shapes: {audio_rows.shape}, {video_rows.shape}")
    print(
        f"FL2VA INPUT PROJECTION PASS | sequence={tuple(hidden.shape)} "
        f"| text={tuple(text_rows.shape)} audio={tuple(audio_rows.shape)} "
        f"video={tuple(video_rows.shape)} | rms={hidden.float().square().mean().sqrt().item():.5f}",
        flush=True,
    )

if __name__ == "__main__":
    main()
