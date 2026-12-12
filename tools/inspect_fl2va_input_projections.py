"""Inspect only FL2VA video/audio input-projection tensor metadata.

No tensor payloads are accessed or decoded. Run with PyCharm.
"""
from pathlib import Path
from gguf import GGUFReader

MODEL_PATH = Path(
    r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models"
    r"\minimax_h3_fl2va_pruned-Q4_K.gguf"
)
REQUIRED = (
    "video_patch_proj.weight",
    "video_patch_proj.bias",
    "audio_patch_proj.weight",
    "audio_patch_proj.bias",
)

def main():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(MODEL_PATH)
    reader = GGUFReader(str(MODEL_PATH), mode="r")
    tensors = {t.name: t for t in reader.tensors}
    print("FL2VA input-projection tensors:", flush=True)
    missing = []
    for name in REQUIRED:
        tensor = tensors.get(name)
        if tensor is None:
            print(f"{name} | MISSING", flush=True)
            missing.append(name)
            continue
        shape = tuple(int(v) for v in tensor.shape)
        qtype = getattr(tensor.tensor_type, "name", str(tensor.tensor_type))
        print(f"{name} | gguf_shape={shape} | type={qtype} | bytes={tensor.n_bytes}", flush=True)
    if missing:
        raise RuntimeError(f"Missing input-projection tensors: {missing}")
    print("Input-projection metadata inspection complete; no tensor payloads read.", flush=True)

if __name__ == "__main__":
    main()
