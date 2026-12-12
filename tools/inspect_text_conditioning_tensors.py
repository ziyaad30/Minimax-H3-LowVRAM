"""Print only the GGUF tensors needed by the text-conditioning bridge.

Run in PyCharm. This is a metadata-only read: it does not decode tensor data
or allocate model weights.
"""
from pathlib import Path
from gguf import GGUFReader

MODEL_PATH = Path(
    r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models"
    r"\minimax_h3_fl2va_pruned-Q4_K.gguf"
)

PREFIXES = ("condition_proj.", "token_refiner.")

def main():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(MODEL_PATH)
    reader = GGUFReader(str(MODEL_PATH), mode="r")
    selected = [
        tensor for tensor in reader.tensors
        if tensor.name.startswith(PREFIXES)
    ]
    print(f"GGUF conditioning tensors: {len(selected)}", flush=True)
    for tensor in sorted(selected, key=lambda item: item.name):
        dims = tuple(int(value) for value in tensor.shape)
        qtype = getattr(tensor.tensor_type, "name", str(tensor.tensor_type))
        print(f"{tensor.name} | gguf_shape={dims} | type={qtype} | bytes={tensor.n_bytes}", flush=True)
    if not selected:
        raise RuntimeError("No condition_proj/token_refiner tensors found.")
    names = {tensor.name for tensor in selected}
    required = {"condition_proj.weight", "condition_proj.bias", "token_refiner.final_norm.weight"}
    missing = sorted(required - names)
    if missing:
        raise RuntimeError(f"Missing required conditioning tensors: {missing}")
    print("Metadata inspection complete; no tensor payloads were read.", flush=True)

if __name__ == "__main__":
    main()
