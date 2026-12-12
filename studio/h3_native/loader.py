"""Streaming safetensors loader for the standalone MiniMax H3 VAE.

Only one dense source tensor is materialized at a time. INT8 ConvRot weights are
wrapped directly from safetensors and dense tensors are assigned immediately, avoiding
the former full-checkpoint Python state-dict copy and FP32->FP16 duplication.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
from safetensors import safe_open
from comfy_kitchen.tensor import QuantizedTensor, TensorWiseINT8Layout


@dataclass(frozen=True)
class Signature:
    name: str
    keys: tuple[str, ...] = ()


class Header:
    def __init__(self, path, shapes, metadata):
        self.path, self.shapes, self.metadata = str(path), shapes, metadata or {}

    def require(self, signature):
        missing = [key for key in signature.keys if key not in self.shapes]
        if missing:
            raise ValueError(f"{self.path} is not {signature.name}; missing {missing[:4]}")

    def identifies(self, signature):
        return bool(signature.keys) and all(key in self.shapes for key in signature.keys)

    def block_count(self, prefix):
        ids = [int(key[len(prefix):].split(".", 1)[0]) for key in self.shapes
               if key.startswith(prefix) and key[len(prefix):].split(".", 1)[0].isdigit()]
        return max(ids) + 1 if ids else 0

    def metadata_json(self, section):
        try:
            value = json.loads(self.metadata.get(section, "{}"))
            return value if isinstance(value, dict) else {}
        except (TypeError, ValueError):
            return {}


def read_header(path):
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        shapes = {key: tuple(handle.get_slice(key).get_shape()) for key in handle.keys()}
        return Header(path, shapes, handle.metadata() or {})


def _marker(tensor):
    return json.loads(bytes(tensor.to(torch.uint8).tolist()).decode("utf-8"))


def load_codec(vae_path, device, *, what, construct: Callable, dtype=None,
               signature=None, key_map=None, state_map=None, skip_prefixes=(), include_prefixes=()):
    path = Path(vae_path)
    header = read_header(path)
    if signature is not None:
        header.require(signature)

    with torch.device("meta"):
        model = construct(header)

    # Keep only small key/shape metadata. Never build a checkpoint-sized state dict.
    selected = {key for key in header.shapes
                if ((key.startswith("decoder.") or key.startswith("post_quant_conv.")
                     or key in {"latents_mean", "latents_std"}
                     or any(key.startswith(prefix) for prefix in include_prefixes))
                    and not any(key.startswith(prefix) for prefix in skip_prefixes))}
    if state_map is not None:
        # The H3 video state mapper is intentionally tensor-local (latent-stat reshape).
        # A whole-dict mapper would defeat streaming and is therefore rejected.
        if getattr(state_map, "__name__", "") not in {"<lambda>"}:
            raise TypeError("Streaming loader requires a tensor-local state mapper.")
    loaded, quantized, scales, markers = set(), set(), {}, {}
    convrot_count = 0
    expected = model.state_dict()
    expected_names = set(expected)
    del expected

    with safe_open(str(path), framework="pt", device="cpu") as handle:
        available = set(handle.keys())
        missing = sorted(selected - available)
        if missing:
            raise RuntimeError(f"{what} checkpoint keys disappeared: {missing[:5]}")

        # First pass: read only tiny quant metadata (scales and ConvRot markers).
        quant_bases = {key[:-len(".weight")] for key in selected
                       if key.endswith(".weight") and header.shapes[key] and
                       len(header.shapes[key]) == 2}
        for base in quant_bases:
            scale_key, marker_key = base + ".weight_scale", base + ".comfy_quant"
            if scale_key in available:
                scales[base] = handle.get_tensor(scale_key)
            if marker_key in available:
                markers[base] = _marker(handle.get_tensor(marker_key))

        # Second pass: materialize, assign, and release one tensor at a time.
        for key in selected:
            if key.endswith((".weight_scale", ".comfy_quant")):
                continue
            tensor = handle.get_tensor(key)
            if key.endswith(".weight") and tensor.dtype == torch.int8:
                base = key[:-len(".weight")]
                module = model.get_submodule(base)
                if not hasattr(module, "load_quantized"):
                    raise RuntimeError(f"{key} is INT8 but {base} is not a quantized Linear")
                scale = scales.pop(base, None)
                profile = markers.get(base)
                if scale is None:
                    raise RuntimeError(f"{key} has no matching .weight_scale tensor")
                if not profile or not profile.get("convrot", False):
                    raise RuntimeError(f"{key} is missing its explicit ConvRot quantization profile.")
                params = TensorWiseINT8Layout.Params(
                    scale=scale, orig_dtype=dtype or torch.float16,
                    orig_shape=tuple(tensor.shape), is_weight=True, convrot=True,
                    convrot_groupsize=int(profile.get("convrot_groupsize", 256)))
                module.load_quantized(QuantizedTensor(tensor, "TensorWiseINT8Layout", params))
                quantized.add(key)
                convrot_count += 1
                del tensor
                continue

            if tensor.is_floating_point():
                tensor = tensor.to(dtype=dtype or torch.float16)
            # Reshape latent statistics exactly as the previous H3 video mapper did.
            if key in {"latents_mean", "latents_std"}:
                tensor = tensor.view(1, -1, 1, 1, 1)
            result = model.load_state_dict({key: tensor}, strict=False, assign=True)
            if key not in expected_names or key in result.unexpected_keys:
                raise RuntimeError(f"{what} has unexpected tensor: {key}")
            if key in result.missing_keys:
                # Missing keys here are normal because assignment is deliberately incremental.
                pass
            loaded.add(key)
            del tensor, result

    if scales:
        raise RuntimeError(f"orphan INT8 scales: {list(scales)[:4]}")
    if not convrot_count and any(key.startswith("decoder.") for key in selected):
        raise RuntimeError("No ConvRot profiles were found in the INT8 VAE decoder.")

    from .vae import (LATENTS_MEAN, LATENTS_STD, PIXEL_MEAN, PIXEL_STD,
                      ROPE_THETA, VIDEO_ROPE_DIM_RATIO)
    model.pixel_mean = torch.tensor(PIXEL_MEAN, dtype=torch.float32).view(1, 3, 1, 1, 1)
    model.pixel_std = torch.tensor(PIXEL_STD, dtype=torch.float32).view(1, 3, 1, 1, 1)
    if model.latents_mean.is_meta:
        model.latents_mean = torch.tensor(LATENTS_MEAN).view(1, -1, 1, 1, 1)
    if model.latents_std.is_meta:
        model.latents_std = torch.tensor(LATENTS_STD).view(1, -1, 1, 1, 1)
    dim = int(64 * VIDEO_ROPE_DIM_RATIO)
    model.decoder.pos_embed.inv_freq = 1 / ROPE_THETA ** torch.arange(0, 1, 2 * 3 / dim,
                                                                     dtype=torch.float32)
    if model.decoder.mask_token.is_meta:
        model.decoder.mask_token = torch.zeros(1, 1, model.decoder.register_tokens.shape[-1])
    if model.post_quant_conv.weight.is_meta:
        model.post_quant_conv.weight = torch.nn.Parameter(
            torch.eye(24, dtype=torch.float16).view(24, 24, 1, 1, 1), requires_grad=False)
    if model.post_quant_conv.bias is not None and model.post_quant_conv.bias.is_meta:
        model.post_quant_conv.bias = torch.nn.Parameter(
            torch.zeros(24, dtype=torch.float16), requires_grad=False)

    unloaded = [name for name, parameter in model.decoder.named_parameters()
                if parameter.is_meta and not any(
                    ("decoder." + name).startswith(prefix) for prefix in skip_prefixes
                )]
    for prefix in include_prefixes:
        module = model.get_submodule(prefix.rstrip("."))
        missing_module = [name for name, parameter in module.named_parameters() if parameter.is_meta]
        if missing_module:
            unloaded.extend(prefix + name for name in missing_module)
    if unloaded:
        raise RuntimeError(f"{what} left decoder parameters unloaded: {unloaded[:6]}")
    model.eval().requires_grad_(False)
    return model


def load_module_from_safetensors(model, checkpoint_path, source_prefix, module, *,
                                 dtype=torch.float16, require_convrot=True):
    """Materialize one meta-device module from a safetensors prefix.

    Only tensors belonging to this module are read. The caller can move the
    module to its compute device and return it to meta afterwards, keeping the
    complete checkpoint out of host RAM.
    """
    loaded = set()
    expected = set(module.state_dict().keys())
    scales = {}
    markers = {}
    convrot_count = 0

    with safe_open(str(checkpoint_path), framework="pt", device="cpu") as handle:
        available = set(handle.keys())
        names = [key for key in available if key.startswith(source_prefix)]
        if not names:
            raise RuntimeError(f"No checkpoint tensors found for {source_prefix}")

        bases = {key[len(source_prefix):-len(".weight")] for key in names
                 if key.endswith(".weight") and len(handle.get_slice(key).get_shape()) == 2}
        for base in bases:
            scale_key = source_prefix + base + ".weight_scale"
            marker_key = source_prefix + base + ".comfy_quant"
            if scale_key in available:
                scales[base] = handle.get_tensor(scale_key)
            if marker_key in available:
                markers[base] = _marker(handle.get_tensor(marker_key))

        for source_name in names:
            local_name = source_name[len(source_prefix):]
            if local_name.endswith((".weight_scale", ".comfy_quant")):
                continue
            tensor = handle.get_tensor(source_name)
            if local_name.endswith(".weight") and tensor.dtype == torch.int8:
                base = local_name[:-len(".weight")]
                target = module.get_submodule(base)
                scale = scales.pop(base, None)
                profile = markers.get(base)
                if not hasattr(target, "load_quantized") or scale is None:
                    raise RuntimeError(f"Incomplete quantized tensor pair: {source_name}")
                if not profile or not profile.get("convrot", False):
                    raise RuntimeError(f"{source_name} has no explicit ConvRot profile.")
                params = TensorWiseINT8Layout.Params(
                    scale=scale, orig_dtype=dtype, orig_shape=tuple(tensor.shape),
                    is_weight=True, convrot=True,
                    convrot_groupsize=int(profile.get("convrot_groupsize", 256)))
                target.load_quantized(QuantizedTensor(tensor, "TensorWiseINT8Layout", params))
                loaded.add(local_name)
                convrot_count += 1
                del tensor
                continue

            if tensor.is_floating_point():
                tensor = tensor.to(dtype=dtype)
            result = module.load_state_dict({local_name: tensor}, strict=False, assign=True)
            if local_name not in expected or local_name in result.unexpected_keys:
                raise RuntimeError(f"Unexpected tensor in {source_prefix}: {local_name}")
            loaded.add(local_name)
            del tensor, result

    missing = sorted(expected - loaded)
    if missing:
        raise RuntimeError(f"Incomplete module {source_prefix}; missing {missing[:8]}")
    if scales:
        raise RuntimeError(f"Orphan quantization scales in {source_prefix}: {list(scales)[:4]}")
    if require_convrot and not convrot_count:
        raise RuntimeError(f"No ConvRot weights found in {source_prefix}")
    module.eval().requires_grad_(False)
    return module
