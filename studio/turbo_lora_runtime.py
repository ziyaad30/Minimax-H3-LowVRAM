"""Bridge the optional Turbo LoRA into the existing Flask generation path."""
from __future__ import annotations

import threading

from studio.generation import generate_video as _generate_video
from studio import model_forward
from studio.turbo_lora import H3ComfyTurboLoRA, DEFAULT_PATH

_PATCH_LOCK = threading.RLock()
_ACTIVE = threading.local()
_BASE_MODEL_FORWARD = model_forward.H3ModelForward


class _TurboAwareModelForward(_BASE_MODEL_FORWARD):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._turbo_adapter = getattr(_ACTIVE, "adapter", None)

    def __call__(self, *args, **kwargs):
        if self._turbo_adapter is None:
            return super().__call__(*args, **kwargs)
        if self.transformer is None:
            raise RuntimeError("Turbo LoRA cannot run after transformer close.")
        with self._turbo_adapter.inject():
            return super().__call__(*args, **kwargs)


def generate_video_with_turbo_lora(request, cancel, progress=None):
    """Use the ordinary pipeline unless the request explicitly enables Turbo."""
    payload = dict(request)
    enabled = payload.pop("turbo_lora", False)
    strength = payload.pop("turbo_lora_strength", 1.0)
    if not isinstance(enabled, bool):
        raise ValueError("turbo_lora must be a boolean.")
    if not enabled:
        return _generate_video(payload, cancel, progress)

    adapter = H3ComfyTurboLoRA(DEFAULT_PATH, strength=strength)
    print(
        f"[H3 Turbo LoRA] Enabled: {adapter.path.name} "
        f"(strength={adapter.strength:g}; trained for 4-step FL2V)",
        flush=True,
    )
    with _PATCH_LOCK:
        previous = model_forward.H3ModelForward
        _ACTIVE.adapter = adapter
        model_forward.H3ModelForward = _TurboAwareModelForward
        try:
            return _generate_video(payload, cancel, progress)
        finally:
            model_forward.H3ModelForward = previous
            _ACTIVE.adapter = None


__all__ = ["generate_video_with_turbo_lora"]
