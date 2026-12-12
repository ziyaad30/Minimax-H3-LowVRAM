"""Bounded cross-generation host cache for MiniMax-H3 AdaLN projections.

Each plan stores the two modality-specific timestep projections for all 50
transformer blocks. Pinned host storage allows asynchronous D2H/H2D copies
without retaining the transformer or its weights on the GPU between jobs.
"""
from __future__ import annotations

import threading
from collections import OrderedDict

import torch

NUM_BLOCKS = 50
HIDDEN = 5376
PLAN_SHAPE = (NUM_BLOCKS, 3, 6, HIDDEN)
PLAN_BYTES = NUM_BLOCKS * 3 * 6 * HIDDEN * 4


class AdaLNPlanCache:
    """LRU cache of complete per-timestep-pair AdaLN plans on host memory."""

    def __init__(self, max_bytes: int) -> None:
        self.max_bytes = max(0, int(max_bytes))
        self._plans: OrderedDict[tuple, dict] = OrderedDict()
        self._resident_bytes = 0
        self._lock = threading.RLock()
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.pinned_plans = 0
        self.pageable_plans = 0

    def _release_plan(self, plan: dict) -> None:
        # Host slabs must remain alive until all queued transfers have finished.
        for event in (*plan["ready"].values(), *plan["uses"].values()):
            event.synchronize()

    def _evict_oldest(self) -> None:
        _, plan = self._plans.popitem(last=False)
        self._release_plan(plan)
        self._resident_bytes -= PLAN_BYTES
        self.evictions += 1

    def get(self, key: tuple, block_index: int) -> torch.Tensor | None:
        """Return [video-group, text-group, audio-group, 6, hidden] on CUDA."""
        with self._lock:
            plan = self._plans.get(key)
            if plan is None or block_index not in plan["ready"]:
                self.misses += 1
                return None
            self._plans.move_to_end(key)
            plan["ready"][block_index].synchronize()
            value = plan["host"][block_index].to(
                device="cuda", non_blocking=plan["pinned"]
            )
            used = torch.cuda.Event()
            used.record(torch.cuda.current_stream())
            plan["uses"][block_index] = used
            self.hits += 1
            return value

    def put(
        self,
        key: tuple,
        block_index: int,
        video: torch.Tensor,
        text: torch.Tensor,
        audio: torch.Tensor,
    ) -> None:
        """Queue two small D2H copies into the plan's host slab."""
        if self.max_bytes < PLAN_BYTES:
            return
        with self._lock:
            plan = self._plans.get(key)
            if plan is None:
                while self._plans and self._resident_bytes + PLAN_BYTES > self.max_bytes:
                    self._evict_oldest()
                try:
                    host = torch.empty(PLAN_SHAPE, dtype=torch.float32, pin_memory=True)
                    pinned = True
                    self.pinned_plans += 1
                except RuntimeError:
                    host = torch.empty(PLAN_SHAPE, dtype=torch.float32)
                    pinned = False
                    self.pageable_plans += 1
                plan = {"host": host, "pinned": pinned, "ready": {}, "uses": {}}
                self._plans[key] = plan
                self._resident_bytes += PLAN_BYTES
            else:
                self._plans.move_to_end(key)
            if block_index in plan["ready"]:
                return
            non_blocking = plan["pinned"]
            plan["host"][block_index, 0].copy_(video.detach(), non_blocking=non_blocking)
            plan["host"][block_index, 1].copy_(text.detach(), non_blocking=non_blocking)
            plan["host"][block_index, 2].copy_(audio.detach(), non_blocking=non_blocking)
            ready = torch.cuda.Event()
            ready.record(torch.cuda.current_stream())
            plan["ready"][block_index] = ready

    def clear(self) -> None:
        with self._lock:
            while self._plans:
                self._evict_oldest()

    def stats(self) -> dict:
        with self._lock:
            return {
                "hits": self.hits,
                "misses": self.misses,
                "plans": len(self._plans),
                "resident_mib": self._resident_bytes / 2**20,
                "pinned_plans": self.pinned_plans,
                "pageable_plans": self.pageable_plans,
                "evictions": self.evictions,
            }


__all__ = ["AdaLNPlanCache", "PLAN_BYTES", "PLAN_SHAPE"]
