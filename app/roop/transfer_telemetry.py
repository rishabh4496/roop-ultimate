"""P8D data-only transfer telemetry and DLPack ownership contract (no CUDA, stdlib only)."""
from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .byte_budget import check_bytes


class TransferTelemetry:
    """Bytes and counts accumulated per route; thread-safe, snapshot-only reads."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._bytes: Dict[str, int] = {}
        self._count: Dict[str, int] = {}

    def record(self, route: str, nbytes: int) -> None:
        if not isinstance(route, str) or not route:
            raise ValueError("route must be a non-empty string")
        check_bytes("nbytes", nbytes)
        with self._lock:
            self._bytes[route] = self._bytes.get(route, 0) + nbytes
            self._count[route] = self._count.get(route, 0) + 1

    def snapshot(self) -> Dict[str, Tuple[int, int]]:
        """route -> (total_bytes, transfer_count)."""
        with self._lock:
            return {route: (self._bytes[route], self._count[route]) for route in self._bytes}


@dataclass(frozen=True)
class DLPackHandoff:
    """Data contract for one DLPack handoff. Describes the ownership rules; does not touch memory."""

    producer_device_id: str
    consumer_device_id: str
    shape: Tuple[int, ...]
    itemsize: int
    strides_bytes: Optional[Tuple[int, ...]]
    producer_event_recorded: bool
    consumer_event_completed: bool
    capsule_consumptions: int

    def violations(self) -> List[str]:
        out: List[str] = []
        if self.producer_device_id != self.consumer_device_id:
            out.append("device identity mismatch")
        if any(isinstance(d, bool) or not isinstance(d, int) or d < 0 for d in self.shape):
            out.append("shape has a negative or non-int dimension")
        if isinstance(self.itemsize, bool) or not isinstance(self.itemsize, int) or self.itemsize <= 0:
            out.append("itemsize must be a positive int")
        if self.strides_bytes is not None and len(self.strides_bytes) != len(self.shape):
            out.append("strides length does not match shape")
        if not self.producer_event_recorded:
            out.append("producer event not recorded")
        if not self.consumer_event_completed:
            out.append("consumer completion not observed before release")
        if self.capsule_consumptions > 1:
            out.append("raw DLPack capsule consumed more than once")
        return out
