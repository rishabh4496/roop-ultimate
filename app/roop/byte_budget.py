"""P8B pure byte-budget admission and lease ledger (stdlib only).

Bytes are ints. GiB = 2**30 bytes, MiB = 2**20 bytes. Admission refuses by default.
"""
from __future__ import annotations

import itertools
import threading
from dataclasses import dataclass, field
from typing import Dict, Mapping, Optional, Sequence

MAX_BYTES = 2**63 - 1


def check_bytes(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int byte count, got {value!r}")
    if value < 0 or value > MAX_BYTES:
        raise ValueError(f"{name} out of range: {value}")
    return value


def admissible_bytes(increment: int, cap: int, app_resident: int, device_free: int, reserve: int) -> bool:
    """Admit incremental unallocated bytes only when I <= max(0, min(B-A, F-R))."""
    incr = check_bytes("increment", increment)
    app_cap = check_bytes("cap", cap)
    resident = check_bytes("app_resident", app_resident)
    free = check_bytes("device_free", device_free)
    keep = check_bytes("reserve", reserve)
    return incr <= max(0, min(app_cap - resident, free - keep))


def host_admissible(increment: int, host_cap: int, host_app: int, host_free: int, host_reserve: int) -> bool:
    """Host RAM uses the same rule: I_host <= max(0, min(H_cap-H_app, H_free-H_res))."""
    return admissible_bytes(increment, host_cap, host_app, host_free, host_reserve)


def packed_bytes(width: int, height: int, channels: int, bytes_per_element: int) -> int:
    """Tightly packed storage only. Pitched planes use pitched_planar_bytes."""
    return (
        check_bytes("width", width)
        * check_bytes("height", height)
        * check_bytes("channels", channels)
        * check_bytes("bytes_per_element", bytes_per_element)
    )


def pitched_planar_bytes(pitches: Sequence[int], allocated_heights: Sequence[int]) -> int:
    if len(pitches) != len(allocated_heights):
        raise ValueError("pitches and allocated_heights must have equal length")
    return sum(check_bytes("pitch", p) * check_bytes("height", h) for p, h in zip(pitches, allocated_heights))


def nv12_bytes(width: int, height: int) -> int:
    """8-bit NV12: full-size Y plus interleaved half-size UV (ceil for odd sizes)."""
    check_bytes("width", width)
    check_bytes("height", height)
    return width * height + 2 * ((width + 1) // 2) * ((height + 1) // 2)


@dataclass(frozen=True)
class LeaseTicket:
    lease_id: int
    owner: str
    job_id: str
    frame_index: int
    device_id: str
    bytes_by_domain: Mapping[str, int]
    backing_id: str


@dataclass
class DeviceBudget:
    """One device's budget. Domains are e.g. 'gpu' and 'host'; each has cap, app_cap, reserve, base.

    base is the app's fixed resident bytes (contexts, libraries) per domain; leases add on top.
    shortcut: non-blocking try_acquire only, no timeout/cancel wait; callers poll. Upgrade when a
    render worker must block on budget.
    """

    device_id: str
    app_cap: Dict[str, int]
    reserve: Dict[str, int]
    base: Dict[str, int]
    device_free: Dict[str, int] = field(default_factory=dict)
    _leased: Dict[str, int] = field(default_factory=dict)
    _live: Dict[int, LeaseTicket] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._lock = threading.Lock()
        self._ids = itertools.count(1)
        for table in (self.app_cap, self.reserve, self.base, self.device_free):
            for domain, value in table.items():
                check_bytes(f"{domain} value", value)
        self._leased = {d: 0 for d in self.app_cap}

    def set_device_free(self, domain: str, free: int) -> None:
        with self._lock:
            self.device_free[domain] = check_bytes("device_free", free)

    def leased_bytes(self, domain: str) -> int:
        with self._lock:
            return self._leased.get(domain, 0)

    def live_count(self) -> int:
        with self._lock:
            return len(self._live)

    def try_acquire(
        self, owner: str, job_id: str, frame_index: int, bytes_by_domain: Mapping[str, int], backing_id: str
    ) -> Optional[LeaseTicket]:
        """All domains are checked before any is committed, so a partial lease never persists."""
        with self._lock:
            for domain, nbytes in bytes_by_domain.items():
                if domain not in self.app_cap:
                    return None
                check_bytes("bytes", nbytes)
                resident = self.base.get(domain, 0) + self._leased[domain]
                if domain not in self.device_free:
                    return None  # unknown free sensor: refuse, never speculate
                if not admissible_bytes(
                    nbytes, self.app_cap[domain], resident, self.device_free[domain], self.reserve.get(domain, 0)
                ):
                    return None
            ticket = LeaseTicket(
                lease_id=next(self._ids),
                owner=owner,
                job_id=job_id,
                frame_index=frame_index,
                device_id=self.device_id,
                bytes_by_domain=dict(bytes_by_domain),
                backing_id=backing_id,
            )
            for domain, nbytes in bytes_by_domain.items():
                self._leased[domain] += nbytes
            self._live[ticket.lease_id] = ticket
            return ticket

    def release(self, ticket: LeaseTicket) -> None:
        """Exactly-once: a second release of the same ticket raises."""
        with self._lock:
            if self._live.pop(ticket.lease_id, None) is None:
                raise RuntimeError(f"lease {ticket.lease_id} already released or unknown")
            for domain, nbytes in ticket.bytes_by_domain.items():
                self._leased[domain] -= nbytes
