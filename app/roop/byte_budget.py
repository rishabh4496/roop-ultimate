"""P8B pure byte-budget admission and lease ledger (stdlib only).

Bytes are ints. GiB = 2**30 bytes, MiB = 2**20 bytes. Admission refuses by default.
`runtime_scheduler.UnifiedRuntimeScheduler` owns the one ledger a render uses; every frame route leases from it.
"""
from __future__ import annotations

import itertools
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

MAX_BYTES = 2**63 - 1
SCHEMA_VERSION = 1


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
    release_event: str = "encoded"          # what is expected to give it back; `status()` counts what did
    schema_version: int = SCHEMA_VERSION


@dataclass(frozen=True)
class PressureDecision:
    """What one memory reading meant for admission. Bytes; a sensor that gave nothing is named in `unknown`."""

    measured: Mapping[str, int]
    unknown: Tuple[str, ...]
    crossings: Tuple[str, ...]
    in_flight: int
    limit_before: int
    suggested_limit: int
    rollback_limit: int                     # the limit this render was configured with: where recovery ends
    schema_version: int = SCHEMA_VERSION


@dataclass
class DeviceBudget:
    """One device's budget. Domains are e.g. 'gpu' and 'host'; each has cap, app_cap, reserve, base.

    base is the app's fixed resident bytes (contexts, libraries) per domain; leases add on top.
    `limit` also bounds how many leases may be live. `min_live` leases are always admitted, whatever the bytes
    say, so a render that owns nothing yet can move; it is 0 (refuse) unless the owner sets it.
    """

    device_id: str
    app_cap: Dict[str, int]
    reserve: Dict[str, int]
    base: Dict[str, int]
    device_free: Dict[str, int] = field(default_factory=dict)
    _leased: Dict[str, int] = field(default_factory=dict)
    _live: Dict[int, Tuple[LeaseTicket, Dict[str, int]]] = field(default_factory=dict)
    limit: Optional[int] = None
    min_live: int = 0

    def __post_init__(self) -> None:
        self._lock = threading.Condition()
        self._ids = itertools.count(1)
        self._closed = False
        self._released: Dict[str, int] = {}
        self._peak = 0
        # Leased since the last free-memory reading, which therefore does not show them yet; and which reading that was.
        self._unseen: Dict[str, int] = {}
        self._reading: Dict[str, int] = {}
        for table in (self.app_cap, self.reserve, self.base, self.device_free):
            for domain, value in table.items():
                check_bytes(f"{domain} value", value)
        self._leased = {d: 0 for d in self.app_cap}

    def set_device_free(self, domain: str, free: Optional[int]) -> None:
        """A new reading, or None when the sensor gave nothing (unknown is never unlimited)."""
        with self._lock:
            if free is None:
                self.device_free.pop(domain, None)
            else:
                self.device_free[domain] = check_bytes("device_free", free)
            self._unseen[domain] = 0
            self._reading[domain] = self._reading.get(domain, 0) + 1
            self._lock.notify_all()

    def set_limit(self, limit: Optional[int], min_live: Optional[int] = None) -> None:
        """Change future admission only: leases already out are never revoked."""
        with self._lock:
            self.limit = None if limit is None else max(0, int(limit))
            if min_live is not None:
                self.min_live = max(0, int(min_live))
            self._lock.notify_all()

    def leased_bytes(self, domain: str) -> int:
        with self._lock:
            return self._leased.get(domain, 0)

    def live_count(self) -> int:
        with self._lock:
            return len(self._live)

    def _fits(self, bytes_by_domain: Mapping[str, int]) -> bool:
        for domain, nbytes in bytes_by_domain.items():
            if domain not in self.app_cap:
                return False
            check_bytes("bytes", nbytes)
        if len(self._live) < self.min_live:
            return True
        if self.limit is not None and len(self._live) >= self.limit:
            return False
        for domain, nbytes in bytes_by_domain.items():
            if domain not in self.device_free:
                return False  # unknown free sensor: refuse, never speculate
            resident = self.base.get(domain, 0) + self._leased[domain]
            free = max(0, self.device_free[domain] - self._unseen.get(domain, 0))
            if not admissible_bytes(nbytes, self.app_cap[domain], resident, free, self.reserve.get(domain, 0)):
                return False
        return True

    def acquire(
        self, owner: str, job_id: str, frame_index: int, bytes_by_domain: Mapping[str, int], backing_id: str,
        timeout: Optional[float] = None, cancelled: Optional[Callable[[], bool]] = None,
    ) -> Optional[LeaseTicket]:
        """`try_acquire`, waiting for room. None on timeout, on cancellation, or once the ledger is drained."""
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._lock:
            while True:
                ticket = self.try_acquire(owner, job_id, frame_index, bytes_by_domain, backing_id)
                if ticket is not None or self._closed or (cancelled is not None and cancelled()):
                    return ticket
                left = 0.1 if deadline is None else min(0.1, deadline - time.monotonic())
                if left <= 0:
                    return None
                self._lock.wait(left)

    def try_acquire(
        self, owner: str, job_id: str, frame_index: int, bytes_by_domain: Mapping[str, int], backing_id: str
    ) -> Optional[LeaseTicket]:
        """All domains are checked before any is committed, so a partial lease never persists."""
        with self._lock:
            if self._closed or not self._fits(bytes_by_domain):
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
                self._unseen[domain] = self._unseen.get(domain, 0) + nbytes
            self._live[ticket.lease_id] = (ticket, {d: self._reading.get(d, 0) for d in bytes_by_domain})
            self._peak = max(self._peak, len(self._live))
            return ticket

    def release(self, ticket: LeaseTicket, event: Optional[str] = None) -> None:
        """Exactly-once: a second release of the same ticket raises."""
        with self._lock:
            held = self._live.pop(ticket.lease_id, None)
            if held is None:
                raise RuntimeError(f"lease {ticket.lease_id} already released or unknown")
            for domain, nbytes in ticket.bytes_by_domain.items():
                self._leased[domain] -= nbytes
                # A lease older than the reading is already missing from it; only the next reading can credit it.
                if held[1][domain] == self._reading.get(domain, 0):
                    self._unseen[domain] -= nbytes
            name = event or ticket.release_event
            self._released[name] = self._released.get(name, 0) + 1
            self._lock.notify_all()

    def drain(self, event: str) -> List[LeaseTicket]:
        """End of the job: give every live lease back, admit nothing more, wake whoever is waiting."""
        with self._lock:
            tickets = [ticket for ticket, _reading in self._live.values()]
            for ticket in tickets:
                self.release(ticket, event)
            self._closed = True
            self._lock.notify_all()
            return tickets

    @property
    def closed(self) -> bool:
        return self._closed

    def status(self) -> Dict[str, object]:
        with self._lock:
            return {"schema_version": SCHEMA_VERSION, "device_id": self.device_id, "live": len(self._live),
                    "peak_live": self._peak, "limit": self.limit, "min_live": self.min_live,
                    "leased_bytes": sum(self._leased.values()), "cap_bytes": dict(self.app_cap),
                    "reserve_bytes": dict(self.reserve), "free_bytes": dict(self.device_free),
                    "released": dict(self._released), "closed": self._closed}
