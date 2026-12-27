"""Unified resource scheduler for the video pipeline.

The application has several independently safe optimizers (CPU policy,
TensorRT pools, CUDA streams, NVDEC/NVENC selection, and stabilization
chunking).  This module is the small coordination layer that gives those
decisions one owner without taking ownership of model/session lifetimes.

Two execution modes are intentional:

* ``run`` is a bounded three-stage stream.  FFmpeg owns hardware decode and
  encode in its child processes; one Python-owned CUDA inference stage consumes
  frames in presentation order.  Keeping one owner for CUDA contexts avoids the
  GIL/ORT/TensorRT thread stampede and is also the only correct execution order
  for temporal filters.
* ``observe`` is the control plane used at queue boundaries, and ``lease`` /
  ``lease_done`` is the one memory gate: the threaded workers, the stabilizer's
  chunks and ``run`` all take a lease (roop/byte_budget.py) before they decode
  and give it back once the frame is written.

All limits are derived from the detected hardware profile and workload.  No
GPU model, VRAM capacity, or architecture is selected by name here.
"""

from __future__ import annotations
from roop.degrade import swallowed as _swallowed

import os
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from queue import Empty, Full, Queue
from typing import Any, Callable, Mapping, Optional

from roop import byte_budget
from roop.governor_math import PromotionGate, ema_update
from roop.runtime_optimizer import (
    HardwareProfile,
    RuntimeTuning,
    WorkloadProfile,
)


# Decode, CUDA inference, and encode exchange full-resolution mutable BGR
# frames.  A per-queue maxsize is not a memory limit: two queues of four plus a
# frame being processed can retain nine large arrays.  The stream therefore
# owns one aggregate lease budget.  Keep it intentionally small; this is the
# back-pressure boundary that prevents 4K frames from producing RSS sawteeth.
_MAX_STREAM_INFLIGHT = 4


def governor_floor_gb() -> float:
    """Free VRAM (GiB) under which the stream throttles and flushes the cache.

    1.2 by default; `ROOP_GOVERNOR_MIN_FREE_GB=0` turns the absolute floor off (the
    proportional `vram_margin_ratio` still applies)."""
    raw = os.environ.get("ROOP_GOVERNOR_MIN_FREE_GB", "")
    try:
        return max(0.0, float(raw)) if raw.strip() else 1.2
    except ValueError:
        return 1.2


def _number(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _integer(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


# Recovery needs this much more of the card / RAM free than the step down did, so a render sitting on the line does
# not switch back and forth.
_RECOVERY_BAND = 0.06


def _commit_available_gb() -> Optional[float]:
    """Windows: what this process may still commit. With a small page file it runs out before free RAM does."""
    if os.name != "nt":
        return None
    import ctypes

    class _Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong),
                    ("free", ctypes.c_ulonglong), ("total_commit", ctypes.c_ulonglong),
                    ("free_commit", ctypes.c_ulonglong), ("rest", ctypes.c_ulonglong * 3)]
    status = _Status(length=ctypes.sizeof(_Status))
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None
    return status.free_commit / 2**30


def _enabled(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    return str(value).strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class SchedulerBudget:
    """Admission budget for decoded frames and in-flight processing."""

    frame_bytes: int
    ram_budget_bytes: int
    queue_capacity: int
    in_flight_limit: int
    worker_limit: int
    worker_buffer_frames: int
    stabilization_chunk_frames: int
    estimated_host_bytes: int
    vram_margin_ratio: float
    ram_margin_ratio: float
    pinned_host_memory: bool = False
    pinned_memory_reason: str = "not used for mutable OpenCV-owned frames"

    @classmethod
    def from_profile(cls, hardware: HardwareProfile,
                     workload: WorkloadProfile,
                     tuning: RuntimeTuning) -> "SchedulerBudget":
        width = max(1, int(workload.input_width or workload.output_width or 1))
        height = max(1, int(workload.input_height or workload.output_height or 1))
        # BGR frames are three one-byte channels.  Processing may create one
        # destination copy, so the budget counts two frame-sized host buffers
        # per admitted frame rather than pretending one array is sufficient.
        frame_bytes = width * height * 3
        configured_mb = max(1, int(tuning.ram_buffer_mb or 1))
        available_ram = _number(hardware.ram_available_gb)
        if available_ram > 0:
            # Keep the scheduler's buffer budget below a fraction of currently
            # available RAM.  The fraction is a safety margin, not a device
            # capacity assumption; the user can lower the configured budget.
            ram_budget = min(configured_mb * 2**20,
                             int(available_ram * 2**30 * 0.25))
        else:
            ram_budget = configured_mb * 2**20
        ram_budget = max(frame_bytes * 2, ram_budget)

        requested_queue = max(1, int(tuning.queue_depth or 1))
        requested_inflight = max(1, int(tuning.in_flight_frames or 1))
        workers = max(1, int(tuning.worker_count or 1))
        # `run()` has exactly one CUDA/process owner.  Do not reserve a full
        # frame for every legacy execution-thread setting: that made a stale
        # 280-thread setting look like a multi-gigabyte queue requirement even
        # though the ordered stream has one active frame.
        worker_buffer_frames = 1
        stabilization_chunk_frames = (max(0, int(tuning.stabilization_chunk_size or 0))
                                       if workload.stabilization_enabled else 0)
        # Reserve host memory for worker destinations and any stateful
        # stabilizer chunk before admitting queue slots. This is an estimate,
        # not an allocation: the existing stabilizer owns its chunk buffers.
        per_frame_bytes = frame_bytes * 2
        reserved_bytes = frame_bytes * (worker_buffer_frames +
                                        stabilization_chunk_frames)
        queue_budget = max(per_frame_bytes,
                           ram_budget - min(reserved_bytes,
                                            max(0, ram_budget - per_frame_bytes)))
        memory_slots = max(2, queue_budget // max(1, per_frame_bytes))
        queue_capacity = max(1, min(_MAX_STREAM_INFLIGHT, requested_queue,
                                    memory_slots // 2 or 1))
        in_flight = max(1, min(requested_inflight,
                               max(1, memory_slots - queue_capacity * 2)))
        in_flight = min(_MAX_STREAM_INFLIGHT, in_flight,
                        workers + queue_capacity)
        # Queue capacities are individual back-pressure guards.  The shared
        # frame lease, not their sum, is the real number of live frames.
        buffered_frames = in_flight
        estimated_host_bytes = frame_bytes * (
            buffered_frames * 2 + worker_buffer_frames +
            stabilization_chunk_frames)

        # Margins are environment-tunable fractions of detected capacity.  A
        # small-card policy therefore gets the same rule as a desktop card,
        # with different measured free/total memory and tuning inputs.
        vram_margin = _number(os.environ.get(
            "ROOP_SCHEDULER_VRAM_MARGIN", "0.12"), 0.12)
        ram_margin = _number(os.environ.get(
            "ROOP_SCHEDULER_RAM_MARGIN", "0.20"), 0.20)
        return cls(
            frame_bytes=frame_bytes,
            ram_budget_bytes=ram_budget,
            queue_capacity=queue_capacity,
            in_flight_limit=in_flight,
            worker_limit=workers,
            worker_buffer_frames=worker_buffer_frames,
            stabilization_chunk_frames=stabilization_chunk_frames,
            estimated_host_bytes=estimated_host_bytes,
            vram_margin_ratio=max(0.01, min(0.50, vram_margin)),
            ram_margin_ratio=max(0.01, min(0.50, ram_margin)),
        )


@dataclass
class SchedulerMetrics:
    decoded: int = 0
    processed: int = 0
    encoded: int = 0
    dropped: int = 0
    active_frames: int = 0
    max_active_frames: int = 0
    queue_wait_seconds: dict = field(default_factory=dict)
    stage_seconds: dict = field(default_factory=dict)
    stage_calls: dict = field(default_factory=dict)
    max_queue_depths: dict = field(default_factory=dict)
    resource_samples: deque = field(default_factory=lambda: deque(maxlen=64))
    actions: list = field(default_factory=list)
    errors: list = field(default_factory=list)

    def add_stage(self, name: str, elapsed: float) -> None:
        key = str(name)
        self.stage_seconds[key] = self.stage_seconds.get(key, 0.0) + max(0.0, elapsed)
        self.stage_calls[key] = self.stage_calls.get(key, 0) + 1

    def observe_queue(self, name: str, depth: int) -> None:
        value = max(0, int(depth))
        self.max_queue_depths[name] = max(value, self.max_queue_depths.get(name, 0))


@dataclass(slots=True)
class _FramePacket:
    index: int
    frame: Any
    submitted_at: float = field(default_factory=time.perf_counter)


class _FramePacketPool:
    """Reuse the scheduler's packet metadata and drop frame references early.

    Decoder-owned NumPy arrays cannot safely be reused while OpenCV/ORT stages
    may mutate them, but the metadata wrapper can.  More importantly, clearing
    it at the encode boundary makes the intended frame lifetime explicit and
    lets CPython release the array immediately while generational GC is off.
    """

    def __init__(self, capacity: int):
        self._free = deque(_FramePacket(-1, None, 0.0)
                           for _ in range(max(1, int(capacity))))
        self._capacity = max(1, int(capacity))
        self._lock = threading.Lock()

    def acquire(self, index: int, frame: Any) -> _FramePacket:
        with self._lock:
            packet = self._free.pop() if self._free else _FramePacket(-1, None, 0.0)
        packet.index = int(index)
        packet.frame = frame
        packet.submitted_at = time.perf_counter()
        return packet

    def release(self, packet: _FramePacket) -> None:
        packet.frame = None
        packet.index = -1
        packet.submitted_at = 0.0
        with self._lock:
            if len(self._free) < self._capacity:
                self._free.append(packet)


def _queue_depth(queue_depths, names):
    """Depth of the first reported queue among `names`, or None if none was.

    A queue that nobody measured has no depth. Returning 0 for it lets an
    unreported queue be read as an empty one, which is how the classifier came
    to answer questions it had no data for.
    """
    for name in names:
        if name in queue_depths:
            return _number(queue_depths[name])
    return None


class UnifiedRuntimeScheduler:
    """Coordinate bounded pipeline work and safe adaptive control.

    The scheduler never closes a model session, destroys a CUDA context, or
    mutates an active queue's capacity.  Pressure can reduce admission for
    future work; queue geometry and encoder changes are deferred to the next
    run by the caller.
    """

    STAGE_NAMES = ("decode", "preprocess", "detect", "track", "swap",
                   "enhance", "stabilize", "postprocess", "encode")

    def __init__(self, hardware: HardwareProfile, workload: WorkloadProfile,
                 tuning: RuntimeTuning, settings: Any = None,
                 monitor: Any = None, adaptive: Any = None):
        self.hardware = hardware
        self.workload = workload
        self.tuning = tuning
        self.settings = settings
        self.monitor = monitor
        self.adaptive = adaptive
        self.budget = SchedulerBudget.from_profile(hardware, workload, tuning)
        self.metrics = SchedulerMetrics()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._effective_inflight = self.budget.in_flight_limit
        self._clock = time.monotonic
        # Down at once; up one step after 10 s of clear headroom, and later each time that step brings the pressure back.
        self._gate = PromotionGate(low=0, high=1, dwell_s=10, cooldown_s=0, max_level=self.budget.in_flight_limit,
                                   settle_s=2, relapse_s=60, max_dwell_s=600)
        self._smooth: dict = {}              # sensor -> (time, average)
        self._last_resource_sample = 0.0
        self._last_bottleneck = "unknown"
        self._active = 0
        self._last_snapshot = None
        self.live_queues = None
        self._sampling = threading.Lock()
        self._ledger: Optional[byte_budget.DeviceBudget] = None
        self._tickets: dict = {}
        self._route = ("", 0, 0, 0, "")      # name, bytes per lease, max live, floor live, job id
        self.last_pressure: Optional[byte_budget.PressureDecision] = None
        self._vram_critical_seen = False

    @property
    def worker_count(self) -> int:
        return max(1, min(self.budget.worker_limit, self.tuning.worker_count))

    @property
    def queue_capacity(self) -> int:
        return self.budget.queue_capacity

    @property
    def effective_inflight(self) -> int:
        with self._lock:
            return max(1, int(self._effective_inflight))

    # -- the memory gate --------------------------------------------------
    def configure_leases(self, route: str, lease_bytes: int, max_live: int, floor_live: int,
                         job_id: str = "", host_cap: Optional[int] = None) -> None:
        """Start this render's ledger. Called once, before the route's reader starts.

        `max_live` is what the route's own queues can hold, so a healthy render never waits here. `floor_live` is
        the working set that keeps its workers fed: tuning never goes under it, only a real shortage does."""
        lease_bytes, max_live = max(1, int(lease_bytes)), max(1, int(max_live))
        floor_live = max(1, min(max_live, int(floor_live)))
        cap = self.budget.ram_budget_bytes if host_cap is None else int(host_cap)
        total = int(_number(self.hardware.ram_total_gb) * 2**30)
        self._route = (str(route), lease_bytes, max_live, floor_live, str(job_id or "render"))
        with self._lock:
            self._tickets = {}
            self._ledger = byte_budget.DeviceBudget(
                "host", {"host": max(cap, floor_live * lease_bytes)},
                {"host": max(512 * 2**20, total // 40)}, {"host": 0})
        self._apply_limit(host_known=True)
        self.observe(force=True)

    def _limit_for(self, inflight: int) -> int:
        _name, _bytes, max_live, floor_live, _job = self._route
        full = max(1, self.budget.in_flight_limit)
        return max(floor_live, -(-max_live * min(full, inflight) // full))

    def _apply_limit(self, host_known: bool) -> int:
        """Publish the live-lease limit. An unreadable RAM sensor means the proven working set and no more."""
        floor_live = self._route[3]
        limit = self._limit_for(self.effective_inflight) if host_known else floor_live
        if self._ledger is not None:
            self._ledger.set_limit(limit, 1 if host_known else floor_live)
        return limit

    def _try_lease(self, index: int, timeout: float = 0.0):
        name, lease_bytes, _max, _floor, job = self._route
        ledger = self._ledger
        if ledger is None:
            return None
        ticket = ledger.acquire(name, job, int(index), {"host": lease_bytes}, f"{name}-{index}", timeout=timeout)
        if ticket is not None:
            with self._lock:
                self._tickets[int(index)] = ticket
        return ticket

    def lease(self, index: int, should_continue: Callable[[], bool]) -> bool:
        """Wait for room for frame (or chunk) `index`. False when the render stopped or was closed.

        Leases are taken in decode order, so the frame the writer needs next always holds one and the wait ends."""
        while should_continue():
            if self._try_lease(index, timeout=0.25) is not None:
                return True
            if self._ledger is None or self._ledger.closed:
                return False
            self.observe()                   # nobody else may be sampling while the reader is held back
        return False

    def lease_done(self, index: int, event: str = "encoded") -> bool:
        """Give back the lease of `index`. False when it has none (already returned, or drained)."""
        with self._lock:
            ticket = self._tickets.pop(int(index), None)
            if ticket is None or self._ledger.closed:        # drained: `close_leases` already gave it back
                return False
            self._ledger.release(ticket, event)
        return True

    def close_leases(self, reason: str) -> int:
        """End of the render. Returns how many leases were still out: 0 unless it was stopped or failed."""
        with self._lock:
            self._tickets = {}
            return len(self._ledger.drain(reason)) if self._ledger is not None else 0

    def lease_status(self) -> dict:
        name, lease_bytes, max_live, floor_live, job = self._route
        if self._ledger is None:
            return {}
        return dict(self._ledger.status(), route=name, job_id=job, lease_bytes=lease_bytes,
                    max_live=max_live, floor_live=floor_live)

    def frame_pipeline_allowed(self, stateful_stabilization: bool = False) -> bool:
        """Whether the ordered one-owner frame stream runs this render.

        Only for streaming stabilization (``ROOP_STAB_STREAMING=1``), whose
        FIFO needs one owner advancing frames in order. Every other render --
        including stabilized ones, which the parallel/2-pass stabilizers
        already order -- takes the threaded worker path, which also builds the
        cross-frame swap batcher.

        The stream ran ALL inference on one thread and discarded ``threads``
        (``run`` does ``del workers``); it was the default from ba607a3
        (2026-09-02) without an A/B. Measured 2026-09-24, RTX 4070, d4.mp4
        two-person, 600 frames, live config, ABBA: stream 3.88 / 3.88 fps,
        threaded 13.38 / 13.03 fps (3.4x), identical swap counts (677 of 732)
        and 0 wrong-faceset swaps in every arm. ``ROOP_SCHEDULER_FRAME_PIPELINE=1``
        still forces the stream, for re-measuring.
        """
        forced = os.environ.get("ROOP_SCHEDULER_FRAME_PIPELINE")
        if forced is not None and forced.strip():
            return _enabled(forced, False)
        return bool(stateful_stabilization)

    def stage(self, name: str):
        """Return a context manager recording a scheduler-owned stage."""
        scheduler = self
        key = str(name)

        class _Stage:
            def __enter__(self):
                self.started = time.perf_counter()
                scheduler.admit(key)
                return self

            def __exit__(self, exc_type, exc, tb):
                scheduler.release(key)
                scheduler.record_stage(key, time.perf_counter() - self.started)
                return False

        return _Stage()

    def admit(self, stage: str = "process") -> None:
        """Account for work without blocking active GPU resources unsafely."""
        if self._stop.is_set():
            raise RuntimeError("runtime scheduler is stopping")
        with self._lock:
            self._active += 1

    def release(self, stage: str = "process") -> None:
        with self._lock:
            self._active = max(0, self._active - 1)

    def record_stage(self, name: str, elapsed: float, calls: int = 1) -> None:
        if calls <= 0:
            return
        with self._lock:
            for _ in range(int(calls)):
                self.metrics.add_stage(name, elapsed / max(1, int(calls)))
        if self.monitor is not None:
            try:
                self.monitor.record_stage(name, elapsed, calls=calls)
            except Exception as _degrade_error:
                _swallowed("roop/runtime_scheduler.py:331", _degrade_error, "fallback continued")
                pass

    def record_progress(self, decoded: int = 0, processed: int = 0,
                        encoded: int = 0) -> None:
        """Publish frame counters for pipelines outside ``run()``.

        The stabilized renderer has its own ordered chunk queues because each
        block owns filter state.  It therefore cannot use ``run()``'s three
        scheduler threads, but it still owns the same public runtime contract.
        Keep these counters behind one lock so the reader, block workers, and
        writer can report progress without exposing torn values or touching the
        scheduler's internal metrics directly.
        """
        updates = {
            "decoded": decoded,
            "processed": processed,
            "encoded": encoded,
        }
        with self._lock:
            for name, amount in updates.items():
                try:
                    amount = max(0, int(amount))
                except (TypeError, ValueError):
                    amount = 0
                if amount:
                    setattr(self.metrics, name,
                            int(getattr(self.metrics, name, 0)) + amount)

    def observe_queue(self, name: str, depth: int) -> None:
        with self._lock:
            self.metrics.observe_queue(name, depth)

    @staticmethod
    def _process_rss_gb() -> Optional[float]:
        try:
            import psutil
            return float(psutil.Process(os.getpid()).memory_info().rss) / 2**30
        except Exception as _degrade_error:
            _swallowed("roop/runtime_scheduler.py:343", _degrade_error, "fallback continued")
            return None

    def _resource_snapshot(self) -> dict:
        result = {"time": time.time(), "active": self._active,
                  "effective_inflight": self.effective_inflight}
        rss = self._process_rss_gb()
        if rss is not None:
            result["ram_used_gb"] = rss
        try:
            import psutil
            memory = psutil.virtual_memory()
            result["ram_available_gb"] = float(memory.available) / 2**30
            result["ram_total_gb"] = float(memory.total) / 2**30
            commit = _commit_available_gb()
            if commit is not None:
                result["commit_available_gb"] = commit
            result["cpu_utilization_pct"] = float(psutil.cpu_percent(interval=None))
        except Exception as _degrade_error:
            _swallowed("roop/runtime_scheduler.py:358", _degrade_error, "fallback continued")
            pass
        try:
            import torch
            device_id = int(getattr(self.hardware, "device_id", 0) or 0)
            if torch.cuda.is_available():
                free, total = torch.cuda.mem_get_info(device_id)
                result["vram_free_gb"] = int(free) / 2**30
                result["vram_total_gb"] = int(total) / 2**30
        except Exception as _degrade_error:
            _swallowed("roop/runtime_scheduler.py:367", _degrade_error, "fallback continued")
            pass
        try:
            import pynvml
            pynvml.nvmlInit()
            from roop.gpu_identity import nvml_handle  # NVML ignores CUDA_VISIBLE_DEVICES
            handle = nvml_handle(pynvml,
                int(getattr(self.hardware, "device_id", 0) or 0))
            result["gpu_utilization_pct"] = float(
                pynvml.nvmlDeviceGetUtilizationRates(handle).gpu)
        except Exception as _degrade_error:
            # NVML is optional. The scheduler still has queue, stage, CPU, and
            # VRAM signals when a vendor telemetry binding is unavailable.
            _swallowed("roop/runtime_scheduler.py:376", _degrade_error, "fallback continued")
            pass
        if result.get("vram_total_gb"):
            result["vram_pressure_pct"] = max(
                0.0, min(100.0, 100.0 * (1.0 - result["vram_free_gb"] /
                                          result["vram_total_gb"])))
        return result

    def observe(self, queue_depths: Optional[Mapping[str, int]] = None,
                force: bool = False) -> dict:
        """Collect a coarse sample and adjust only future admission."""
        now = time.perf_counter()
        interval = _number(os.environ.get("ROOP_SCHEDULER_SAMPLE_INTERVAL", "1.0"), 1.0)
        if not force and now - self._last_resource_sample < max(0.25, interval):
            return self._last_snapshot or self.snapshot()
        # The reader and the writer both get here; one reading must not be counted twice.
        if not self._sampling.acquire(blocking=force):
            return self._last_snapshot or self.snapshot()
        try:
            return self._observe(now, queue_depths)
        finally:
            self._sampling.release()

    def _observe(self, now: float, queue_depths: Optional[Mapping[str, int]]) -> dict:
        self._last_resource_sample = now
        resource = self._resource_snapshot()
        self._smooth_utilisation(resource)
        resource["queue_depths"] = dict(queue_depths or {})
        for name, depth in resource["queue_depths"].items():
            self.observe_queue(name, depth)
        with self._lock:
            self.metrics.resource_samples.append(resource)
        self._update_admission(resource)
        self._last_snapshot = self.snapshot()
        return self._last_snapshot

    def _smooth_utilisation(self, resource: dict) -> None:
        """10 s averages beside the raw readings: one reading says little about a render."""
        now = self._clock()
        for name in ("gpu", "cpu"):
            then, average = self._smooth.get(name, (now - 1.0, None))
            if now - then > 30.0:
                average = None               # too old to average with
            average = ema_update(average, resource.get(name + "_utilization_pct"), max(now - then, 1e-3), 10.0)
            if average is not None:
                self._smooth[name] = (now, average)
            resource[name + "_utilization_avg_pct"] = average

    def _flush_vram_cache(self) -> None:
        """`torch.cuda.empty_cache()` at most once every 5 s: it synchronises the device."""
        now = time.perf_counter()
        if now - getattr(self, "_last_flush", -1e9) < 5.0:
            return
        self._last_flush = now
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as _degrade_error:
            _swallowed("roop/runtime_scheduler.py:flush_vram_cache", _degrade_error,
                       "cache flush skipped")

    def _update_admission(self, resource: Mapping[str, Any]) -> None:
        vram_total = _number(resource.get("vram_total_gb"))
        vram_free = _number(resource.get("vram_free_gb"))
        ram_total = _number(resource.get("ram_total_gb"))
        # The tighter of free RAM and what Windows will still let this process commit.
        ram_available = min(_number(resource.get("ram_available_gb")),
                            _number(resource.get("commit_available_gb"), float("inf")))
        ram_known = bool(ram_total and resource.get("ram_available_gb") is not None)
        if self._ledger is not None:
            self._ledger.set_device_free("host", int(ram_available * 2**30) if ram_known else None)
        # An ABSOLUTE floor beside the proportional margin: on a 12 GB card the ratio
        # leaves several GB, on a small one it can leave less than a single 4K frame's
        # working set. Under the floor the cache is flushed (the allocator holds freed
        # blocks the next frame would reuse, so "free" understates what is available).
        floor_gb = governor_floor_gb()
        below_floor = bool(vram_total and floor_gb > 0 and vram_free < floor_gb)
        # The ceiling holds whatever ROOP_SCHEDULER_VRAM_MARGIN says: a margin set under 10% must
        # not let a render run past 90% of the card (above ~95% the Windows driver pages to RAM).
        from roop import vram_governor
        used_fraction = (1.0 - vram_free / vram_total) if vram_total else 0.0
        over_ceiling = bool(vram_total and used_fraction >= vram_governor.RUNTIME_FRACTION)
        if vram_total and used_fraction >= vram_governor.CRITICAL_FRACTION:
            # Once a render spills into Windows sysmem paging (>=95%), require much deeper
            # headroom (>=25% free) before promoting in-flight frames or swap batch back up.
            self._vram_critical_seen = True
        if below_floor or over_ceiling:
            self._flush_vram_cache()
        vram_pressure = bool(vram_total and
                             vram_free <= vram_total * self.budget.vram_margin_ratio) or below_floor or over_ceiling
        ram_pressure = bool(ram_known and
                            ram_available <= ram_total * self.budget.ram_margin_ratio)
        # A full queue is NOT pressure: a GPU-bound render keeps its input queues full, and counting that as
        # memory pressure stepped every healthy render down to 1 and never let a lowered swap batch recover.
        pressured = vram_pressure or ram_pressure
        recovery_band = max(_RECOVERY_BAND, 0.13) if self._vram_critical_seen else _RECOVERY_BAND
        vram_clear = not vram_total or vram_free > recovery_band * vram_total + max(
            vram_total * self.budget.vram_margin_ratio, floor_gb,
            vram_total * (1.0 - vram_governor.RUNTIME_FRACTION))
        ram_clear = ram_known and ram_available > ram_total * (self.budget.ram_margin_ratio + _RECOVERY_BAND)
        unknown = [name for name, known in (("host", ram_known), ("vram", bool(
            vram_total) or not _number(getattr(self.hardware, "vram_total_gb", 0)))) if not known]
        limit_before = self._limit_for(self.effective_inflight)
        stepped = healthy_tick = False
        with self._lock:
            clear = vram_clear and ram_clear and "vram" not in unknown
            old = self._effective_inflight
            self._gate.level = old - 1       # `adaptive` moves it too; one level above the limit is the swap-batch rung
            step = self._gate.observe(self._clock(), -1 if pressured else 1 if clear else 0)
            if step == "reduce":
                self._effective_inflight = max(1, old - 1)
                stepped = True
            elif step == "promote":
                self._effective_inflight = min(self.budget.in_flight_limit, old + 1)
                healthy_tick = True
            new = self._effective_inflight
        if self._ledger is not None:
            suggested = self._apply_limit(ram_known)
            status = self.lease_status()
            free = status["free_bytes"].get("host")
            crossings = [name for name, crossed in (
                ("host_emergency", free is not None and
                 free < status["reserve_bytes"]["host"] + status["lease_bytes"]),
                ("host_margin", ram_pressure), ("vram_floor", below_floor), ("vram_ceiling", over_ceiling),
                ("vram_margin", vram_pressure)) if crossed]
            measured = {name: int(value * 2**30) for name, value, known in (
                ("host", ram_available, ram_known), ("host_total", ram_total, ram_known),
                ("vram", vram_free, vram_total), ("vram_total", vram_total, vram_total)) if known}
            self.last_pressure = byte_budget.PressureDecision(
                measured, tuple(unknown), tuple(crossings), status["live"], limit_before, suggested,
                status["max_live"])
            from roop import pipeline_status as _status
            _status.admission(dict(asdict(self.last_pressure), leases=status))
        used_mb = (vram_total - vram_free) * 1024.0 if vram_total else None
        total_mb = vram_total * 1024.0 if vram_total else None
        # Second rung: in-flight frames cannot go below 1, so VRAM pressure that persists at 1 lowers the
        # swap batch instead (vram_governor.runtime_step_down). RAM pressure is not VRAM: it is left alone.
        if stepped and new == old and vram_pressure:
            action = vram_governor.runtime_step_down()
            if action:
                with self._lock:
                    self.metrics.actions.append({"reason": "vram_pressure", "changes": {"swap_batch": action},
                                                 "scope": "future_work", "safe_boundary": True})
                from roop import pipeline_status as _status
                _status.governor_throttle(reason="vram_ceiling" if over_ceiling else "vram_margin",
                                          action=action, vram_free_gb=round(vram_free, 3))
                self._vram_throttled = True
                vram_governor.announce(f"in-flight frames already 1, {action}", used_mb=used_mb, total_mb=total_mb,
                                       detail="VRAM caches flushed; the look is unchanged")
        # Recovery: once in-flight frames are back at their limit and the card has been healthy, win the batch back.
        if healthy_tick and new == self.budget.in_flight_limit:
            action = vram_governor.runtime_restore()
            if action:
                vram_governor.announce(f"VRAM healthy again, {action}", used_mb=used_mb, total_mb=total_mb)
            elif new == old:
                self._gate.promoted_at = None    # nothing was raised, so later pressure is not its doing
        if new != old:
            action = {
                "reason": ("resource_pressure" if new < old else "resources_healthy"),
                "changes": {"in_flight_frames": new},
                "scope": "future_work",
                "safe_boundary": True,
            }
            with self._lock:
                self.metrics.actions.append(action)
            if new < old:
                from roop import pipeline_status
                pipeline_status.governor_throttle(
                    reason=("vram_floor" if below_floor else "resource_pressure"),
                    in_flight_before=old, in_flight_after=new,
                    vram_free_gb=round(vram_free, 3), vram_floor_gb=floor_gb,
                    ram_pressure=bool(ram_pressure), frames_limit=self._limit_for(new))
                if vram_pressure:
                    self._vram_throttled = True
                    vram_governor.announce(f"in-flight frames {old} -> {new}", used_mb=used_mb, total_mb=total_mb,
                                           detail="VRAM cache flushed" if (below_floor or over_ceiling) else "")
            elif vram_total and getattr(self, "_vram_throttled", False):
                # Only when VRAM caused the step down: RAM pressure recovering is not this governor's news.
                self._vram_throttled = new < self.budget.in_flight_limit
                vram_governor.announce(f"in-flight frames {old} -> {new}", used_mb=used_mb, total_mb=total_mb,
                                       detail="VRAM healthy again")
            if self.adaptive is not None:
                try:
                    self.adaptive.tuning = self.adaptive.tuning  # keep ownership explicit
                except Exception as _degrade_error:
                    _swallowed("roop/runtime_scheduler.py:444", _degrade_error, "fallback continued")
                    pass

    def safe_boundary(self, queue_depths: Optional[Mapping[str, int]] = None) -> dict:
        """Observe after a completed encode, the only safe reconfiguration point."""
        # Resource probes are deliberately coarse.  The completed encode is a
        # safe control point, but probing CUDA/psutil for every frame would add
        # a new synchronization/I/O bottleneck to the hot path.
        result = self.observe(queue_depths=queue_depths, force=False)
        if self.adaptive is not None:
            try:
                summary = self.monitor.summary() if self.monitor is not None else result
                action = self.adaptive.update(summary, safe_boundary=True)
                if action:
                    with self._lock:
                        self.metrics.actions.append(dict(action))
                    changes = action.get("changes", {})
                    if "in_flight_frames" in changes:
                        with self._lock:
                            self._effective_inflight = max(
                                1, min(self.budget.in_flight_limit,
                                       _integer(changes["in_flight_frames"],
                                                self._effective_inflight)))
            except Exception as exc:
                _swallowed("roop/runtime_scheduler.py:467", exc, "fallback continued")
                with self._lock:
                    self.metrics.errors.append("adaptive: %s" % exc)
        self._last_bottleneck = self.classify_bottleneck(result)
        return result

    def classify_bottleneck(self, snapshot: Optional[Mapping[str, Any]] = None) -> str:
        """Use rolling queue/resource signals, prioritizing safety pressure."""
        data = snapshot or self.snapshot()
        samples = data.get("resource_samples") or []
        latest = samples[-1] if samples else {}
        if _number(latest.get("vram_pressure_pct")) >= 100.0 * (1.0 - self.budget.vram_margin_ratio):
            return "VRAM-bound"
        if (latest.get("ram_total_gb") and
                _number(latest.get("ram_available_gb")) <=
                _number(latest.get("ram_total_gb")) * self.budget.ram_margin_ratio):
            return "RAM-bound"
        queues = latest.get("queue_depths") or {}
        # Two callers, two vocabularies. `run_stream` reports its own queues as
        # "decode"/"encode"; `ProcessMgr._runtime_queue_snapshot` -- the path a
        # real render takes -- reports the same two ends as "input"/"output".
        # Reading only the first spelling made BOTH queue branches structurally
        # unreachable on the production path: an absent key returned the
        # default 0, which is indistinguishable from a measured empty queue.
        # That is the recurring shape here (a default standing in for a
        # measurement that was never taken), so read the aliases and keep an
        # unreported queue unreported.
        encode_depth = _queue_depth(queues, ("encode", "output"))
        decode_depth = _queue_depth(queues, ("decode", "input"))
        if encode_depth is not None and encode_depth >= self.queue_capacity:
            return "encode-bound"
        if decode_depth is not None and decode_depth <= 0 and self.metrics.decoded:
            return "decode-bound"
        gpu = latest.get("gpu_utilization_avg_pct", latest.get("gpu_utilization_pct"))
        cpu = latest.get("cpu_utilization_avg_pct", latest.get("cpu_utilization_pct"))
        if gpu is not None and _number(gpu) >= 80.0:
            return "GPU-bound"
        if cpu is not None and _number(cpu) >= 80.0:
            return "CPU-bound"
        # A partially occupied queue is normal overlap, not evidence of a
        # synchronization bottleneck.  The old fallback labeled the production
        # stabilized path "synchronization-bound" whenever its one-slot reader
        # queue had a frame, even while the GPU was busy.  Only the explicit full
        # or starved branches above can support a queue verdict; otherwise leave
        # the result unknown until stage/utilization telemetry identifies one.
        return "unknown"

    def snapshot(self) -> dict:
        with self._lock:
            metrics = self.metrics
            return {
                "hardware_profile_key": getattr(self.hardware, "as_dict", lambda: {})().get(
                    "hardware_profile_key"),
                "workload_profile": getattr(self.workload, "as_dict", lambda: {})(),
                "runtime_tuning": getattr(self.tuning, "as_dict", lambda: {})(),
                "queue_capacity": self.queue_capacity,
                "in_flight_limit": self.budget.in_flight_limit,
                "effective_inflight": self._effective_inflight,
                "leases": self.lease_status(),
                "worker_limit": self.worker_count,
                "frame_bytes": self.budget.frame_bytes,
                "ram_budget_bytes": self.budget.ram_budget_bytes,
                "worker_buffer_frames": self.budget.worker_buffer_frames,
                "stabilization_chunk_frames": self.budget.stabilization_chunk_frames,
                "estimated_host_bytes": self.budget.estimated_host_bytes,
                "pinned_host_memory": self.budget.pinned_host_memory,
                "pinned_memory_reason": self.budget.pinned_memory_reason,
                "decoded": metrics.decoded,
                "processed": metrics.processed,
                "encoded": metrics.encoded,
                "dropped": metrics.dropped,
                "active_frames": metrics.active_frames,
                "max_active_frames": metrics.max_active_frames,
                "stage_seconds": dict(metrics.stage_seconds),
                "stage_calls": dict(metrics.stage_calls),
                "max_queue_depths": dict(metrics.max_queue_depths),
                "resource_samples": list(metrics.resource_samples),
                "actions": list(metrics.actions),
                "errors": list(metrics.errors),
                "bottleneck": self._last_bottleneck,
            }

    def run(self, decode: Callable[[], Any], process: Callable[[Any, int], Any],
            encode: Callable[[Any, int], None],
            should_continue: Optional[Callable[[], bool]] = None,
            on_frame: Optional[Callable[[int], None]] = None,
            workers: Optional[int] = None) -> dict:
        """Run a bounded decode/infer/encode pipeline in frame order.

        There is intentionally no frame-worker executor here.  TensorRT
        contexts are not safely shareable among Python worker threads, and a
        stateful filter cannot be advanced out of order.  FFmpeg decode and
        encode already run in independent child *processes*; this coordinator
        contributes just three light Python threads (pipe reader, one CUDA
        owner, pipe writer) with bounded queues between them.
        """
        should_continue = should_continue or (lambda: not self._stop.is_set())
        # Retain the argument for API compatibility.  A single CUDA owner is a
        # correctness and throughput boundary, not a user-visible worker cap.
        del workers
        self._stop.clear()
        decode_q: Queue = Queue(maxsize=self.queue_capacity)
        encode_q: Queue = Queue(maxsize=self.queue_capacity)
        # Exposed so the pipeline monitor can read this stream's real queues;
        # they are otherwise local to this call.
        self.live_queues = (decode_q, encode_q)
        errors = []
        decoder_done = object()
        processor_done = object()
        # This is deliberately shared by both queues and the active CUDA
        # owner.  It is the real memory bound; queue.maxsize alone cannot bound
        # the sum of decode waiting + processing + encode waiting frames.
        lease_limit = min(_MAX_STREAM_INFLIGHT, self.budget.in_flight_limit)
        self.configure_leases("stream", self.budget.frame_bytes * 2, lease_limit, 1)
        packet_pool = _FramePacketPool(lease_limit)

        def acquire_frame_lease(index: int) -> bool:
            if self.lease(index, lambda: not self._stop.is_set() and should_continue()):
                return True
            self._stop.set()
            return False

        def release_packet(packet: Any) -> None:
            if not isinstance(packet, _FramePacket):
                return
            # Clear the sole scheduler-owned reference before returning its
            # capacity.  This is what makes refcount reclamation deterministic
            # while the render has intentionally disabled generational GC.
            index = packet.index
            packet_pool.release(packet)
            with self._lock:
                self.metrics.active_frames = max(0, self.metrics.active_frames - 1)
            # Error shutdown can race a queue drain: a second return of one index is a no-op.
            self.lease_done(index)

        def put_until(queue: Queue, item: Any) -> bool:
            while not self._stop.is_set():
                try:
                    queue.put(item, timeout=0.25)
                    return True
                except Full:
                    self.observe({"decode": decode_q.qsize(),
                                  "encode": encode_q.qsize()})
                    if not should_continue():
                        self._stop.set()
                        return False
            return False

        def decoder() -> None:
            index = 0
            lease_owned_here = False
            try:
                while should_continue() and not self._stop.is_set():
                    if not acquire_frame_lease(index):
                        break
                    lease_owned_here = True
                    started = time.perf_counter()
                    frame = decode()
                    self.record_stage("decode", time.perf_counter() - started)
                    if frame is None:
                        self.lease_done(index, "end_of_stream")
                        lease_owned_here = False
                        break
                    packet = packet_pool.acquire(index=index, frame=frame)
                    with self._lock:
                        self.metrics.active_frames += 1
                        self.metrics.max_active_frames = max(
                            self.metrics.max_active_frames,
                            self.metrics.active_frames)
                    if not put_until(decode_q, packet):
                        release_packet(packet)
                        lease_owned_here = False
                        break
                    # The packet now owns this lease until encode completes.
                    lease_owned_here = False
                    with self._lock:
                        self.metrics.decoded += 1
                    index += 1
            except Exception as exc:
                _swallowed("roop/runtime_scheduler.py:645", exc, "fallback continued")
                if lease_owned_here:
                    self.lease_done(index, "decode_failed")
                errors.append(exc)
                self._stop.set()
            finally:
                put_until(decode_q, decoder_done)

        def processor() -> None:
            active_packet = None
            try:
                while not self._stop.is_set():
                    try:
                        item = decode_q.get(timeout=0.25)
                    except Empty:
                        if not should_continue():
                            self._stop.set()
                            break
                        continue
                    self.observe({"decode": decode_q.qsize(),
                                  "encode": encode_q.qsize()})
                    if item is decoder_done:
                        break
                    active_packet = item
                    result = self._process_one(process, item)
                    if result is None:          # the encoder waits for every frame, so a missing one would hang the render
                        with self._lock:
                            self.metrics.dropped += 1
                        raise RuntimeError(f"frame {item.index} was processed without a result")
                    item.frame = result
                    if not put_until(encode_q, item):
                        release_packet(item)
                        active_packet = None
                        return
                    active_packet = None
                    with self._lock:
                        self.metrics.processed += 1
            except Exception as exc:
                _swallowed("roop/runtime_scheduler.py:684", exc, "fallback continued")
                if active_packet is not None:
                    release_packet(active_packet)
                errors.append(exc)
                self._stop.set()
            finally:
                put_until(encode_q, processor_done)

        def encoder() -> None:
            expected = 0
            pending = {}
            try:
                while not self._stop.is_set():
                    try:
                        item = encode_q.get(timeout=0.25)
                    except Empty:
                        if not should_continue() and not pending:
                            break
                        continue
                    if item is processor_done:
                        for index in sorted(pending):
                            packet = pending.pop(index)
                            try:
                                self._encode_one(encode, packet, on_frame)
                            finally:
                                release_packet(packet)
                        pending.clear()
                        break
                    pending[item.index] = item
                    while expected in pending:
                        packet = pending.pop(expected)
                        try:
                            self._encode_one(encode, packet, on_frame)
                        finally:
                            release_packet(packet)
                        expected += 1
            except Exception as exc:
                _swallowed("roop/runtime_scheduler.py:720", exc, "fallback continued")
                errors.append(exc)
                self._stop.set()
            finally:
                for packet in pending.values():
                    release_packet(packet)
                pending.clear()

        threads = [
            threading.Thread(target=decoder, name="roop-scheduler-decode", daemon=True),
            threading.Thread(target=processor, name="roop-scheduler-process", daemon=True),
            threading.Thread(target=encoder, name="roop-scheduler-encode", daemon=True),
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self._stop.set()
        self.live_queues = None
        # Cancellation/error paths can leave packets in a queue after another
        # stage has stopped.  Drop those frame references before returning to
        # ProcessMgr's checkpoint/final GC boundary.
        for queue in (decode_q, encode_q):
            try:
                while True:
                    release_packet(queue.get_nowait())
            except Empty:
                pass
        self.close_leases("failed" if errors else "finished")
        if errors:
            with self._lock:
                self.metrics.errors.extend("%s: %s" % (type(e).__name__, e)
                                           for e in errors)
            raise errors[0]
        self.safe_boundary({"decode": decode_q.qsize(), "encode": encode_q.qsize()})
        return self.snapshot()

    def _process_one(self, process: Callable[[Any, int], Any], packet: _FramePacket):
        started = time.perf_counter()
        try:
            return process(packet.frame, packet.index)
        finally:
            self.record_stage("process", time.perf_counter() - started)

    def _encode_one(self, encode: Callable[[Any, int], None], packet: _FramePacket,
                    on_frame: Optional[Callable[[int], None]]) -> None:
        started = time.perf_counter()
        encode(packet.frame, packet.index)
        self.record_stage("encode", time.perf_counter() - started)
        with self._lock:
            self.metrics.encoded += 1
        if on_frame is not None:
            on_frame(packet.index)
        self.safe_boundary({"decode": 0, "encode": 0})


__all__ = ["SchedulerBudget", "SchedulerMetrics", "UnifiedRuntimeScheduler"]
