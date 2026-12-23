"""P8B: one memory gate for every render route.

The threaded route used to print "in-flight frames 4 -> 3" while nothing on it read the number. These tests drive the
real reader / worker / writer threads and the real chunk route against `UnifiedRuntimeScheduler`'s lease ledger.
"""
import os
import sys
import threading
import time
import types
import unittest
from queue import Queue
from unittest import mock

import numpy as np

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (APP, os.path.dirname(os.path.abspath(__file__))):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import roop.globals as g  # noqa: E402
from roop import byte_budget as bb  # noqa: E402
from roop import pipeline_status as ps  # noqa: E402
from roop.ProcessMgr import ProcessMgr  # noqa: E402
from roop.runtime_optimizer import RuntimeTuning  # noqa: E402
from roop.runtime_scheduler import UnifiedRuntimeScheduler  # noqa: E402
from test_runtime_scheduler import _hardware, _workload  # noqa: E402

GIB = 2 ** 30


def ledger(limit=None, min_live=0, cap=100, free=1000, reserve=0):
    b = bb.DeviceBudget("host", {"host": cap}, {"host": reserve}, {"host": 0}, {"host": free})
    b.set_limit(limit, min_live)
    return b


def take(b, index, nbytes=10, **kw):
    return b.acquire("reader", "job", index, {"host": nbytes}, f"frame-{index}", **kw)


def scheduler(vram=12.0, **tuning):
    t = dict(worker_count=4, queue_depth=3, in_flight_frames=4, ram_buffer_mb=1024)
    t.update(tuning)
    return UnifiedRuntimeScheduler(_hardware(vram), _workload(), RuntimeTuning(**t))


def reading(vram_used=0.4, ram_free=24.0, vram=12.0, ram=32.0, **extra):
    s = {"time": time.time(), "vram_free_gb": vram * (1 - vram_used), "vram_total_gb": vram,
         "ram_available_gb": ram_free, "ram_total_gb": ram}
    s.update(extra)
    return {k: v for k, v in s.items() if v is not None}


def observe(s, times=1, queues=None, **kw):
    with mock.patch.object(s, "_resource_snapshot", return_value=reading(**kw)), \
            mock.patch.object(s, "_flush_vram_cache", lambda: None):
        for _ in range(times):                  # one reading a second
            now = s._clock() + 1.0
            s._clock = lambda now=now: now
            s.observe(queues or {}, force=True)


class Ledger(unittest.TestCase):
    def test_ticket_names_its_schema_and_the_event_that_returns_it(self):
        t = take(ledger(), 7, timeout=0)
        self.assertEqual((t.schema_version, t.job_id, t.frame_index, t.owner, t.device_id, t.release_event),
                         (bb.SCHEMA_VERSION, "job", 7, "reader", "host", "encoded"))

    def test_bytes_taken_since_the_last_reading_count_against_free_memory(self):
        """Free RAM is read once a second; frames taken in between are not in that reading yet."""
        b = ledger(free=25, cap=1000)
        self.assertIsNotNone(take(b, 0, timeout=0))
        self.assertIsNotNone(take(b, 1, timeout=0))
        self.assertIsNone(take(b, 2, timeout=0), "10 + 10 + 10 > 25")
        b.set_device_free("host", 25)               # a new reading already includes the first two
        self.assertIsNotNone(take(b, 2, timeout=0))

    def test_a_lease_from_before_the_reading_is_not_credited_twice(self):
        b = ledger(free=25, cap=1000)
        old = take(b, 0, timeout=0)
        b.set_device_free("host", 10)
        self.assertIsNotNone(take(b, 1, timeout=0))
        b.release(old)                              # its bytes were already missing from that reading
        self.assertIsNone(take(b, 2, timeout=0))

    def test_waits_for_a_release_and_times_out_otherwise(self):
        b = ledger(limit=1)
        first = take(b, 0, timeout=0)
        started = time.perf_counter()
        self.assertIsNone(take(b, 1, timeout=0.1))
        self.assertLess(time.perf_counter() - started, 2.0)
        threading.Timer(0.05, b.release, (first,)).start()
        self.assertIsNotNone(take(b, 1, timeout=5))

    def test_cancel_ends_the_wait(self):
        b, stop = ledger(limit=1), threading.Event()
        take(b, 0, timeout=0)
        threading.Timer(0.05, stop.set).start()
        self.assertIsNone(take(b, 1, timeout=30, cancelled=stop.is_set))

    def test_minimum_live_keeps_a_render_moving_when_nothing_fits(self):
        b = ledger(min_live=1, free=0)
        only = take(b, 0, timeout=0)
        self.assertIsNotNone(only)
        self.assertIsNone(take(b, 1, timeout=0))
        b.release(only)
        self.assertIsNotNone(take(b, 1, timeout=0))

    def test_unknown_free_memory_refuses_past_the_proven_minimum(self):
        b = ledger(min_live=2)
        b.set_device_free("host", None)
        self.assertTrue(take(b, 0, timeout=0) and take(b, 1, timeout=0))
        self.assertIsNone(take(b, 2, timeout=0))

    def test_zero_capacity_and_absurd_sizes(self):
        self.assertIsNone(take(ledger(cap=0), 0, timeout=0))
        with self.assertRaises(ValueError):
            take(ledger(), 0, nbytes=bb.MAX_BYTES + 1, timeout=0)

    def test_drain_returns_every_lease_closes_and_wakes_waiters(self):
        b, got = ledger(limit=1), []
        t = take(b, 0, timeout=0)
        waiter = threading.Thread(target=lambda: got.append(take(b, 1, timeout=30)))
        waiter.start()
        self.assertEqual([x.lease_id for x in b.drain("cancelled")], [t.lease_id])
        waiter.join(5)
        self.assertEqual((got, b.live_count(), b.leased_bytes("host")), ([None], 0, 0))
        with self.assertRaises(RuntimeError):
            b.release(t)

    def test_many_threads_never_pass_the_limit_and_end_at_zero(self):
        b, peak, lock = ledger(limit=3, cap=10 ** 6, free=10 ** 6), [0], threading.Lock()

        def run(base):
            for i in range(200):
                t = take(b, base + i, timeout=10)
                with lock:
                    peak[0] = max(peak[0], b.live_count())
                b.release(t)
        ts = [threading.Thread(target=run, args=(k * 1000,)) for k in range(8)]
        [t.start() for t in ts]
        [t.join(30) for t in ts]
        self.assertLessEqual(peak[0], 3)
        self.assertEqual((b.live_count(), b.leased_bytes("host")), (0, 0))
        self.assertEqual(b.status()["released"], {"encoded": 1600})


class Pressure(unittest.TestCase):
    def setUp(self):
        ps.reset()
        # configure_leases takes a reading of its own: this PC may really be short of memory while the suite runs.
        fixed = mock.patch.object(UnifiedRuntimeScheduler, "_resource_snapshot", lambda _self: reading())
        fixed.start()
        self.addCleanup(fixed.stop)
        self.s = scheduler()
        self.s.configure_leases("frames", 1000, max_live=40, floor_live=9)

    def limit(self):
        return self.s.lease_status()["limit"]

    def test_a_full_queue_is_not_memory_pressure(self):
        """The input queues of a GPU-bound render are always full: that must not throttle it."""
        observe(self.s, 12, queues={"input": 99, "output": 99})
        self.assertEqual((self.s.effective_inflight, self.limit()), (self.s.budget.in_flight_limit, 40))
        self.assertEqual(ps.snapshot()["governor"]["throttles"], 0)

    def test_vram_pressure_shrinks_the_real_limit_and_recovery_restores_it(self):
        observe(self.s, 2, vram_used=0.95)
        self.assertEqual(self.limit(), 30)
        observe(self.s, 12, vram_used=0.95)
        self.assertEqual(self.limit(), 10)
        observe(self.s, 40, vram_used=0.40)
        self.assertEqual(self.limit(), 40)

    def test_the_tuned_limit_never_starves_the_workers(self):
        self.s.configure_leases("frames", 1000, max_live=40, floor_live=17)
        observe(self.s, 12, ram_free=3.0)
        self.assertEqual(self.limit(), 17)

    def test_between_the_two_thresholds_nothing_moves(self):
        observe(self.s, 2, ram_free=6.0)            # margin 20% of 32 = 6.4
        held = self.limit()
        observe(self.s, 12, ram_free=6.6)           # above the margin, below the recovery line
        self.assertEqual(self.limit(), held)
        observe(self.s, 12, ram_free=8.0)
        self.assertGreater(self.limit(), held)

    def test_an_emergency_acts_on_the_next_frame_not_two_readings_later(self):
        observe(self.s, 1, ram_free=0.2)
        self.assertTrue(self.s.lease(0, lambda: True))
        self.assertIsNone(self.s._try_lease(1))
        self.assertIn("host_emergency", self.s.last_pressure.crossings)

    def test_windows_commit_limit_counts_as_free_memory(self):
        observe(self.s, 1, ram_free=20.0, commit_available_gb=0.1)
        self.assertTrue(self.s.lease(0, lambda: True))
        self.assertIsNone(self.s._try_lease(1))

    def test_an_unreadable_sensor_lowers_admission_and_is_named(self):
        observe(self.s, 1, ram_free=None)
        self.assertEqual(self.limit(), 9)
        self.assertIn("host", self.s.last_pressure.unknown)
        self.assertNotIn("host", self.s.last_pressure.measured)

    def test_the_decision_is_published_with_its_rollback_profile(self):
        self.s.lease(0, lambda: True)
        observe(self.s, 2, vram_used=0.95)
        d = self.s.last_pressure
        self.assertEqual((d.schema_version, d.in_flight, d.suggested_limit, d.rollback_limit),
                         (bb.SCHEMA_VERSION, 1, 30, 40))
        self.assertIn("vram_ceiling", d.crossings)
        self.assertEqual(d.measured["vram_total"], 12 * GIB)
        self.assertEqual(ps.snapshot()["governor"]["admission"]["suggested_limit"], 30)

    def test_two_jobs_share_nothing(self):
        self.s.lease(0, lambda: True)
        other = scheduler()
        other.configure_leases("frames", 1000, max_live=40, floor_live=9)
        self.assertEqual(other.lease_status()["live"], 0)
        self.assertEqual(self.s.close_leases("cancelled"), 1)
        self.assertFalse(self.s.lease(1, lambda: True), "a straggler of a finished render gets nothing")
        self.assertTrue(other.lease(0, lambda: True))


class _Cap:
    def __init__(self, n, shape=(4, 4, 3), fail_at=None):
        self.n, self.i, self.shape, self.fail_at = n, 0, shape, fail_at

    def set(self, _prop, value):
        self.i = int(value)

    def read(self):
        if self.i == self.fail_at:
            raise RuntimeError("decoder crash")
        if self.i >= self.n:
            return False, None
        self.i += 1
        return True, np.full(self.shape, self.i - 1, np.uint8)


class _Writer:
    def __init__(self, delay=0.0, fail_at=None):
        self.out, self.delay, self.fail_at = [], delay, fail_at

    def write_frame(self, frame):
        time.sleep(self.delay)
        if len(self.out) == self.fail_at:
            raise IOError("disk full")
        self.out.append(int(frame[0, 0, 0]))


class ThreadedRoute(unittest.TestCase):
    """The default route, with its own reader, worker and writer methods."""

    def setUp(self):
        self._was = g.processing
        g.processing = True
        from roop.procmgr_runtime import pause_controller
        pause_controller.finish()

    def tearDown(self):
        g.processing = self._was
        from roop.procmgr_runtime import pause_controller
        pause_controller.finish()

    def run_route(self, cap, writer, limit, threads=4, n=40, start=0, min_live=1):
        m = ProcessMgr.__new__(ProcessMgr)
        s = scheduler()
        s.configure_leases("frames", 100, max_live=limit, floor_live=min_live)
        m._runtime_scheduler, m.num_threads, m.processing_threads = s, threads, threads
        m.frames_queue = [Queue(3) for _ in range(threads)]
        m.processed_queue = [Queue(3) for _ in range(threads)]
        m.options = types.SimpleNamespace(frame_processing=False)
        m.output_to_file, m.output_to_cam, m.videowriter = True, False, writer
        m._temporal_faces = m._track_assignments = m._precomputed_kps = None
        m._writer_error = m._runtime_monitor = m._runtime_adaptive = None
        m._gpu_busy = set()
        m._void_faces = lambda *a, **k: None
        self.peak, lock = 0, threading.Lock()

        def process(frame, frame_idx=None, output_pending=False):
            from roop.procmgr_runtime import pause_controller
            with lock:
                self.peak = max(self.peak, s.lease_status()["live"])
            time.sleep(0.001 * (frame_idx % 3))
            pause_controller.pending_output(1)
            return frame
        m.process_frame = process
        with mock.patch.object(s, "_resource_snapshot", return_value=reading()):
            ts = [threading.Thread(target=m.read_frames_thread, args=(cap, start, start + n, threads), daemon=True),
                  threading.Thread(target=m.write_frames_thread, daemon=True)]
            ts += [threading.Thread(target=m.process_videoframes, args=(i, lambda: None), daemon=True)
                   for i in range(threads)]
            [t.start() for t in ts]
            [t.join(20) for t in ts]
        self.assertFalse([t for t in ts if t.is_alive()], "a thread never ended")
        return m, s

    def test_every_frame_is_written_in_order_under_the_smallest_limit(self):
        for limit in (1, 2, 5):
            w = _Writer()
            _m, s = self.run_route(_Cap(40), w, limit)
            self.assertEqual(w.out, list(range(40)))
            self.assertLessEqual(self.peak, limit)
            self.assertEqual(s.close_leases("finished"), 0, "every frame gave its lease back")

    def test_a_slow_writer_holds_the_reader_back(self):
        w = _Writer(delay=0.004)
        self.run_route(_Cap(40), w, 6)
        self.assertEqual((w.out, self.peak <= 6), (list(range(40)), True))

    def test_a_seek_and_a_second_job_start_clean(self):
        w = _Writer()
        self.run_route(_Cap(40), w, 4, n=20, start=15)
        self.assertEqual(w.out, list(range(15, 35)))

    def test_a_decoder_crash_ends_the_render_and_is_reported(self):
        m, s = self.run_route(_Cap(40, fail_at=9), _Writer(), 5)
        self.assertFalse(g.processing)
        self.assertIn("decoder crash", str(m._reader_error))
        s.close_leases("failed")
        self.assertEqual(s.lease_status()["live"], 0)

    def test_a_dead_writer_ends_the_render_and_drains(self):
        m, s = self.run_route(_Cap(40), _Writer(fail_at=6), 5)
        self.assertIn("disk full", str(m._writer_error))
        s.close_leases("failed")
        self.assertEqual((s.lease_status()["live"], s.lease_status()["leased_bytes"]), (0, 0))


class ChunkRoute(unittest.TestCase):
    def setUp(self):
        from roop.procmgr_runtime import pause_controller
        pause_controller.finish()

    def run_chunks(self, free_gb, n=48, pause_at=None):
        from roop.procmgr_runtime import pause_controller
        from test_stab_chunk_overlap import _manager, _run, _Writer as FrameWriter
        w, s, peak = FrameWriter(), scheduler(), [0]
        self.seen = []

        def process(frame, frame_idx=None, output_pending=False):
            peak[0] = max(peak[0], s.lease_status()["live"])
            self.seen.append(frame_idx)
            if frame_idx == pause_at and self.seen.count(pause_at) == 1:
                pause_controller.request()
                threading.Timer(0.3, pause_controller.resume).start()
            time.sleep(0.001 if pause_at is None else 0.02)
            return frame
        m = _manager(process, w)
        m._runtime_scheduler, m._stab_frame_bytes = s, 1000
        with mock.patch.object(s, "_resource_snapshot", return_value=reading(ram_free=free_gb)), \
                mock.patch.dict(os.environ, {"ROOP_SCHEDULER_SAMPLE_INTERVAL": "0.25"}):
            s.observe({}, force=True)
            _run(m, n, (0, 4, 2, 2), threads=2)
        self.assertEqual(w.frames, list(range(n)))
        self.assertEqual(s.lease_status()["live"], 0)
        self.assertEqual(set(s.lease_status()["released"]), {"encoded", "end_of_stream"}, "nothing left to drain")
        return peak[0]

    def test_short_memory_stops_reading_ahead_and_keeps_every_frame(self):
        self.assertEqual(self.run_chunks(free_gb=0.2), 1)

    def test_a_paused_chunk_keeps_its_lease_until_it_is_written(self):
        for free_gb in (0.2, 24.0):
            self.run_chunks(free_gb=free_gb, pause_at=5)
            self.assertGreater(len(self.seen), 48, "the pause never interrupted a chunk")

    def test_a_slow_encoder_is_waited_for_as_long_as_it_keeps_writing(self):
        """The file used to be closed 15 seconds after the last frame was made, whatever was still being written."""
        from test_stab_chunk_overlap import _manager, _run, _Writer as FrameWriter

        class Slow(FrameWriter):
            def write_frame(self, frame):
                time.sleep(0.15)
                super().write_frame(frame)
        w = Slow()
        with mock.patch("roop.ProcessMgr.WRITER_STALL_SECONDS", 0.6):
            _run(_manager(lambda frame, frame_idx=None, output_pending=False: frame, w), 24, (0, 4, 2, 2), threads=2)
            written = list(w.frames)
        self.assertEqual(written, list(range(24)))

    def test_healthy_memory_still_overlaps_chunks(self):
        self.assertGreaterEqual(self.run_chunks(free_gb=24.0), 2)


class FrozenBlock(unittest.TestCase):
    """The block size sets the picture and came from the RAM free at that moment."""

    def geometry(self, frozen, chunk_mb):
        m = ProcessMgr.__new__(ProcessMgr)
        m._stab_warmup, m._runtime_stab_small, m._stab_frame_bytes = 6, False, 1920 * 1080 * 3
        m._runtime_scheduler, m._stab_chunk_queue_capacity = None, 1
        m._stab_frozen_block = frozen
        with mock.patch.dict(os.environ, {"ROOP_STAB_CHUNK_MB": str(chunk_mb)}):
            for k in ("ROOP_STAB_BLOCK_MULT", "ROOP_STAB_BLOCKS_PER_WORKER", "ROOP_STAB_BLOCKS_PER_THREAD"):
                os.environ.pop(k, None)
            return m._stab_parallel_geometry(8)

    def test_a_recorded_block_survives_a_different_amount_of_free_ram(self):
        free_blocks = {self.geometry(None, mb)[1] for mb in (400, 1200, 8000)}
        self.assertGreater(len(free_blocks), 1, "without a record the block follows free RAM")
        self.assertEqual({self.geometry(24, mb)[1] for mb in (400, 1200, 8000)}, {24})

    def test_less_ram_costs_width_not_the_picture(self):
        _wu, block, width, _n = self.geometry(24, 400)
        self.assertEqual((block, width >= 1, width < 8), (24, True, True))

    def test_the_part_list_carries_the_block_to_the_next_run(self):
        import json
        import tempfile
        from roop import segment_writer as sw
        with tempfile.TemporaryDirectory() as d:
            target = os.path.join(d, "clip.mp4")
            self.assertIsNone(sw.recorded_stab_block(target, "sig"))
            w = sw.SegmentedVideoWriter(target, (64, 48), 25.0, signature="sig")
            w.record_stab_block(24)
            self.assertIsNone(sw.recorded_stab_block(target, "sig"), "no finished part: nothing to stay equal to")
            w.segments = [{"file": "x.mp4", "frames": 50}]
            w._write_manifest()
            self.assertEqual(sw.recorded_stab_block(target, "sig"), 24)
            self.assertIsNone(sw.recorded_stab_block(target, "other"))
            with open(w.manifest, encoding="utf-8") as fh:
                self.assertEqual(json.load(fh)["stab_block"], 24)
            w.abort()


class LookIsNotABudgetKnob(unittest.TestCase):
    def test_short_vram_never_lowers_the_chosen_enhancer_size(self):
        from roop import vram_governor as vg
        from test_vram_governor import job
        plan = vg.plan_job(job(enhancer="GPEN 2048"), free_mb=2000, total_mb=12282)
        self.assertEqual((plan.gpen_size, plan.batch_cap, plan.fits), (2048, 1, False))
        self.assertFalse([a for a in plan.actions if "GPEN" in a])


if __name__ == "__main__":
    unittest.main()
