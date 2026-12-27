"""Phase 3 contracts for TensorRT context budgeting and safe pool lifecycle."""

import os
import sys
import threading
import time
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.dirname(HERE)
if APP not in sys.path:
    sys.path.insert(0, APP)

from roop import session_pool  # noqa: E402
from roop import bench  # noqa: E402


class TensorRTResourceManagerTests(unittest.TestCase):

    def test_the_registry_does_not_keep_a_dropped_pool_alive(self):
        """The manager accounts for pools; it must not own them. It held each registered pool
        strongly, so a pool whose owner was dropped without `release()` (a ProcessMgr going
        out of scope, a bench, a test) stayed resident with its sessions and TensorRT contexts
        for the life of the process, and stayed charged to the budget. Found 2026-12-07: two
        benchmark test modules left ~8 GB of the 12 GB card held that way."""
        import gc
        import weakref

        class Pool:  # stands in for a SessionPool; the manager only needs its identity
            pass

        manager = session_pool.TensorRTResourceManager()
        with mock.patch.object(session_pool, '_live_vram_mb', return_value=(9000, 12000)):
            kept, dropped = Pool(), Pool()
            manager.register(kept, 'swapper:realswap', 2)
            manager.register(dropped, 'enhancer:gpen256', 3)
            manager._decisions[('enhancer:gpen256',)] = 3
            ref = weakref.ref(dropped)
            del dropped
            gc.collect()
        self.assertIsNone(ref(), 'the resource manager still holds the dropped pool')
        self.assertEqual([r['model_key'] for r in manager._pools.values()], ['swapper:realswap'])
        self.assertNotIn(('enhancer:gpen256',), manager._decisions,
                         'a pool that dies must re-open its width decision, as unregister does')
        manager.unregister(kept)                       # the explicit path is unchanged
        self.assertEqual(manager._pools, {})

    def test_phase4_sweep_includes_six_contexts(self):
        self.assertEqual(bench.PROFILES['full']['pool_levels'], (1, 2, 3, 4, 6))
        self.assertEqual(bench.PROFILES['stress']['pool_levels'], (1, 2, 3, 4, 6))
        self.assertEqual(session_pool._resource_spec('swapper:realswap').max_contexts, 6)

    def test_model_and_shape_are_part_of_the_budget(self):
        small = session_pool._resource_spec(
            'enhancer:gpen256', (1, 3, 256, 256)).slot_mb((1, 3, 256, 256))
        large = session_pool._resource_spec(
            'enhancer:gpen512', (1, 3, 512, 512)).slot_mb((1, 3, 512, 512))
        self.assertGreater(large, small)

    def test_auto_selection_uses_live_free_memory_and_safety_margin(self):
        """The sizing FORMULA at two memory levels.

        Each level gets a fresh decision (`reset_decisions`) because a width is
        memoised once taken -- deliberately, so a mid-render VRAM dip cannot
        resize a live pool. Asking one manager the same question twice would
        measure the cache, not the formula.
        """
        manager = session_pool.TensorRTResourceManager()
        with mock.patch.object(session_pool, '_live_vram_mb', return_value=(9000, 12000)):
            self.assertEqual(manager.select_pool_size(
                4, 'enhancer:ultramax', (1, 3, 512, 512), explicit=False), 4)
        manager.reset_decisions()
        with mock.patch.object(session_pool, '_live_vram_mb', return_value=(1200, 12000)):
            self.assertEqual(manager.select_pool_size(
                4, 'enhancer:ultramax', (1, 3, 512, 512), explicit=False), 1)

    def test_explicit_selection_is_exempt_from_policy_caps(self):
        """Commit 0382a70's contract: no static tier ceiling, no measured knee.

        An operator who asks for more contexts than the automatic policy would
        pick gets them, provided the memory is there. A control that offers a
        value the backend quietly refuses to use is the defect that commit
        removed, and this asserts it stays removed.
        """
        manager = session_pool.TensorRTResourceManager()
        spec = session_pool._resource_spec('enhancer:ultramax', (1, 3, 512, 512))
        with mock.patch.object(session_pool, '_live_vram_mb', return_value=(11000, 12000)):
            # Above what the auto path would choose, and above any knee.
            with mock.patch.object(session_pool, '_matching_benchmark_knee', return_value=2):
                self.assertEqual(manager.select_pool_size(
                    4, 'enhancer:ultramax', (1, 3, 512, 512), explicit=True), 4)
                # ...and the auto path, same call, IS held to that knee.
                self.assertEqual(
                    session_pool.TensorRTResourceManager().select_pool_size(
                        4, 'enhancer:ultramax', (1, 3, 512, 512), explicit=False), 2)
        self.assertLessEqual(spec.slot_mb((1, 3, 512, 512)) * 4, 11000)

    def test_explicit_selection_is_still_bounded_by_physical_vram(self):
        """Explicit overrules POLICY, not physics.

        Building 4 x ~920MB of contexts with 100MB free does not run slower in
        a tunable way: the driver pages contexts over PCIe and the render
        wedges, reporting ~100% GPU "utilisation" at a third of the power limit
        with the memory bus near idle. It presents as a hang rather than an
        OOM, so no other guard catches it — which is exactly how a 12GB card
        reached 0.0GB free mid-render with every pool knob set explicitly.
        """
        manager = session_pool.TensorRTResourceManager()
        with mock.patch.object(session_pool, '_live_vram_mb', return_value=(100, 12000)):
            self.assertEqual(manager.select_pool_size(
                4, 'enhancer:ultramax', (1, 3, 512, 512), explicit=True), 1)

    def test_a_pool_width_is_decided_once_and_then_held(self):
        """A width that moves with live VRAM tears the pool down mid-render.

        `face_util._ensure_face_analyser` re-asks on its HOT PATH and compares
        the answer against `len(FACE_ANALYSER_POOL)` as a cache key. So a
        smaller answer does not merely cost a probe -- it rebuilds every
        FaceAnalysis instance (five models each), which frees the memory that
        caused the shrink, so the next frame rebuilds wider again. Under real
        pressure that oscillates continuously and costs far more than the
        context it was trying to save. Re-deciding is meaningless anyway while
        the contexts are alive: the memory is already committed.
        """
        manager = session_pool.TensorRTResourceManager()
        with mock.patch.object(session_pool, '_live_vram_mb', return_value=(11000, 12000)):
            self.assertEqual(manager.select_pool_size(
                2, 'detector:face-analysis', (1, 3, 512, 512), explicit=True), 2)
        with mock.patch.object(session_pool, '_live_vram_mb', return_value=(50, 12000)) as probe:
            self.assertEqual(manager.select_pool_size(
                2, 'detector:face-analysis', (1, 3, 512, 512), explicit=True), 2)
            probe.assert_not_called()  # not even probed: the answer is settled
            # A model that has NOT been decided is still measured live, so the
            # guard keeps working for pools built later in the same run.
            self.assertEqual(manager.select_pool_size(
                2, 'enhancer:ultramax', (1, 3, 512, 512), explicit=True), 1)

    def test_releasing_a_pool_lets_its_model_be_re_measured(self):
        """Release is what invalidates the decision -- not time, not a VRAM dip."""
        manager = session_pool.TensorRTResourceManager()
        pool = object()
        with mock.patch.object(session_pool, '_live_vram_mb', return_value=(11000, 12000)):
            self.assertEqual(manager.select_pool_size(
                2, 'enhancer:ultramax', (1, 3, 512, 512), explicit=True), 2)
            manager.register(pool, 'enhancer:ultramax', 2, (1, 3, 512, 512))
        manager.unregister(pool)
        with mock.patch.object(session_pool, '_live_vram_mb', return_value=(50, 12000)):
            self.assertEqual(manager.select_pool_size(
                2, 'enhancer:ultramax', (1, 3, 512, 512), explicit=True), 1)

    def test_reset_decisions_clears_every_memoised_width(self):
        manager = session_pool.TensorRTResourceManager()
        with mock.patch.object(session_pool, '_live_vram_mb', return_value=(11000, 12000)):
            self.assertEqual(manager.select_pool_size(
                2, 'enhancer:ultramax', (1, 3, 512, 512), explicit=True), 2)
        manager.reset_decisions()
        with mock.patch.object(session_pool, '_live_vram_mb', return_value=(50, 12000)):
            self.assertEqual(manager.select_pool_size(
                2, 'enhancer:ultramax', (1, 3, 512, 512), explicit=True), 1)

    def test_explicit_selection_survives_an_unreadable_vram_probe(self):
        """A missing reading says nothing about the card, so it must not be
        treated as pressure and used to overrule the operator. Only the
        automatic path falls back to one context there."""
        manager = session_pool.TensorRTResourceManager()
        with mock.patch.object(session_pool, '_live_vram_mb', return_value=(0, 0)):
            self.assertEqual(manager.select_pool_size(
                4, 'enhancer:ultramax', (1, 3, 512, 512), explicit=True), 4)
            self.assertEqual(manager.select_pool_size(
                4, 'enhancer:ultramax', (1, 3, 512, 512), explicit=False), 1)


class SessionPoolLifecycleTests(unittest.TestCase):

    def test_queue_is_bounded_and_warmup_covers_each_context(self):
        warmed = []
        pool = session_pool.SessionPool(
            lambda i: i, 2, model_key='test:swap',
            warmup_fn=lambda item, index: warmed.append((item, index)))
        self.assertEqual(pool._q.maxsize, 2)
        self.assertEqual(pool.warmup(), 2)
        self.assertEqual(warmed, [(0, 0), (1, 1)])
        pool.release()

    def test_leases_wait_for_pool_warmup_transition(self):
        started = threading.Event()
        finish = threading.Event()
        acquired = threading.Event()

        def warm(_item, _index):
            started.set()
            finish.wait(1.0)

        pool = session_pool.SessionPool(lambda i: i, 1,
                                        model_key='test:swap',
                                        warmup_fn=warm)
        thread = threading.Thread(target=pool.warmup)
        thread.start()
        self.assertTrue(started.wait(1.0))

        def waiter():
            with pool.lease():
                acquired.set()

        lease_thread = threading.Thread(target=waiter)
        lease_thread.start()
        time.sleep(0.03)
        self.assertFalse(acquired.is_set())
        finish.set()
        thread.join(1.0)
        lease_thread.join(1.0)
        self.assertTrue(acquired.is_set())
        pool.release()

    def test_waiting_threads_sleep_instead_of_waking_each_other(self):
        """2026-12-27: refresh_pressure notified on every call, so two waiters span at ~65,000 wake-ups/s."""
        pool = session_pool.SessionPool(lambda i: object(), 1)
        calls = []
        refresh = pool.refresh_pressure
        pool.refresh_pressure = lambda: (calls.append(1), refresh())[1]

        def waiter():
            with pool.lease():
                pass
        threads = [threading.Thread(target=waiter) for _ in range(4)]
        with pool.lease():
            for t in threads:
                t.start()
            time.sleep(0.3)
            self.assertLess(len(calls), 50)
        for t in threads:
            t.join(5.0)
            self.assertFalse(t.is_alive())
        pool.release()

    def test_admission_limit_bounds_new_leases(self):
        pool = session_pool.SessionPool(lambda i: i, 2, model_key='test:swap')
        pool.set_admission_limit(1)
        held = pool.lease()
        held.__enter__()
        acquired = threading.Event()

        def waiter():
            with pool.lease():
                acquired.set()

        thread = threading.Thread(target=waiter)
        thread.start()
        time.sleep(0.03)
        self.assertFalse(acquired.is_set())
        held.__exit__(None, None, None)
        thread.join(1.0)
        self.assertTrue(acquired.is_set())
        pool.release()

    def test_release_waits_for_active_lease_before_clearing_items(self):
        pool = session_pool.SessionPool(lambda i: i, 1, model_key='test:swap')
        entered = pool.lease()
        entered.__enter__()
        released = threading.Event()

        def closer():
            pool.release()
            released.set()

        thread = threading.Thread(target=closer)
        thread.start()
        time.sleep(0.03)
        self.assertFalse(released.is_set())
        entered.__exit__(None, None, None)
        thread.join(1.0)
        self.assertTrue(released.is_set())
        self.assertEqual(pool.size, 0)

    def test_resize_refuses_active_contexts(self):
        pool = session_pool.SessionPool(lambda i: i, 1, model_key='test:swap')
        with pool.lease():
            with self.assertRaises(RuntimeError):
                pool.resize(2)
        pool.release()


if __name__ == '__main__':
    unittest.main()
