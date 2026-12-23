"""Regression tests for the opt-in Phase 14 stage profiler."""

import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.dirname(HERE)
if APP not in sys.path:
    sys.path.insert(0, APP)

from roop.stage_profiler import REQUIRED_STAGES, StageProfiler


def test_cpu_profile_has_required_stage_contract():
    profiler = StageProfiler(gpu_sync=False)
    token = profiler.begin("detect")
    time.sleep(0.001)
    profiler.end(token)
    profiler.record_transfer("swap", "h2d", 128)
    report = profiler.report()

    assert report["schema"] == "roop-phase14-stage-profile-v1"
    assert report["mode"] == "event-only"
    assert report["required_stages"] == list(REQUIRED_STAGES)
    assert report["canonical_stages"]["detection"]["status"] == "measured"
    assert report["canonical_stages"]["detection"]["calls"] == 1
    assert report["canonical_stages"]["swap"]["transfer_h2d_bytes"] == 128
    assert report["canonical_stages"]["swap"]["transfer_attribution"].startswith("explicit")


def test_empty_profile_is_explicit_about_missing_measurements():
    report = StageProfiler().report()
    for name in REQUIRED_STAGES:
        stage = report["canonical_stages"][name]
        assert stage["status"] == "not_observed"
        assert stage["calls"] == 0
        assert stage["cpu_ms_total"] == 0.0
        assert stage["transfer_h2d_bytes"] == 0
        assert stage["transfer_d2h_bytes"] == 0


def test_end_none_is_safe_for_optional_profiler_hook():
    StageProfiler().end(None)


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`.

    Without this, `unittest` collects nothing here and reports OK; see
    tests/unittest_shim.py. pytest never calls load_tests, so it is unaffected.
    """
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())


def test_a_copy_is_credited_to_the_stage_open_on_its_own_thread():
    import threading
    from roop import procmgr_runtime as rt
    from roop import stage_profiler

    profiler = StageProfiler()
    rt.set_detailed_profiler(profiler)
    try:
        def other():
            with rt._prof('mask'):
                stage_profiler.count_transfer('d2h', 7)
        with rt._prof('swap'):
            stage_profiler.count_transfer('h2d', 100)
            worker = threading.Thread(target=other)
            worker.start()
            worker.join()
            with rt._prof('enhance'):
                stage_profiler.count_transfer('d2h', 30)
            stage_profiler.count_transfer('d2h', 5)
        stage_profiler.count_transfer('h2d', 1)
    finally:
        rt.set_detailed_profiler(None)
    stage_profiler.count_transfer('h2d', 1000)              # detached: nothing to count into
    stages = profiler.report()['stages']
    got = {name: (s['transfer_h2d_bytes'], s['transfer_d2h_bytes']) for name, s in stages.items()}
    assert got == {'swap': (100, 5), 'mask': (0, 7), 'enhance': (0, 30), 'outside a stage': (1, 0)}
    assert stages['swap']['transfer_attribution'] == 'explicit boundary counters'


def test_the_gpu_boundaries_count_their_bytes():
    """The copies a render makes most often, each driven through its real function."""
    import numpy as np
    from roop import procmgr_runtime as rt
    from roop.processors.graph_tune import FixedIOSlot
    from roop.trt_health import count_host_run

    def on_another_thread(_fn):
        import threading
        worker = threading.Thread(target=lambda: None)      # a pinned slot runs, and copies, on its own thread
        worker.start()
        worker.join()
        return result

    slot = FixedIOSlot.__new__(FixedIOSlot)
    slot._call = on_another_thread
    slot._x_dtype = np.float32
    slot.initial = {'x': np.zeros(1, np.float32)}
    profiler = StageProfiler()
    rt.set_detailed_profiler(profiler)
    try:
        with rt._prof('mask'):
            result = np.zeros(4, np.float32)
            slot.run(np.zeros(10, np.uint8))                # uploaded as the slot's float32
            result = [np.zeros(2, np.float32)]
            slot.run_many({'x': np.zeros(5, np.float32)})
        with rt._prof('detect'):
            out = count_host_run({'x': np.zeros(10, np.float32)}, [np.zeros(3, np.uint8)])
    finally:
        rt.set_detailed_profiler(None)
    assert len(out) == 1
    stages = profiler.report()['stages']
    assert (stages['mask']['transfer_h2d_bytes'], stages['mask']['transfer_d2h_bytes']) == (60, 24)
    assert (stages['detect']['transfer_h2d_bytes'], stages['detect']['transfer_d2h_bytes']) == (40, 3)
