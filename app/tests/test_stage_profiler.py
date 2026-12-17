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


def test_allocator_average_is_constant_space_over_10000_frames(monkeypatch):
    from roop import stage_profiler

    monkeypatch.setattr(stage_profiler, "_cuda_module", lambda: None)
    profiler = StageProfiler()
    profiler.torch = object()
    monkeypatch.setattr(stage_profiler, "_memory_snapshot", lambda _: {
        "allocated_mb": 3.0, "reserved_mb": 7.0,
    })
    for _ in range(10_001):
        profiler.end(profiler.begin("swap"))
    report = profiler.report()["stages"]["swap"]
    assert report["steady_state_allocated_mb"] == 3.0
    assert report["steady_state_reserved_mb"] == 7.0
    assert profiler._stages["swap"]["steady_state_samples"] == 9_998
    assert isinstance(profiler._stages["swap"]["steady_state_allocated_mb"], float)


def test_profiler_is_released_when_batch_setup_raises(monkeypatch):
    import pytest
    from roop import gpu_event_timer, procmgr_runtime, stage_telemetry
    from roop.procmgr_batch import BatchProcessingMixin
    from roop.stage_profiler import StageProfiler

    batch = BatchProcessingMixin()
    profiler = StageProfiler()

    def fail(*args, **kwargs):
        batch._stage_profiler = profiler
        procmgr_runtime.set_detailed_profiler(profiler)
        gpu_event_timer.register(profiler.gpu_timer)
        raise RuntimeError("setup failed")

    monkeypatch.setattr(batch, "_run_batch_inmem", fail)
    monkeypatch.setattr(stage_telemetry, "_counters", {})
    with pytest.raises(RuntimeError, match="setup failed"):
        batch.run_batch_inmem("Files", "src.mp4", "dst.mp4", 0, 60, 30)
    assert batch._stage_profiler is None
    assert procmgr_runtime._DETAILED_PROFILER is None
    assert gpu_event_timer.registered() is None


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
