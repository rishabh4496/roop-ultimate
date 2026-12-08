"""`_prof` passive rows stay out of the RuntimeMonitor, the detailed profiler and the benchmark sinks (review 2026-12-08).

`wait_reorder` / `wait_work` / `wait_parse` time a thread blocked on a queue, and `mask_parse` runs inside its caller's
`mask`. Fed to the RuntimeMonitor, ten workers' summed idle time became the largest "stage": it inflated the peak
`classify_bottleneck` compares encode/decode against (so the adaptive controller's encode verdict could not fire) and
`_dominant_stage` named `wait_work`. They still reach the ROOP_PROFILE table, which is where they are read.
"""
import os
import sys

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if APP not in sys.path:
    sys.path.insert(0, APP)

import pytest  # noqa: E402

from roop import procmgr_runtime as pr  # noqa: E402
from roop.runtime_optimizer import RuntimeMonitor  # noqa: E402


def load_tests(loader, tests, pattern):
    from tests.unittest_shim import load_tests_for
    return load_tests_for(globals())


class _Recorder:
    def __init__(self):
        self.stages = []

    def record_stage(self, stage, elapsed, calls=1):
        self.stages.append(stage)

    def __call__(self, stage, dt):          # stage sink
        self.stages.append(stage)

    def begin(self, stage):                 # detailed profiler
        self.stages.append(stage)
        return stage

    def end(self, token):
        pass


@pytest.fixture
def attached():
    monitor, sink, profiler = _Recorder(), _Recorder(), _Recorder()
    pr.set_runtime_monitor(monitor)
    pr.set_stage_sink(sink)
    pr.set_detailed_profiler(profiler)
    try:
        yield monitor, sink, profiler
    finally:
        pr.set_runtime_monitor(None)
        pr.set_stage_sink(None)
        pr.set_detailed_profiler(None)


@pytest.mark.parametrize("passive", ["wait_reorder", "wait_work", "wait_parse", "mask_parse"])
def test_passive_rows_reach_no_monitor_profiler_or_sink(attached, passive):
    with pr._prof(passive):
        pass
    assert all(passive not in r.stages for r in attached)


@pytest.mark.parametrize("work", ["swap", "mask", "encode", "enhance_bypass"])
def test_work_rows_still_reach_all_three(attached, work):
    with pr._prof(work):
        pass
    assert all(r.stages == [work] for r in attached)


def test_passive_rows_still_reach_the_roop_profile_table(monkeypatch):
    monkeypatch.setattr(pr, "_PROFILE", True)
    before = pr._prof_counts.get("wait_work", 0)
    with pr._prof("wait_work"):
        pass
    assert pr._prof_counts["wait_work"] == before + 1


def test_an_exception_inside_a_passive_row_still_propagates():
    with pytest.raises(KeyError):
        with pr._prof("wait_reorder"):
            raise KeyError("queue empty")


def test_idle_time_no_longer_hides_an_encode_bound_render():
    """Through the real monitor: 200 idle waits must not become its largest stage, and with them out, encode at 60%
    of the largest work row is the encode-bound verdict the adaptive controller acts on."""
    monitor = RuntimeMonitor(enabled=True)
    pr.set_runtime_monitor(monitor)
    try:
        for stage, n in (("swap", 10), ("encode", 6), ("wait_work", 200)):
            for _ in range(n):
                with pr._prof(stage):
                    pass
    finally:
        pr.set_runtime_monitor(None)
    summary = monitor.summary()
    assert set(summary["stage_seconds"]) == {"swap", "encode"}
    # the same table the classifier would have seen before the fix, with the waits in it
    with_waits = {"swap": 10.0, "encode": 6.0, "wait_work": 200.0}
    assert RuntimeMonitor.classify_bottleneck({"stage_seconds": with_waits}) != "encode-bound"
    assert RuntimeMonitor.classify_bottleneck({"stage_seconds": {"swap": 10.0, "encode": 6.0}}) == "encode-bound"
