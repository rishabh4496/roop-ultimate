"""P8E: the live memory governor steps down at once, comes back slowly, and does not flap.

Traces are replayed through `UnifiedRuntimeScheduler._update_admission` on a fake clock."""
import os
import sys
from unittest import mock

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.dirname(__file__))

from roop import vram_governor  # noqa: E402
from roop.governor_math import PromotionGate  # noqa: E402
from roop.runtime_optimizer import RuntimeTuning  # noqa: E402
from roop.runtime_scheduler import UnifiedRuntimeScheduler  # noqa: E402
from test_runtime_scheduler import _hardware, _workload  # noqa: E402

GIB = 12.0


@pytest.fixture
def replay():
    vram_governor.clear_batchers()
    sched = UnifiedRuntimeScheduler(_hardware(GIB), _workload(), RuntimeTuning(
        worker_count=4, queue_depth=3, in_flight_frames=4, ram_buffer_mb=1024))
    now = [1000.0]
    sched._clock = lambda: now[0]
    sched._flush_vram_cache = lambda: None

    def run(free, seconds, hz=1.0, ram=24.0):
        """`free`: GiB of free VRAM, or a function of the frames in flight. Returns [(second, in flight)]."""
        out = []
        for i in range(int(seconds * hz)):
            now[0] += 1.0 / hz
            value = free(sched.effective_inflight) if callable(free) else free
            sample = {"vram_total_gb": GIB, "vram_free_gb": value, "ram_total_gb": 32.0}
            if value is None:
                sample = {"ram_total_gb": 32.0}
            if ram is not None:
                sample["ram_available_gb"] = ram
            sched._update_admission(sample)
            out.append((i / hz, sched.effective_inflight))
        return out
    run.sched = sched
    with mock.patch.object(vram_governor, "_say"):
        yield run


def changes(trace):
    levels = [level for _, level in trace]
    return sum(a != b for a, b in zip(levels, levels[1:]))


def test_the_first_reading_under_the_floor_already_steps_down(replay):
    full = replay.sched.budget.in_flight_limit
    assert replay(0.5, 1)[-1][1] == full - 1


def test_pressure_that_stays_only_ever_steps_down(replay):
    levels = [level for _, level in replay(0.5, 120)]
    assert levels == sorted(levels, reverse=True) and levels[-1] == 1


def test_memory_that_follows_the_frames_in_flight_does_not_make_it_flap(replay):
    full = replay.sched.budget.in_flight_limit
    trace = replay(lambda n: 0.5 if n == full else 6.0, 600)
    assert changes(trace) <= 12                 # it was 200: up and down again every 6 seconds
    assert changes([t for t in trace if t[0] >= 300]) <= 3


def test_it_comes_back_after_a_real_recovery(replay):
    replay(0.5, 20)
    trace = replay(6.0, 120)
    assert trace[-1][1] == replay.sched.budget.in_flight_limit
    assert trace[4][1] == 1                     # not on the first good readings


@pytest.mark.parametrize("hz", (1.0, 4.0))
def test_recovery_takes_seconds_not_samples(replay, hz):
    replay(0.5, 20, hz)
    first = next(second for second, level in replay(6.0, 60, hz) if level > 1)
    assert 9.0 <= first <= 12.0


def test_an_unreadable_sensor_never_steps_up(replay):
    replay(0.5, 20)
    assert {level for _, level in replay(6.0, 120, ram=None)} == {1}
    assert {level for _, level in replay(None, 120)} == {1}


def test_a_lost_vram_sensor_also_holds_after_a_shortage_of_ram(replay):
    replay(6.0, 20, ram=1.0)
    assert {level for _, level in replay(None, 60)} == {1}
    assert replay(6.0, 120)[-1][1] == replay.sched.budget.in_flight_limit


def test_one_missed_reading_does_not_restart_the_average(replay):
    sched = replay.sched
    now = [0.0]
    sched._clock = lambda: now[0]
    for gpu in [95.0] * 30 + [None, 5.0]:
        now[0] += 1.0
        sample = {"gpu_utilization_pct": gpu}
        sched._smooth_utilisation(sample)
        assert gpu is not None or sample["gpu_utilization_avg_pct"] is None     # unknown stays unknown
    assert sample["gpu_utilization_avg_pct"] > 70


def test_the_gate_waits_longer_each_time_a_step_up_brings_the_pressure_back():
    gate = PromotionGate(low=0, high=1, dwell_s=10, cooldown_s=0, max_level=1, relapse_s=60, max_dwell_s=60)
    waits, now = [], 0.0
    for _ in range(5):
        since = now
        while gate.observe(now, 2.0) != "promote":
            now += 1.0
        waits.append(now - since)
        now += 1.0
        assert gate.observe(now, -1.0) == "reduce"
        now += 1.0
    assert waits == [10, 20, 40, 60, 60]
    while gate.observe(now, 2.0) != "promote":
        now += 1.0
    gate.observe(now + 61, 2.0)                 # that step held: the next one starts from the short wait again
    gate.observe(now + 62, -1.0)
    since = now = now + 63
    while gate.observe(now, 2.0) != "promote":
        now += 1.0
    assert now - since == 10


def test_the_bottleneck_verdict_is_not_the_last_sample(replay):
    sched = replay.sched
    now = [0.0]
    sched._clock = lambda: now[0]
    for gpu in [95.0] * 30 + [5.0]:
        now[0] += 1.0
        with mock.patch.object(sched, "_resource_snapshot", return_value={
                "gpu_utilization_pct": gpu, "cpu_utilization_pct": 20.0, "vram_total_gb": GIB, "vram_free_gb": 8.0,
                "ram_total_gb": 32.0, "ram_available_gb": 24.0}):
            sched.observe({}, force=True)
    assert sched.classify_bottleneck() == "GPU-bound"


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
