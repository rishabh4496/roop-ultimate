"""P3A/P3C L0/L1 contract tests: swap-output paste gate, engine slot routing, adapter ABI.

No optional engine, model or licence is loaded here. Every optional slot must stay refused.
"""

from dataclasses import replace

import numpy as np
import pytest

from app.roop.applied_face import SwapOutputDecision, validate_swap_output
from app.roop.engine3d.capabilities import CapabilityRegistry
from app.roop.engine3d.adapter_host import EngineUnavailable, run_adapter
from app.roop.engine3d.contracts import EngineAdapter, EngineFrame


SHAPE = (4, 4, 3)
RUNTIME = dict(provider="CUDAExecutionProvider", precision="fp32", available_memory=8 << 30,
               input_color_contract="bt709_limited_sdr")
CALL = dict(media_kind="video", permissions=frozenset({"consent"}), visibility_tier="private",
            license_profile="FREE_PUBLIC", **RUNTIME)


def qualified_registry():
    """CanonSwap's slot made available by hand: only a test can do this."""
    registry = CapabilityRegistry()
    registry._slots["CanonSwap"] = replace(
        registry.slots["CanonSwap"], status="available", license_status="FREE_PUBLIC_REVIEWED",
        reason="", visibility_tiers=frozenset({"private"}), required_permissions=frozenset({"consent"}),
        runtimes=frozenset({("CUDAExecutionProvider", "fp32")}),
        color_contracts=frozenset({"bt709_limited_sdr"}), min_memory_bytes=6 << 30)
    return registry


def good_output():
    return np.full(SHAPE, 0.5, dtype=np.float32)


def check(output, **overrides):
    kwargs = dict(expected_shape=SHAPE, output_generation=7, current_generation=7)
    kwargs.update(overrides)
    return validate_swap_output(output, **kwargs)


def test_valid_output_is_allowed_to_paste():
    decision = check(good_output())
    assert decision == SwapOutputDecision(paste=True, reasons=())
    assert decision.output_status == "applied"
    assert decision.fallback_reason is None


@pytest.mark.parametrize("output, reason", [
    (None, "not_array"),
    (np.zeros((4, 4), dtype=np.float32), "shape_mismatch"),
    (np.zeros(SHAPE, dtype=np.uint8), "dtype_not_float"),
    (np.where(np.arange(np.prod(SHAPE)).reshape(SHAPE) == 0, np.nan, 0.5).astype(np.float32), "non_finite"),
    (np.full(SHAPE, np.inf, dtype=np.float32), "non_finite"),
    (np.zeros(SHAPE, dtype=np.float32), "all_zero"),
])
def test_malformed_output_refuses_paste(output, reason):
    decision = check(output)
    assert decision.paste is False
    assert decision.reasons == (reason,)
    assert decision.output_status == "abstain"
    assert decision.fallback_reason == reason


def test_stale_generation_refuses_paste_even_for_valid_output():
    decision = check(good_output(), output_generation=6, current_generation=7)
    assert decision.paste is False
    assert decision.reasons == ("stale_generation",)


def test_shape_and_generation_failures_are_both_reported():
    decision = check(np.full((2, 2), np.nan, dtype=np.float32), output_generation=1)
    assert decision.reasons == ("shape_mismatch", "stale_generation")
    assert decision.fallback_reason == "shape_mismatch,stale_generation"


def test_slots_are_registered_unreviewed_and_unavailable():
    slots = CapabilityRegistry().slots
    assert set(slots) == {"CanonSwap", "3DGS", "DreamID-V"}
    for slot in slots.values():
        assert slot.status == "unavailable"
        assert slot.license_status == "UNREVIEWED"
        assert slot.reason


@pytest.mark.parametrize("name", ["CanonSwap", "3DGS", "DreamID-V"])
def test_free_public_cannot_use_optional_slot(name):
    registry = CapabilityRegistry()
    media = registry.slots[name].media_kind
    ok, reason = registry.supports(name, media_kind=media, permissions=frozenset(),
                                   visibility_tier="private", license_profile="FREE_PUBLIC", **RUNTIME)
    assert ok is False
    assert reason


def test_unknown_slot_and_profile_are_refused():
    registry = CapabilityRegistry()
    ok, _ = registry.supports("NoSuchEngine", media_kind="video", permissions=frozenset(),
                              visibility_tier="private", license_profile="FREE_PUBLIC", **RUNTIME)
    assert ok is False
    ok, _ = registry.supports("CanonSwap", media_kind="video", permissions=frozenset(),
                              visibility_tier="private", license_profile="UNKNOWN", **RUNTIME)
    assert ok is False


@pytest.mark.parametrize("change", [
    {"media_kind": "3d"}, {"visibility_tier": "public"}, {"permissions": frozenset()}, {"license_profile": "OTHER"},
    {"provider": "CPUExecutionProvider"}, {"precision": "fp16"}, {"available_memory": 1 << 30},
    {"input_color_contract": "bt2020_pq"},
])
def test_supports_admits_only_when_every_gate_passes(change):
    registry = qualified_registry()
    assert registry.supports("CanonSwap", **CALL) == (True, "")
    ok, reason = registry.supports("CanonSwap", **{**CALL, **change})
    assert ok is False and reason


def test_an_unmeasured_memory_need_is_never_enough():
    registry = qualified_registry()
    registry._slots["CanonSwap"] = replace(registry.slots["CanonSwap"], min_memory_bytes=None)
    assert registry.supports("CanonSwap", **CALL)[0] is False


class _Fake(EngineAdapter):
    """Inverts the frame. `break_it` replaces one output, to stand in for a broken engine."""

    def __init__(self, break_it=lambda frame, out: out, fail_prepare=False):
        self.break_it, self.fail_prepare, self.calls = break_it, fail_prepare, []

    def prepare(self, config):
        self.calls.append("prepare")
        if self.fail_prepare:
            raise RuntimeError("no weights")

    def render(self, frame):
        self.calls.append(frame.frame_id)
        return self.break_it(frame, replace(frame, image=1.0 - frame.image))

    def close(self):
        self.calls.append("close")


def frames(count=3):
    protected = np.zeros(SHAPE[:2], dtype=bool)
    protected[0] = True
    return [(EngineFrame(f"f{i}", 3003 * i, 90000, np.full(SHAPE, 0.2, dtype=np.float32)), protected)
            for i in range(count)]


def run(adapter, registry=None, **kwargs):
    return run_adapter(adapter, registry or qualified_registry(), "CanonSwap", CALL, {"seed": 1}, frames(), **kwargs)


def test_adapter_abi_is_abstract():
    with pytest.raises(TypeError):
        EngineAdapter()


def test_a_run_keeps_frame_order_time_and_protected_pixels():
    adapter = _Fake()
    results = list(run(adapter))
    assert [(r.frame.frame_id, r.frame.pts_num, r.frame.pts_den, r.status) for r in results] == [
        ("f0", 0, 90000, "applied"), ("f1", 3003, 90000, "applied"), ("f2", 6006, 90000, "applied")]
    for (plate, protected), result in zip(frames(), results):
        assert np.array_equal(result.frame.image[protected], plate.image[protected])
        assert np.allclose(result.frame.image[~protected], 0.8)
    assert adapter.calls == ["prepare", "f0", "f1", "f2", "close"]


def _raise(frame, out):
    raise RuntimeError("engine")


def _overwrite_plate(frame, out):
    """Try every way back to the caller's pixels."""
    for image in (frame.image, frame.image.base):
        if image is not None:
            image.setflags(write=True)
            image[:] = 0.0
    return out


def test_an_engine_cannot_reach_the_plate():
    given = frames()
    results = list(run_adapter(_Fake(_overwrite_plate), qualified_registry(), "CanonSwap", CALL, {}, given))
    for (plate, protected), result in zip(given, results):
        assert np.all(plate.image == np.float32(0.2))
        assert np.array_equal(result.frame.image[protected], plate.image[protected])


def _write_input(frame, out):
    frame.image[:] = 0.0
    return out


@pytest.mark.parametrize("break_it, reason", [
    (lambda f, o: replace(o, frame_id="f9"), "frame_or_pts_mismatch"),
    (lambda f, o: replace(o, pts_num=o.pts_num + 1), "frame_or_pts_mismatch"),
    (lambda f, o: replace(o, pts_den=1), "frame_or_pts_mismatch"),
    (lambda f, o: replace(o, image=np.full(SHAPE, np.nan, dtype=np.float32)), "non_finite"),
    (lambda f, o: replace(o, image=o.image[:2]), "shape_mismatch"),
    (lambda f, o: replace(o, image=(o.image * 255).astype(np.uint8)), "dtype_not_float"),
    (lambda f, o: o.image, "not_a_frame"),
    (lambda f, o: None, "not_a_frame"),
    (_raise, "engine_error:RuntimeError"),
    (_write_input, "engine_error:ValueError"),
])
def test_a_bad_output_gives_the_untouched_plate(break_it, reason):
    adapter = _Fake(break_it)
    results = list(run(adapter))
    assert [(r.status, r.reason) for r in results] == [("abstain", reason)] * 3
    for (plate, _), result in zip(frames(), results):
        assert np.array_equal(result.frame.image, plate.image)
        assert (result.frame.frame_id, result.frame.pts_num) == (plate.frame_id, plate.pts_num)
    assert adapter.calls[-1] == "close"


def test_an_unqualified_or_missing_engine_never_starts():
    adapter = _Fake()
    with pytest.raises(EngineUnavailable, match="licence not reviewed"):
        list(run(adapter, CapabilityRegistry()))
    assert adapter.calls == []
    with pytest.raises(EngineUnavailable, match="no adapter"):
        list(run(None))


def test_cancel_stops_closes_and_can_be_retried():
    adapter = _Fake()
    assert [r.frame.frame_id for r in run(adapter, cancelled=lambda: "f1" in adapter.calls)] == ["f0"]
    assert adapter.calls == ["prepare", "f0", "f1", "close"]
    adapter.calls.clear()
    assert len(list(run(adapter))) == 3


def test_the_engine_is_closed_when_it_fails_to_start_or_the_caller_stops():
    adapter = _Fake(fail_prepare=True)
    with pytest.raises(RuntimeError, match="no weights"):
        list(run(adapter))
    assert adapter.calls == ["prepare", "close"]
    adapter = _Fake()
    results = run(adapter)
    next(results)
    results.close()
    assert adapter.calls == ["prepare", "f0", "close"]


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
