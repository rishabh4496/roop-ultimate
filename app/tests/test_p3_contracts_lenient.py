"""P3A/P3C L0/L1 contract tests: swap-output paste gate, engine slot routing, adapter ABI.

No optional engine, model or licence is loaded here. Every optional slot must stay refused.
"""

from dataclasses import replace

import numpy as np
import pytest

from app.roop.applied_face import SwapOutputDecision, validate_swap_output
from app.roop.engine3d.capabilities import CapabilityRegistry
from app.roop.engine3d.contracts import EngineAdapter


SHAPE = (4, 4, 3)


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
                                   visibility_tier="private", license_profile="FREE_PUBLIC")
    assert ok is False
    assert reason


def test_unknown_slot_and_profile_are_refused():
    registry = CapabilityRegistry()
    ok, _ = registry.supports("NoSuchEngine", media_kind="video", permissions=frozenset(),
                              visibility_tier="private", license_profile="FREE_PUBLIC")
    assert ok is False
    ok, _ = registry.supports("CanonSwap", media_kind="video", permissions=frozenset(),
                              visibility_tier="private", license_profile="UNKNOWN")
    assert ok is False


def test_supports_admits_only_when_every_gate_passes():
    registry = CapabilityRegistry()
    registry._slots["CanonSwap"] = replace(
        registry.slots["CanonSwap"], status="available", license_status="FREE_PUBLIC_REVIEWED",
        reason="", visibility_tiers=frozenset({"private"}),
        required_permissions=frozenset({"consent"}))
    call = dict(media_kind="video", permissions=frozenset({"consent"}),
                visibility_tier="private", license_profile="FREE_PUBLIC")
    assert registry.supports("CanonSwap", **call) == (True, "")
    assert registry.supports("CanonSwap", **{**call, "media_kind": "3d"})[0] is False
    assert registry.supports("CanonSwap", **{**call, "visibility_tier": "public"})[0] is False
    assert registry.supports("CanonSwap", **{**call, "permissions": frozenset()})[0] is False


class _Stub(EngineAdapter):
    def __init__(self):
        self.closed = False

    def prepare(self, config):
        self.config = dict(config)

    def render(self, frame_id, pts_num, pts_den, frame):
        return frame

    def close(self):
        self.closed = True


def test_adapter_abi_is_abstract_and_runs_prepare_render_close():
    with pytest.raises(TypeError):
        EngineAdapter()
    adapter = _Stub()
    adapter.prepare({"seed": 1})
    frame = good_output()
    assert adapter.render("f1", 3003, 90000, frame) is frame
    adapter.close()
    assert adapter.closed


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
