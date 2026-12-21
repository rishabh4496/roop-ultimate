import pytest

from roop.quality_event import MAX_REASONS, QualityStatus, build_quality_event
from roop.temporal_generation import TemporalState, decide_temporal_step


def _event(**overrides):
    fields = dict(
        frame_id="f-1", generation=3, pts_num=1001, pts_den=30000, track_id="t-anon",
        selection_intent="A", active_source_ref="sha256:" + "a" * 64,
        evidence_level="L1", visibility_certainty=0.9, ownership_certainty=0.8,
        status=QualityStatus.APPLIED_UNVERIFIED, protected_count=0, diagnostic_id="d-1",
    )
    fields.update(overrides)
    return build_quality_event(**fields)


def test_verified_applied_is_downgraded_without_independent_evidence():
    event = _event(status=QualityStatus.VERIFIED_APPLIED)
    assert event.status is QualityStatus.APPLIED_UNVERIFIED


def test_verified_applied_requires_explicit_independent_evidence():
    event = _event(status=QualityStatus.VERIFIED_APPLIED, independent_evidence=True)
    assert event.status is QualityStatus.VERIFIED_APPLIED


def test_reasons_are_bounded():
    event = _event(status="NO_VISIBLE_FACE", reasons=tuple(f"r{i}" for i in range(MAX_REASONS + 5)))
    assert len(event.reasons) == MAX_REASONS


@pytest.mark.parametrize("override", [
    {"status": "NOT_A_STATUS"},
    {"evidence_level": "L9"},
    {"visibility_certainty": float("nan")},
    {"ownership_certainty": 1.5},
    {"pts_den": 0},
    {"generation": -1},
    {"protected_count": True},
    {"source_transform_sha256": "XYZ"},
    {"track_id": "  "},
])
def test_invalid_event_fields_are_refused(override):
    with pytest.raises(ValueError):
        _event(**override)


def test_temporal_restart_resets_continuity():
    first = decide_temporal_step(
        TemporalState(), pts_num=0, pts_den=1, source_generation=1,
        selection_generation=1, model_generation=1, config_generation=1,
        scene_id="shot-a", track_id="face-a",
    )
    retried = decide_temporal_step(
        first.state, pts_num=1, pts_den=30, source_generation=1,
        selection_generation=1, model_generation=1, config_generation=1,
        scene_id="shot-a", track_id="face-a", restart=True,
    )
    assert retried.reset is True
    assert retried.reset_reasons == ("restart",)


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
