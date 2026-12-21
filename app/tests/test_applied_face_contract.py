from dataclasses import FrozenInstanceError

import pytest

from app.roop.applied_face import AppliedFace


def evidence(**overrides):
    values = dict(
        frame_id="frame-1",
        pts_num=3003,
        pts_den=90000,
        track_id="track-2",
        requested_source_ref="sha256:" + "b" * 64,
        effective_source_ref="sha256:" + "c" * 64,
        active_model="swapper-a",
        active_model_hash="a" * 64,
        transform={"matrix": ((1.0, 0.0), (0.0, 1.0))},
        support={"fraction": 0.75},
        output_status="applied",
        fallback_reason=None,
        generation=3,
        actual_applied_region={"bounds": (1, 2, 30, 40)},
    )
    values.update(overrides)
    return AppliedFace(**values)


def test_applied_face_preserves_rational_pts_and_is_immutable():
    face = evidence()
    assert (face.pts_num, face.pts_den) == (3003, 90000)
    with pytest.raises(FrozenInstanceError):
        face.frame_id = "changed"
    with pytest.raises(TypeError):
        face.transform["matrix"] = ((1.0, 0.0), (0.0, 1.0))


@pytest.mark.parametrize("overrides", [
    {"frame_id": ""},
    {"track_id": ""},
    {"pts_den": 0},
    {"pts_num": 1.5},
    {"active_model_hash": "not-a-digest"},
    {"requested_source_ref": "source-name"},
    {"effective_source_ref": "private-person"},
    {"output_status": "success"},
    {"output_status": "fallback", "fallback_reason": None},
    {"output_status": "applied", "actual_applied_region": None},
    {"support": {"embedding": [0.1] * 512}},
    {"support": {"fraction": float("nan")}},
])
def test_contract_rejects_invalid_required_fields(overrides):
    with pytest.raises(ValueError):
        evidence(**overrides)


def test_non_applied_result_can_report_failure_without_region():
    face = evidence(output_status="abstain", actual_applied_region=None, fallback_reason="non_finite")
    assert face.output_status == "abstain"
    assert face.actual_applied_region is None


def test_contract_rejects_array_like_identity_payload():
    class Payload:
        shape = (512,)

    with pytest.raises(ValueError, match="bounded region"):
        evidence(support=Payload())


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
