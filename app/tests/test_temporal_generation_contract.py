from fractions import Fraction

import pytest

from roop.temporal_generation import TemporalState, decide_temporal_step


def test_rational_pts_are_canonical_and_duplicates_are_distinct_from_backward():
    state = TemporalState()
    first = decide_temporal_step(
        state, pts_num=2, pts_den=2, source_generation=1,
        selection_generation=1, model_generation=1, config_generation=1,
        scene_id="shot-a", track_id="face-a",
    )
    duplicate = decide_temporal_step(
        first.state, pts_num=1, pts_den=1, source_generation=1,
        selection_generation=1, model_generation=1, config_generation=1,
        scene_id="shot-a", track_id="face-a",
    )
    backward = decide_temporal_step(
        duplicate.state, pts_num=3, pts_den=4, source_generation=1,
        selection_generation=1, model_generation=1, config_generation=1,
        scene_id="shot-a", track_id="face-a",
    )

    assert first.pts == Fraction(1, 1)
    assert duplicate.pts == Fraction(1, 1)
    assert duplicate.pts_relation == "duplicate"
    assert duplicate.reset is True
    assert duplicate.reset_reasons == ("duplicate_pts",)
    assert backward.pts_relation == "backward"
    assert backward.reset_reasons == ("backward_pts",)


def test_reset_reasons_cover_all_generation_and_continuity_changes():
    initial = decide_temporal_step(
        TemporalState(), pts_num=0, pts_den=1, source_generation=1,
        selection_generation=1, model_generation=1, config_generation=1,
        scene_id="shot-a", track_id="face-a",
    )
    changed = decide_temporal_step(
        initial.state, pts_num=1, pts_den=24, source_generation=2,
        selection_generation=2, model_generation=2, config_generation=2,
        scene_id="shot-b", track_id="face-b", seek=True, discontinuity=True,
    )

    assert changed.reset_reasons == (
        "seek", "discontinuity", "source_generation", "selection_generation",
        "model_generation", "config_generation", "scene_change", "track_change",
    )
    assert changed.reset is True


def test_invalid_denominator_is_rejected():
    with pytest.raises(ValueError):
        decide_temporal_step(
            TemporalState(), pts_num=1, pts_den=0, source_generation=1,
            selection_generation=1, model_generation=1, config_generation=1,
            scene_id="shot-a", track_id="face-a",
        )


def test_predicted_geometry_never_authorizes_output():
    result = decide_temporal_step(
        TemporalState(), pts_num=1, pts_den=30, source_generation=1,
        selection_generation=1, model_generation=1, config_generation=1,
        scene_id="shot-a", track_id="face-a", predicted_geometry=True,
    )

    assert result.output_authorized is False


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
