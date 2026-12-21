"""Synthetic CPU tests for Stage 6 temporal filtering and multiband blending."""

from __future__ import annotations

import numpy as np
import pytest

from roop.engine3d.blender_temporal import (
    TemporalBlender,
    _gaussian_pyramid,
    _laplacian_pyramid,
    _reconstruct_laplacian,
    multiband_blend,
    protected_composite,
)
from roop.engine3d.contracts import TrackState
from roop.engine3d.kinematics import so3_exp, so3_log


def _state(frame: int, pts: float, *, track: str = "face", q=None, t=None,
           pivot=None, jaw: float = 0.0, psi=None, gaze=None, light=None,
           jaw_components=None) -> TrackState:
    return TrackState(
        track_id=track,
        frame_id=frame,
        PTS=pts,
        Q=np.eye(3) if q is None else np.asarray(q, dtype=np.float64),
        t=np.zeros(3) if t is None else np.asarray(t, dtype=np.float64),
        pivot_H=np.zeros(3) if pivot is None else np.asarray(pivot, dtype=np.float64),
        beta_tgt=np.zeros(2),
        jaw=jaw,
        psi=np.zeros(2) if psi is None else np.asarray(psi, dtype=np.float64),
        gaze=np.zeros(2) if gaze is None else np.asarray(gaze, dtype=np.float64),
        light=np.zeros(3) if light is None else np.asarray(light, dtype=np.float64),
        covariance=np.eye(1),
        visibility=np.ones(1),
        confidence=1.0,
        status="observed",
        jaw_components=None if jaw_components is None else np.asarray(jaw_components, dtype=np.float64),
    )


def test_one_euro_tracks_observed_multiple_turns_without_averaging_matrices():
    filt = TemporalBlender(rotation_min_cutoff=0.5, rotation_beta=0.2)
    emitted = []
    for frame, angle in enumerate(np.linspace(0.0, 4.0 * np.pi, 49)):
        raw = _state(frame, frame / 24.0, q=so3_exp(np.array([0.0, angle, 0.0])))
        emitted.append(filt.filter([], raw))
    final_lag = np.linalg.norm(so3_log(emitted[0].Q.T @ emitted[-1].Q))
    assert 0.0 < final_lag < np.deg2rad(45.0)
    for item in emitted:
        assert np.allclose(item.Q.T @ item.Q, np.eye(3), atol=2e-12)
        assert np.linalg.det(item.Q) == pytest.approx(1.0, abs=2e-12)
    # The causal result follows the sampled turn rather than staying at the first pose.
    assert np.linalg.norm(emitted[12].Q - np.eye(3)) > 1.5


def test_rotation_speed_uses_raw_to_raw_derivative():
    filt = TemporalBlender(rotation_min_cutoff=0.5, rotation_beta=0.2)
    filt.filter([], _state(0, 0.0))
    filt.filter([], _state(1, 0.1, q=so3_exp([0.0, 0.4, 0.0])))
    previous_speed = filt._tracks["face"].speed
    dt = 0.2
    raw_rate = 0.8 / dt
    # A third raw observation moves 0.8 rad in 0.2 s; the derivative low-pass
    # must use that raw-to-raw velocity, not the filtered pose error.
    out = filt.filter([], _state(2, 0.3, q=so3_exp([0.0, 1.2, 0.0])))
    alpha_d = 2 * np.pi * dt / (1 + 2 * np.pi * dt)
    assert filt._tracks["face"].speed == pytest.approx((1 - alpha_d) * previous_speed + alpha_d * raw_rate)
    assert np.linalg.det(out.Q) == pytest.approx(1.0, abs=2e-12)
    assert filt._tracks["face"].speed > previous_speed


def test_variable_pts_changes_gain_and_invalid_time_reseeds():
    slow = TemporalBlender(rotation_min_cutoff=0.5, rotation_beta=0.0)
    fast = TemporalBlender(rotation_min_cutoff=0.5, rotation_beta=0.0)
    results = []
    for filt, dt in ((slow, 1.0 / 60.0), (fast, 1.0 / 15.0)):
        filt.filter([], _state(0, 0.0))
        result = filt.filter([], _state(1, dt, jaw=1.0))
        assert 0.0 < result.jaw < 1.0
        assert result.PTS == pytest.approx(dt)
        results.append(result.jaw)
    assert results[1] > results[0]
    reset = slow.filter([], _state(2, 0.0, jaw=2.0))
    assert reset.jaw == 2.0


def test_pi_ambiguity_cut_track_change_and_closure_reset_without_lag():
    filt = TemporalBlender()
    filt.filter([], _state(0, 0.0, jaw=0.0))
    near_pi = _state(1, 0.04, q=so3_exp([0.0, np.pi - 1e-5, 0.0]), jaw=1.0)
    assert filt.filter([], near_pi).jaw == 1.0
    cut = _state(2, 0.08, q=so3_exp([0.0, 0.1, 0.0]), jaw=2.0)
    assert filt.filter([], cut, cut=True).jaw == 2.0
    changed = _state(3, 0.12, track="other", jaw=3.0)
    assert filt.filter([], changed).jaw == 3.0
    closure = _state(4, 0.16, track="other", jaw=0.0, psi=[0.0, 0.0])
    filt.filter([], closure)
    closing = _state(5, 0.20, track="other", jaw=0.7, psi=[0.5, -0.2], jaw_components=[0.7, 0.0, 0.0])
    out = filt.filter([], closing, expression_closure=True)
    assert out.jaw == closing.jaw
    assert np.array_equal(out.psi, closing.psi)
    assert np.array_equal(out.jaw_components, closing.jaw_components)


def test_translation_is_filtered_about_the_fixed_head_pivot():
    pivot = np.array([0.3, -0.1, 0.2])
    pivot_camera = np.array([0.0, 0.0, 2.0])
    filt = TemporalBlender(rotation_min_cutoff=0.5, rotation_beta=0.2)
    result = None
    for frame, angle in enumerate(np.linspace(0.0, 1.0, 12)):
        q = so3_exp([0.0, angle, 0.0])
        r_ch = q @ np.diag([1.0, -1.0, -1.0])
        t = pivot_camera - r_ch @ pivot
        result = filt.filter([], _state(frame, frame / 30.0, q=q, t=t, pivot=pivot))
        filtered_pivot = result.Q @ np.diag([1.0, -1.0, -1.0]) @ pivot + result.t
        assert np.allclose(filtered_pivot, pivot_camera, atol=1e-10)
    assert result is not None


def test_laplacian_reconstruction_is_exact_for_odd_shapes():
    rng = np.random.default_rng(8)
    image = rng.normal(size=(13, 17, 3)).astype(np.float64)
    gaussian = _gaussian_pyramid(image, 5)
    laplacian = _laplacian_pyramid(gaussian)
    reconstructed = _reconstruct_laplacian(laplacian)
    assert reconstructed.shape == image.shape
    assert np.max(np.abs(reconstructed - image)) < 1e-12


@pytest.mark.parametrize("shape,levels", [((1, 1), 6), ((2, 3), 6), ((9, 11), 6), ((8, 12), 4)])
def test_multiband_blend_handles_tiny_odd_and_even_rois(shape, levels):
    h, w = shape
    target = np.full((h, w, 3), 0.2, dtype=np.float32)
    source = np.full((h, w, 3), 0.8, dtype=np.float32)
    mask = np.ones((h, w), dtype=np.float32)
    result = multiband_blend(source, target, mask, mask, levels=levels)
    assert result.shape == target.shape
    assert np.isfinite(result).all()
    assert np.allclose(result, source, atol=2e-6)


def test_empty_roi_returns_target_and_protected_support_is_exact():
    source = np.ones((7, 9, 3), dtype=np.float32)
    target = np.full_like(source, 0.25)
    zero = np.zeros((7, 9), dtype=np.float32)
    assert np.array_equal(multiband_blend(source, target, zero, zero), target)
    proposal = np.full_like(source, 0.9)
    support = np.ones((7, 9), dtype=np.float32)
    eligible = np.ones((7, 9), dtype=np.float32)
    support[2, 3] = 0.0
    eligible[4, 5] = 0.0
    eligible[0, 0] = 0.35
    result = protected_composite(proposal, target, support, eligible)
    assert np.array_equal(result[2, 3], target[2, 3])
    assert np.array_equal(result[4, 5], target[4, 5])
    assert np.allclose(result[0, 0], target[0, 0] + 0.35 * (proposal[0, 0] - target[0, 0]))


def test_fractional_occluder_is_applied_once_after_candidate_blend():
    source = np.full((5, 5, 3), 1.0, dtype=np.float32)
    target = np.zeros_like(source)
    masks = np.ones((5, 5), dtype=np.float32)
    candidate = multiband_blend(source, target, masks, masks, levels=3)
    eligible = np.full((5, 5), 0.4, dtype=np.float32)
    result = protected_composite(candidate, target, masks, eligible)
    assert np.allclose(result, 0.4, atol=1e-6)


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
