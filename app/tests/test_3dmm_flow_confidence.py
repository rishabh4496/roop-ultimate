"""Synthetic CPU gates for Stage 5B flow confidence."""

import numpy as np

from roop.engine3d.flow_confidence import forward_backward_confidence


def _grid(shape):
    y, x = np.indices(shape, dtype=np.float64)
    return np.stack((x, y), axis=-1)


def _crop_consistent_fields(shape, A_prev, A_cur, shift_full):
    """Build affine forward/backward flow fields for one full-frame shift."""
    prev_crop = _grid(shape)
    cur_crop = _grid(shape)
    prev_full = _map(prev_crop, np.linalg.inv(A_prev))
    cur_full = _map(cur_crop, np.linalg.inv(A_cur))
    forward_endpoint = _map(prev_full + shift_full, A_cur)
    backward_endpoint = _map(cur_full - shift_full, A_prev)
    return forward_endpoint - prev_crop, backward_endpoint - cur_crop


def _map(points, matrix):
    homogeneous = np.concatenate((points, np.ones((*points.shape[:-1], 1))), axis=-1)
    mapped = homogeneous @ matrix.T
    return mapped[..., :2] / mapped[..., 2, None]


def test_constant_translation_has_unit_forward_backward_confidence():
    shape = (15, 17)
    forward = np.zeros((*shape, 2), dtype=np.float64)
    forward[..., 0] = 2.0
    forward[..., 1] = -1.0
    backward = -forward.copy()
    result = forward_backward_confidence(
        forward, backward, np.ones(shape, bool), np.ones(shape, bool), sigma_fb=0.5,
        track_confidence=1.0, photo_confidence=1.0, innovation_confidence=1.0,
    )
    assert np.all(result.valid[2:-2, 3:-3])
    np.testing.assert_allclose(result.fb_error[2:-2, 3:-3], 0.0, atol=1e-12)
    np.testing.assert_allclose(result.confidence[2:-2, 3:-3], 1.0, atol=1e-7)


def test_crop_transforms_compare_full_frame_endpoints():
    shape = (28, 32)
    A_prev = np.array([[1.25, 0.0, -7.0], [0.0, 1.25, -4.0], [0.0, 0.0, 1.0]])
    A_cur = np.array([[0.8, 0.0, 8.0], [0.0, 0.8, 5.0], [0.0, 0.0, 1.0]])
    forward, backward = _crop_consistent_fields(shape, A_prev, A_cur, np.array([1.5, -0.75]))
    result = forward_backward_confidence(
        forward, backward, np.ones(shape, bool), np.ones(shape, bool), sigma_fb=0.1,
        crop_prev=A_prev, crop_cur=A_cur, track_confidence=1.0,
        photo_confidence=1.0, innovation_confidence=1.0,
    )
    supported = result.valid[8:-8, 8:-8]
    assert np.any(supported)
    np.testing.assert_allclose(result.fb_error[8:-8, 8:-8][supported], 0.0, atol=1e-10)


def test_backward_cycle_is_bilinearly_sampled_at_forward_endpoint():
    shape = (8, 9)
    forward = np.zeros((*shape, 2), dtype=np.float64)
    forward[..., 0] = 1.5
    backward = np.zeros_like(forward)
    # Linear spatial variation is reproduced exactly by bilinear sampling.
    backward[..., 0] = -1.5 + 0.1 * _grid(shape)[..., 0]
    result = forward_backward_confidence(
        forward, backward, np.ones(shape, bool), np.ones(shape, bool), sigma_fb=1.0,
        track_confidence=1.0, photo_confidence=1.0, innovation_confidence=1.0,
    )
    assert result.valid[3, 3]
    assert result.fb_error[3, 3] > 0.0
    assert result.fb_confidence[3, 3] < 1.0


def test_occlusion_confidence_is_applied_once_per_endpoint():
    shape = (9, 9)
    flow = np.zeros((*shape, 2), dtype=np.float64)
    occ_prev = np.full(shape, 0.2)
    occ_cur = np.full(shape, 0.3)
    result = forward_backward_confidence(
        flow, flow, np.ones(shape, bool), np.ones(shape, bool), sigma_fb=1.0,
        track_confidence=0.8, photo_confidence=0.7, innovation_confidence=0.6,
        occ_prev=occ_prev, occ_cur=occ_cur,
    )
    expected = 1.0 * 0.8 * 0.7 * 0.6 * 0.8 * 0.7
    np.testing.assert_allclose(result.confidence[4, 4], expected, atol=1e-7)
    np.testing.assert_allclose(result.occlusion_confidence[4, 4], 0.8 * 0.7, atol=1e-7)
    occ_prev[4, 4] = 1.0
    blocked = forward_backward_confidence(
        flow, flow, np.ones(shape, bool), np.ones(shape, bool), sigma_fb=1.0,
        track_confidence=1.0, photo_confidence=1.0, innovation_confidence=1.0, occ_prev=occ_prev,
    )
    assert not blocked.valid[4, 4]
    assert blocked.confidence[4, 4] == 0.0


def test_out_of_bounds_endpoints_and_invalid_current_pixels_are_rejected():
    shape = (6, 7)
    forward = np.zeros((*shape, 2), dtype=np.float64)
    forward[..., 0] = 20.0
    backward = np.zeros_like(forward)
    result = forward_backward_confidence(
        forward, backward, np.ones(shape, bool), np.ones(shape, bool), sigma_fb=1.0,
        track_confidence=1.0,
    )
    assert not result.valid.any()
    assert np.all(result.confidence == 0.0)

    forward.fill(0.0)
    valid_cur = np.ones(shape, bool)
    valid_cur[2, 3] = False
    result = forward_backward_confidence(
        forward, backward, np.ones(shape, bool), valid_cur, sigma_fb=1.0,
        track_confidence=1.0, photo_confidence=1.0, innovation_confidence=1.0,
    )
    assert not result.valid[2, 3]


def test_track_cut_and_invalid_dt_gate_confidence():
    shape = (5, 5)
    flow = np.zeros((*shape, 2), dtype=np.float64)
    masks = np.ones(shape, bool)
    wrong_track = forward_backward_confidence(
        flow, flow, masks, masks, sigma_fb=1.0, track_confidence=0.0,
    )
    assert not wrong_track.valid.any()
    np.testing.assert_allclose(wrong_track.fb_confidence, 1.0)
    assert not wrong_track.confidence.any()
    assert not forward_backward_confidence(flow, flow, masks, masks, sigma_fb=1.5, cut=True).valid.any()
    for dt_s in (0.0, -0.1, np.nan, np.inf):
        invalid_time = forward_backward_confidence(
            flow, flow, masks, masks, sigma_fb=1.0, track_confidence=1.0,
            photo_confidence=1.0, innovation_confidence=1.0, dt_s=dt_s,
        )
        assert not invalid_time.valid.any()
        assert not invalid_time.confidence.any()


def test_nonfinite_flow_and_auxiliary_confidence_do_not_leak():
    shape = (7, 8)
    flow = np.zeros((*shape, 2), dtype=np.float64)
    flow[3, 4, 0] = np.nan
    result = forward_backward_confidence(
        flow, np.zeros_like(flow), np.ones(shape, bool), np.ones(shape, bool), sigma_fb=1.0,
        track_confidence=1.0, photo_confidence=1.0, innovation_confidence=1.0,
    )
    assert not result.valid[3, 4]
    assert result.confidence[3, 4] == 0.0
    assert result.valid[2, 4]

    clean = np.zeros_like(flow)
    photo = np.ones(shape)
    photo[1, 2] = np.nan
    result = forward_backward_confidence(
        clean, clean, np.ones(shape, bool), np.ones(shape, bool), sigma_fb=1.0,
        track_confidence=1.0, photo_confidence=photo, innovation_confidence=1.0,
    )
    assert not result.valid[1, 2]
    assert result.confidence[1, 2] == 0.0
    # The same reciprocal flow without track/photo/innovation evidence is not trusted.
    unsupported = forward_backward_confidence(
        clean, clean, np.ones(shape, bool), np.ones(shape, bool), sigma_fb=1.0,
    )
    assert not unsupported.valid.any()
    assert not unsupported.confidence.any()


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
