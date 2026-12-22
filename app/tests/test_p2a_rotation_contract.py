"""P2A rotation / pose contract, checked against the V5 playbook's independent oracle.

The oracle functions below are copied from the playbook's ``V5_QUALITY_PY`` block (rotate,
rotate_box) so the implementation is compared with something it does not share code with.
"""

import math
import os
import sys
from unittest.mock import patch

import numpy as np
import pytest

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if APP not in sys.path:
    sys.path.insert(0, APP)

fu = pytest.importorskip("roop.face_util")

TURN_K = {"clockwise": 1, "180": 2, "anticlockwise": 3}     # quarter-turns clockwise


def oracle_rotate(x, y, w, h, k, edge=False):
    wm, hm = (w, h) if edge else (w - 1, h - 1)
    return [(x, y, w, h), (hm - y, x, h, w), (wm - x, hm - y, w, h), (y, wm - x, h, w)][k]


def oracle_rotate_box(box, w, h, k):
    x0, y0, x1, y1 = box
    corners = [oracle_rotate(x, y, w, h, k, True)[:2] for x in (x0, x1) for y in (y0, y1)]
    xs, ys = zip(*corners)
    return min(xs), min(ys), max(xs), max(ys)


class Face(dict):
    __getattr__ = dict.get

    def __setattr__(self, key, value):
        self[key] = value


@pytest.mark.parametrize("w,h", [(7, 3), (8, 1), (101, 151), (640, 480)])
@pytest.mark.parametrize("angle", ["clockwise", "anticlockwise", "180"])
def test_unrotate_inverts_the_oracle_for_boxes_and_points(w, h, angle):
    k = TURN_K[angle]
    plate_box = (0, 0, w, h) if w * h < 100 else (w // 7, h // 5, w // 2 + 3, h // 2 + 2)
    kx, ky = min(plate_box[0] + 1, w - 1), min(plate_box[1] + 1, h - 1)
    tx0, ty0, tx1, ty1 = oracle_rotate_box(plate_box, w, h, k)
    tkx, tky, _, _ = oracle_rotate(kx, ky, w, h, k)
    face = Face(bbox=np.array([tx0, ty0, tx1, ty1], dtype=np.float32),
                kps=np.array([[tkx, tky]], dtype=np.float32))
    fu._unrotate_face_coords(face, w, h, angle)
    np.testing.assert_array_equal(face["bbox"], np.array(plate_box, dtype=np.float32))
    np.testing.assert_array_equal(face["kps"], np.array([[kx, ky]], dtype=np.float32))


def test_unrotate_is_strict_about_unknown_turns_missing_boxes_and_non_finite_points():
    ok = Face(bbox=np.array([1, 1, 3, 3], dtype=np.float32))
    with pytest.raises(ValueError, match="unknown turn"):
        fu._unrotate_face_coords(ok, 10, 10, "sideways")
    with pytest.raises(ValueError, match="no bbox"):
        fu._unrotate_face_coords(Face(), 10, 10, "180")
    bad = Face(bbox=np.array([1, 1, 3, 3], dtype=np.float32), kps=np.array([[np.nan, 1.0]], dtype=np.float32))
    with pytest.raises(ValueError):
        fu._unrotate_face_coords(bad, 10, 10, "180")


def test_landmark_3d_68_keeps_depth_while_xy_is_mapped():
    lm = np.zeros((68, 3), dtype=np.float32)
    lm[:, 0], lm[:, 1], lm[:, 2] = 2.0, 3.0, 7.5
    face = Face(bbox=np.array([1, 1, 4, 4], dtype=np.float32), landmark_3d_68=lm)
    fu._unrotate_face_coords(face, 20, 10, "180")
    assert np.all(face["landmark_3d_68"][:, 2] == 7.5)
    assert np.all(face["landmark_3d_68"][:, 0] == 20 - 1 - 2.0)
    assert np.all(face["landmark_3d_68"][:, 1] == 10 - 1 - 3.0)


def test_roi_redetection_uses_rounded_resize_scales_and_linear_pixel_centres():
    """ROI resize mapping follows its actual dsize and OpenCV's half-pixel kernel."""
    from roop import ProcessMgr as pmmod

    frame = np.zeros((500, 800, 3), dtype=np.uint8)
    last = np.array([300, 200, 420, 280], dtype=np.float32)
    # The padded crop is 240 x 200; scale=4/3 gives dsize=(320, 266), so
    # the actual vertical scale differs from the nominal scalar.
    sx, sy = 320 / 240, 266 / 200
    ramp_x = np.tile(np.arange(240, dtype=np.float32), (200, 1))
    ramp_y = np.tile(np.arange(200, dtype=np.float32)[:, None], (1, 240))
    resized_x = pmmod.cv2.resize(ramp_x, (320, 266), interpolation=pmmod.cv2.INTER_LINEAR)
    resized_y = pmmod.cv2.resize(ramp_y, (320, 266), interpolation=pmmod.cv2.INTER_LINEAR)
    assert resized_x[100, 137] == pytest.approx((137.5 / sx) - 0.5, abs=0.02)
    assert resized_y[105, 137] == pytest.approx((105.5 / sy) - 0.5, abs=0.02)
    local_box = np.array([60.0, 60.0, 180.0, 140.0])
    detector_box = np.array([local_box[0] * sx, local_box[1] * sy,
                             local_box[2] * sx, local_box[3] * sy], dtype=np.float32)
    source_point = np.array([130.25, 90.75], dtype=np.float64)
    detector_point = (source_point + 0.5) * np.array([sx, sy]) - 0.5
    detected = Face(
        bbox=detector_box,
        kps=np.array([detector_point], dtype=np.float32),
    )
    seen_shapes = []

    def detect(crop):
        seen_shapes.append(crop.shape[:2])
        return [detected]

    with patch.object(pmmod, "get_all_faces", detect):
        got = pmmod._detect_face_in_roi(frame, last)

    assert got is detected
    assert seen_shapes == [(266, 320)]
    np.testing.assert_allclose(got.bbox, last, atol=1e-5)
    np.testing.assert_allclose(got.kps[0], source_point + [240, 140], atol=1e-4)


def test_upscaled_rescue_maps_points_by_opencvs_pixel_centres_and_boxes_by_edges():
    """Oracle: resize a coordinate ramp with the real kernel, then ask what a detected point really shows."""
    w, h = 41, 27
    ramp = np.dstack([np.tile(np.arange(w, dtype=np.float32), (h, 1)),
                      np.tile(np.arange(h, dtype=np.float32)[:, None], (1, w))])
    up = fu.cv2.resize(ramp, None, fx=2.0, fy=2.0, interpolation=fu.cv2.INTER_LINEAR)
    assert up.shape[:2] == (2 * h, 2 * w)
    px, py = 31, 18
    lm68 = np.zeros((68, 3), dtype=np.float32)
    lm68[:] = (px, py, 6.0)
    face = Face(bbox=np.array([10, 8, 50, 40], dtype=np.float32),
                kps=np.array([[px, py]], dtype=np.float32), landmark_3d_68=lm68)
    fu._scale_face_coords(face, 0.5)
    np.testing.assert_allclose(face["kps"][0], up[py, px], atol=1e-4)
    np.testing.assert_allclose(face["landmark_3d_68"][0], [*up[py, px], 6.0], atol=1e-4)
    np.testing.assert_array_equal(face["bbox"], [5, 4, 25, 20])


def _project(yaw, pitch, roll):
    """Keypoints of a head at this pose, from the repo's own test geometry (tests/facegeom.py)."""
    from tests.facegeom import project_kps
    return project_kps(yaw, pitch, roll)


@pytest.mark.parametrize("yaw", [-70, -30, 0, 25, 60])
@pytest.mark.parametrize("pitch", [-25, 0, 20])
@pytest.mark.parametrize("roll", [-30, 0, 45])
def test_solve_pose_5pt_recovers_a_synthetic_projection(yaw, pitch, roll):
    got = fu.solve_pose_5pt(_project(yaw, pitch, roll))
    assert got is not None
    assert got == pytest.approx((yaw, pitch, roll), abs=0.5)


def test_solve_pose_5pt_refuses_unusable_input():
    assert fu.solve_pose_5pt(None) is None
    assert fu.solve_pose_5pt(np.zeros((5, 2))) is None                    # all points coincide
    assert fu.solve_pose_5pt(np.full((5, 2), np.nan)) is None
    assert fu.solve_pose_5pt(np.zeros((4, 2))) is None
    assert fu.kps_pose_ratios(np.zeros((5, 2))) == (None, None)


def test_pose_roll_sign_is_counter_clockwise_on_screen():
    """+roll puts the right eye ABOVE the left (smaller image y); face_roll_degrees is the opposite
    sign, so this pins which of the two a caller is holding."""
    kps = _project(0, 0, 20)
    assert kps[1, 1] < kps[0, 1]
    assert fu.solve_pose_5pt(kps)[2] == pytest.approx(20, abs=0.5)


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
