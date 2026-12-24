"""Tracking stage 3: 24 tracked face points, the head they belong to, and the five points the swap is placed by.

The first parts are numpy only; tests marked `gpu` need CUDA and `app/models/tapnextpp_512.ckpt`, and those with a real face use the owner's local photos.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

APP = Path(__file__).resolve().parents[1]
for _p in (str(APP), str(APP / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import facegeom  # noqa: E402
from roop import face_util, head_pose  # noqa: E402
from roop import visibility_alignment as va  # noqa: E402

SCALE, CENTRE = 80.0, np.array([300.0, 240.0])


# ── a head whose true angles are known ────────────────────────────────────────────────────────────────

def own_head(seed=3):
    """The generic head with this person's own differences (at most 0.03 head units per axis)."""
    points = va.GENERIC_HEAD + np.random.default_rng(seed).uniform(-0.03, 0.03, (24, 3))
    eyes = [points[[0, 1]].mean(0), points[[3, 4]].mean(0)]
    return va.FaceHead(points, np.array([*eyes, points[16], points[19], points[20]]), None)


def view(points3d, yaw, pitch, roll):
    """Projection by facegeom's own rotation (y up), not by the code under test."""
    p = (points3d * (1, -1, 1)) @ facegeom.rotation(yaw, pitch, roll).T
    return CENTRE + SCALE * p[:, :2] * (1, -1)


def turning_head(n=30, head=None):
    head = head or own_head()
    angles = np.column_stack([np.linspace(-20, 20, n), np.full(n, 5.0), np.linspace(-10, 10, n)])
    return (np.stack([view(head.points, *a) for a in angles]), np.stack([view(head.kps, *a) for a in angles]),
            angles, head)


def eye_distance(head):
    return SCALE * np.linalg.norm(head.kps[1] - head.kps[0])


# ── task 1: the head and the solver ───────────────────────────────────────────────────────────────────

def test_layout_has_16_upper_and_8_lower_points():
    assert len(va.POINT_106) == len(set(va.POINT_106)) == 24
    assert va.GENERIC_HEAD.shape == (24, 3) and va.STRUCTURAL_WEIGHT.shape == (24,)
    assert len(range(24)[va.UPPER]) == 16 and len(range(24)[va.LOWER]) == 8
    mirror = [3 + i for i in (1, 0, 2)]                       # right eye: inner, outer, pupil
    assert np.allclose(va.GENERIC_HEAD[:3] * (-1, 1, 1), va.GENERIC_HEAD[mirror], atol=0.01)


def test_solver_reads_the_true_angles():
    pts, kps, angles, head = turning_head()
    for i in range(30):
        s = va.solve_visibility_weighted_similarity(pts[i], np.ones(24), head)
        assert np.abs(np.array(s.pose) - angles[i]).max() <= 0.05
        assert np.abs(s.kps - kps[i]).max() <= 0.05


def test_covered_lower_face_keeps_angles_and_mouth():
    pts, kps, angles, head = turning_head()
    vis = np.ones((30, 24))
    vis[:, va.LOWER] = 0.3
    pts[:, va.LOWER] += (35.0, -25.0)                         # what a hand does to them
    prev = None
    for i in range(30):
        prev = s = va.solve_visibility_weighted_similarity(pts[i], vis[i], head, prev)
        assert abs(s.pose[0] - angles[i][0]) <= 1.5 and abs(s.pose[2] - angles[i][2]) <= 1.5
        assert np.abs(s.kps - kps[i]).max() <= 1.0


def test_visible_open_mouth_stays_open():
    pts, kps, _, head = turning_head()
    drop = np.array([0.0, 0.25 * eye_distance(head)])
    pts[10, 19:24] += drop
    s = va.solve_visibility_weighted_similarity(pts[10], np.full(24, 0.95), head)
    assert np.abs(s.kps[3:] - (kps[10, 3:] + drop)).max() <= 1.0
    assert np.abs(s.kps[:3] - kps[10, :3]).max() <= 1.0


def test_mouth_fades_from_tracked_to_head_without_a_switch():
    pts, _, _, head = turning_head()
    pts[10, 19:21] += (0.0, 12.0)
    ys = []
    for v in np.linspace(0.3, 0.95, 40):
        vis = np.ones(24)
        vis[va.LOWER] = v
        ys.append(va.solve_visibility_weighted_similarity(pts[10], vis, head).kps[3, 1])
    steps = np.abs(np.diff(ys))
    assert abs(ys[-1] - ys[0]) > 9 and steps.max() < 1.5


def test_two_points_on_a_hand_are_voted_out():
    pts, kps, angles, head = turning_head()
    pts[20, [0, 12]] += (40.0, 0.0)
    s = va.solve_visibility_weighted_similarity(pts[20], np.full(24, 0.9), head)
    assert abs(s.pose[2] - angles[20][2]) <= 1.5 and abs(s.pose[0] - angles[20][0]) <= 1.5
    assert np.abs(s.kps - kps[20]).max() <= 1.5


def test_too_few_visible_upper_points_gives_none():
    pts, _, _, head = turning_head()
    vis = np.full(24, 0.1)
    vis[:5] = 0.9
    assert va.solve_visibility_weighted_similarity(pts[0], vis, head) is None
    vis[5] = 0.9
    assert va.solve_visibility_weighted_similarity(pts[0], vis, head) is not None


def test_a_point_that_is_not_a_number_is_ignored_and_all_of_them_give_none():
    pts, kps, _, head = turning_head()
    pts[4, 17] = np.nan
    assert np.abs(va.solve_visibility_weighted_similarity(pts[4], np.ones(24), head).kps - kps[4]).max() <= 0.05
    assert va.solve_visibility_weighted_similarity(np.full((24, 2), np.nan), np.ones(24), head) is None


def test_matrix_is_the_renders_own():
    pts, _, _, head = turning_head()
    s = va.solve_visibility_weighted_similarity(pts[3], np.ones(24), head)
    assert np.allclose(s.M, face_util.estimate_norm(s.kps.astype(np.float32), 112))


def test_head_fitted_on_one_clear_frame_gives_that_frame_back():
    truth = own_head()
    for yaw in (0.0, 25.0, 60.0):
        p, k = view(truth.points, yaw, 4, 3), view(truth.kps, yaw, 4, 3)
        head = va.fit_face_head(p[None], k[None], p[None])
        s = va.solve_visibility_weighted_similarity(p, np.ones(24), head)
        assert np.abs(s.kps - k).max() <= 0.05, yaw
        assert np.abs(va.project_head(s.params, head.dense) - p).max() <= 0.05, yaw


def test_head_fitted_on_a_clear_frame_follows_a_covered_turn():
    pts, kps, angles, truth = turning_head()
    head = va.fit_face_head(pts[13:16], kps[13:16])
    vis = np.ones(24)
    vis[va.LOWER] = 0.3
    zero = va.solve_visibility_weighted_similarity(pts[14], np.ones(24), head).pose
    for i in range(30):
        s = va.solve_visibility_weighted_similarity(pts[i], vis, head)
        turned = np.array(s.pose) - zero - (angles[i] - angles[14])
        assert abs(turned[0]) <= 1.5 and abs(turned[2]) <= 1.5
        assert np.abs(s.kps - kps[i]).max() <= 0.05 * eye_distance(truth)


def test_no_usable_frame_gives_no_head():
    assert va.fit_face_head(np.full((2, 24, 2), np.nan), np.full((2, 5, 2), np.nan)) is None
    assert va.fit_face_head(np.zeros((0, 24, 2)), np.zeros((0, 5, 2))) is None


def test_insightface_order_round_trips():
    p = head_pose.normalize_pose_tuple((3.0, -20.0, 7.0), head_pose.INSIGHTFACE_ORDER)
    assert np.allclose(head_pose.insightface_tuple(p), (3.0, -20.0, 7.0))


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
