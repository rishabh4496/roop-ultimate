"""Tracking stage 3: 24 tracked face points, the head they belong to, and the five points the swap is placed by.

The first parts are numpy only. Tests marked `gpu` need CUDA and `app/models/tapnextpp_512.ckpt`; those with a real
face use the owner's local photos.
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
from roop import hard_spans as hs  # noqa: E402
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


# ── task 2: which frames are hard ─────────────────────────────────────────────────────────────────────

def face_at(yaw=0.0, pitch=0.0, roll=0.0, shift=(0.0, 0.0), sharp=100.0, score=0.9, lower=None, **marks):
    """A face record as tracking leaves it. `lower` (24-point offsets) misplaces points of the lower face."""
    head = own_head()
    pts = view(head.points, yaw, pitch, roll) + shift
    if lower is not None:
        pts = pts + lower
    kps = view(head.kps, yaw, pitch, roll) + shift
    if lower is not None:
        kps[2] += lower[16]
        kps[3:] += lower[19:21]
    dense = np.zeros((106, 2)) + pts.mean(0)
    dense[list(va.POINT_106)] = pts
    box = np.array([CENTRE[0] - 90, CENTRE[1] - 70, CENTRE[0] + 90, CENTRE[1] + 130]) + np.tile(shift, 2)
    return dict(bbox=box, kps=kps, landmark_2d_106=dense, det_score=score, _sharp=sharp, **marks)


def still(n, **changes):
    """n quiet frames; `changes` = {frame: face_at keywords}."""
    return {f: face_at(**changes.get(str(f), {})) for f in range(n)}


def hard_frames(faces, **kw):
    s = hs.signs(faces, 0, max(faces), **kw)
    return list(np.flatnonzero(s.hard))


def spans_of(faces, **kw):
    s = hs.signs(faces, 0, max(faces), **kw)
    return hs.stretches(s.hard, s.clear, 0)


def test_clean_still_sequence_has_no_stretch():
    assert spans_of(still(200)) == []


def test_blur_and_cover_give_the_expected_padded_stretches():
    odd = {str(f): dict(sharp=40.0) for f in range(50, 55)}
    odd.update({str(f): dict(_interpolated=True) for f in range(70, 74)})
    odd.update({str(f): dict(score=0.5) for f in range(140, 150)})
    got = spans_of(still(200, **odd))
    assert [(s.first, s.last) for s in got] == [(35, 88), (125, 164)]
    assert [(s.hard_first, s.hard_last) for s in got] == [(50, 73), (140, 149)]
    assert got[1].clear == (*range(125, 140), *range(150, 165))


def test_neighbours_share_no_frame():
    got = spans_of(still(200, **{"50": dict(score=0.5), "75": dict(score=0.5)}))
    assert [(s.first, s.last) for s in got] == [(35, 62), (63, 90)]


def test_a_stretch_stops_at_the_shot_edge():
    got = spans_of(still(200, **{"3": dict(score=0.5), "198": dict(score=0.5)}))
    assert [(s.first, s.last) for s in got] == [(0, 18), (183, 199)]


def test_frames_count_from_the_first_frame_of_the_shot():
    faces = {f + 1000: x for f, x in still(100, **{"50": dict(score=0.5)}).items()}
    s = hs.signs(faces, 1000, 1099)
    assert [(x.first, x.last) for x in hs.stretches(s.hard, s.clear, 1000)] == [(1035, 1065)]


def test_each_sign_starts_at_its_limit():
    at = lambda **kw: hard_frames(still(60, **{"30": kw}))  # noqa: E731
    assert at(score=0.66) == [] and at(score=0.64) == [30]
    assert at(sharp=61.0) == [] and at(sharp=59.0) == [30]
    assert at(_coasted=True) == [30]
    turn = lambda deg: hard_frames({f: face_at(yaw=0.0 if f < 30 else deg) for f in range(60)})  # noqa: E731
    assert turn(7.0) == [] and turn(9.0) == [30]
    assert hard_frames(still(60), overlap={30: 0.04}) == [] and hard_frames(still(60), overlap={30: 0.06}) == [30]
    area = {f: 1000.0 for f in range(60)}
    assert hard_frames(still(60), mask_area={**area, 30: 860.0}) == []
    assert hard_frames(still(60), mask_area={**area, 30: 840.0}) == [30]


def test_one_point_that_jumps_is_a_sign_and_a_head_that_moves_is_not():
    moved = {f: face_at(shift=(0.0, 0.0) if f < 30 else (54.0, 0.0)) for f in range(60)}        # 30% of the face width
    assert hard_frames(moved) == []
    faces = still(60)
    faces[30]["kps"][0] += (30.0, 0.0)
    assert 30 in hard_frames(faces)


def lower_offset(points, xy):
    out = np.zeros((24, 2))
    out[list(points)] = xy
    return out


def test_covered_mouth_raises_the_lower_face_sign_and_talking_does_not():
    e = eye_distance(own_head())
    hand = lower_offset(range(16, 24), (0.4 * e, -0.2 * e))
    covered = {f: face_at(lower=hand if 40 <= f < 80 else None) for f in range(120)}
    assert set(range(40, 80)) <= set(hard_frames(covered))
    talking = lower_offset((22, 23), (0.0, 0.25 * e))                                            # lower lip and chin
    talk = {f: face_at(lower=talking * (0.5 - 0.5 * np.cos(f / 3.0))) for f in range(120)}
    assert hard_frames(talk) == []


def test_no_sharpness_recorded_means_no_blur_sign():
    faces = still(60)
    for x in faces.values():
        del x["_sharp"]
    assert hard_frames(faces) == []


def test_full_shot_makes_every_frame_hard_but_keeps_the_clear_ones():
    s = hs.signs(still(60, **{"30": dict(score=0.5)}), 0, 59, full=True)
    assert s.hard.all() and list(np.flatnonzero(~s.clear)) == [30]


def test_frames_without_a_face_are_neither_hard_nor_clear():
    faces = still(60)
    del faces[20], faces[21]
    s = hs.signs(faces, 0, 59)
    assert not s.hard.any() and list(np.flatnonzero(~s.clear)) == [20, 21]


def test_signs_are_nearly_free():
    import time
    faces = still(4000)
    t = time.perf_counter()
    hs.signs(faces, 0, 3999)
    assert (time.perf_counter() - t) / 4000 <= 0.0003          # 0.3 ms a frame, the scan takes about 10


def test_sharpness_falls_with_blur_and_ignores_size():
    import cv2
    gray = np.random.default_rng(1).integers(0, 255, (60, 60), np.uint8)
    gray = cv2.resize(gray, (480, 480), interpolation=cv2.INTER_CUBIC)
    whole = hs.face_sharpness(gray, (0, 0, 480, 480))
    assert hs.face_sharpness(cv2.GaussianBlur(gray, (0, 0), 12), (0, 0, 480, 480)) < 0.3 * whole
    assert hs.face_sharpness(cv2.resize(gray, (960, 960)), (0, 0, 960, 960)) == pytest.approx(whole, rel=0.15)
    assert hs.face_sharpness(gray, (600, 600, 700, 700)) is None and hs.face_sharpness(None, (0, 0, 9, 9)) is None


def test_mode_reads_the_setting_and_an_unknown_one_is_off():
    import os
    before = os.environ.pop("ROOP_POINT_TRACKING", None)
    try:
        assert hs.mode() == "off"
        for value, want in (("adaptive_fast", "adaptive_fast"), ("ULTRA", "ultra"), ("full_shot", "full_shot"),
                            ("nonsense", "off")):
            os.environ["ROOP_POINT_TRACKING"] = value
            assert hs.mode() == want
    finally:
        os.environ.pop("ROOP_POINT_TRACKING", None)
        if before is not None:
            os.environ["ROOP_POINT_TRACKING"] = before


def scan(frames, setting):
    """The real face scan over pictures in memory, with a stand-in detector; returns the scanned face records."""
    import contextlib
    import io
    import os
    from unittest import mock
    import roop.globals
    from insightface.app.common import Face
    from test_stage2_range_tracking import TARGET, _Mgr

    def detect(*_a, **_k):
        kps = np.array([[130, 120], [170, 120], [150, 140], [135, 165], [165, 165]], np.float32)
        return [Face(bbox=np.array([100, 80, 200, 200], np.float32), kps=kps, det_score=0.9,
                     embedding=np.asarray(TARGET, np.float32))]

    was, roop.globals.processing = roop.globals.processing, True
    try:
        with contextlib.redirect_stdout(io.StringIO()), mock.patch("roop.face_util.get_all_faces", detect), \
                mock.patch.dict(os.environ, {"ROOP_POINT_TRACKING": setting}):
            tracks = _Mgr()._precompute_tracks(None, 0, len(frames), len(frames), awebp_frames=frames, step=1,
                                               collect_obs=True)
    finally:
        roop.globals.processing = was
    return {f: x for t in tracks for f, x in t["obs"].items()}


def test_the_scan_records_sharpness_only_when_the_setting_is_on():
    import cv2
    sharp = np.random.default_rng(2).integers(0, 255, (270, 480, 3), np.uint8)
    frames = [sharp if f != 12 else cv2.GaussianBlur(sharp, (0, 0), 6) for f in range(24)]
    seen = scan(frames, "adaptive_fast")
    assert len(seen) == 24 and all(isinstance(x["_sharp"], float) for x in seen.values())
    assert seen[12]["_sharp"] < 0.6 * seen[11]["_sharp"]
    assert not any("_sharp" in x for x in scan(frames, "off").values())


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
