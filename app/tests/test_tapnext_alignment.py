"""Tracking stage 3: 24 tracked face points, the head they belong to, and the five points the swap is placed by.

The first parts are numpy only. Tests marked `gpu` need CUDA and `app/models/tapnextpp_512.ckpt`; those with a real
face use the owner's local photos.
"""
import sys
from functools import lru_cache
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
from roop import point_stage as ps  # noqa: E402
from roop import point_tracker as pt  # noqa: E402
from roop import visibility_alignment as va  # noqa: E402
from roop.shot_feed import ArrayFeed  # noqa: E402

SCALE, CENTRE = 80.0, np.array([300.0, 240.0])


@pytest.fixture(autouse=True)
def _no_file_checked_yet(monkeypatch):
    monkeypatch.setattr(pt, "_checked", [])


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
    import json
    import os
    schema = json.loads((APP / "settings.schema.json").read_text(encoding="utf-8"))
    default = schema["settings"]["tracking_speed_mode"]["default"]
    before = os.environ.pop("ROOP_TRACKING_SPEED_MODE", None)
    try:
        assert hs.mode() == default == "adaptive_fast"         # a config written before the setting existed
        for value, want in (("adaptive_fast", "adaptive_fast"), ("ULTRA", "ultra"), ("full_shot", "full_shot"),
                            ("off", "off"), ("nonsense", "off")):
            os.environ["ROOP_TRACKING_SPEED_MODE"] = value
            assert hs.mode() == want
    finally:
        os.environ.pop("ROOP_TRACKING_SPEED_MODE", None)
        if before is not None:
            os.environ["ROOP_TRACKING_SPEED_MODE"] = before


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
                mock.patch.dict(os.environ, {"ROOP_TRACKING_SPEED_MODE": setting}):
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
    assert all(x["_look"].dtype == np.int16 for x in seen.values())
    assert not any("_sharp" in x or "_look" in x for x in scan(frames, "off").values())


# ── task 3: the point tracker ─────────────────────────────────────────────────────────────────────────

DRIFT = np.array([0.31, 0.17])                                # picture pixels per frame, in the stand-in's world


# ── does the lower face still look like itself? ─────────────────────────────────────────────────────

def looks(n, covered=(), drift=0.0, talk=0.0):
    """n looks of one face: a fixed pattern with a little noise; `covered` frames show something else."""
    rng = np.random.default_rng(3)
    face, hand = rng.uniform(-60, 60, (2, hs.LOOK_CELLS[0] * hs.LOOK_CELLS[1]))
    out = face + rng.normal(0, 1.5, (n, len(face))) + drift * np.arange(n)[:, None] * np.sign(face)
    out[:, :len(face) // 4] += talk * rng.uniform(-1, 1, (n, 1))     # the mouth itself is a quarter of the cells
    for f in covered:
        out[f] = hand + rng.normal(0, 1.5, len(face))
    return out.round().astype(np.int16)


def test_look_that_leaves_and_comes_back_is_a_cover():
    marked = np.flatnonzero(hs.look_change(looks(300, range(100, 190))) > hs.LOOK_LIMIT)
    assert marked.min() >= 97 and marked.max() <= 192
    assert set(range(100, 190)) <= set(marked.tolist())


def test_talking_and_slow_turning_are_no_cover():
    assert (hs.look_change(looks(300, talk=80.0)) <= hs.LOOK_LIMIT).all()
    assert (hs.look_change(looks(300, drift=0.3)) <= hs.LOOK_LIMIT).all()
    assert len(hs.look_change(looks(3))) == 3


def test_look_ignores_light_and_sees_a_block_over_the_mouth():
    import cv2
    rng = np.random.default_rng(1)
    picture = cv2.GaussianBlur(rng.integers(40, 160, (400, 400), np.uint8), (0, 0), 3)
    kps = np.array([[160, 170], [240, 170], [200, 215], [167, 255], [233, 255]], float)
    look = hs.face_look(picture, kps)
    assert look.shape == (hs.LOOK_CELLS[0] * hs.LOOK_CELLS[1],) and look.dtype == np.int16
    assert np.abs(look - hs.face_look(picture + 40, kps)).max() <= 1
    covered = picture.copy()
    covered[225:] = 10
    assert np.median(np.abs(look - hs.face_look(covered, kps))) > hs.LOOK_LIMIT
    assert hs.face_look(None, kps) is None and hs.face_look(picture, kps * np.nan) is None


def test_still_cover_with_a_believable_mouth_is_found():
    """The face finder invents a mouth where it cannot see one, so the points alone look fine."""
    faces = still(200)
    for f, look in enumerate(looks(200, range(80, 130))):
        faces[f]["_look"] = look
    s = hs.signs(faces, 0, 199)
    (one,) = hs.stretches(s.hard, s.clear, 0)
    assert 77 <= one.hard_first <= 80 and 129 <= one.hard_last <= 132


class FakeNet:
    """Stands in for TAPNext++: reads the frame number painted into the crop and moves every point by DRIFT per frame.

    `visibility(frame, forward)` sets what it reports. Positions are (y, x) on a 256 grid, like the network's."""

    def __init__(self, visibility=lambda frame, forward: 0.95, step=DRIFT):
        self.visibility, self.step, self.calls = visibility, step, 0

    def __call__(self, video, query_points=None, state=None):
        import torch
        self.calls += 1
        rgb = ((video[:, 0].float().mean((1, 2)) + 1) * 127.5).round().cpu().numpy()       # (B, 3)
        frame = (rgb[:, 2] + 256 * rgb[:, 1]).astype(int)                                  # painted as b + 256 g
        if state is None:
            state = (query_points[..., [2, 1]].double().cpu().numpy(), frame, [None] * len(frame))
        start, first, way = state
        xy = start + (frame - first)[:, None, None] * self.step
        for lane in range(len(frame)):
            if way[lane] is None and frame[lane] != first[lane]:
                way[lane] = frame[lane] > first[lane]
        p = np.array([self.visibility(int(f), bool(w is None or w)) for f, w in zip(frame, way)])
        logits = torch.tensor(np.log(p / (1 - p)))[:, None, None, None].expand(-1, 1, xy.shape[1], 1)
        return torch.tensor(xy[:, None][..., ::-1].copy()), None, logits, state


def numbered_clip(n, h=240, w=320):
    return [np.full((h, w, 3), (f % 256, f // 256, 0), np.uint8) for f in range(n)]


def tracker_with(net, size=256, window=300):
    t = pt.TapNextFaceTubeTracker(size=size, device="cpu", window=window)
    t._net = net
    return t


def run_track(n, clear, net=None, window=300, side=100, quality=None, first=0, last=None):
    last = n - 1 if last is None else last
    boxes = {f: np.array([110, 70, 110 + side, 70 + side], float) for f in range(first, last + 1)}
    seed = np.random.default_rng(0).uniform(-20, 20, (24, 2)) + (160, 120)
    # one crop pixel is `side * 2.2 / 256` picture pixels, and the stand-in moves in crop pixels
    move = DRIFT * round(side * 2.2) / 256
    seeds = {f: seed + f * move for f in clear}
    stretch = hs.Stretch(first, last, first, last, tuple(clear))
    net = net or FakeNet()
    with ArrayFeed(numbered_clip(n), device="cpu") as feed:
        got = tracker_with(net, window=window).track(feed, stretch, boxes, seeds, quality or {f: 1.0 for f in clear})
    return got, lambda f: seed + f * move, net


def test_crop_and_back_is_within_half_a_pixel():
    import torch
    h, w = 360, 640
    ys, xs = np.mgrid[0:h, 0:w]
    for centre, side, size in (((320.0, 180.0), 300.0, 256), ((20.3, 15.7), 300.0, 256), ((600.0, 340.0), 90.0, 256),
                               ((320.0, 180.0), 700.0, 384)):
        for x, y in ((centre[0] + 11.3, centre[1] + 7.9), (min(centre[0] + 38, w - 14), min(centre[1] + 15, h - 14))):
            dot = 255 * np.exp(-((xs - x) ** 2 + (ys - y) ** 2) / (2 * 4.0 ** 2))
            frame = torch.from_numpy(np.repeat(dot[None], 3, 0).round().astype(np.uint8))
            crop, M = pt.crop_tube(frame, centre, side, size)
            assert crop.shape == (3, size, size) and crop.dtype == torch.uint8
            c = crop[0].double().numpy()
            c[c < 25] = 0
            v, u = np.mgrid[0:size, 0:size]
            seen = np.array([(c * u).sum(), (c * v).sum()]) / c.sum()
            back = (seen - M[:, 2]) / M[0, 0]
            assert np.abs(back - (x, y)).max() <= 0.5, (centre, side, size)


def test_crop_repeats_the_edge_and_swaps_the_channels():
    import torch
    frame = torch.zeros((3, 50, 80), dtype=torch.uint8)
    frame[0], frame[2] = 200, 40                              # blue 200, red 40
    crop, _ = pt.crop_tube(frame, (0.0, 0.0), 60.0, 64)
    assert (crop[0] == 40).all() and (crop[2] == 200).all()


@pytest.mark.parametrize("size", [320, 512])
def test_the_network_sees_the_scale_it_was_trained_on(size):
    """512 pixels are its 256 units. A smaller crop is the middle of that picture, not the whole of it made smaller:
    fed that way it followed only half of a head's movement."""
    class Listening(FakeNet):
        def __call__(self, video, query_points=None, state=None):
            self.asked = query_points if state is None else self.asked
            return super().__call__(video, query_points, state)
    net, stretch = Listening(), hs.Stretch(0, 9, 3, 6, (0, 9))
    boxes, seed = {f: np.array([110.0, 70, 210, 170]) for f in range(10)}, np.tile([[160.0, 120.0]], (24, 1))
    seed[1] += (22, 11)                                       # a tenth and a twentieth of 2.2 face boxes
    with ArrayFeed(numbered_clip(10), device="cpu") as feed:
        got = tracker_with(net, size).track(feed, stretch, boxes, {0: seed, 9: seed}, {0: 1.0, 9: 1.0})
    assert np.allclose(net.asked[0, 0], [0, 128, 128], atol=1.3)            # the crop sits on whole pixels
    assert np.allclose(net.asked[0, 1] - net.asked[0, 0], [0, 12.8, 25.6], atol=0.4)
    assert np.allclose(got.points[0], seed, atol=0.05)


def test_the_middle_of_the_position_table_goes_with_the_middle_of_the_picture():
    import torch

    class Net:
        def _video_pos_emb(self, h, w):
            return torch.arange(h * w).reshape(1, 1, h * w, 1)
    net = Net()
    pt._look_at_the_middle(net, 320)
    table = net._video_pos_emb(40, 40).reshape(40, 40)
    assert table[0, 0] == 12 * 64 + 12 and table[-1, -1] == 51 * 64 + 51


def test_points_come_back_in_picture_pixels():
    got, truth, _ = run_track(60, [5, 50])
    assert got.first == 0 and got.points.shape == (60, 24, 2) and got.visibility.shape == (60, 24)
    assert max(np.abs(got.points[f] - truth(f)).max() for f in range(60)) <= 0.05
    assert np.allclose(got.visibility, 0.95, atol=1e-4) and np.allclose(got.occlusion_ratio, 0)


def anchors_for(quality):
    clear = [*range(0, 20), *range(60, 80)]
    stretch = hs.Stretch(0, 79, 20, 59, tuple(clear))
    boxes = {f: np.array([110.0, 70, 210, 170]) for f in range(80)}
    with ArrayFeed(numbered_clip(80), device="cpu") as feed:
        return tracker_with(FakeNet()).track(feed, stretch, boxes, {f: np.full((24, 2), 150.0) for f in clear},
                                             {**{f: 0.5 for f in clear}, **quality}).anchors


def test_each_direction_starts_on_a_clear_frame_near_the_covered_part():
    assert anchors_for({}) == (15, 64)                             # equally clear: the nearest, it drifts least
    assert anchors_for({12: 0.9, 67: 0.9}) == (12, 67)             # much clearer wins over a little nearer
    assert anchors_for({12: 0.55, 67: 0.55}) == (15, 64)           # a little clearer does not
    assert anchors_for({0: 1.0, 79: 1.0}) == (15, 64)              # too far away
    assert anchors_for({19: 1.0, 60: 1.0}) == (15, 64)             # a cover is noticed a few frames late


def crop_path(boxes, clear, hard):
    return pt._path(boxes, hs.Stretch(0, 59, hard[0], hard[1], tuple(clear)), 2.2)


def test_crop_does_not_follow_the_box_of_a_covered_face():
    """With the mouth covered the face finder's box shrinks and slides up; the network lags behind that false move."""
    boxes = {f: np.array([100.0, 100, 200, 200]) for f in range(60)}
    boxes.update({f: np.array([110.0, 95, 190, 165]) for f in range(15, 45)})
    centres, sides = crop_path(boxes, [*range(15), *range(45, 60)], (15, 44))
    assert np.allclose(centres, 150) and np.allclose(sides, 220)


def test_crop_follows_a_face_that_really_moves_while_it_is_covered():
    boxes = {f: np.array([100.0, 100, 200, 200]) + np.array([1.0, 0, 1, 0]) * 300 * np.sin(np.pi * f / 59)
             for f in range(60)}
    centres, sides = crop_path(boxes, [0, 1, 58, 59], (2, 57))
    face = np.array([(boxes[f][0] + boxes[f][2]) / 2 for f in range(60)])
    assert np.abs(centres[:, 0] - face).max() < 0.45 * 100          # the crop reaches 1.1 face boxes to each side
    assert np.allclose(sides, 220)


def test_each_direction_starts_on_its_own_side_of_the_covered_part():
    """A poor lead-in must not make both directions start behind the cover: then nothing runs forward through it."""
    clear = [*range(10, 14), *range(60, 75)]
    stretch = hs.Stretch(0, 74, 14, 59, tuple(clear))
    quality = {f: 0.3 if f < 14 else 0.9 for f in clear}
    boxes = {f: np.array([110.0, 70, 210, 170]) for f in range(75)}
    seeds = {f: np.full((24, 2), 150.0) for f in clear}
    with ArrayFeed(numbered_clip(75), device="cpu") as feed:
        ahead, back = tracker_with(FakeNet()).track(feed, stretch, boxes, seeds, quality).anchors
    assert ahead < 14 and back > 59


def test_shot_that_starts_covered_uses_only_the_later_side():
    got, truth, _ = run_track(60, list(range(45, 60)))
    assert min(got.anchors) >= 45
    assert max(np.abs(got.points[f] - truth(f)).max() for f in range(60)) <= 0.05


def test_no_clear_frame_returns_none_without_running_the_network():
    got, _, net = run_track(40, [])
    assert got is None and net.calls == 0


def test_directions_are_joined_by_visibility():
    class Drifting(FakeNet):                                  # forward and backward disagree by 8 crop pixels
        def __call__(self, video, query_points=None, state=None):
            xy, a, logits, state = super().__call__(video, query_points, state)
            xy[0] += 8.0
            return xy, a, logits, state
    got, truth, _ = run_track(61, [0, 60], Drifting(lambda f, forward: 0.9 if forward else 0.1))
    apart = 8.0 * 220 / 256                                   # frame 30 is as far from one clear frame as the other
    assert np.allclose(got.points[30] - truth(30), 0.9 * apart, atol=0.02)
    assert np.allclose(got.visibility[30], 0.9, atol=1e-3)


def test_long_stretch_equals_one_pass():
    a, truth, _ = run_track(700, [3, 690])
    b, _, _ = run_track(700, [3, 690], window=1000)
    assert np.allclose(a.points, b.points, atol=1e-6) and np.allclose(a.visibility, b.visibility)
    assert max(np.abs(a.points[f] - truth(f)).max() for f in range(700)) <= 0.05


def test_stretch_in_the_middle_of_a_clip_reads_its_own_frames():
    got, truth, _ = run_track(120, [45, 88], first=40, last=95)
    assert got.first == 40 and len(got.points) == 56
    assert max(np.abs(got.points[i] - truth(40 + i)).max() for i in range(56)) <= 0.05


def test_a_stop_or_a_short_clip_gives_none():
    stretch = hs.Stretch(0, 59, 20, 40, (2, 55))
    boxes = {f: np.array([110.0, 70, 210, 170]) for f in range(60)}
    seeds = {f: np.full((24, 2), 150.0) for f in (2, 55)}
    with ArrayFeed(numbered_clip(60), device="cpu") as feed:
        left = [30]
        feed.keep_going = lambda: left.append(left.pop() - 1) or left[0] > 0
        assert tracker_with(FakeNet()).track(feed, stretch, boxes, seeds, {2: 1.0, 55: 1.0}) is None
    with ArrayFeed(numbered_clip(50), device="cpu") as feed:
        assert tracker_with(FakeNet()).track(feed, stretch, boxes, seeds, {2: 1.0, 55: 1.0}) is None


def test_blocked_weights_give_a_reason_and_no_exception():
    from unittest import mock
    from roop.model_integrity import DownloadError
    with mock.patch("torch.cuda.is_available", lambda: True), \
            mock.patch("roop.tracking_models.weight_path", side_effect=DownloadError("not admitted")):
        assert "not admitted" in pt.unavailable_reason()
    with mock.patch("torch.cuda.is_available", lambda: False):
        assert "GPU" in pt.unavailable_reason()
    with mock.patch("torch.cuda.is_available", lambda: True), \
            mock.patch("roop.tracking_models.weight_path", lambda name: __file__):
        assert pt.unavailable_reason() is None


def test_the_large_file_is_checked_once_per_job(monkeypatch, tmp_path):
    """Its checksum takes 1.6 s, and it was made twice in a row."""
    import torch
    checks, file = [], tmp_path / "weights"
    file.write_bytes(b"approved")
    monkeypatch.setattr(pt.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(pt.importlib.util, "find_spec", lambda _name: object())
    monkeypatch.setattr(pt.tracking_models, "weight_path", lambda name: checks.append(name) or str(file))
    monkeypatch.setattr(pt, "_network", lambda path: loaded.append(path) or torch.nn.Identity())
    monkeypatch.setattr(pt, "_look_at_the_middle", lambda *_a: None)
    loaded = []
    for job in (1, 2):
        assert pt.unavailable_reason() is None
        pt.TapNextFaceTubeTracker(320, device="cpu").load()
        assert len(checks) == job and loaded == [str(file)] * job
    pt.TapNextFaceTubeTracker(320, device="cpu").load()                  # nobody has asked just before
    assert len(checks) == 3
    assert pt.unavailable_reason() is None
    file.write_bytes(b"something else")                                  # replaced after the check
    pt.TapNextFaceTubeTracker(320, device="cpu").load()
    assert len(checks) == 5


def test_the_network_is_read_without_the_training_state(tmp_path, monkeypatch):
    import torch
    tapnext_torch = pytest.importorskip("tapnet.tapnext.tapnext_torch")
    small = lambda **k: whole(image_size=(32, 32), width=24, num_heads=2, lru_width=24, depth=1)
    whole = tapnext_torch.TAPNext
    net = small()
    path = tmp_path / "weights.ckpt"
    torch.save({"state_dict": {f"tapnext.{k}": v for k, v in net.state_dict().items()}, "optimizer_states": [torch.zeros(9)]}, path)
    monkeypatch.setattr(tapnext_torch, "TAPNext", small)
    got = pt._network(str(path))
    assert not got.training and got.state_dict().keys() == net.state_dict().keys()
    assert all(torch.equal(v, net.state_dict()[k]) for k, v in got.state_dict().items())


def test_too_little_video_memory_is_said_and_nothing_is_loaded():
    from unittest import mock
    t = pt.TapNextFaceTubeTracker(size=256, device="cuda")
    with mock.patch("roop.vram_governor.admit_transient", lambda *a, **k: False), \
            mock.patch("roop.tracking_models.weight_path", side_effect=AssertionError("must not be reached")):
        with pytest.raises(MemoryError):
            t.load()


def test_directions_that_lag_cancel_out_between_their_clear_frames():
    """The network follows only part of a motion, so each direction is further off the further it is from its start."""
    clear = [0, 59]
    got, truth, _ = run_track(60, clear, net=FakeNet(step=DRIFT / 2))
    assert got.anchors == (0, 59)
    off = max(np.abs(got.points[f] - truth(f)).max() for f in range(60))
    assert off < 0.05, off


# ── task 5: the step in the pipeline ──────────────────────────────────────────────────────────────────

SOURCES = {1: (0, None)}                          # track 1 is swapped with source 0
N, HARD = 120, range(40, 80)


def truth_at(f):
    return dict(yaw=-15 + 0.25 * f, roll=-6 + 0.1 * f)


def job_faces(n=N, hard=HARD, **kw):
    """A slowly turning head. On `hard` today's lower-face points are wrong by a third of the eye distance."""
    from insightface.app.common import Face
    from roop.temporal_stabilizer import smooth_track
    rng = np.random.default_rng(4)
    wrong = lower_offset(range(16, 24), (0.0, 26.0))
    faces = {}
    for f in range(n):
        pose = truth_at(f)
        x = face_at(lower=wrong + rng.normal(0, 0.05, (24, 2)) if f in hard else None, **pose, _track_id=1,
                    pose=np.array([0.0, pose["yaw"], pose["roll"]], np.float32), reuse_flow_warp=True, **kw)
        for k in ("kps", "landmark_2d_106", "bbox"):
            x[k] = np.asarray(x[k], np.float32)
        x["landmark_3d_68"] = np.column_stack([x["landmark_2d_106"][:68], np.arange(68)]).astype(np.float32)
        faces[f] = Face(**x)
    smooth_track(faces, set(), 30.0, template="arcface", size=128, min_cutoff=1e6)     # as the pre-pass leaves them
    return {f: [x] for f, x in faces.items()}


class TrueTracker:
    """Returns where the points really are; the lower ones as hidden on HARD, those of `blind` frames all hidden."""

    def __init__(self, blind=(), shift=0.0):
        self.blind, self.shift, self.seen = set(blind), shift, []

    def track(self, feed, stretch, boxes, seeds, quality, between_anchors=False):
        self.seen.append(stretch)
        if not seeds:
            return None
        frames = range(stretch.first, stretch.last + 1)
        points = np.array([view(own_head().points, truth_at(f)["yaw"], 0, truth_at(f)["roll"]) for f in frames])
        vis = np.full(points.shape[:2], 0.95)
        for i, f in enumerate(frames):
            if f in HARD:
                vis[i, va.LOWER] = 0.2
                points[i] += self.shift
            if f in self.blind:
                vis[i] = 0.1
        before = [f for f in seeds if f < stretch.hard_first - pt.EDGE] or sorted(seeds)[:1]
        after = [f for f in seeds if f > stretch.hard_last + pt.EDGE] or sorted(seeds)[-1:]
        return pt.PointTrack(stretch.first, points, vis, (vis < 0.5).mean(1), (max(before), min(after)))


def run_step(faces, tracker=None, mode="adaptive_fast", going=lambda: True, cuts=(), sources=SOURCES):
    jobs = ps.find(faces, sources, cuts, max(faces) + 1, mode)
    return ps.run(jobs, None, tracker or TrueTracker(), going)


def true_kps(f):
    return view(own_head().kps, truth_at(f)["yaw"], 0, truth_at(f)["roll"])


def frozen(faces, frames):
    return {f: {k: np.array(v, copy=True) if isinstance(v, np.ndarray) else v for k, v in faces[f][0].items()}
            for f in frames}


def assert_same(faces, was):
    for f, old in was.items():
        assert faces[f][0].keys() == old.keys(), f
        for k, v in old.items():
            assert np.array_equal(faces[f][0][k], v) if isinstance(v, np.ndarray) else faces[f][0][k] == v, (f, k)


def test_easy_frames_are_untouched():
    faces = job_faces()
    was = frozen(faces, [*range(0, 25), *range(95, N)])
    report = run_step(faces)
    assert report.stretches == 1 and report.corrected >= 40
    assert_same(faces, was)


def test_hard_frames_get_new_points_and_the_mark():
    faces = job_faces()
    off = np.abs(faces[60][0].kps - true_kps(60)).max()
    run_step(faces)
    for f in HARD:
        x = faces[f][0]
        assert np.abs(x.kps - true_kps(f)).max() < 1.0 < off / 10
        assert x["_points_tracked"] == 1.0 and x["_stage2_geometry"] is True and not x["reuse_flow_warp"]
        assert x.kps.dtype == np.float32 and x.pose.dtype == np.float32
        assert np.abs(x.pose - (0, truth_at(f)["yaw"], truth_at(f)["roll"])).max() < 1.0
        true = view(own_head().points, truth_at(f)["yaw"], 0, truth_at(f)["roll"])
        assert np.abs(x.landmark_2d_106[list(va.POINT_106)] - true).max() < 1.5
        assert np.array_equal(x.landmark_3d_68[:, 2], np.arange(68))


def test_render_receives_exactly_the_written_points():
    """The render places a face with the matrix the pre-pass smoothed, not with its points: both have to change."""
    from types import SimpleNamespace
    from roop import ProcessMgr as pm
    faces = job_faces()
    before = {f: faces[f][0]["_stabilized_affine"].copy() for f in range(N)}
    run_step(faces)
    for f in (30, 38, 60, 82):
        seen = pm._copy_face_fields(faces[f][0])
        pm.ProcessMgr._apply_stab(SimpleNamespace(), seen)
        assert np.array_equal(seen.kps, faces[f][0].kps)
        want = face_util.estimate_norm(seen.kps, 128)
        got = np.asarray(seen["_stabilized_affine"])
        corners = np.array([[200, 150, 1], [330, 160, 1], [260, 300, 1]], float)
        assert np.abs(corners @ got.T - corners @ np.asarray(want).T).max() < 0.2, f
    assert np.abs(before[60] - faces[60][0]["_stabilized_affine"]).max() > 0.01


def test_change_fades_in_and_out_from_the_clear_frames():
    faces = job_faces()
    old = {f: faces[f][0].kps.copy() for f in range(N)}

    class Shifted(TrueTracker):
        def track(self, *a, **kw):
            t = super().track(*a, **kw)
            t.points[:] += 6.0                     # the tracker sees the whole face 6 px further on every frame
            return t
    run_step(faces, Shifted())
    change = np.array([np.abs(faces[f][0].kps[0] - old[f][0]).max() for f in range(N)])
    full = change[45:75].mean()
    assert full > 4
    assert np.abs(np.diff(change)).max() <= full / 4
    assert change[:25].max() == 0 and change[95:].max() == 0


def test_unsolved_frames_are_carried_then_left_alone():
    faces, short = job_faces(), range(50, 60)
    run_step(faces, TrueTracker(blind=short))
    assert max(np.abs(faces[f][0].kps - true_kps(f)).max() for f in short) < 4
    faces = job_faces()
    old = faces[60][0].kps.copy()
    report = run_step(faces, TrueTracker(blind=range(41, 79)))
    assert np.array_equal(faces[60][0].kps, old) and not faces[60][0].get("_points_tracked")
    assert report.reasons["points hidden"] >= 8


class Slipping(TrueTracker):
    """Half of the points slide over the skin while the head is turned, so no placement of the head fits them."""

    def track(self, *a, **kw):
        t = super().track(*a, **kw)
        for i in range(len(t.points)):
            if t.first + i in HARD:
                t.points[i, ::2] += (26.0, 0.0)
                t.points[i, 1::2] -= (26.0, 0.0)
        return t


@pytest.mark.parametrize("yaw, slips, over, guessed, kept", [
    (72, True, 0.0, False, True), (72, False, 0.0, False, False), (0, True, 0.0, False, False),
    (72, True, 0.4, False, False), (72, True, 0.0, True, False)])
def test_points_that_do_not_fit_the_head_leave_a_profile_where_the_finder_saw_it(
        monkeypatch, yaw, slips, over, guessed, kept):
    monkeypatch.setitem(globals(), "truth_at", lambda f: dict(yaw=yaw + 0.02 * f, roll=0.0))
    faces = job_faces()
    old = {f: faces[f][0].kps.copy() for f in HARD}
    for f in HARD if guessed else ():
        faces[f][0]["_interpolated"] = True
    jobs = [job._replace(overlap={f: over for f in job.seen}) for job in ps.find(faces, SOURCES, (), N, "adaptive_fast")]
    report = ps.run(jobs, None, (Slipping if slips else TrueTracker)())
    assert all(np.array_equal(faces[f][0].kps, old[f]) == kept for f in HARD)
    assert (report.reasons["points do not fit"] >= len(HARD)) == kept


class EyeOffTheHead(TrueTracker):
    """The left eye sits 5 px lower than the head has it, more and more over the turn, and hides for four frames."""

    def track(self, *a, **kw):
        t = super().track(*a, **kw)
        for i in range(len(t.points)):
            f = t.first + i
            t.points[i, :3, 1] += 5.0 * np.clip((f - 40) / 10, 0, 1) * np.clip((80 - f) / 10, 0, 1)
            if 58 <= f < 62:
                t.visibility[i, :3] = 0.1
        return t


def test_an_eye_that_hides_for_a_moment_does_not_tilt_the_face():
    faces = job_faces()
    run_step(faces, EyeOffTheHead())
    roll = [np.degrees(np.arctan2(*(faces[f][0].kps[1] - faces[f][0].kps[0])[::-1])) for f in range(54, 66)]
    assert np.abs(np.diff(roll)).max() < 1.0, np.round(roll, 2)      # it was 5.3; the rest is the fit without the eye


class OnlyTheChin(TrueTracker):
    """Behind somebody else's head: for 32 frames a corner of the mouth, the lower lip and the chin are all there is."""

    def __init__(self, apart=0.0, lost=None):
        super().__init__()
        self.apart, self.lost = apart, lost

    def track(self, *a, **kw):
        t = super().track(*a, **kw)
        for i in range(len(t.points)):
            if 44 <= t.first + i < 76:
                t.visibility[i] = 0.1
                t.visibility[i, [19, 22, 23]] = 0.97
                t.points[i, 23, 0] += self.apart
                if self.lost == t.first + i:
                    t.points[i, 23] = np.nan
        return t


def test_a_face_is_held_by_the_few_points_that_still_show():
    """Three points are too few for the turn of a head, but where it is and how it is tilted they do say."""
    faces = job_faces()
    report = run_step(faces, OnlyTheChin())
    off = [np.abs(faces[f][0].kps - true_kps(f)).max() for f in range(44, 76)]
    assert max(off) < 3.0, np.round(off, 1)                              # the eyes are 80 px apart
    assert report.kept == 0
    faces = job_faces()                                                  # points that contradict each other say nothing
    old = faces[60][0].kps.copy()
    run_step(faces, OnlyTheChin(apart=40.0))
    assert np.array_equal(faces[60][0].kps, old)
    faces = job_faces()
    run_step(faces, OnlyTheChin(lost=60))                                # a point without a place
    assert np.array_equal(faces[60][0].kps, old) and np.abs(faces[59][0].kps - true_kps(59)).max() < 3.0


def test_result_on_the_other_face_is_refused():
    faces = job_faces()
    old = {f: faces[f][0].kps.copy() for f in HARD}
    report = run_step(faces, TrueTracker(shift=400.0))
    assert all(np.array_equal(faces[f][0].kps, old[f]) for f in HARD)
    assert report.reasons["on another face"] == len(HARD)


def test_stop_leaves_every_face_of_that_person_as_it_was():
    faces = job_faces(300, [*range(40, 80), *range(200, 240)])
    was = frozen(faces, range(300))
    tracker = TrueTracker()
    run_step(faces, tracker, going=lambda: len(tracker.seen) < 2)
    assert len(tracker.seen) == 2
    assert_same(faces, was)


def test_no_clear_frame_keeps_todays_points_and_is_counted():
    faces = job_faces(60, score=0.4)
    was = frozen(faces, range(60))
    report = run_step(faces)
    assert_same(faces, was)
    assert report.kept == 60 and report.reasons == {"no clear frame": 60}


def test_only_people_who_are_swapped_are_tracked_and_faces_are_never_added():
    faces = job_faces()
    del faces[60]
    run_step(faces)
    assert 60 not in faces
    tracker = TrueTracker()
    run_step(job_faces(), tracker, sources={1: (None, None), 2: (0, None)})
    assert tracker.seen == []


def beside(faces, apart):
    """The same head once more, `apart(f)` eye distances to the right, not swapped."""
    from insightface.app.common import Face
    for f, seen in list(faces.items()):
        x = Face(**{k: v for k, v in seen[0].items()})
        step = np.array([apart(f) * 64.0, 0.0], np.float32)
        x["kps"], x["landmark_2d_106"] = x["kps"] + step, x["landmark_2d_106"] + step
        x["bbox"], x["_track_id"] = x["bbox"] + np.tile(step, 2), 2
        seen.append(x)
    return faces


def test_heads_side_by_side_are_not_covered_but_a_head_that_moves_in_front_is():
    # Boxes that share a corner, and cheeks that touch through the whole shot, made every frame hard: nothing was fixed.
    for apart in (3.0, 2.0, 1.6):
        assert ps.find(beside(job_faces(hard=()), lambda f: apart), SOURCES, (), N, "adaptive_fast") == [], apart
    jobs = ps.find(beside(job_faces(hard=()), lambda f: 0.3 if f in HARD else 4.0), SOURCES, (), N, "adaptive_fast")
    assert [(s.hard_first, s.hard_last) for s in jobs[0].stretches] == [(40, 79)]
    assert len(jobs[0].stretches[0].clear) == 2 * hs.ADAPTIVE_PAD


def test_a_tracker_that_lands_on_the_partner_of_a_kiss_is_refused():
    near = lambda: beside(job_faces(), lambda f: 1.4)  # noqa: E731      half a face width between the two
    faces = near()
    old = {f: faces[f][0].kps.copy() for f in HARD}
    report = run_step(faces, TrueTracker(shift=np.array([1.4 * 64.0, 0.0])))
    assert report.reasons["on another face"] == len(HARD)
    assert all(np.array_equal(faces[f][0].kps, old[f]) for f in HARD)
    faces = near()
    assert run_step(faces).kept == 0
    assert max(np.abs(faces[f][0].kps - true_kps(f)).max() for f in HARD) < 4


def test_all_dense_points_follow_when_the_finder_was_wrong_about_the_whole_face():
    faces = job_faces()
    for f in HARD:
        for key in ("kps", "landmark_2d_106", "landmark_3d_68"):
            faces[f][0][key][:, :2] += (20.0, 8.0)
    run_step(faces)
    index = list(va.POINT_106)
    for f in range(45, 75):
        want = view(own_head().points, truth_at(f)["yaw"], 0, truth_at(f)["roll"])
        assert np.abs(faces[f][0].landmark_2d_106[index] - want).max() < 3, f
        same = [i for i in index if i < 68]            # the stand-in's 68 are the first of its 106
        assert np.abs(faces[f][0].landmark_3d_68[same, :2] - faces[f][0].landmark_2d_106[same]).max() < 3, f


def test_dense_points_the_finder_had_right_stay_when_only_the_mouth_was_wrong():
    faces = job_faces()
    upper = list(va.POINT_106[:16])
    old = {f: faces[f][0].landmark_2d_106[upper].copy() for f in HARD}
    run_step(faces)
    assert max(np.abs(faces[f][0].landmark_2d_106[upper] - old[f]).max() for f in HARD) < 1.5


def test_upside_down_head_is_carried_and_measured_the_right_way_round(monkeypatch):
    monkeypatch.setitem(globals(), "truth_at", lambda f: dict(yaw=5.0, roll=180.0 + 0.3 * (f - 60)))
    faces, short = job_faces(), range(55, 65)
    run_step(faces, TrueTracker(blind=short))
    assert max(np.abs(faces[f][0].kps - true_kps(f)).max() for f in HARD) < 4
    rolls = np.array([faces[f][0]["pose"][2] - truth_at(f)["roll"] for f in HARD])
    assert np.abs((rolls + 180.0) % 360.0 - 180.0).max() < 5


def test_far_from_every_clear_frame_todays_points_stay(monkeypatch):
    monkeypatch.setitem(globals(), "truth_at", lambda f: dict(yaw=10.0 * np.sin(f / 40), roll=0.0))
    monkeypatch.setitem(globals(), "HARD", range(40, 760))
    faces = job_faces(800, HARD, score=0.9)
    for f in HARD:
        faces[f][0]["det_score"] = 0.4
    old = faces[400][0].kps.copy()
    report = run_step(faces)
    assert faces[100][0].get("_points_tracked") and faces[700][0].get("_points_tracked")
    assert np.array_equal(faces[400][0].kps, old) and report.kept > 300


def every(k, n=240, missed=()):
    """A quiet clip whose faces were looked for on every k-th frame and filled in between."""
    seen = [f for f in range(0, n, k) if f not in missed]
    return still(n, **{str(f): dict(_interpolated=True, score=0.4) for f in range(n) if f not in seen})


def test_frames_skipped_on_purpose_are_no_sign_but_a_missed_face_is():
    for k in (2, 3, 8):
        s = hs.signs(every(k), 0, 239, stride=k)
        assert not s.hard.any() and s.clear.sum() == len(range(0, 240, k)), k
        s = hs.signs(every(k, missed=(120,)), 0, 239, stride=k)
        assert list(np.flatnonzero(s.hard)) == list(range(120 - k + 1, 120 + k)), k
    assert hs.signs(every(2), 0, 239).hard.sum() == 120          # looked for on every frame, these are misses


def test_a_long_stretch_is_split_when_faces_were_looked_for_on_every_second_frame():
    s = hs.signs(every(2, 600), 0, 599, full=True, stride=2)
    pieces = hs.split_long(hs.stretches(s.hard, s.clear, 0, filled=s.filled)[0])
    assert len(pieces) >= 4 and all(p.last - p.first <= 150 and p.last in p.clear for p in pieces[:-1])


def test_long_stretch_starts_again_on_clear_frames_inside_it():
    clear = tuple([*range(0, 15), *range(120, 140), 200, *range(585, 600)])
    pieces = hs.split_long(hs.Stretch(0, 599, 15, 584, clear))
    assert len(pieces) == 2                                     # frame 200 alone may be a cover nobody noticed
    a, b = pieces
    assert a.first == 0 and a.last == b.first and 124 <= a.last <= 135 and b.last == 599
    assert a.hard_first == 15 and a.hard_last == a.last - 1 and b.hard_first == b.first + 1 and b.hard_last == 584
    short = hs.Stretch(0, 100, 15, 85, tuple(range(15)))
    assert hs.split_long(short) == [short]
    whole = hs.split_long(hs.Stretch(0, 999, 0, 999, tuple(range(1000))))
    assert len(whole) >= 6 and all(p.last - p.first <= 150 for p in whole)


class Manager:
    """What `_run_point_stage` reads of the render's manager."""

    def __init__(self, faces):
        from roop.stage2_plan import build_stage2_plan
        self._temporal_faces, self._track_source_map, self._shot_boundaries = faces, SOURCES, set()
        self.stage2_frame_plan = build_stage2_plan(faces, SOURCES)[0]
        self.sealed = []

    def _seal_trajectory(self, *a, **k):
        self.sealed.append(a)

    def _mark_people_in_front(self, *a):
        pass

    def _note_tracking(self, **facts):
        pass

    def run(self, monkeypatch, tracker, setting="adaptive_fast", missing=None, start=0):
        import roop.globals
        from roop import shot_feed, vram_governor
        from roop.procmgr_tracking import TrackingMixin
        self.fed, self.closed = [], []

        class Feed:
            def __init__(feed, path, frame_start=0, frame_count=None, **kw):
                self.fed.append((path, frame_start, frame_count))

            def close(feed):
                self.closed.append("feed")
        tracker.close = lambda: self.closed.append("tracker")
        monkeypatch.setenv("ROOP_TRACKING_SPEED_MODE", setting)
        monkeypatch.setattr(roop.globals, "processing", True)
        monkeypatch.setattr(shot_feed, "VideoFeed", Feed)
        monkeypatch.setattr(pt, "TapNextFaceTubeTracker", lambda size: self.fed.append(size) or tracker)
        monkeypatch.setattr(pt, "unavailable_reason", lambda: missing)
        monkeypatch.setattr(vram_governor, "admit_transient", lambda *a, **k: True)
        TrackingMixin._run_point_stage(self, "clip.mp4", start, len(self._temporal_faces))


def test_the_step_reads_the_trimmed_clip_and_renews_what_depends_on_the_faces(monkeypatch, capsys):
    from roop.stage2_plan import build_stage2_plan
    from roop.stage_cache import serialize_plan
    pm, tracker = Manager(job_faces()), TrueTracker()
    pm.run(monkeypatch, tracker, start=40)
    assert pm.fed == [320, ("clip.mp4", 40, N)]                 # the feed counts from the trim, like the faces
    assert [(s.hard_first, s.hard_last) for s in tracker.seen] == [(40, 79)]
    assert pm._temporal_faces[60][0]["_points_tracked"] and pm._points_mode == "adaptive_fast"
    fresh = build_stage2_plan(pm._temporal_faces, SOURCES)[0]
    assert serialize_plan(pm.stage2_frame_plan, 0) == serialize_plan(fresh, 0) and pm.sealed == [(40, N)]
    assert sorted(pm.closed) == ["feed", "tracker"]
    assert capsys.readouterr().out.count("[Points]") == 1


def test_point_stage_counts_the_frames_it_has_walked_through():
    jobs = ps.find(job_faces(), SOURCES, (), N, "adaptive_fast")
    updates = []
    ps.run(jobs, None, TrueTracker(), on_progress=lambda done, total: updates.append((done, total)))
    whole = ps.length(jobs)
    assert whole > 0 and updates[-1] == (whole, whole)
    assert [d for d, _ in updates] == sorted(d for d, _ in updates)


def test_the_passes_after_tracking_have_their_own_progress(monkeypatch):
    """Both read 100% for as long as they took (21 minutes on a real clip), which looked like a hang."""
    from roop import stage_telemetry as st
    st.reset()
    st.begin_run(N)
    st.enter(st.STAGE_2_ACTIVE_PREPASS, N)
    st.progress(st.STAGE_2_ACTIVE_PREPASS, N, N)
    pm, seen = Manager(job_faces()), []
    pm.progress_gradio = lambda at, **kw: seen.append((st.progress_view()["stages"][st.STAGE_2_ACTIVE_PREPASS], at, kw["desc"]))
    pm.run(monkeypatch, TrueTracker())
    stage, at, name = seen[-1]
    assert (stage["phase"], name) == ("Fix hard faces",) * 2
    assert at == (stage["done"], stage["total"]) and at[0] == at[1] > 0
    st.leave(st.STAGE_2_ACTIVE_PREPASS)
    assert st.progress_view()["stages"][st.STAGE_2_ACTIVE_PREPASS]["phase"] is None
    st.reset()


def test_ultra_uses_the_larger_crop(monkeypatch):
    pm = Manager(job_faces())
    pm.run(monkeypatch, TrueTracker(), "ultra")
    assert pm.fed[0] == 512 and pm._points_mode == "ultra"


def test_nothing_is_loaded_when_off_when_easy_or_without_the_model(monkeypatch, capsys):
    for faces, setting, missing, ran, lines in ((job_faces(), "off", None, "off", 0),
                                                (job_faces(hard=()), "adaptive_fast", None, "easy", 1),
                                                (job_faces(hard=()), "adaptive_fast", "not approved here", "easy", 1),
                                                (job_faces(), "adaptive_fast", "not approved here", "off", 1)):
        pm, was = Manager(faces), frozen(faces, range(N))
        pm.run(monkeypatch, TrueTracker(), setting, missing)
        assert pm.fed == [] and pm.sealed == [] and pm._points_mode == ran
        assert_same(faces, was)
        out = capsys.readouterr().out
        assert out.count("[Points]") == lines and (ran == "easy" or (missing or "") in out)


def test_tracker_error_keeps_todays_points_and_prints_one_points_line(monkeypatch, capsys):
    class Broken(TrueTracker):
        def track(self, *a, **kw):
            raise RuntimeError("no luck")
    pm = Manager(job_faces())
    was = frozen(pm._temporal_faces, range(N))
    pm.run(monkeypatch, Broken())
    assert_same(pm._temporal_faces, was)
    assert pm._points_mode == "failed" and sorted(pm.closed) == ["feed", "tracker"]
    out = capsys.readouterr().out
    assert out.count("[Points]") == 1 and "no luck" in out


def test_a_dead_gpu_is_not_swallowed(monkeypatch):
    from roop import gpu_recovery

    class Dead(TrueTracker):
        def track(self, *a, **kw):
            raise RuntimeError("gone")
    monkeypatch.setattr(gpu_recovery, "is_fatal_cuda_error", lambda e: True)
    pm = Manager(job_faces())
    with pytest.raises(RuntimeError, match="gone"):
        pm.run(monkeypatch, Dead())
    assert sorted(pm.closed) == ["feed", "tracker"]


def test_batch_order_is_track_sam2_points_seal_save():
    s = (APP / "roop" / "procmgr_batch.py").read_text(encoding="utf-8")
    order = [s.index("self._precompute_temporal(source_video"),
             s.index("self._run_sam2_prepass(", s.index("self._precompute_temporal(source_video")),
             s.index("self._solve_tracks("), s.index("_stage_cache.save_stage2(self"),
             s.index("_release_replayed_analysis(frame_count, restored=_stage2_restored)")]
    assert order == sorted(order)
    assert "'failed' not in (self._points_mode, self._sam2_ran)" in s[order[2]:order[3]]


def saved_and_restored(pm, path, mode, start=100, new_start=100, count=N):
    from types import SimpleNamespace
    from roop import stage_cache as sc
    from roop.stage2_plan import build_stage2_plan
    pm._temporal_covered, pm._track_assignments = N, {}
    sc.write_stage2(str(path), pm, frame_start=start, frame_count=N, ranges_abs=None, plan=pm.stage2_frame_plan)
    back = SimpleNamespace()
    sc.restore_stage2(str(path), back, new_start=new_start, new_count=count, current_ranges_abs=None,
                      build_plan=build_stage2_plan, points_mode=mode)
    return back


def test_resume_gives_the_same_points_as_a_fresh_run(monkeypatch, tmp_path):
    pm = Manager(job_faces())
    pm.run(monkeypatch, TrueTracker(), start=100)
    back = saved_and_restored(pm, tmp_path / "a.npz", "adaptive_fast", new_start=130, count=N - 30)
    assert back._points_mode == "adaptive_fast"
    assert_same(back._temporal_faces, {f - 30: v for f, v in frozen(pm._temporal_faces, range(30, N)).items()})


def test_a_clip_without_a_hard_stretch_resumes_with_and_without_the_model(monkeypatch, tmp_path):
    from roop import stage_cache as sc
    pm = Manager(job_faces(hard=()))
    pm.run(monkeypatch, TrueTracker(), missing="not approved here")
    for mode in ("off", "adaptive_fast", "ultra"):
        assert len(saved_and_restored(pm, tmp_path / "a.npz", mode)._temporal_faces) == N
    with pytest.raises(sc.Unserializable, match="point tracking"):
        saved_and_restored(pm, tmp_path / "a.npz", "full_shot")


def test_the_step_says_how_many_frames_were_skipped_on_purpose(monkeypatch):
    from types import SimpleNamespace
    asked = []
    monkeypatch.setattr(ps, "find", lambda *a, **k: asked.append(k["stride"]) or [])
    for step, interval, want in ((None, 1, 1), (None, 3, 3), ("4", 1, 4)):
        pm = Manager(job_faces())
        pm._temporal_tracker = SimpleNamespace(detect_interval=interval)
        monkeypatch.setenv("ROOP_TEMPORAL_STEP", step or "1")
        pm.run(monkeypatch, TrueTracker())
        assert asked.pop() == want


def test_a_missing_tapnet_package_counts_as_not_available(monkeypatch):
    import importlib.util
    find = importlib.util.find_spec
    monkeypatch.setattr(pt.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(pt.tracking_models, "weight_path", lambda *_a: __file__)
    assert pt.unavailable_reason() is None
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None if name == "tapnet" else find(name, *a))
    assert "tapnet" in pt.unavailable_reason()


def test_resume_is_refused_for_an_old_record_or_another_mode(monkeypatch, tmp_path):
    from roop import stage_cache as sc
    pm = Manager(job_faces())
    pm.run(monkeypatch, TrueTracker())
    for other in ("off", "ultra"):
        with pytest.raises(sc.Unserializable, match="point tracking"):
            saved_and_restored(pm, tmp_path / "a.npz", other)
    monkeypatch.setattr(sc, "FORMAT_VERSION", 1)
    from types import SimpleNamespace
    sc.write_stage2(str(tmp_path / "old.npz"), pm, frame_start=0, frame_count=N, ranges_abs=None,
                    plan=pm.stage2_frame_plan)
    monkeypatch.undo()
    with pytest.raises(sc.Unserializable):
        sc.restore_stage2(str(tmp_path / "old.npz"), SimpleNamespace(), new_start=0, new_count=N,
                          current_ranges_abs=None, build_plan=None, points_mode="adaptive_fast")


# ── the real network on a real face turned by known angles ────────────────────────────────────────────

COVERED = range(15, 45)


@lru_cache(maxsize=1)
def turning_photo():
    """A local face photo on its own 3D mesh, turned and tilted over 60 frames, the lower 45% black on COVERED.

    The photo's landmarks give the mesh, so where every point really is comes from the geometry, not from a detector."""
    import cv2
    from scipy.spatial import Delaunay
    photos = sorted((APP / "facesets").glob("*.png"))
    if not photos:
        pytest.skip("no local face photos")
    from angle_bench import init_pipeline
    init_pipeline("cuda", "InSwapper 128", "None", "None")
    import roop.globals
    roop.globals.processing = True
    for path in photos:
        photo = cv2.copyMakeBorder(cv2.imread(str(path)), 120, 120, 120, 120, cv2.BORDER_REPLICATE)
        found = face_util.get_all_faces(photo) or []
        if (len(found) == 1 and found[0].landmark_2d_106 is not None
                and abs(face_util.solve_pose_5pt(found[0].kps)[0]) < 12):
            break
    else:
        pytest.skip("no usable local face photo")
    lm, five = np.asarray(found[0].landmark_2d_106, float), np.asarray(found[0].kps, float)
    truth = va.fit_face_head(lm[list(va.POINT_106)][None], five[None], lm[None])

    # skin beyond the landmarks: a ring around them, further back
    middle, round_ = lm.mean(0), np.linspace(0, 2 * np.pi, 24, endpoint=False)
    reach = 0.95 * np.abs(lm - middle).max()
    ring = middle + 1.35 * reach * np.column_stack([np.cos(round_), np.sin(round_)])
    unit = np.linalg.norm(truth.kps[1] - truth.kps[0]) / np.linalg.norm(five[1] - five[0])
    ring3d = np.column_stack([truth.dense[:, :2].mean(0) + (ring - middle) * unit,
                              np.full(24, truth.dense[:, 2].min() - 0.3)])
    flat, solid = np.vstack([lm, ring]).astype(np.float32), np.vstack([truth.dense, ring3d])
    tris = Delaunay(flat).simplices

    turn = np.clip((np.arange(60) - 10) / 40, 0, 1)
    angles = np.column_stack([-20 + 40 * turn, np.full(60, 3.0), -10 + 20 * turn])
    back = cv2.GaussianBlur(np.random.default_rng(5).integers(0, 255, (480, 640, 3), np.uint8), (0, 0), 6)
    frames, points, kps, boxes = [], [], [], []
    for f, a in enumerate(angles):
        spot = view(solid, *a)
        depth = ((solid * (1, -1, 1)) @ facegeom.rotation(*a).T)[:, 2]
        picture = back.copy()
        for t in tris[np.argsort(depth[tris].mean(1))]:
            M = cv2.getAffineTransform(flat[t], spot[t].astype(np.float32))
            lo, hi = np.floor(spot[t].min(0)).astype(int) - 1, np.ceil(spot[t].max(0)).astype(int) + 2
            M[:, 2] -= lo
            part = cv2.warpAffine(photo, M, tuple(int(v) for v in hi - lo), flags=cv2.INTER_LINEAR)
            mask = np.zeros(part.shape[:2], np.uint8)
            cv2.fillConvexPoly(mask, np.round(spot[t] - lo).astype(np.int32), 1)
            picture[lo[1]:hi[1], lo[0]:hi[0]][mask > 0] = part[mask > 0]
        face = spot[:106]
        box = np.concatenate([face.min(0), face.max(0)])
        if f in COVERED:
            picture[int(box[3] - 0.45 * (box[3] - box[1])):int(box[3]) + 25] = 0
        frames.append(picture)
        boxes.append(box)
        points.append(view(truth.points, *a))
        kps.append(view(truth.kps, *a))
    return frames, np.array(points), np.array(kps), boxes, angles


def follow(size):
    frames, points, kps, boxes, angles = turning_photo()
    clear = [f for f in range(60) if f not in COVERED]
    stretch = hs.Stretch(0, 59, COVERED[0], COVERED[-1], tuple(clear))
    quality = {f: float(np.cos(np.radians(angles[f][0]))) for f in clear}
    with ArrayFeed(frames, device="cuda") as feed, pt.TapNextFaceTubeTracker(size=size, device="cuda") as t:
        track = t.track(feed, stretch, dict(enumerate(boxes)), {f: points[f] for f in clear}, quality)
    head = va.fit_face_head(points[list(track.anchors)], kps[list(track.anchors)])
    zero = va.solve_visibility_weighted_similarity(points[track.anchors[0]], np.ones(24), head).pose
    yaw, roll, mouth = [], [], []
    for f in COVERED:
        s = va.solve_visibility_weighted_similarity(track.points[f], track.visibility[f], head)
        off = np.array(s.pose) - zero - (angles[f] - angles[track.anchors[0]])
        yaw.append(abs(off[0]))
        roll.append(abs(off[2]))
        mouth.append(np.linalg.norm(s.kps[3:] - kps[f, 3:], axis=1).max())
    return np.array(yaw), np.array(roll), np.array(mouth), track


@pytest.mark.gpu
def test_covered_turning_face_stays_within_1_5_degrees():
    yaw, roll, mouth, track = follow(320)
    eyes = np.linalg.norm(turning_photo()[2][30, 1] - turning_photo()[2][30, 0])
    assert np.median(yaw) <= 1.5 and np.median(roll) <= 1.5
    assert mouth.max() <= 0.10 * eyes
    assert track.visibility[20:40, va.LOWER].mean() < track.visibility[20:40, va.UPPER].mean() - 0.3


@pytest.mark.gpu
@pytest.mark.perf
def test_speed_and_memory():
    import time
    import torch
    frames, points, _, boxes, _ = turning_photo()
    clear = [f for f in range(60) if f not in COVERED]
    stretch, seeds = hs.Stretch(0, 59, 15, 44, tuple(clear)), {f: points[f] for f in clear}
    for size in (320, 512):
        with ArrayFeed(frames, device="cuda") as feed, pt.TapNextFaceTubeTracker(size=size, device="cuda") as t:
            torch.cuda.empty_cache()
            before = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            t.track(feed, stretch, dict(enumerate(boxes)), seeds, {})                  # loads and warms up
            start = time.perf_counter()
            t.track(feed, stretch, dict(enumerate(boxes)), seeds, {})
            ms = 1000 * (time.perf_counter() - start) / 60
            peak = (torch.cuda.max_memory_allocated() - before) / 2 ** 20
        print("TAPNext++ %d, both ways: %.1f ms per frame (%.0f FPS), peak %.0f MB" % (size, ms, 1000 / ms, peak))
        if size == 320:
            assert peak <= 1536


def test_adaptive_clear_stays_strict_and_fallback_excludes_raw_spikes_and_invented():
    # Blur, turn, jump, mild lower_face are excluded from strict clear, but allowed as fallback.
    blurred = hs.signs(still(60, **{"30": dict(sharp=20.0), "31": dict(sharp=20.0)}), 0, 59, adaptive=True)
    assert not blurred.hard.any()
    assert not blurred.clear[30] and not blurred.clear[31]
    assert blurred.fallback[30] and blurred.fallback[31]

    turned = hs.signs({f: face_at(yaw=0.0 if f < 30 else 25.0) for f in range(60)}, 0, 59, adaptive=True)
    assert not turned.hard.any() and not turned.clear[30] and turned.fallback[30]

    jumped = still(60)
    jumped[30]["kps"][0] += (30.0, 0.0)
    j = hs.signs(jumped, 0, 59, adaptive=True)
    assert not j.hard.any() and not j.clear[30] and j.fallback[30]

    e = eye_distance(own_head())
    mild_lower = {f: face_at(lower=lower_offset(range(16, 24), (0.0, 0.16 * e)) if f in (30, 31) else None) for f in range(60)}
    ml = hs.signs(mild_lower, 0, 59, adaptive=True)
    assert not ml.hard.any() and not ml.clear[30] and ml.fallback[30]

    # Single-frame spikes of raw adaptive signs or invented frames are excluded from BOTH clear AND fallback.
    for kw, ov in ((dict(_interpolated=True), None), (dict(score=0.5), None), ({}, {30: 0.2})):
        s = hs.signs(still(60, **({"30": kw} if kw else {})), 0, 59, overlap=ov, adaptive=True)
        assert not s.hard.any() and not s.clear[30] and not s.fallback[30], (kw, ov)

    # Mild look (28) is fallback only; strong look spike (55, 1 frame) is neither clear nor fallback.
    for delta, in_fb in ((28, True), (55, False)):
        rng = np.random.default_rng(7)
        base = rng.uniform(-40, 40, hs.LOOK_CELLS[0] * hs.LOOK_CELLS[1])
        seq = np.tile(base, (80, 1))
        seq[35] = base + delta
        faces = still(80)
        for f, lk in enumerate(seq.round().astype(np.int16)):
            faces[f]["_look"] = lk
        s = hs.signs(faces, 0, 79, adaptive=True)
        assert not s.hard[35] and not s.clear[35] and bool(s.fallback[35]) is in_fb

    # Default adaptive=False leaves fallback as None (bit-identical to before).
    assert hs.signs(still(60), 0, 59).fallback is None


def test_point_stage_uses_strict_clear_first_and_fallback_only_when_empty():
    # 1) When strict clear frames exist, fallback frames are NOT passed as clear anchors.
    faces = job_faces(120, HARD)
    seen = {f: faces[f][0] for f in range(120)}
    stretch = hs.Stretch(32, 87, 40, 79, tuple(range(32, 36)), fallback=tuple(range(32, 40)) + tuple(range(80, 88)))
    tracker = TrueTracker()
    ps.run([ps.Job(seen, [stretch], {}, 1, {})], None, tracker)
    assert tracker.seen[0].clear == tuple(range(32, 36))

    # 2) When a stretch has no strict clear frame, fallback frames are used.
    stretch_fb = hs.Stretch(32, 87, 40, 79, (), fallback=tuple(range(32, 40)) + tuple(range(80, 88)))
    tracker_fb = TrueTracker()
    report_fb = ps.run([ps.Job(seen, [stretch_fb], {}, 1, {})], None, tracker_fb)
    assert tracker_fb.seen[0].clear == stretch_fb.fallback
    assert report_fb.corrected > 0

    # 3) A split_long piece lacking strict clear frames falls back to its own fallback frames.
    faces_long = job_faces(320, [*range(20, 120), *range(160, 300)])
    seen_long = {f: faces_long[f][0] for f in range(320)}
    # Strict clear on 0..19 and 120..159 (with 120..159 stripped of 106-pt landmarks), fallback on 300..319.
    for f in range(120, 160):
        seen_long[f]["landmark_2d_106"] = None
    st_long = hs.Stretch(0, 319, 20, 299, tuple([*range(0, 20), *range(120, 160)]), fallback=tuple(range(300, 320)))
    tracker_long = TrueTracker()
    ps.run([ps.Job(seen_long, [st_long], {}, 1, {})], None, tracker_long)
    assert len(tracker_long.seen) == 2
    assert set(range(0, 20)) <= set(tracker_long.seen[0].clear)
    assert set(tracker_long.seen[0].clear).isdisjoint(range(300, 320))
    assert tracker_long.seen[1].clear == tuple(range(300, 320))


def test_points_are_skipped_when_a_split_piece_has_no_dense_clear_frame():
    """A piece whose clear frames lack 106-point landmarks must report 'no clear frame', not read error."""
    faces = job_faces(320, [*range(20, 120), *range(160, 300)])
    # Strip 106-point landmarks from the inner clear bridge (120..159) and trailing pad (300..319):
    # piece 1 keeps clear frames 0..19, while piece 2 has no dense clear frame.
    for f in [*range(120, 160), *range(300, 320)]:
        faces[f][0]["landmark_2d_106"] = None
    stretch = hs.Stretch(0, 319, 20, 299, tuple([*range(0, 20), *range(120, 160), *range(300, 320)]))
    seen = {f: faces[f][0] for f in range(320)}
    tracker = TrueTracker()
    report = ps.run([ps.Job(seen, [stretch], {}, 1, {})], None, tracker)
    assert len(tracker.seen) == 1
    assert report.reasons["no clear frame"] == report.kept > 0


def test_adaptive_signs_skip_turn_jump_mild_blur_and_single_frame_blips():
    at = lambda **kw: list(np.flatnonzero(hs.signs(still(60, **kw), 0, 59, adaptive=True).hard))  # noqa: E731
    # Turn, jump, and blur alone do not fire in adaptive_fast.
    assert list(np.flatnonzero(hs.signs({f: face_at(yaw=0.0 if f < 30 else 25.0) for f in range(60)}, 0, 59, adaptive=True).hard)) == []
    assert at(**{"30": dict(sharp=20.0), "31": dict(sharp=20.0)}) == []
    jumped = still(60)
    for f in (30, 31):
        jumped[f]["kps"][0] += (30.0, 0.0)
    assert list(np.flatnonzero(hs.signs(jumped, 0, 59, adaptive=True).hard)) == []
    # Single-frame spikes are dropped, and a dropped interpolated frame is not marked clear.
    one_inv = hs.signs(still(60, **{"30": dict(_interpolated=True)}), 0, 59, adaptive=True)
    assert not one_inv.hard.any() and not one_inv.clear[30]
    # Real runs (>= 2 frames) of loss / low_conf / overlap / mask drop fire in adaptive_fast.
    assert at(**{"30": dict(_interpolated=True), "31": dict(_interpolated=True)}) == [30, 31]
    assert at(**{"30": dict(score=0.5), "31": dict(score=0.5)}) == [30, 31]
    assert list(np.flatnonzero(hs.signs(still(60), 0, 59, overlap={30: 0.2, 31: 0.2}, adaptive=True).hard)) == [30, 31]
    area = {f: 1000.0 for f in range(60)}
    assert list(np.flatnonzero(hs.signs(still(60), 0, 59, mask_area={**area, 30: 700.0, 31: 700.0}, adaptive=True).hard)) == [30, 31]
    # Mild look change (25) and mild lower-face miss (~0.15) are ignored in adaptive_fast, kept in default (ultra).
    e = eye_distance(own_head())
    mild_lower = {f: face_at(lower=lower_offset(range(16, 24), (0.0, 0.16 * e)) if f in (30, 31) else None) for f in range(60)}
    assert list(np.flatnonzero(hs.signs(mild_lower, 0, 59, adaptive=True).hard)) == []
    assert set((30, 31)) <= set(np.flatnonzero(hs.signs(mild_lower, 0, 59, adaptive=False).hard))
    strong_lower = {f: face_at(lower=lower_offset(range(16, 24), (0.0, 0.35 * e)) if f in (30, 31) else None) for f in range(60)}
    assert set((30, 31)) <= set(np.flatnonzero(hs.signs(strong_lower, 0, 59, adaptive=True).hard))
    # Default adaptive=False still flags mild blur, turn, jump (ultra unchanged).
    assert list(np.flatnonzero(hs.signs(still(60, **{"30": dict(sharp=40.0)}), 0, 59).hard)) == [30]


def test_adaptive_look_limit_filters_mild_changes_and_keeps_hand_covers():
    # A mild 28-level look change is ignored by adaptive_fast; a 55-level hand cover (>= 2 frames) fires.
    for delta, want_adaptive in ((28, False), (55, True)):
        rng = np.random.default_rng(7)
        base = rng.uniform(-40, 40, hs.LOOK_CELLS[0] * hs.LOOK_CELLS[1])
        seq = np.tile(base, (80, 1))
        seq[35:39] = base + delta
        seq = seq.round().astype(np.int16)
        faces = still(80)
        for f, lk in enumerate(seq):
            faces[f]["_look"] = lk
        got_ad = hs.signs(faces, 0, 79, adaptive=True).hard[35:39].any()
        got_full = hs.signs(faces, 0, 79, adaptive=False).hard[35:39].any()
        assert bool(got_full) is True
        assert bool(got_ad) is want_adaptive, delta


def test_find_uses_tighter_join_and_pad_for_adaptive_fast_only():
    faces = job_faces(120, [*range(40, 44), *range(58, 62)])   # 14-frame gap: joined in ultra, split in adaptive_fast
    ad = ps.find(faces, SOURCES, (), 120, "adaptive_fast")[0].stretches
    ul = ps.find(faces, SOURCES, (), 120, "ultra")[0].stretches
    assert len(ad) == 2 and ad[0].first == 40 - hs.ADAPTIVE_PAD
    assert len(ul) == 1 and ul[0].first == 40 - hs.PAD and ul[0].last == 62 + hs.PAD
    fs = ps.find(faces, SOURCES, (), 120, "full_shot")[0].stretches
    assert len(fs) == 1 and (fs[0].first, fs[0].last) == (0, 119)


def test_between_anchors_skips_unused_frames_outside_anchors_and_matches_full_run():
    requested = []

    class RecordingFeed(ArrayFeed):
        def frames(self, first, last):
            requested.append((first, last))
            return super().frames(first, last)

    clear = [*range(0, 15), *range(45, 60)]
    stretch = hs.Stretch(0, 59, 15, 44, tuple(clear))
    boxes = {f: np.array([110.0, 70, 210, 170]) for f in range(60)}
    seed = np.random.default_rng(0).uniform(-20, 20, (24, 2)) + (160, 120)
    move = DRIFT * round(100 * 2.2) / 256
    seeds = {f: seed + f * move for f in clear}
    quality = {f: 1.0 for f in clear}
    clip = numbered_clip(60)
    with ArrayFeed(clip, device="cpu") as feed_full:
        full = tracker_with(FakeNet()).track(feed_full, stretch, boxes, seeds, quality)
    with RecordingFeed(clip, device="cpu") as feed_fast:
        fast = tracker_with(FakeNet()).track(feed_fast, stretch, boxes, seeds, quality, between_anchors=True)
    ahead, back = full.anchors
    assert fast.anchors == full.anchors
    assert requested == [(ahead, back)]
    assert np.allclose(fast.points[ahead:back + 1], full.points[ahead:back + 1], atol=1e-6)
    assert np.allclose(fast.visibility[ahead:back + 1], full.visibility[ahead:back + 1], atol=1e-6)


def test_point_tracker_drops_finished_lane_from_batch_on_real_tapnext_cpu():
    import torch
    tapnext_torch = pytest.importorskip("tapnet.tapnext.tapnext_torch")
    torch.manual_seed(0)
    net = tapnext_torch.TAPNext(image_size=(32, 32), width=24, num_heads=2, lru_width=24, depth=1).eval()
    with torch.no_grad():                                   # several TAPNext layers use torch.empty()
        for p in net.parameters():
            p.normal_(0.0, 0.02)

    batches = []

    class SpyNet:
        def __call__(self, video, query_points=None, state=None):
            batches.append(int(video.shape[0]))
            return net(video, query_points=query_points, state=state)

    # One-sided shot with anchors at frame 2 and frame 5: forward lane runs 2..9 (len 8), backward 5..0 (len 6).
    boxes = {f: np.array([10.0, 10.0, 42.0, 42.0]) for f in range(10)}
    seeds = {f: np.tile([[26.0, 26.0]], (24, 1)) for f in (2, 5)}
    clip = [np.full((64, 64, 3), (f * 20 % 256, f * 13 % 256, 40), np.uint8) for f in range(10)]
    stretch = hs.Stretch(0, 9, 0, 9, (2, 5))

    def make_tracker(m):
        t = pt.TapNextFaceTubeTracker(size=32, device="cpu", window=300)
        t._net = m
        return t

    # Reference: run each lane alone (batch 1).
    with ArrayFeed(clip, device="cpu") as feed:
        ref_t = make_tracker(net)
        centres, sides = pt._path(boxes, stretch, pt.MARGIN * 32 / pt.FULL)
        ref_pts, ref_vis = np.zeros((2, 10, 24, 2)), np.zeros((2, 10, 24))
        lanes = [(list(range(2, 10)), seeds[2]), (list(range(5, -1, -1)), seeds[5])]
        for idx in (0, 1):
            ref_t._run(feed, [lanes[idx]], 0, centres, sides, ref_pts, ref_vis, [idx])

    # Batched with SpyNet: must drop finished lane (batch 2 -> batch 1) and match single-lane output.
    with ArrayFeed(clip, device="cpu") as feed:
        got_pts, got_vis = np.zeros((2, 10, 24, 2)), np.zeros((2, 10, 24))
        make_tracker(SpyNet())._run(feed, lanes, 0, centres, sides, got_pts, got_vis, [0, 1])

    assert batches == [2, 2, 2, 2, 2, 2, 1, 1]
    pts_diff = float(np.abs(got_pts - ref_pts).max())
    vis_diff = float(np.abs(got_vis - ref_vis).max())
    assert np.allclose(got_pts, ref_pts, atol=1e-4), f"pts_diff={pts_diff}, vis_diff={vis_diff}"
    assert np.allclose(got_vis, ref_vis, atol=1e-4), f"pts_diff={pts_diff}, vis_diff={vis_diff}"


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
