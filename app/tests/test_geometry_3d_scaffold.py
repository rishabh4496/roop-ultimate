"""geometry_mode 3d_ict_scaffold from the setting to the edge of the swap, with a made-up head: the real one is a file
that is not in the repository."""
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

APP = Path(__file__).resolve().parents[1]
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

from insightface.app.common import Face  # noqa: E402
from roop import tracking_config as tc  # noqa: E402
from roop.geometry_3d import outline, stage  # noqa: E402
from roop.geometry_3d.base import Camera, HeadFit  # noqa: E402
from roop.geometry_3d.ict_model import IctModel  # noqa: E402

SIZE = (640, 480)
HOW = tc.Geometry(0.65, 0.5, 14.0)


def load_tests(loader, tests, pattern):
    from tests.unittest_shim import load_tests_for
    return load_tests_for(globals())


def dome():
    """A face: the front of a 14 x 20 x 18 cm egg with a nose, every vertex about 2 mm from the next."""
    side = np.linspace(-1, 1, 93)
    x, y = (v.ravel() for v in np.meshgrid(side, side))
    r = np.maximum(np.hypot(x, y), 1e-9)
    square = np.maximum(abs(x), abs(y))                    # the square grid pressed into a disc
    x, y = x * square / r, y * square / r
    z = np.sqrt(np.maximum(1 - x * x - y * y, 0))
    v = np.stack([7 * x, 10 * y, 9 * z + 2.5 * np.exp(-((x / .2) ** 2 + ((y + .1) / .25) ** 2))], 1)
    v = np.resize(v, (outline.FACE_VERTICES, 3)) if len(v) < outline.FACE_VERTICES else v
    rng = np.random.default_rng(1)
    marks = rng.permutation(np.flatnonzero(np.hypot(x, y) < .8))[:68].astype(np.int32)
    ids, exps = (np.zeros((n, len(v), 3), np.float16) for n in (100, 53))
    ids[0, :, 0] = v[:, 0] * .05                           # a wider head
    exps[0, :, 1] = np.minimum(v[:, 1] + 4, 0) * .25       # an open jaw
    names = np.array([f"e{i}" for i in range(53)])
    return IctModel(v.astype(np.float32), np.zeros((1, 3), np.int32), np.zeros((1, 2), np.float32),
                    np.zeros((1, 3), np.int32), ids, exps, marks, names, "0" * 64)


HEAD = dome()


@pytest.fixture(autouse=True)
def made_up_head(monkeypatch, tmp_path):
    monkeypatch.setattr(outline, "_shell", outline._Shell(HEAD))
    for name in tc.ENV.values():
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(tc, "HEAD_ASSET", str(tmp_path / "head.npz"))
    return tmp_path


def pose(yaw=0.0, x=0.0, z=65.0, mouth=0.0, error=0.01):
    R = cv2.Rodrigues(np.array([0.0, np.deg2rad(yaw), 0.0]))[0] @ np.diag((1.0, -1.0, -1.0))
    beta = np.zeros(53, np.float32)
    beta[0] = mouth
    return HeadFit(R, np.array([x, 0.5, z]), np.zeros(100, np.float32), beta, Camera.of(*SIZE), error)


def seen(fit, tid=1, look=0):
    p = fit.camera.project(HEAD.landmarks(fit.alpha, fit.beta) @ fit.R.T + fit.t)
    who = np.eye(8, dtype=np.float32)[look]
    return Face(bbox=np.r_[p.min(0), p.max(0)].astype(np.float32), kps=stage.five(p).astype(np.float32), det_score=.9,
                embedding=who, _track_id=tid)


def turned_on(monkeypatch, tmp_path):
    (tmp_path / "head.npz").write_bytes(b"not a head")
    monkeypatch.setenv(tc.ENV["geometry_mode"], tc.SCAFFOLD)


class Pictures:
    shape = SIZE[::-1]

    def frames(self, first, last):
        for f in range(first, last + 1):
            yield f, torch.zeros((3, *self.shape), dtype=torch.uint8)

    def close(self):
        pass


# --- the setting -------------------------------------------------------------------------------------------------

def test_nothing_changes_by_default_and_old_checkpoints_still_fit(monkeypatch, tmp_path):
    (tmp_path / "head.npz").write_bytes(b"there")
    assert tc.geometry() is None
    assert tc.solved_with() == [True, True, True, True, True, 6.0]


def test_a_checkpoint_knows_the_3d_mode_and_the_head_it_was_made_with(monkeypatch, tmp_path):
    plain = tc.solved_with()
    turned_on(monkeypatch, tmp_path)
    solid = tc.solved_with()
    assert solid[:len(plain)] == plain and solid != plain and solid == tc.solved_with()
    (tmp_path / "head.npz").write_bytes(b"another head")
    assert tc.solved_with() != solid


def test_a_missing_head_file_means_the_2d_way_and_a_line_in_the_log(monkeypatch, capsys):
    from roop.procmgr_tracking import TrackingMixin
    plain = tc.solved_with()
    monkeypatch.setenv(tc.ENV["geometry_mode"], tc.SCAFFOLD)
    assert tc.geometry() is None and tc.solved_with() == plain
    pm = type("PM", (TrackingMixin,), {})()
    pm._temporal_faces = {0: [seen(pose())]}
    pm._run_head_stage("clip.mp4", 0, 1)
    said = capsys.readouterr().out
    assert "2d_classic" in said and "head.npz" in said
    assert pm._tracking_report["geometry"] == "missing" and stage.HEAD not in pm._temporal_faces[0][0]


def test_a_damaged_head_file_leaves_every_face_as_it_was(monkeypatch, tmp_path, capsys):
    from roop.procmgr_tracking import TrackingMixin
    turned_on(monkeypatch, tmp_path)
    pm = type("PM", (TrackingMixin,), {})()
    face = seen(pose())
    before = {k: np.copy(v) for k, v in face.items()}
    pm._temporal_faces = {0: [face]}
    pm._run_head_stage("clip.mp4", 0, 1)
    assert "failed" in capsys.readouterr().out and pm._tracking_report["geometry"] == "failed"
    assert face.keys() == before.keys() and all(np.array_equal(face[k], v) for k, v in before.items())
    assert outline._shell is None           # the head of an earlier render went too: the file was made anew since then


# --- between tracking and the swap ---------------------------------------------------------------------------------

def solve(poses, amount=1.0, lost=(), wrong=(), other=()):
    faces = {f: [seen(fit)] for f, fit in poses.items()}

    def measure(_picture, here, at=iter(sorted(poses))):
        f = next(at)
        fit = poses[f]
        p = fit.camera.project(HEAD.landmarks(fit.alpha, fit.beta) @ fit.R.T + fit.t)
        if f in wrong:
            p = np.random.default_rng(f).uniform(0, 400, p.shape)
        if f in other:                                                 # the face of whoever is in front
            p = p + 0.15 * np.ptp(p, 0)
        return [None if f in lost else p for _ in here]
    return faces, stage.run(faces, {1: (0, np.eye(8, dtype=np.float32)[0])}, None, max(poses) + 1, Pictures(), measure,
                            HEAD, amount)


def test_every_frame_of_a_turn_gets_its_pose_also_where_the_points_were_lost_or_wrong():
    poses = {f: pose(yaw=-85 + 5 * f, mouth=.5) for f in range(35)}
    faces, r = solve(poses, lost=(10, 11, 12), wrong=(20,))
    assert r.heads == 35 and r.people == 1
    for f, want in poses.items():
        got = stage.unpack(faces[f][0])
        off = np.rad2deg(np.linalg.norm(cv2.Rodrigues(got.R.T @ want.R)[0]))
        assert off < 6, (f, off)


def test_the_head_of_the_person_in_front_is_nobody_elses():
    faces, result = solve({f: pose(f) for f in range(20)}, other=range(5, 15))
    assert [f for f in range(20) if stage.HEAD not in faces[f][0]] == list(range(5, 15)) and result.missed == 10


def test_a_head_that_misses_its_face_is_not_used():
    """Bridging a gap in which the face went another way, or half of the points under a hand: the error of the fit does
    not notice, but the tracker knows where the face is."""
    poses = {f: pose(x=0.0 if f < 5 else 8.0) for f in range(20)}                # stands still while nobody could measure it
    faces, result = solve({**poses, **{f: pose(x=0.0) for f in range(5, 9)}}, lost=range(5, 9))
    assert result.missed == sum(stage.HEAD not in faces[f][0] for f in range(20)) > 0
    for f in range(20):
        fit = stage.unpack(faces[f][0])
        if fit is not None:
            at = stage.five(fit.camera.project(HEAD.landmarks(fit.alpha, fit.beta) @ fit.R.T + fit.t))
            assert np.linalg.norm(at - faces[f][0]["kps"], axis=1).mean() < .1 * np.ptp(faces[f][0]["bbox"][[1, 3]]), f


def test_a_long_gap_is_not_made_up():
    faces, r = solve({f: pose() for f in range(30)}, lost=range(10, 20))
    assert r.heads == 20 and all((stage.HEAD in faces[f][0]) == (f not in range(10, 20)) for f in faces)


def test_smoothing_goes_from_nothing_to_all_of_it():
    still = {f: pose(yaw=(-1) ** f) for f in range(12)}
    shake = []
    for amount in (0.0, 0.5, 1.0):
        faces, _ = solve(still, amount)
        z = [stage.unpack(faces[f][0]).R[0, 2] for f in range(3, 9)]
        shake.append(np.ptp(z))
    assert shake[0] > 1.4 * shake[1] > 1.4 * 1.4 * shake[2]


def test_the_head_survives_the_project_checkpoint_to_the_bit(monkeypatch, tmp_path):
    from roop import stage_cache
    from roop.stage2_plan import build_stage2_plan
    turned_on(monkeypatch, tmp_path)
    faces, _ = solve({f: pose(yaw=10 * f) for f in range(8)})
    sources = {1: (0, np.eye(8, dtype=np.float32)[0])}
    pm = SimpleNamespace(_temporal_faces=faces, _track_source_map=sources, _shot_boundaries=set(), _temporal_covered=8,
                         _track_assignments={}, _points_mode="off", _sam2_ran=None)
    path, plan = str(tmp_path / "stage2.npz"), build_stage2_plan(faces, sources)[0]
    stage_cache.write_stage2(path, pm, frame_start=0, frame_count=8, ranges_abs=None, plan=plan)
    back = SimpleNamespace()
    restore = dict(new_start=0, new_count=8, current_ranges_abs=None, build_plan=build_stage2_plan)
    stage_cache.restore_stage2(path, back, **restore)
    for f in range(8):
        old, new = faces[f][0][stage.HEAD], back._temporal_faces[f][0][stage.HEAD]
        assert old.dtype == new.dtype == np.float32 and old.tobytes() == new.tobytes()
    monkeypatch.delenv(tc.ENV["geometry_mode"])                    # solved with a head, resumed without: solve again
    with pytest.raises(stage_cache.Unserializable, match="tracking settings"):
        stage_cache.restore_stage2(path, SimpleNamespace(), **restore)


# --- the edge of the swap --------------------------------------------------------------------------------------------

def edge(fit):
    face = Face(_track_id=1)
    face[stage.HEAD] = stage.pack(fit)
    return outline.keep_inside(np.ones(SIZE[::-1], np.float32), (0, 0), face, HOW)


def test_the_edge_follows_the_head_from_one_profile_to_the_other_without_holes_or_jumps():
    last = None
    for yaw in range(-85, 86, 5):
        fit = pose(yaw, mouth=.7)
        m = edge(fit)
        inside = (m > .5).astype(np.uint8)
        assert cv2.connectedComponents(inside)[0] == 2, yaw
        at = fit.camera.project(outline._head().posed(fit))
        assert m[at[:, 1].astype(int), at[:, 0].astype(int)].min() > .5, yaw      # no part of the face is lost
        beside = np.ptp(at[:, 0]) * .3
        assert m[:, :int(at[:, 0].min() - beside)].max() == 0 and m[:, int(at[:, 0].max() + beside):].max() == 0
        if last is not None:
            assert abs(m - last).max(initial=0) <= 1 and abs(inside.sum() / (last > .5).sum() - 1) < .12, yaw
        last = m


def test_a_poor_fit_widens_the_edge():
    assert edge(pose(error=.08)).sum() > 1.05 * edge(pose(error=.01)).sum()


def test_the_edge_lands_on_the_same_pixels_on_a_part_of_the_picture():
    face = Face(_track_id=1)
    face[stage.HEAD] = stage.pack(pose(40))
    whole = outline.keep_inside(np.ones(SIZE[::-1], np.float32), (0, 0), face, HOW)
    part = outline.keep_inside(np.ones((200, 220), np.float32), (210, 130), face, HOW)
    assert np.allclose(part, whole[130:330, 210:430], atol=2 / 255)


def test_a_fault_in_the_outline_keeps_the_2d_edge_and_the_render(monkeypatch):
    from roop.procmgr_masking import MaskingMixin
    monkeypatch.setenv("ROOP_GEOMETRY_MODE", tc.SCAFFOLD)
    monkeypatch.setattr(tc, "HEAD_ASSET", __file__)              # a file is there, but it is no head
    monkeypatch.setattr(outline, "_shell", None)
    matte = np.ones((20, 20), np.float32)
    head = HeadFit(np.diag((1.0, -1.0, -1.0)), np.array((0.0, 0.0, 60.0)), np.zeros(100, np.float32),
                   np.zeros(53, np.float32), Camera.of(20, 20), 0.01)
    monkeypatch.setattr(outline, "HEAD_ASSET", __file__)
    MaskingMixin._keep_inside_head(matte, (0, 0), {stage.HEAD: stage.pack(head)})
    assert (matte == 1).all()


def test_a_face_without_a_head_keeps_its_edge():
    m = np.random.default_rng(0).random((20, 30)).astype(np.float32)
    assert outline.keep_inside(m, (0, 0), Face(_track_id=1), HOW) is m


# --- two people ----------------------------------------------------------------------------------------------------

def heads(*depths):
    out = []
    for i, z in enumerate(depths):
        face = Face(_track_id=i)
        if z:
            face[stage.HEAD] = stage.pack(pose(z=z))
        out.append(face)
    return out


@pytest.mark.parametrize("depths, order, want", [
    ((60, 90), [0, 1], [1, 0]),            # the nearer one is painted last, whatever their boxes said
    ((60, 90), [1, 0], [1, 0]),
    ((60, 65), [0, 1], [0, 1]),            # nearly the same distance: the guessed lens cannot tell
    ((60, None), [0, 1], [0, 1]),
    ((90, 60, 120), [0, 1, 2], [2, 0, 1]),
])
def test_the_nearer_head_is_painted_last(depths, order, want):
    assert outline.nearer_last(heads(*depths), order, HOW) == want


def test_strictness_nothing_leaves_the_order_alone():
    assert outline.nearer_last(heads(60, 90), [0, 1], HOW._replace(occlusion=0.0)) == [0, 1]


def test_the_package_is_not_loaded_in_the_default_mode():
    import subprocess
    code = ("import sys, roop.procmgr_tracking, roop.procmgr_masking; from roop import tracking_config as t; t.geometry(); "
            "assert not [m for m in sys.modules if m.startswith('roop.geometry_3d')]")
    done = subprocess.run([sys.executable, "-c", code], cwd=APP, capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(APP), os.environ.get("PYTHONPATH")]))})
    assert done.returncode == 0, done.stderr[-600:]
