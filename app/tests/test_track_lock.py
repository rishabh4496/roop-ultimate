"""Tracking stage 4 on the face records: smoothed positions, a swap that stays on, and what the render may veto."""
import sys
from pathlib import Path

import numpy as np
import pytest

APP = Path(__file__).resolve().parents[1]
for _p in (str(APP), str(APP / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from roop import track_lock  # noqa: E402
from roop.samurai_sentry import TARGET, TrackedFace, rle_encode  # noqa: E402
from test_rts_hysteresis import apart, five_points, roll_of, shaking_head  # noqa: E402
from roop.trajectory_cache import similarity_matrices, template_points  # noqa: E402

BOUND = {1: (0, None)}


def record(kps, tid=1, sharp=100.0, **more):
    kps = np.asarray(kps, np.float32)
    lm = (kps.mean(0) + 1.4 * (np.tile(kps, (22, 1))[:106] - kps.mean(0))).astype(np.float32)
    box = np.r_[lm.min(0), lm.max(0)].astype(np.float32)
    late = kps - 5.0                                    # what the causal filter made of it
    return {"kps": late, "landmark_2d_106": lm - 5.0, "bbox": box - 5.0, "det_score": 0.9, "_track_id": tid,
            "_sharp": sharp, track_lock.RAW: (kps, lm, box), **more}


def still(n, centre=(300.0, 240.0), **more):
    return {f: [record(k, **more)] for f, k in enumerate(five_points(np.tile(centre, (n, 1)), 0.0))}


def mask_of(frame, share, person=1):
    m = np.zeros((20, 20), bool)
    m.ravel()[:int(200 * share)] = True
    return {person: TrackedFace(frame, person, TARGET, 0, np.zeros(4), 1.0, share == 0, False,
                                rle_encode(m) if share else None)}


def test_positions_come_from_the_raw_measurements_without_lag_also_through_a_gap():
    centre, roll = shaking_head()
    kps = five_points(centre, roll) + np.random.default_rng(1).normal(0, 0.15, (len(centre), 5, 2))
    faces = {f: [record(k)] for f, k in enumerate(kps)}
    for f in range(63, 73):                             # the finder saw nothing; tracking drew something wrong
        faces[f] = [record(kps[62], _interpolated=True)]
    report = track_lock.apply(faces, BOUND, set(), len(faces))
    got = np.array([faces[f][0]["kps"] for f in range(len(faces))])
    assert np.linalg.norm(got.mean(1) - five_points(centre, roll).mean(1), axis=1).max() <= 1.0
    assert apart(roll_of(similarity_matrices(got, template_points(112))), roll).max() <= 1.0
    lm = np.array([faces[f][0]["landmark_2d_106"] for f in range(len(faces))])
    assert np.linalg.norm(lm.mean(1) - got.mean(1), axis=1).max() < 3.0          # the outline moved along
    assert all(faces[f][0]["_stage2_geometry"] and track_lock.RAW not in faces[f][0] for f in faces)
    assert [f for f in faces if faces[f][0].get("_stage2_reset")] == [0]
    assert report.smoothed == len(faces) and got.dtype == np.float32


def test_a_blurred_frame_far_off_does_not_move_the_face():
    faces = still(60)
    faces[30] = [record(five_points([[320.0, 240.0]], 0.0)[0], sharp=5.0)]
    track_lock.apply(faces, BOUND, set(), 60)
    assert np.abs(faces[30][0]["kps"].mean(0) - faces[29][0]["kps"].mean(0)).max() < 1.0
    assert faces[30][0][track_lock.FROZEN] is True and faces[29][0][track_lock.FROZEN] is False


def test_a_face_that_jumps_while_it_is_blurred_is_followed():
    """Blurred points are off by a part of the eye distance, not by more than all of it: that is a real move."""
    faces = still(60)
    for f in range(30, 40):
        faces[f] = [record(five_points([[362.0, 240.0]], 0.0)[0], sharp=3.0)]
    raw = {f: faces[f][0][track_lock.RAW][0] for f in faces}
    track_lock.apply(faces, BOUND, set(), 60)
    assert max(np.abs(faces[f][0]["kps"] - raw[f]).max() for f in faces) < 1.0


def test_points_from_the_point_tracker_are_the_measurement_on_their_frames():
    faces = still(60)
    placed = five_points([[306.0, 240.0]], 0.0)[0].astype(np.float32)
    for f in range(20, 40):
        faces[f][0].update(kps=placed.copy(), _points_tracked=True, _sharp=5.0)
    track_lock.apply(faces, BOUND, set(), 60, points={1: {f: (1.0, 0.6) for f in range(20, 40)}})
    assert np.abs(faces[30][0]["kps"] - placed).max() < 0.5
    assert np.abs(faces[5][0]["kps"].mean(0) - faces[30][0]["kps"].mean(0) + [6.0, 0.0]).max() < 0.5


@pytest.mark.parametrize("stalls", [(), (40,)])
def test_nothing_is_smoothed_across_a_cut_a_teleport_or_a_stall(stalls):
    faces = still(40)
    faces.update({f: v for f, v in still(80, (700.0, 500.0)).items() if f >= 40})
    slow = still(80, (320.0, 240.0))
    faces.update({f: v for f, v in slow.items() if f >= 40} if stalls else {})
    for cuts in ((set(),) if stalls else ({40}, set())):
        now = {f: [dict(x) for x in v] for f, v in faces.items()}
        track_lock.apply(now, BOUND, cuts, 80, stalls=stalls)
        for f in (38, 39, 40, 41):
            assert np.abs(now[f][0]["kps"] - faces[f][0][track_lock.RAW][0]).max() < 0.05
        assert now[40][0]["_stage2_reset"]


def test_only_people_who_are_swapped_change():
    faces = still(30)
    other = {f: record(five_points([[600.0, 240.0]], 0.0)[0], tid=2) for f in faces}
    for f in faces:
        faces[f].append(other[f])
    before = other[3]["kps"].copy()
    track_lock.apply(faces, {1: (0, None), 2: (None, None)}, set(), 30)
    assert np.array_equal(other[3]["kps"], before) and "_stage2_geometry" not in other[3]
    assert track_lock.RAW not in other[3]


def test_without_raw_measurements_the_chosen_filter_keeps_its_result():
    faces = still(30)
    for f in faces:
        del faces[f][0][track_lock.RAW]
    before = faces[7][0]["kps"].copy()
    assert track_lock.apply(faces, BOUND, set(), 30).smoothed == 0
    assert np.array_equal(faces[7][0]["kps"], before) and "_stage2_geometry" not in faces[7][0]


def test_a_face_that_ends_in_the_middle_of_a_shot_fades_on_its_last_frames():
    faces = still(40)
    report = track_lock.apply(faces, BOUND, set(), 80)
    weights = [faces[f][0].get("swap_weight", 1.0) for f in range(40)]
    assert weights[:36] == [1.0] * 36
    assert weights[36:] == pytest.approx(0.5 * (1 + np.cos(np.pi * np.arange(1, 5) / 5)))
    assert report.faded == 4


def test_a_filled_gap_never_fades_unless_both_trackers_say_the_face_is_gone():
    def run(**evidence):
        faces = still(60)
        for f in range(20, 32):
            faces[f][0]["_interpolated"] = True
        track_lock.apply(faces, BOUND, set(), 60, **evidence)
        return faces
    masks = {f: mask_of(f, 0.0 if 20 <= f < 32 else 1.0) for f in range(60)}
    gone = {1: {f: (0.0, 0.0) for f in range(20, 32)}}
    for evidence in ({}, dict(masks=masks, points={1: {f: (0.2, 0.1) for f in range(20, 32)}}),
                     dict(masks={f: mask_of(f, 0.2 if 20 <= f < 32 else 1.0) for f in range(60)}, points=gone)):
        faces = run(**evidence)
        assert all("swap_weight" not in faces[f][0] for f in faces), evidence.keys()
    assert faces[25][0][track_lock.PRESENCE] == pytest.approx(0.2)
    faces = run(masks=masks, points=gone)
    assert "swap_weight" not in faces[21][0] and faces[28][0]["swap_weight"] == 0.0
    assert 0 < faces[22][0]["swap_weight"] < 1 and 0 < faces[32][0]["swap_weight"] < 1


def test_the_records_survive_the_resume_cache():
    faces = still(20)
    track_lock.apply(faces, BOUND, set(), 40, points={1: {5: (0.5, 0.5)}})
    for value in (v for f in faces for v in faces[f][0].values()):
        assert isinstance(value, (bool, int, float, str, np.ndarray)), type(value)


def test_the_gap_filler_can_be_imported_the_way_the_app_starts():
    """`run.py` starts in `app`, without the repository root on the path."""
    import os
    import subprocess
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    subprocess.run([sys.executable, "-c", "from roop.temporal_state_machine import ConfidenceAwareInterpolator"],
                   cwd=APP, env=env, check=True, timeout=120)


def test_off_switch(monkeypatch):
    monkeypatch.setenv("ROOP_TRACKING_ENGINE", "classic")
    assert not track_lock.enabled()
    monkeypatch.delenv("ROOP_TRACKING_ENGINE")
    assert track_lock.enabled()


# ── the parts of the pipeline that feed it and read it ────────────────────────────────────────────────

def test_the_prepass_puts_the_measurements_aside_only_for_its_causal_filter(monkeypatch):
    from types import SimpleNamespace
    from insightface.app.common import Face
    from roop.procmgr_tracking import TrackingMixin

    def build(kind, engine="samurai_sentry_tapnext", **options):
        monkeypatch.setenv("ROOP_PREPASS_FILTER", kind)
        monkeypatch.setenv("ROOP_TRACKING_ENGINE", engine)
        mgr = TrackingMixin.__new__(type("M", (TrackingMixin,), {}))
        mgr.options = SimpleNamespace(**{**dict(stabilize_face=True, stabilize_method="one_euro",
                                                stabilize_landmarks=True), **options})
        centre, roll = shaking_head(30)
        kps = five_points(centre, roll).astype(np.float32)
        obs = {f: Face(kps=k, landmark_2d_106=np.tile(k, (22, 1))[:106], bbox=np.r_[k.min(0), k.max(0)],
                       det_score=0.9, embedding=np.ones(4, np.float32)) for f, k in enumerate(kps)}
        return kps, mgr._build_temporal_faces([dict(id=1, obs=obs, emb_mean=np.ones(4, np.float32))], 5)

    kps, faces = build("adaptive")
    assert all(np.array_equal(faces[f][0][track_lock.RAW][0], kps[f]) for f in range(30))
    assert not np.array_equal(faces[20][0]["kps"], kps[20])                      # today's result is still there
    for other in (build("zero_phase"), build("adaptive", engine="classic"), build("adaptive", stabilize_face=False),
                  build("adaptive", stabilize_method="kalman")):
        assert track_lock.RAW not in other[1][20][0]


def scan(per_frame, **env):
    """The real tracking pass over blank pictures with a scripted face finder."""
    import contextlib
    import io
    from unittest import mock
    import roop.globals
    from test_stage2_range_tracking import _Mgr
    script = iter(per_frame)
    frames = [np.zeros((360, 640, 3), np.uint8) for _ in per_frame]
    was, roop.globals.processing = roop.globals.processing, True
    try:
        with contextlib.redirect_stdout(io.StringIO()), \
                mock.patch("roop.face_util.get_all_faces", lambda *a, **k: next(script)), \
                mock.patch.multiple(roop.globals, TARGET_FACE_GROUP=[], INPUT_FACESETS=[]), \
                mock.patch.dict("os.environ", env):
            return _Mgr()._precompute_tracks(None, 0, len(frames), len(frames), awebp_frames=frames, step=1,
                                             collect_obs=True)
    finally:
        roop.globals.processing = was


def seen_face(embedding, yaw=0.0, x=300.0):
    from insightface.app.common import Face
    from test_tapnext_alignment import own_head, view
    kps = view(own_head().kps, yaw, 0, 0).astype(np.float32)
    kps += np.float32([x, 180.0]) - kps.mean(0)
    return Face(bbox=np.r_[kps.min(0) - 40, kps.max(0) + 40].astype(np.float32), kps=kps, det_score=0.9,
                embedding=np.asarray(embedding, np.float32))


def test_a_profile_that_reads_like_nobody_stays_on_its_track_and_teaches_it_nothing():
    from test_stage2_range_tracking import TARGET as PERSON
    own = np.asarray(PERSON, np.float32)
    nobody = np.roll(own, 1) if abs(np.dot(own, np.roll(own, 1))) < 0.2 else np.eye(len(own), dtype=np.float32)[-1]
    clip = [[seen_face(own)] for _ in range(12)] + [[seen_face(nobody, yaw=75.0)] for _ in range(6)] \
        + [[seen_face(own)] for _ in range(12)]
    tracks = scan(clip)
    assert len(tracks) == 1 and len(tracks[0]["obs"]) == 30
    assert np.dot(tracks[0]["emb_mean"], own) / np.linalg.norm(tracks[0]["emb_mean"]) > 0.99
    assert tracks[0]["obs"][14][track_lock.FROZEN] is True
    # the same reading on a clear frontal face is not held by position
    frontal = [[seen_face(own)] for _ in range(12)] + [[seen_face(nobody)] for _ in range(6)]
    assert not any(x.get(track_lock.FROZEN) for t in scan(frontal) for x in t["obs"].values())


def test_the_point_tracker_reports_what_it_saw_also_where_there_is_no_face_record():
    from test_tapnext_alignment import job_faces, run_step
    faces = job_faces()
    del faces[60]
    seen = run_step(faces).seen[1]
    assert seen[60] == pytest.approx((1.0, 16 / 24)) and seen[37] == pytest.approx((1.0, 1.0))


def swap_run(face, d_frame_mean=0.05):
    from test_identity_confidence_track import _manager, run
    from insightface.app.common import Face
    pm = _manager(face, d_track=d_frame_mean, threshold=0.0)
    pm.target_face_datas = [Face(embedding=np.array([1, 0, 0, 0], np.float32)),
                            Face(embedding=np.array([0, 1, 0, 0], np.float32))]
    pm.target_face_groups = [0, 1]
    pm.selected_target_groups = {0, 1}
    pm.input_face_datas = pm.input_face_datas * 2
    return run(pm)


def test_a_frozen_frame_cannot_veto_and_a_clean_one_still_can():
    from test_identity_confidence_track import _face
    for frozen in (False, True):
        face = _face(0.0)
        face["embedding"] = np.array([0.1, 0.99, 0, 0], np.float32)              # reads as the other person
        face[track_lock.FROZEN] = frozen
        pasted, audit = swap_run(face)
        assert [src for src, _ in pasted] == ([0] if frozen else []), audit


@pytest.mark.parametrize("frozen, bound, want", [(True, 0, [0]), (False, 0, []), (True, None, []), (True, 1, [])])
def test_without_the_identity_lock_a_frozen_face_is_held_on_its_own_track(frozen, bound, want):
    import roop.selected_routing as sr
    import test_selected_track_hold as th
    face = th._Face(th._at_distance(th.PERSON_0, 0.98), track=7)                # past the hold gate of 0.95
    got = sr.compute_selected_assignment(
        [face], [th._Face(th.PERSON_0), th._Face(th.PERSON_1)], [0, 1], [0], 0, 2, th.THRESHOLD,
        identity_match=th._identity_match, unreliable=th._unreliable, track_binding=lambda f: bound,
        hold_threshold=th.HOLD, frozen=lambda f: frozen)
    assert got.swapped_face_indices() == want


def test_a_face_a_tracker_still_sees_is_not_dropped_for_a_low_score():
    from test_identity_confidence_track import _face
    for presence, want in ((None, 0), (0.1, 0), (0.2, 1)):
        face = _face(0.9)
        face.det_score = 0.2
        if presence is not None:
            face[track_lock.PRESENCE] = presence
        pasted, audit = swap_run(face)
        assert len(pasted) == want, (presence, audit)


def test_a_filled_frame_is_painted_when_a_tracker_measured_the_face():
    from roop.ProcessMgr import ProcessMgr
    manager = object.__new__(ProcessMgr)
    manager._dispatch_epoch = 1
    for marks, want in (({}, False), ({track_lock.PRESENCE: 0.14}, False), ({track_lock.PRESENCE: 0.15}, True),
                        ({track_lock.PRESENCE: 0.9, "occlusion_state": "occluded"}, False)):     # the mask knows better
        face = {"_track_id": 1, "_interpolated": True, **marks}
        manager._stamp_track_permission(face, 0, 5)
        assert manager._track_permission_allows_render(face, 0, 5) is want, marks


def test_the_step_runs_between_the_points_and_the_record_and_renews_the_plan(monkeypatch, capsys):
    from roop.procmgr_tracking import TrackingMixin
    from test_tapnext_alignment import Manager
    pm = Manager(still(40))
    pm._point_evidence = {}
    TrackingMixin._run_lock_stage(pm, 100, 80)
    assert pm._temporal_faces[39][0]["swap_weight"] < 1 and pm.sealed == [(100, 80)]
    assert "[Lock]" in capsys.readouterr().out
    s = (APP / "roop" / "procmgr_tracking.py").read_text(encoding="utf-8")
    assert s.index("self._run_point_stage(") < s.index("self._run_lock_stage(")


def test_an_error_keeps_the_faces_as_tracked(monkeypatch, capsys):
    from roop.procmgr_tracking import TrackingMixin
    from test_tapnext_alignment import Manager
    pm = Manager(still(40))
    before = pm._temporal_faces[20][0]["kps"].copy()
    monkeypatch.setattr(track_lock, "_one", lambda *a: 1 / 0)
    TrackingMixin._run_lock_stage(pm, 0, 40)
    face = pm._temporal_faces[20][0]
    assert np.array_equal(face["kps"], before) and track_lock.RAW not in face
    assert "division" in capsys.readouterr().out


def test_a_record_made_with_the_other_setting_is_not_resumed(monkeypatch, tmp_path):
    from roop import stage_cache as sc
    from test_tapnext_alignment import Manager, TrueTracker, job_faces, saved_and_restored
    pm = Manager(job_faces())
    pm.run(monkeypatch, TrueTracker())
    saved_and_restored(pm, tmp_path / "a.npz", "adaptive_fast")
    monkeypatch.setenv("ROOP_TRACKING_ENGINE", "classic")
    with pytest.raises(sc.Unserializable, match="tracking settings"):
        _restore(sc, tmp_path / "a.npz")


def _restore(sc, path):
    from types import SimpleNamespace
    from roop.stage2_plan import build_stage2_plan
    sc.restore_stage2(str(path), SimpleNamespace(), new_start=100, new_count=120, current_ranges_abs=None,
                      build_plan=build_stage2_plan, points_mode="adaptive_fast")


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())


def turned_away(score=0.55, **more):
    """A face goes away after frame 29 and is back from 60 on. On the hair the finder sees something for a few frames."""
    faces = {f: v for f, v in still(100).items() if f < 30 or f >= 60}
    hair = five_points([[420.0, 330.0]], 80.0)[0]
    for f in (30, 31, 32, 33, 58, 59):
        faces[f] = [record(hair, det_score=score, **more)]
    return faces


def test_something_on_the_hair_beside_a_disappearance_is_not_the_face():
    """The four frames of the fade were spent on it, where the mask lets nothing through: a hard cut to look at."""
    faces = turned_away()
    head = {f: mask_of(f, 1.0) for f in range(100)}                 # the mask of the head is there all along
    track_lock.apply(faces, BOUND, set(), 100, masks=head)
    weight = {f: faces[f][0].get("swap_weight", 1.0) for f in faces}
    assert all(weight[f] == 0.0 for f in (30, 31, 32, 33, 58, 59))
    assert weight[25] == 1.0 > weight[26] > weight[27] > weight[28] > weight[29] > 0.0       # out on the last real frames
    assert 0.0 < weight[60] < weight[61] < weight[62] < weight[63] < weight[64] == 1.0


def test_a_clearly_seen_face_that_jumps_before_it_leaves_stays_swapped():
    faces = turned_away(score=0.9)
    track_lock.apply(faces, BOUND, set(), 100)
    assert faces[30][0].get("swap_weight", 1.0) > 0.9 > faces[33][0]["swap_weight"] > 0.0      # and fades out there


def test_a_weak_face_that_stays_or_does_not_jump_is_the_face():
    faces = still(40)
    for f in range(30, 40):
        faces[f][0]["det_score"] = 0.55                             # weaker, but where it was
    track_lock.apply(faces, BOUND, set(), 60)
    assert faces[35][0].get("swap_weight", 1.0) == 1.0
    faces = {f: v for f, v in still(100).items() if f < 30}
    faces.update({f: [record(five_points([[420.0, 330.0]], 80.0)[0], det_score=0.55)] for f in range(30, 60)})
    track_lock.apply(faces, BOUND, set(), 100)
    assert faces[40][0].get("swap_weight", 1.0) == 1.0              # half a second there: it did move


def test_a_blurred_face_that_rushes_in_is_swapped_at_once():
    """Weak and jumping, but upright: only what lies on its side is taken for hair."""
    faces = {f: v for f, v in still(100).items() if f >= 34}
    for f in range(30, 34):
        faces[f] = [record(five_points([[60.0 * (f - 30), 240.0]], 5.0)[0], det_score=0.55)]
    track_lock.apply(faces, BOUND, set(), 100, stalls=(31, 32, 33, 34))
    assert [f for f in range(30, 40) if faces[f][0].get("swap_weight", 1.0) == 1.0] == [34, 35, 36, 37, 38, 39]


@pytest.mark.parametrize("hole", [2, 3, 4, 8])
def test_a_short_hole_does_not_weaken_the_frames_beside_it(hole):
    faces = {f: v for f, v in still(100).items() if not 40 <= f < 40 + hole}
    track_lock.apply(faces, BOUND, set(), 100, masks={f: mask_of(f, 1.0) for f in range(100)})
    assert all(faces[f][0].get("swap_weight", 1.0) == 1.0 for f in faces)


def test_filled_frames_stay_on_without_a_mask_engine():
    faces = still(100)
    for f in range(40, 52):
        faces[f][0]["_interpolated"] = True
    track_lock.apply(faces, BOUND, set(), 100, mask_engine=False)
    assert all(faces[f][0].get("swap_weight", 1.0) == 1.0 for f in faces)


def test_guessed_frames_between_a_jump_and_a_lone_sighting_stay_where_they_were_guessed():
    """Without a sighting on their other side the path was drawn on freely, up to outside the picture."""
    faces = still(60)
    away = [(700.0 + 6.0 * (f - 30), 500.0 - 9.0 * (f - 30)) for f in range(30, 60)]
    for f in range(30, 60):
        faces[f] = [record(five_points([away[f - 30]], 0.0)[0], **({"_interpolated": True} if f < 33 else {}))]
    raw = {f: faces[f][0][track_lock.RAW][0] for f in faces}
    track_lock.apply(faces, BOUND, set(), 60, stalls=(30, 34))
    assert max(np.abs(faces[f][0]["kps"] - raw[f]).max() for f in (30, 31, 32)) < 3.0


def turning(n, tid=1, yaw=88.0):
    """A head that turns to its profile by frame 40; what the finder still reports after that is a cheek or an ear."""
    from roop.face_util import _project_reference
    faces = {}
    for f in range(n):
        k = _project_reference(min(f / 40.0, 1.0) * yaw, 0.0)
        faces[f] = [record((k - k.mean(0)) * 150.0 / np.ptp(k) + 300.0, tid=tid, det_score=0.99)]
    return faces


def points_left(n, hidden, few=0.125):
    return {1: {f: (few if f in hidden else 1.0, few if f in hidden else 0.6) for f in range(n)}}


def test_a_head_turned_past_its_profile_fades_out_however_sure_the_finder_is():
    """99 % sure of a face on an ear, with 3 of 24 points left: the swap was smeared over cheek, ear and neck."""
    n = 100
    faces, head = turning(n), {f: mask_of(f, 1.0) for f in range(n)}
    track_lock.apply(faces, BOUND, set(), n, masks=head, points=points_left(n, range(45, 80)))
    weight = [faces[f][0].get("swap_weight", 1.0) for f in range(n)]
    assert max(weight[45:80]) == 0.0
    assert weight[40] == 1.0 > weight[41] > weight[44] > 0.0 and 0.0 < weight[80] < weight[84] == 1.0


@pytest.mark.parametrize("passes", [True, False])
def test_the_swap_waits_until_enough_of_a_returning_face_is_back(passes):
    """With 8 of 24 points the swap model still paints an eye on the cheek. A head that stays in profile keeps its swap:
    it shows as few points, but never fewer than a quarter."""
    n = 100
    points = points_left(n, range(45, 60), few=0.125 if passes else 0.33)
    points[1].update({f: (0.4, 0.33) for f in range(60, 72)})
    faces = turning(n)
    track_lock.apply(faces, BOUND, set(), n, masks={f: mask_of(f, 1.0) for f in range(n)}, points=points)
    weight = [faces[f][0].get("swap_weight", 1.0) for f in range(n)]
    assert max(weight[45:72]) == 0.0 and weight[76] == 1.0 if passes else min(weight) == 1.0


@pytest.mark.parametrize("why", ["a cover from the front", "another person in front", "a short moment",
                                 "a profile long ago"])
def test_few_visible_points_alone_do_not_end_a_swap(why):
    n = 100
    faces = turning(n, yaw=50.0 if why == "a cover from the front" else 88.0)
    if why == "another person in front":
        for f in range(45, 80):
            faces[f].append(record(faces[f][0][track_lock.RAW][0] + 20.0, tid=2))
    if why == "a profile long ago":                  # nobody there, then a covered face seen from the front
        for f in range(41, 80):
            del faces[f]
        front = turning(1)[0][0]
        faces.update({f: [record(front[track_lock.RAW][0], det_score=0.99)] for f in range(65, n)})
        track_lock.apply(faces, BOUND, set(), n, points=points_left(n, range(65, 80)))
        assert all(faces[f][0].get("swap_weight", 1.0) == 1.0 for f in range(70, n))
        return
    track_lock.apply(faces, BOUND, set(), n, points=points_left(n, range(45, 50 if why == "a short moment" else 80)))
    assert all(faces[f][0].get("swap_weight", 1.0) == 1.0 for f in range(n))
