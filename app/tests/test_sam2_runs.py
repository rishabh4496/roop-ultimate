"""Whom SAM 2 follows, on which frames and from where (`roop/sam2_runs.py`), and that the render uses it.

No network and no GPU: the tracker itself is tested in `tests/test_samurai_sentry.py`."""
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if APP not in sys.path:
    sys.path.insert(0, APP)

from roop import sam2_runs as sr  # noqa: E402
from roop.samurai_sentry import BYSTANDER, TARGET, TrackedFace, rle_encode  # noqa: E402


def load_tests(loader, tests, pattern):
    from tests.unittest_shim import load_tests_for
    return load_tests_for(globals())


ANNA, BEN = np.eye(4)[0], np.eye(4)[1]


def face(tid, x, look=ANNA, score=0.9, **more):
    return SimpleNamespace(_track_id=tid, bbox=np.array([x, 100, x + 100, 220], np.float32), det_score=score,
                           embedding=look, **more)


def ids(shot, role):
    return [p.id for p in shot[2] if p.role == role]


# ── which frames ─────────────────────────────────────────────────────────────────────────────────────────────
def test_a_shot_is_followed_from_its_first_to_its_last_frame_and_a_cut_starts_the_next():
    faces = {f: [face(1 if f < 50 else 2, 100)] for f in range(10, 90)}
    shots = sr.shots_from_tracks(faces, {1: (0, ANNA), 2: (0, ANNA)}, {50}, 100)
    assert [(s[0], s[1]) for s in shots] == [(0, 49), (50, 99)]
    assert [ids(s, TARGET) for s in shots] == [[1], [2]]                 # nothing crosses a cut
    assert all(s[0] <= seed.frame <= s[1] for s in shots for seed in s[3])


def test_long_stretches_without_a_target_are_left_out():
    faces = {f: [face(1, 100)] for f in [*range(500, 520), *range(1500, 1510)]}
    shots = sr.shots_from_tracks(faces, {1: (0, ANNA)}, None, 3000)
    assert [(s[0], s[1]) for s in shots] == [(500 - sr.GAP, 519 + sr.GAP), (1500 - sr.GAP, 1509 + sr.GAP)]
    assert sr.coverage(shots, 3000)[0] < 400


def test_a_shot_without_a_target_is_skipped():
    faces = {f: [face(1 if f < 50 else 2, 100, ANNA if f < 50 else BEN)] for f in range(100)}
    assert [(s[0], s[1]) for s in sr.shots_from_tracks(faces, {1: (0, ANNA), 2: (None, BEN)}, {50}, 100)] == [(0, 49)]


# ── whom ─────────────────────────────────────────────────────────────────────────────────────────────────────
def test_roles_and_sources_come_from_the_track_map():
    faces = {f: [face(1, 100), face(2, 260, BEN), face(3, 420, np.eye(4)[2])] for f in range(20)}
    (shot,) = sr.shots_from_tracks(faces, {1: (4, ANNA), 2: (None, BEN), 3: (7, np.eye(4)[2])}, None, 20)
    assert ids(shot, TARGET) == [1, 3] and ids(shot, BYSTANDER) == [2]
    assert {p.id: p.source_face_id for p in shot[2]} == {1: 4, 2: None, 3: 7}


def test_pieces_of_one_persons_track_become_one_person():
    faces = {f: [face(1 if f < 20 else 5, 100), face(2 if f < 30 else 6, 260, BEN)] for f in range(60)}
    bindings = {1: (0, ANNA), 5: (0, ANNA), 2: (None, BEN), 6: (None, BEN)}
    (shot,) = sr.shots_from_tracks(faces, bindings, None, 60)
    assert len(ids(shot, TARGET)) == 1 and len(ids(shot, BYSTANDER)) == 1
    assert {s.frame for s in shot[3] if s.person_id == ids(shot, TARGET)[0]} == set(range(60))


def test_people_carry_their_own_faces_and_the_same_ids_as_the_shots():
    faces = {f: [face(1 if f < 20 else 5, 100), face(2, 260, BEN)] for f in range(60)}
    bindings = {1: (0, ANNA), 5: (0, ANNA), 2: (None, BEN)}
    (shot,) = sr.people_in_shots(faces, bindings, {60}, 60)
    assert (shot.first, shot.last) == (0, 59)
    mine = {p.role: (p.id, seen) for p, seen in shot.people}
    assert sorted(mine[TARGET][1]) == list(range(60))
    assert all(mine[TARGET][1][f] is faces[f][0] for f in range(60))
    (tracked,) = sr.shots_from_tracks(faces, bindings, {60}, 60)
    assert ids(tracked, TARGET) == [mine[TARGET][0]] and ids(tracked, BYSTANDER) == [mine[BYSTANDER][0]]


def test_two_people_on_the_same_frame_are_never_joined():
    faces = {f: [face(1, 100), face(2, 300)] for f in range(20)}         # twins, same source
    (shot,) = sr.shots_from_tracks(faces, {1: (0, ANNA), 2: (0, ANNA)}, None, 20)
    assert sorted(ids(shot, TARGET)) == [1, 2]


def test_an_unmatched_piece_of_the_target_is_not_followed_as_a_rival():
    faces = {f: [face(1 if f < 30 else 9, 100)] for f in range(60)}
    (shot,) = sr.shots_from_tracks(faces, {1: (0, ANNA), 9: (None, ANNA)}, None, 60)
    assert [p.id for p in shot[2]] == [1] and max(s.frame for s in shot[3]) == 29


def test_only_lasting_bystanders_who_come_near_a_target_are_followed():
    far, near, blink = 5000, 260, 420
    faces = {f: [face(1, 100), face(2, far, BEN), face(3, near, np.eye(4)[2])]
             + ([face(4, blink, np.eye(4)[3])] if f < 3 else []) for f in range(20)}
    bindings = {1: (0, ANNA), 2: (None, BEN), 3: (None, np.eye(4)[2]), 4: (None, np.eye(4)[3])}
    (shot,) = sr.shots_from_tracks(faces, bindings, None, 20)
    assert ids(shot, BYSTANDER) == [3]


def test_full_shot_foreground_cutouts_keep_the_existing_bystander_cap():
    faces = {f: [face(1, 100)] + [face(tid, 260, np.eye(4)[tid % 4]) for tid in range(2, 7)]
             for f in range(20)}
    (shot,) = sr.shots_from_tracks(faces, {1: (0, ANNA), **{tid: (None, np.eye(4)[tid % 4]) for tid in range(2, 7)}},
                                   None, 20)
    assert len(ids(shot, BYSTANDER)) == sr.MAX_BYSTANDERS


def test_the_back_of_a_targets_head_is_no_second_person():
    """Where a head turns away the finder sees a face in hair or on an ear. Followed as somebody else, its mask was
    taken for a person in front and cut half of the swap out, long after the face was back."""
    def clip(away, x=100, **more):
        return {f: [face(9, x, BEN)] + ([face(1, 100, _interpolated=True)] if more else []) if f in away else
                [face(1, 100)] for f in range(60)}
    bindings = {1: (0, ANNA), 9: (None, BEN)}

    def bystanders(faces):
        return [p.id for shot in sr.people_in_shots(faces, bindings, None, 60) for p, _ in shot.people if p.role == BYSTANDER]
    assert bystanders(clip(range(20, 30))) == [] == bystanders(clip(range(20, 30), guessed=True))
    assert bystanders(clip(range(20, 30), x=400)) == [9]                 # somebody else, somewhere else
    late = {f: x for f, x in clip(range(10, 60)).items() if not 10 <= f < 40}
    assert bystanders(late) == [9]                                       # the target left long before they came
    big = clip(range(20, 30))
    for f in range(20, 30):
        big[f][0].bbox = np.array([0, 0, 400, 400], np.float32)
    assert bystanders(big) == []
    beside = clip(range(20, 30))
    beside[30] = [face(1, 100), face(9, 160, BEN)]
    assert bystanders(beside) == [9]                                     # seen together once: two people
    # seen in the middle of their frames: the ends say nothing
    around = {f: [face(9, 100, BEN)] for f in range(0, 60, 4) if f != 28} | {28: [face(1, 100)]}
    assert bystanders(around) == []
    # somebody who steps right in front of a target who is lost there: the recogniser is sure that this is a face
    for strength, who in ((10.6, []), (14.8, [9])):
        front = clip(range(20, 30), guessed=True)
        front[24][0].embedding = strength * BEN
        assert bystanders(front) == who


def test_a_guessed_sighting_does_not_count_towards_a_lasting_bystander():
    faces = {f: [face(1, 100)] + ([face(4, 260, BEN, **({"_interpolated": True} if f > 2 else {}))] if f < 9 else [])
             for f in range(20)}
    (shot,) = sr.people_in_shots(faces, {1: (0, ANNA), 4: (None, BEN)}, None, 20)
    assert [p.id for p, _ in shot.people] == [1]


def test_with_no_source_at_all_everybody_is_a_target():
    faces = {f: [face(1, 100), face(2, 260, BEN)] for f in range(20)}
    (shot,) = sr.shots_from_tracks(faces, {1: (None, ANNA), 2: (None, BEN)}, None, 20)
    assert ids(shot, TARGET) == [1, 2]


# ── only where it matters (tracking_speed_mode: adaptive_fast) ───────────────────────────────────────────────
def test_somebody_near_or_a_lost_face_is_followed_and_the_rest_of_the_shot_is_not():
    def x(f):                                # Ben comes to Anna's side around frame 300 and leaves again
        return 210 + 40 * max(0, abs(f - 300) - 10)
    faces = {f: [face(1, 100), face(2, x(f), BEN)] for f in range(1000)}
    for f in range(700, 706):
        faces[f][0] = face(1, 100, _interpolated=True)          # the finder lost Anna here
    del faces[800]
    bindings = {1: (0, ANNA), 2: (None, BEN)}
    shots = sr.shots_from_tracks(faces, bindings, None, 1000, everywhere=False)
    kept = {f for s in shots for f in range(s[0], s[1] + 1)}
    assert set(range(290, 311)) | set(range(700, 706)) | {800} <= kept and len(kept) < 250
    assert ids(shots[0], BYSTANDER) == [2] and ids(shots[1], BYSTANDER) == []      # nobody is near at frame 700
    for first, last, people, seeds in shots:
        for person in people:
            assert any(s.person_id == person.id and first <= s.frame <= last for s in seeds)
    assert len(sr.shots_from_tracks(faces, bindings, None, 1000)) == 1             # the mask engine needs every frame


def test_nothing_is_followed_when_nothing_is_in_doubt():
    faces = {f: [face(1, 100), face(2, 900, BEN)] for f in range(200)}
    assert sr.shots_from_tracks(faces, {1: (0, ANNA), 2: (None, BEN)}, None, 200, everywhere=False) == []


def test_regular_sparse_observation_cadence_is_not_a_doubt_span():
    faces = {f: [face(1, 100)] for f in range(0, 120, 4)}
    assert sr.shots_from_tracks(faces, {1: (0, ANNA)}, None, 120, everywhere=False) == []


def test_a_real_multi_frame_loss_still_gets_a_padded_doubt_span():
    faces = {f: [face(1, 100)] for f in range(60) if not 30 <= f < 36}
    (shot,) = sr.shots_from_tracks(faces, {1: (0, ANNA)}, None, 60, everywhere=False)
    assert shot[:2] == (20, 45)
    assert ids(shot, TARGET) == [1]


def test_low_confidence_blur_profile_and_landmark_jump_are_doubtful():
    kps = np.array([[30, 40], [70, 40], [50, 65], [34, 90], [66, 90]], np.float32)
    faces = {f: [face(1, 100, kps=kps.copy(), _sharp=100.0)] for f in range(25)}
    faces[5][0].det_score = 0.4
    faces[10][0]._sharp = 20.0
    faces[15][0].pose = np.array([0.0, 60.0, 0.0])
    faces[20][0].kps[2, 0] += 30.0
    seen = {1: {f: frame[0] for f, frame in faces.items()}}
    boxes = {1: {f: x.bbox for f, x in seen[1].items()}}

    assert {5, 10, 15, 20} <= set(sr._in_doubt([1], [], seen, boxes))


def test_bystanders_are_selected_per_doubt_span():
    faces = {}
    for f in range(100):
        people = [face(1, 100, score=0.4 if f in (20, 60) else 0.9)]
        if 15 <= f < 25:
            people.append(face(2, 260, BEN))
        if 55 <= f < 65:
            people.append(face(3, 260, np.eye(4)[2]))
        faces[f] = people

    shots = sr.shots_from_tracks(faces, {1: (0, ANNA), 2: (None, BEN), 3: (None, np.eye(4)[2])},
                                 None, 100, everywhere=False)
    assert len(shots) == 2
    assert ids(shots[0], BYSTANDER) == [2]
    assert ids(shots[1], BYSTANDER) == [3]


def test_contact_between_two_targets_is_still_followed_with_padding():
    faces = {f: [face(1, 100), face(2, 200 if 20 <= f < 30 else 900, BEN)] for f in range(60)}
    (shot,) = sr.shots_from_tracks(faces, {1: (0, ANNA), 2: (1, BEN)}, None, 60, everywhere=False)
    assert shot[:2] == (10, 39)
    assert ids(shot, TARGET) == [1, 2]


def test_a_stretch_reaches_to_the_next_clear_frame_of_everybody_in_it():
    faces = {f: [face(1, 100), face(2, 130 if f < 60 else 2000, BEN)] for f in range(400)}
    (shot,) = sr.shots_from_tracks(faces, {1: (0, ANNA), 2: (None, BEN)}, None, 400, everywhere=False)
    assert shot[0] == 0 and 60 <= shot[1] < 200 and ids(shot, BYSTANDER) == [2]


def test_somebody_the_finder_loses_while_they_touch_is_followed_on():
    faces = {f: [face(1, 100)] + ([face(2, 215, BEN)] if 200 <= f < 260 else []) for f in range(400)}
    (shot,) = sr.shots_from_tracks(faces, {1: (0, ANNA), 2: (None, BEN)}, None, 400, everywhere=False)
    assert shot[:2] == (190, 269) and ids(shot, BYSTANDER) == [2]


# ── from where ───────────────────────────────────────────────────────────────────────────────────────────────
def test_guessed_and_covered_boxes_are_no_starting_points():
    faces = {0: [face(1, 100, _interpolated=True)], 1: [face(1, 100, _coasted=True)],
             2: [face(1, 100), face(2, 150, BEN)], 3: [face(1, 100), face(2, 400, BEN)]}
    (shot,) = sr.shots_from_tracks(faces, {1: (0, ANNA), 2: (None, BEN)}, None, 4)
    assert [s.frame for s in shot[3] if s.person_id == 1] == [3]


def test_a_sure_look_beats_one_that_could_be_somebody_else():
    unsure = (ANNA + BEN) / 2
    faces = {f: [face(1, 100, unsure if f == 0 else ANNA), face(2, 400, BEN)] for f in range(20)}
    (shot,) = sr.shots_from_tracks(faces, {1: (0, ANNA), 2: (0, BEN)}, None, 20)
    quality = {s.frame: s.quality for s in shot[3] if s.person_id == 1}
    assert quality[0] < 0.6 * quality[1]


def test_without_tracks_the_fullest_frame_starts_everybody():
    seen = {0: [face(None, 100)], 10: [face(None, 100), face(None, 300)], 20: []}
    first, last, people, seeds = sr.shot_from_detections(0, 40, seen)
    assert (first, last) == (0, 40) and [p.role for p in people] == [TARGET, TARGET]
    assert {s.frame for s in seeds} == {10} and [s.box[0] for s in seeds] == [100, 300]
    assert sr.shot_from_detections(0, 40, {0: [], 10: []}) is None


def test_without_tracks_the_ranges_or_the_clip_are_followed():
    assert sr.spans_without_tracks([(0, 4), (8, 30), (50, 60)], 12) == [(0, 4), (8, 11)]
    assert sr.spans_without_tracks(None, 20) == [(0, 19)]
    assert sr.frames_to_look_at(10, 12) == [10, 11, 12]


# ── a target the finder lost in a hug, whom SAM 2 still sees ─────────────────────────────────────────────────
def hug(gone=range(20, 60), drift=0.0, ben_x=190, seen_x=None, coasted=(), turn=0):
    """Anna moves `drift` a frame; Ben stands at `ben_x`; the finder has no Anna on `gone`, SAM 2 has."""
    five = np.array([[30, 40], [70, 40], [50, 65], [34, 90], [66, 90]], float)
    faces, masks = {}, {}
    for f in range(80):
        x = 100 + drift * (f - 19 if f > 19 else 0)
        kps = five + [x, 100] + (np.array([[0, 0], [0, 0], [turn, 0], [0, 0], [0, 0]]) if f >= 60 else 0)
        faces[f] = [face(2, ben_x, BEN)] + ([] if f in gone else [face(1, x, kps=kps)])
        box = np.array([x, 100, x + 100, 220.0])
        masks[f] = {1: TrackedFace(f, 1, TARGET, 0, box, 0.9, False, f in coasted, rle_encode(np.ones((4, 4), bool))),
                    2: TrackedFace(f, 2, BYSTANDER, None, np.array([ben_x, 100, ben_x + 100, 220.0]), 0.9, False, False,
                                   rle_encode(np.ones((4, 4), bool)))}
    return faces, {1: (0, ANNA), 2: (None, BEN)}, masks


def test_a_target_lost_in_a_hug_is_found_again_where_sam2_saw_them():
    faces, sources, masks = hug(drift=0.5)
    for f in range(30, 40):                                              # a sway the straight line does not know
        masks[f][1].box[[0, 2]] += 12
    lost = sr.lost_in_contact(faces, sources, None, 80, masks)
    assert [x.frame for x in lost] == list(range(20, 60))
    assert all(x.before is faces[19][1] and x.after is faces[60][1] for x in lost)
    assert np.allclose([x.shift[0] for x in lost], [12 if 30 <= x.frame < 40 else 0 for x in lost])
    assert lost[0].share == pytest.approx(1 / 41)


@pytest.mark.parametrize("why, change", [
    ("nobody is near: they may have turned away, which SAM 2 does not know", dict(ben_x=600)),
    ("SAM 2 lost them for a moment too", dict(coasted=(40,))),
    ("they come back facing elsewhere", dict(turn=25)),
])
def test_a_lost_target_stays_lost_when(why, change):
    faces, sources, masks = hug(**change)
    assert sr.lost_in_contact(faces, sources, None, 80, masks) == [], why


def test_a_lost_target_is_not_carried_over_a_cut_or_a_long_absence():
    faces, sources, masks = hug()
    assert sr.lost_in_contact(faces, sources, {40}, 80, masks) == []
    del masks[30]                                                        # not followed there
    assert sr.lost_in_contact(faces, sources, None, 80, masks) == []


# ── what is kept, and its use in the render ──────────────────────────────────────────────────────────────────
def tracked(role, mask):
    return TrackedFace(0, 1, role, None, np.zeros(4), 1.0, False, False, None if mask is None else rle_encode(mask))


def test_the_swap_mask_is_the_targets_and_never_a_bystander():
    left, right = np.zeros((4, 8), bool), np.zeros((4, 8), bool)
    left[:, :3], right[:, 5:] = True, True
    assert np.array_equal(sr.target_mask({1: tracked(TARGET, left), 2: tracked(BYSTANDER, right)}), left)
    assert np.array_equal(sr.target_mask({1: tracked(TARGET, left), 2: tracked(TARGET, right)}), left | right)
    assert sr.target_mask({2: tracked(BYSTANDER, right)}) is None


@pytest.mark.parametrize("people, keeps_original", [
    ({1: tracked(TARGET, np.ones((4, 4), bool))}, 0.0),
    ({1: tracked(TARGET, None)}, 1.0),                                   # followed but hidden: do not swap over it
    ({}, 0.0),                                                           # not followed: no extra masking
])
def test_the_crop_mask(people, keeps_original):
    from roop.processors.Mask_SAM2 import Mask_SAM2
    m = Mask_SAM2()
    m.precomputed, m._orig_hw = {5: people}, (4, 4)
    crop = m.get_crop_mask(5, np.eye(2, 3, dtype=np.float32), (4, 4))
    assert crop.shape == (4, 4) and np.allclose(crop[1:3, 1:3], keeps_original, atol=0.35)
    assert m.get_crop_mask(6, np.eye(2, 3, dtype=np.float32), (4, 4)).max() == 0.0


def _src(rel):
    with open(os.path.join(APP, rel), encoding='utf-8') as fh:
        return fh.read()


def test_batch_runs_sam2_after_stage2_in_temporal_mode_and_before_it_otherwise():
    s = _src('roop/procmgr_batch.py')
    assert s.count('self._run_sam2_prepass(') == 3                       # early (non-temporal), after Stage 2, fallback
    assert 'not is_awebp and not self._temporal_mode' in s
    after_stage2 = s.index('self._precompute_temporal(source_video')
    assert s.index('self._run_sam2_prepass(', after_stage2) > after_stage2
    assert s.index('self._run_sam2_prepass(', after_stage2) < s.index('_release_replayed_analysis', after_stage2)
