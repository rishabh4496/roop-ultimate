"""Faults that the last review of the tracking found (stage 6). Each test failed before its fix."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

APP = Path(__file__).resolve().parents[1]
for _p in (str(APP), str(APP / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from insightface.app.common import Face  # noqa: E402
from roop import foreground_cutout as fc, temporal_color as tc, track_lock, trajectory_cache  # noqa: E402
from roop.samurai_sentry import BYSTANDER, TARGET, TrackedFace, rle_encode  # noqa: E402

LOOK = np.eye(4, dtype=np.float32)[0]
KPS = np.array([(260, 180), (340, 180), (300, 230), (268, 270), (332, 270)], np.float32)


def load_tests(loader, tests, pattern):
    from tests.unittest_shim import load_tests_for
    return load_tests_for(globals())


def face(kps, **more):
    kps = np.asarray(kps, np.float32)
    return Face(kps=kps, bbox=np.r_[kps.min(0) - 30, kps.max(0) + 30], landmark_2d_106=np.tile(kps, (22, 1))[:106],
                det_score=0.9, embedding=LOOK, _track_id=1, **more)


def test_the_first_start_after_an_install_smooths_both_ways(monkeypatch):
    """run.py exports the settings file as it is, and a new one does not name the filter of the pre-pass."""
    from roop.procmgr_tracking import TrackingMixin
    monkeypatch.delenv("ROOP_PREPASS_FILTER", raising=False)

    def build():
        it = TrackingMixin.__new__(type("M", (TrackingMixin,), {}))
        it.options = SimpleNamespace(stabilize_face=True, stabilize_method="one_euro", stabilize_landmarks=True)
        obs = {f: face(KPS + f) for f in range(12)}
        return it._build_temporal_faces([dict(id=1, obs=obs, emb_mean=LOOK)], 5)
    assert all(np.array_equal(some[0][track_lock.RAW][0], KPS + f) for f, some in build().items())
    monkeypatch.setenv("ROOP_TRACKING_ENGINE", "classic")
    assert track_lock.RAW not in build()[6][0]


def test_a_frame_without_the_dense_points_does_not_bend_the_others():
    def shot(missing):
        faces = {}
        for f in range(40):
            one = face(KPS, _sharp=40.0)
            one["landmark_2d_106"] = np.stack([np.linspace(240, 360, 106), np.linspace(160, 300, 106)], 1).astype(np.float32)
            if f in missing:
                one["landmark_2d_106"] = None
            one[track_lock.RAW] = (one["kps"].copy(), one["landmark_2d_106"], one["bbox"].copy())
            faces[f] = [one]
        track_lock.apply(faces, {1: (0, LOOK)}, set(), 40)
        return faces
    whole, holed = shot(()), shot((20,))
    for f in (18, 19, 21, 22):
        assert np.abs(whole[f][0]["landmark_2d_106"] - holed[f][0]["landmark_2d_106"]).max() < 0.05
        assert np.abs(whole[f][0]["bbox"] - holed[f][0]["bbox"]).max() < 0.05
    assert holed[20][0]["landmark_2d_106"] is None and np.isfinite(holed[20][0]["bbox"]).all()


def test_an_anchor_frame_without_a_mask_still_knows_how_large_the_person_is():
    torch = pytest.importorskip("torch")
    from roop import samurai_sentry as ss
    it = ss.SamuraiSentryTracker.__new__(ss.SamuraiSentryTracker)
    it._t, it.dtype, it.size = torch, torch.float32, 512
    it.model = SimpleNamespace(no_mem_embed=torch.zeros(1, 1, 4))
    it._pick = lambda window, frames: [torch.zeros(1, 4, 2, 2)]
    it._decode = lambda *a: (torch.full((1, 1, 128, 128), -5.0), torch.ones(1, 1), torch.zeros(1, 1, 4), torch.ones(1, 1))
    it._pointer = lambda tokens, presence: torch.zeros(1, 4)
    it._memorise = lambda *a: torch.zeros(1, 4)
    box = np.array([100.0, 100.0, 180.0, 200.0])                   # 80 x 100 network pixels are 20 x 25 cells
    lanes = it._start(None, [(1, 5, box, None)], {1: SimpleNamespace(id=1)}, {5: {}})
    assert lanes[0].area == pytest.approx(500) and not lanes[0].swollen(box, 500.0)


def test_a_wide_pixel_clip_is_measured_where_the_face_is(monkeypatch):
    """Pixels 1.6 times as wide as high: the stored picture is narrow, and so is the face in it."""
    import cv2
    from roop.face_util import estimate_norm
    y, x = np.mgrid[0:480, 0:640].astype(np.float32)
    square = np.stack([90 + 0.2 * x, 120 + 0.15 * y, 190 - 0.1 * x], -1).astype(np.uint8)
    cv2.circle(square, (300, 215), 95, (120, 150, 215), -1)

    def cover(sar):
        monkeypatch.setattr("roop.globals.video_sar", sar)
        stored, kps = cv2.resize(square, (int(640 / sar), 480), interpolation=cv2.INTER_AREA), KPS / np.float32([sar, 1.0])
        M = np.asarray(estimate_norm(kps, 256))
        crop = cv2.warpAffine(stored, M, (256, 256), borderMode=cv2.BORDER_REPLICATE)
        assert tc.find_cover(crop, tc.face_tone(stored, kps), 1.0, np.full((5, 2), np.nan), M, sar=sar) is None  # no face
        return tc.find_cover(crop, tc.face_tone(stored, kps), 1.0, kps, M, sar=sar).amount
    assert np.abs(cover(1.0) - cover(1.6)).mean() < 0.02


@pytest.mark.parametrize("cutout", [True, False])
def test_cutting_bystanders_out_can_be_switched_off_alone(monkeypatch, cutout):
    from roop.procmgr_tracking import TrackingMixin
    monkeypatch.setenv("ROOP_BYSTANDER_CUTOUT", "1" if cutout else "0")
    from roop import tracking_config
    assert tracking_config.current().cutout is cutout and tracking_config.current().zorder

    def seen(person, role, x0, x1):
        mask = np.zeros((360, 640), bool)
        mask[80:320, x0:x1] = True
        return TrackedFace(0, person, role, None, np.array((x0, 80, x1, 320), float), 0.9, False, False, rle_encode(mask))
    it = TrackingMixin.__new__(type("M", (TrackingMixin,), {}))
    other = {f: face(KPS + (80, 0)) for f in range(5)}
    for one in other.values():
        one["_track_id"], one["embedding"] = 2, np.eye(4, dtype=np.float32)[1]
    it._temporal_faces = {f: [face(KPS), other[f]] for f in range(5)}
    it._track_source_map = {1: (0, LOOK), 2: (None, np.eye(4, dtype=np.float32)[1])}
    people = SimpleNamespace(_orig_hw=(360, 640), precomputed={
        f: {1: seen(1, TARGET, 230, 315), 2: seen(2, BYSTANDER, 315, 450)} for f in range(5)})
    it._mark_people_in_front(5, people)
    assert (it._temporal_faces[2][0].get(fc.CUTOUT) is not None) is cutout
    assert it._temporal_faces[2][0].get(fc.CONTACT) is not None


def test_hair_and_neck_of_the_person_in_front_are_not_painted_over():
    """SAM 2 follows faces. What hangs below the chin in front belongs to nobody's mask, and the swap painted a nose on
    it; but the mask of the covered face ends there too."""
    def one(person, role, *boxes):
        mask = np.zeros((360, 640), bool)
        for x0, y0, x1, y1 in boxes:
            mask[y0:y1, x0:x1] = True
        return TrackedFace(0, person, role, None, np.zeros(4), 0.9, False, False, rle_encode(mask))

    def cut(in_front, own):
        faces = {f: [face(KPS), face(KPS - (0, 90))] for f in range(9)}
        for pair in faces.values():
            pair[1]["_track_id"] = 2
        masks = {f: {1: one(1, TARGET, *own), 2: one(2, BYSTANDER, (230, 60, 370, 200) if in_front else (230, 60, 370, 150))}
                 for f in range(9)}
        fc.mark(faces, {1: (0, LOOK), 2: (None, LOOK)}, None, 9, masks, (360, 640), zorder=True)
        return fc.before_painting(np.zeros((360, 640, 3), np.uint8), faces[4][0])

    def kept(parts, x, y):
        return any(0 <= y - b < soft.shape[0] and 0 <= x - a < soft.shape[1] and soft[y - b, x - a] == 255 for a, b, soft, _ in parts)
    below = cut(True, [(230, 240, 370, 300)])                            # seen from the mouth down
    assert kept(below, 300, 190) and kept(below, 300, 220)               # the chin in front, and the neck under it
    assert not kept(below, 300, 250) and not kept(below, 300, 290)       # not the mouth behind it
    far = cut(True, [(230, 200, 370, 260)])                              # a hole in the own mask, away from them
    assert not kept(far, 300, 295)
    assert kept(cut(True, [(230, 198, 370, 300)]), 300, 200)             # where the masks meet, the edge is theirs
    behind = cut(False, [(230, 150, 370, 210), (230, 230, 370, 300)])    # in front itself: nothing but their own pixels
    assert not kept(behind, 300, 220)


@pytest.mark.parametrize("same", [True, False])
def test_the_preview_forgets_the_render_when_other_people_are_chosen(monkeypatch, same):
    from roop import core
    told = [{"fields": {}, "face": None, "people": "then", "source": 0}]
    got = []
    preview = SimpleNamespace(initialize=lambda *a: None, _people_key=lambda: "then" if same else "now")
    preview.process_frame = lambda frame: got.append(preview.rendered_faces) or frame
    monkeypatch.setattr(core, "_preview_process_mgr", preview)
    core.live_swap(np.zeros((4, 4, 3), np.uint8), None, [], told)
    assert got == [told if same else None]


def test_a_repaired_range_forgets_whom_the_old_render_painted():
    def cache(frames):
        out = trajectory_cache.TrajectoryCache.build({f: [face(KPS)] for f in frames}, frame_start=0, total_frames=10)
        out.people = "same"
        out.painted = {f: {1: 0} for f in frames}
        return out
    piece = cache([4])
    assert set(cache(range(10)).patched(piece, 3, 6).painted) == {0, 1, 2, 4, 6, 7, 8, 9}


def test_a_quick_return_is_not_called_an_exit():
    from roop.temporal_state_machine import GONE_FRAMES, SwapState, swap_timeline
    seen = np.ones(60, bool)
    seen[20:20 + GONE_FRAMES + 1] = False
    zero = np.where(seen, 1.0, 0.0)
    line = swap_timeline(seen, zero, zero)
    assert not any(s == SwapState.EXIT_FADING for s in line.states[np.flatnonzero(seen)])
    assert any(s == SwapState.EXIT_FADING for s in line.states)


def test_a_face_that_leaves_just_before_a_cut_fades_too():
    """The trackers still saw a sliver of it on the shot's last two frames, but there was no face to paint any more."""
    from roop.temporal_state_machine import swap_timeline
    seen = np.arange(20) < 18
    line = swap_timeline(seen, point_visibility=np.where(seen, 1.0, 0.3), paintable=seen)
    assert (np.diff(line.opacity[13:18]) < 0).all() and line.opacity[13] == 1.0 and line.opacity[17] < 0.2
    there = swap_timeline(np.ones(20, bool), paintable=np.ones(20, bool))        # there up to the cut: no fade
    assert (there.opacity == 1.0).all()


def test_a_face_lost_in_a_hug_is_filled_in_without_a_chosen_person():
    from roop.procmgr_tracking import TrackingMixin
    it = TrackingMixin.__new__(type("M", (TrackingMixin,), {}))
    lost = SimpleNamespace(before=face(KPS), after=face(KPS + 4), share=0.5, shift=np.zeros(2))
    assert np.abs(it._face_between(lost, {})["kps"] - KPS - 2).max() < 1.0            # "swap all" binds nobody


# ── SAM 2: a person who comes in over the edge of the picture ────────────────────────────────────────────────
def _lane(box, area):
    from roop import samurai_sentry as ss
    start = ss._Found(1.0, np.asarray(box, float), 1.0, False, False, None)
    lane = ss._Lane(ss.Person(1, ss.BYSTANDER), ss._Note(10, None, None), start, 1, 50, area)
    lane.frame = 12
    return lane


@pytest.mark.parametrize("sighting, refused", [((105, 100, 200, 220), set()), (None, {0}), ((300, 100, 400, 220), {0})])
def test_a_person_who_grows_is_believed_where_the_finder_sees_them(sighting, refused):
    from roop import samurai_sentry as ss
    me = object.__new__(ss.SamuraiSentryTracker)
    me._seeds = {1: {} if sighting is None else {12: (np.array(sighting, float), 0.9)}, 0: {}}
    whole, other = np.array([100.0, 100, 200, 220]), np.array([260.0, 100, 360, 220])
    lane = _lane((150, 100, 200, 220), 50 * 120)                     # half of them was outside when they were first seen
    assert me._refuse_jumps([lane], [0], np.tile(whole, (1, 3, 1)), np.full((1, 3), 100 * 120.0),
                            np.zeros((1, 3, 1, 3)), [lane.kalman.predict()], [[(0, other)]]) == refused


def test_nobody_is_followed_from_a_frame_that_cuts_them_off():
    from roop import samurai_sentry as ss
    assert ss.in_picture((300, 200, 400, 320), (720, 1280)) == 1.0
    assert ss.in_picture((0, 200, 60, 320), (720, 1280)) < 0.7 * ss.in_picture((300, 200, 400, 320), (720, 1280))
    assert ss.in_picture((1190, 200, 1279, 320), (720, 1280)) < 0.7


# ── mask models look for ONE face in the crop; in a hug they took the neighbour's ────────────────────────────
@pytest.mark.parametrize("engine", ["mask_occluder", "mask_xseg"])
def test_a_mask_model_does_not_get_to_see_the_person_in_front(engine):
    from roop.procmgr_masking import MaskingMixin
    shown = []

    class Net:
        processorname = engine

        def Run(self, crop, *_a, **_k):
            shown.append(crop.copy())
            return np.zeros(crop.shape[:2], np.float32)

    class It(MaskingMixin):
        options, processors, _stab_active = SimpleNamespace(masking_text="", show_face_masking=False), (), False
        _tls = SimpleNamespace(frame_idx=0, cur_M=None)

        def _cur_mask_stab(self):
            return None
    crop = np.full((64, 64, 3), 200, np.uint8)
    crop[:, 32:] = (10, 20, 30)                                          # the person in front, on the right half
    front = np.zeros((64, 64), bool)
    front[:, 32:] = True
    one, before = face(KPS / 8), crop.copy()
    one["kps"] = None
    M = np.array([[1.0, 0, 0], [0, 1, 0]])
    It().process_mask(Net(), crop, crop.copy(), orig_frame=crop, target_face=one, M=M, defer_composite=True)
    one[fc.CUTOUT] = np.r_[[0, 0, 64, 64, 64, 64], rle_encode(front)["counts"]].astype(np.uint32)
    It().process_mask(Net(), crop, crop.copy(), orig_frame=crop, target_face=one, M=M, defer_composite=True)
    assert np.array_equal(shown[0], before) and np.array_equal(crop, before)
    assert (shown[1] == 200).all()                                       # covered with what the rest looks like


def _tilted(kps, degrees, shift=(0.0, 0.0)):
    a, c = np.radians(degrees), kps.mean(0)
    return (kps - c) @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) + c + shift


def _tilt(kps):
    return np.degrees(np.arctan2(*(kps[1] - kps[0])[::-1]))


@pytest.mark.parametrize("visible, off", [(1.0, 0.0), (0.4, 40.0)])
def test_in_blur_the_finder_says_where_the_face_is_and_the_points_say_how_it_is_tilted(visible, off):
    """A smeared face has no spot that a point could hold on to along the smear, but its tilt is seen well. The finder
    is the other way round. Behind a hand only the points know anything."""
    faces, points = {}, {}
    for f in range(40):
        blurred = 14 <= f < 26
        one = face(_tilted(KPS, 5.0, (40.0, 0.0)) if blurred else _tilted(KPS, 5.0), _sharp=8.0 if blurred else 40.0)
        found = _tilted(KPS, -7.0) if blurred else _tilted(KPS, 5.0)
        one[track_lock.RAW] = (np.float32(found), np.tile(np.float32(found), (22, 1))[:106],
                               np.r_[found.min(0) - 30, found.max(0) + 30].astype(np.float32))
        if blurred:
            one["_points_tracked"], points[f] = True, (visible, visible)
        faces[f] = [one]
    track_lock.apply(faces, {1: (0, LOOK)}, set(), 40, points={1: points})
    middle = np.asarray(faces[20][0]["kps"], float)
    assert np.allclose(middle.mean(0), KPS.mean(0) + (off, 0.0), atol=1.0)
    assert _tilt(middle) == pytest.approx(5.0, abs=1.0)
    box = np.asarray(faces[20][0]["bbox"], float).reshape(2, 2).mean(0)
    assert np.allclose(box, (_tilted(KPS, 5.0).min(0) + _tilted(KPS, 5.0).max(0)) / 2 + (off, 0.0), atol=6.0)


def test_how_far_the_head_is_turned_in_blur_comes_from_the_sharp_frames_around_it():
    """In a smear the finder sees every head from the front: the swapped face looked away and back again."""
    def turned(f):                                       # the nose wanders over the face
        kps = KPS.astype(float).copy()
        kps[2, 0] += f - 20.0
        return kps
    faces = {}
    for f in range(40):
        blurred = 14 <= f < 26
        found = turned(20 if blurred or f == 13 else f)      # just before it the finder is off already
        one = face(found, _sharp=6.0 if blurred else 39.0 if f == 13 else 40.0)
        one[track_lock.RAW] = (np.float32(found), one["landmark_2d_106"].copy(), one["bbox"].copy())
        if blurred:
            one["_points_tracked"] = True
        faces[f] = [one]
    track_lock.apply(faces, {1: (0, LOOK)}, set(), 40, points={1: {f: (1.0, 1.0) for f in range(14, 26)}})
    nose = [float((faces[f][0]["kps"][2] - faces[f][0]["kps"][:2].mean(0))[0]) for f in range(40)]
    assert np.allclose(nose, np.arange(40) - 20.0, atol=2.0)


# ── a whip pan: the mask models take a smeared face for a covered one, and the shutter may stay open long ───
def test_a_frame_two_further_on_is_no_neighbour(monkeypatch):
    """Only a smeared frame right beside a sharp one spoils it; across a hole in the records there is nothing beside it."""
    seen, real = {}, track_lock._smooth

    def spy(frames, *a, **k):
        seen["look"] = np.array(a[4])
        return real(frames, *a, **k)
    monkeypatch.setattr(track_lock, "_smooth", spy)

    def look(step):
        faces = {}
        for i in range(12):
            one = face(KPS, _sharp=5.0 if i == 6 else 40.0)
            one[track_lock.RAW] = (one["kps"].copy(), one["landmark_2d_106"], one["bbox"].copy())
            faces[i * step] = [one]
        track_lock.apply(faces, {1: (0, LOOK)}, set(), 12 * step)
        return seen["look"][5]
    assert look(1) < 0.1 and look(2) == 1.0


def _mask_of(engine, says, one):
    from roop.procmgr_masking import MaskingMixin

    class Net:
        processorname = engine

        def Run(self, crop, *_a, **_k):
            return np.full(crop.shape[:2], says, np.float32)

    class It(MaskingMixin):
        options, processors, _stab_active = SimpleNamespace(masking_text="", show_face_masking=False), (), False
        _tls = SimpleNamespace(frame_idx=0, cur_M=None)

        def _cur_mask_stab(self):
            return None
    crop = np.full((128, 128, 3), 200, np.uint8)
    return np.squeeze(It().process_mask(Net(), crop, crop.copy(), orig_frame=crop, target_face=one,
                                        M=np.array([[1.0, 0, 0], [0, 1, 0]]), defer_composite=True)[1])


@pytest.mark.parametrize("engine", ["mask_occluder", "mask_xseg"])
def test_a_smeared_face_that_nothing_covers_is_not_masked_away(engine):
    around = np.array([(64 + 34 * np.cos(a), 64 + 40 * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 106)], np.float32)

    def middle(**marks):
        one = face(KPS / 4, **marks)
        one["kps"], one["landmark_2d_106"] = None, around
        mask = _mask_of(engine, 1.0, one)
        assert mask[2, 2] == 1.0                                         # beside the face nothing changes
        return float(mask[60:68, 60:68].mean())
    assert middle(_sharpness=0.15, _visible_anchors=1.0) < 0.02
    assert middle(_sharpness=0.15, _visible_anchors=0.6) == 1.0          # something does cover it
    assert middle(_sharpness=0.15) == middle(_visible_anchors=1.0) == middle(_sharpness=0.6, _visible_anchors=1.0) == 1.0


def _hidden_for(first, last, frames=100, **filled):
    """A face that somebody covers more and more until nothing sees it for a while: its box shrinks on the way in."""
    faces = {}
    for f in range(frames):
        gone = first <= f < last
        one = face(KPS, _sharp=40.0, **({"_interpolated": True, **filled} if gone else {}))
        late = max(0.0, 1 - min(abs(f - first), abs(f - last + 1)) / 5)
        one["bbox"] = np.r_[one["bbox"][:1], one["bbox"][1] + 40 * late, one["bbox"][2:]].astype(np.float32)
        one[track_lock.RAW] = (one["kps"].copy(), one["landmark_2d_106"], one["bbox"].copy())
        faces[f] = [one]
    return faces


def test_a_face_hidden_for_long_keeps_its_size():
    """The curve through both sides, carried on over 40 frames, made a box of a tenth of its height; no cut-out fits that."""
    faces = _hidden_for(30, 70)
    track_lock.apply(faces, {1: (0, LOOK)}, set(), 100)
    high = np.array([faces[f][0]["bbox"][3] - faces[f][0]["bbox"][1] for f in range(100)])
    assert high.min() > 80 and high.max() < 170                          # 150 in the open, 110 at the edge and falling


@pytest.mark.parametrize("share, degrees", [(1.0, 8.0), (0.5, 0.0)])
def test_the_points_count_on_a_frame_the_finder_missed(share, degrees):
    """...but not where they fade out: half of that is the guess drawn between two sightings."""
    faces = _hidden_for(30, 70)
    for f in range(30, 70):
        faces[f][0]["kps"], faces[f][0]["_points_tracked"] = _tilted(KPS, 8.0), share
        faces[f][0]["landmark_2d_106"] = np.tile(faces[f][0]["kps"], (22, 1))[:106]
    track_lock.apply(faces, {1: (0, LOOK)}, set(), 100, points={1: {f: (0.4, 0.4) for f in range(30, 70)}})
    assert abs(_tilt(faces[50][0]["kps"]) - _tilt(KPS) - degrees) < 0.5


@pytest.mark.parametrize("open_for", [0.5, 1.0, 1.8])
def test_a_swap_is_smeared_as_long_as_the_picture_is(open_for):
    import cv2
    from roop import motion_blur as mb
    rng = np.random.default_rng(5)
    sharp = cv2.GaussianBlur(np.repeat(np.repeat(rng.integers(40, 215, (30, 30, 3)), 8, 0), 8, 1).astype(np.float32), (0, 0), 1.5)
    speed = (44.0, 6.0)
    plate = np.mean([cv2.warpAffine(sharp, np.float32([[1, 0, t * speed[0]], [0, 1, t * speed[1]]]), (240, 240), borderMode=cv2.BORDER_REPLICATE)
                     for t in np.linspace(-0.5, 0.5, 81) * open_for], axis=0).astype(np.float32)
    got = mb.follow_motion(sharp, plate, np.ones((240, 240), np.float32), speed, 0.2)
    across = np.abs(np.diff(got, axis=1)).mean() / np.abs(np.diff(plate, axis=1)).mean()
    assert 0.75 < across < 1.35


def test_a_picture_without_detail_does_not_ask_for_an_endless_smear():
    from roop import motion_blur as mb
    ramp = np.repeat(np.linspace(100, 120, 240, dtype=np.float32)[:, None, None], 240, 1).repeat(3, 2)
    rng = np.random.default_rng(8)                                       # it was 17.7 frames, 780 pixels of blur
    a, b = (ramp + rng.normal(0, 0.2, ramp.shape).astype(np.float32) for _ in range(2))
    assert 0.0 <= mb._smear(a, b, np.ones((240, 240), np.float32), 44.0, 0.0) < 3.0


def test_a_whole_smear_of_bad_sightings_does_not_turn_the_head():
    from roop.temporal_smoother import BidirectionalRTSSmoother
    from roop.trajectory_cache import template_points
    frames, true = np.arange(40), np.linspace(-20.0, 20.0, 40)
    pose, look = np.column_stack([true, np.zeros((40, 2))]), np.ones(40)
    pose[15:27, 0] += 12.0                                                   # the finder, wrong the same way in every one
    look[15:27] = 0.05
    kps = np.repeat(template_points()[None] + 200.0, 40, 0)
    turned = BidirectionalRTSSmoother().smooth(frames, kps, np.ones(40), pose, look=look).pose[:, 0]
    assert np.abs(turned - true).max() < 0.1
    # nothing better on one side: they are all there is
    look[:15] = 0.05
    assert np.isfinite(BidirectionalRTSSmoother().smooth(frames, kps, np.ones(40), pose, look=look).pose).all()


def test_one_worthless_sighting_does_not_split_a_long_gap():
    from roop.temporal_smoother import BidirectionalRTSSmoother
    from roop.trajectory_cache import template_points
    shift = np.zeros((40, 1, 2))
    shift[:, 0, 0] = np.r_[np.arange(10) ** 2 * 0.8, np.zeros(20), np.full(10, 100.0)]
    quality = np.r_[np.ones(10), np.zeros(20), np.ones(10)]
    paths = []
    for some in (0.0, 5e-5):
        quality[20] = some
        paths.append(BidirectionalRTSSmoother().smooth(np.arange(40), template_points()[None] + 100.0 + shift, quality).kps)
    assert np.abs(paths[0] - paths[1]).max() < 1.0


@pytest.mark.parametrize("visible, widened", [(None, True), (1.0, True), (0.6, False)])
def test_a_covered_face_is_not_taken_for_a_mask_that_is_too_small(visible, widened):
    """Behind a hand a small mask is right: widened to the whole face, the swap was painted onto the fingers."""
    from types import SimpleNamespace
    from roop.procmgr_masking import MaskingMixin

    class Render(MaskingMixin):
        def __init__(self):
            self.options = SimpleNamespace(masking_text="", show_face_masking=False)
            self._stab_active, self._tls = False, SimpleNamespace(frame_idx=0, cur_M=None)
            self.processors = [SimpleNamespace(processorname="mask_occluder")]

        def _temporal_engine(self, _name):
            return None

    frame = np.full((256, 256, 3), 90, np.uint8)
    face = Face(kps=np.array([[95, 110], [161, 110], [128, 145], [100, 180], [156, 180]], np.float32), det_score=0.9)
    if visible is not None:
        face["_visible_anchors"] = visible
    covered = np.ones((256, 256), np.float32)
    covered[70:110, 70:186] = 0.0                                             # only the eyes show
    engine = SimpleNamespace(processorname="mask_xseg", Run=lambda *_a, **_k: covered.copy())
    _, mask = Render().process_mask(engine, frame, frame.copy(), target_face=face, M=np.float32([[1, 0, 0], [0, 1, 0]]))
    assert (float(np.squeeze(mask)[150:170, 118:138].mean()) < 0.5) is widened


def test_the_few_points_of_a_long_cover_still_place_the_face():
    """They count little but are right: a face that moves behind somebody is not drawn straight across."""
    from roop.temporal_smoother import BidirectionalRTSSmoother
    from roop.trajectory_cache import template_points
    frames = np.arange(60)
    shift = np.zeros((60, 1, 2))
    shift[:, 0, 0] = 30.0 * np.sin(np.pi * np.clip((frames - 15) / 30.0, 0, 1)) ** 2
    kps = template_points()[None] + 100.0 + shift
    quality = np.where((frames >= 15) & (frames < 45), 0.07, 1.0)
    path = BidirectionalRTSSmoother().smooth(frames, kps, quality, look=np.ones(60)).kps
    assert np.abs(path - kps).max() < 5.0                                     # it was 30


@pytest.mark.parametrize("speed", [100.0, 1000.0])
def test_the_blur_of_a_very_fast_face_stays_cheap(speed, monkeypatch):
    """One shifted copy for every 7 pixels of the smear cost up to 48 ms a face."""
    import cv2
    from roop import motion_blur as mb
    rng, moved, warp = np.random.default_rng(2), [], cv2.warpAffine
    plate = cv2.GaussianBlur(rng.uniform(0, 255, (512, 512, 3)).astype(np.float32), (0, 0), 3)
    monkeypatch.setattr(cv2, "warpAffine", lambda img, *a, **k: moved.append(img.size) or warp(img, *a, **k))
    mb.follow_motion(plate.copy(), mb.line_blur(plate, speed, 0.0, np.inf), np.ones((512, 512), np.float32), (speed, 5.0), 0.2)
    assert sum(moved) / plate.size < 40


def test_a_long_smear_is_one_even_line():
    from roop import motion_blur as mb
    dot = np.zeros((41, 401, 1), np.float32)
    dot[20, 200] = 1000.0
    line = mb.line_blur(dot, 200.0, 0.0, np.inf).reshape(41, 401)
    assert abs(line.sum() - 1000.0) < 5 and np.abs(line[20, 105:296] - 5.0).max() < 1.1 and line[20, :95].max() < 0.1


def test_nothing_is_painted_beyond_the_edge_of_the_face_picture():
    """A big head at the top of the frame: the soft edge of the mask reaches past the crop, where its last row was repeated."""
    import threading
    import types
    from roop.procmgr_masking import MaskingMixin

    class Paster(MaskingMixin):
        def __init__(self):
            self.options = types.SimpleNamespace(blend_ratio=1.0, show_face_area_overlay=False, mask_flow_warp=False)
            self._tls = threading.local()
    plate = np.full((600, 600, 3), 10, np.uint8)
    crop = np.full((256, 256, 3), 10, np.uint8)
    crop[:, 100:156] = 200                                                # reaches the first row of the crop
    M = np.array([[256 / 400, 0, -64.0], [0, 256 / 400, -64.0]], np.float32)       # the crop covers 100..500
    out = Paster().paste_upscale(crop, crop, M, plate.copy(), 1, [0, 0, 0, 0, 20.0, 10.0])
    assert out[300, 300].min() > 180                                       # the face itself is there
    assert np.abs(out[:99].astype(int) - 10).max() <= 1 and np.abs(out[502:].astype(int) - 10).max() <= 1
