"""Tracking stage 5B: what is painted stays steady from frame to frame (order, colour, sharpness, source, preview)."""
import sys
from pathlib import Path

import numpy as np
import pytest

APP = Path(__file__).resolve().parents[1]
for _p in (str(APP), str(APP / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from insightface.app.common import Face  # noqa: E402
from roop import face_contact, foreground_cutout as fc  # noqa: E402
from roop.samurai_sentry import BYSTANDER, TARGET, TrackedFace, rle_encode  # noqa: E402

H, W = 360, 640
ANNA, BEN = np.eye(4, dtype=np.float32)[:2]
BOX_A, BOX_B = (200, 80, 340, 270), (300, 80, 440, 270)      # they share the columns 300 to 340


def load_tests(loader, tests, pattern):
    from tests.unittest_shim import load_tests_for
    return load_tests_for(globals())


# ── who is in front ──────────────────────────────────────────────────────────────────────────────────
def face(tid, box, look, **more):
    x0, y0, x1, y1 = box
    kps = np.array([(x0 + .3 * (x1 - x0), y0 + .4 * (y1 - y0)), (x0 + .7 * (x1 - x0), y0 + .4 * (y1 - y0)),
                    (x0 + .5 * (x1 - x0), y0 + .6 * (y1 - y0)), (x0 + .35 * (x1 - x0), y0 + .8 * (y1 - y0)),
                    (x0 + .65 * (x1 - x0), y0 + .8 * (y1 - y0))], np.float32)
    return Face(bbox=np.array(box, np.float32), kps=kps, det_score=0.9, embedding=look, _track_id=tid, **more)


def seen(person, role, x0, x1, coasted=False):
    mask = np.zeros((H, W), bool)
    mask[80:270, x0:x1] = True
    return TrackedFace(0, person, role, None, np.array((x0, 80, x1, 270), float), 0.9, False, coasted, rle_encode(mask))


def kiss(edge, n=30, ben_swapped=False, **more):
    """Anna reaches to `edge`, Ben starts there: 300 = Ben covers all they share, 340 = Anna does."""
    edge = np.broadcast_to(edge, n)
    faces = {f: [face(1, BOX_A, ANNA), face(2, BOX_B, BEN)] for f in range(n)}
    masks = {f: {1: seen(1, TARGET, 200, edge[f]), 2: seen(2, TARGET if ben_swapped else BYSTANDER, edge[f], 440, **more)}
             for f in range(n)}
    fc.mark(faces, {1: (0, ANNA), 2: (1 if ben_swapped else None, BEN)}, None, n, masks, (H, W), zorder=True)
    return faces


def in_front(faces, f):
    """Is Anna in front of Ben on this frame?"""
    return {int(tid): bool(front) for tid, front, _ in faces[f][0][fc.CONTACT]}[2]


def paint(faces, f, colours=(200, 120)):
    """A frame painted by swaps that run 50 pixels over their faces, each over the one before, as the render does it."""
    plate = np.full((H, W, 3), 50, np.uint8)
    out = plate.copy()
    pending = [x for x in faces[f] if x.get("_swapped", True)]
    for i in fc.paint_order(pending, list(range(len(pending)))):
        kept = fc.before_painting(out, pending[i])
        x0, x1 = (int(v) for v in pending[i]["bbox"][[0, 2]])
        out[60:290, x0 - 50:x1 + 50] = colours[i]
        fc.after_painting(out, kept)
    return out


def test_a_person_in_front_is_cut_out_without_one_flip_in_thirty_frames():
    rng = np.random.default_rng(3)
    edge = 305 + rng.integers(-5, 6, 30)                         # Ben covers most of what they share, with rough edges
    faces = kiss(edge)
    assert [in_front(faces, f) for f in range(30)] == [False] * 30
    for f in range(30):
        faces[f][1]["_swapped"] = False
        row = paint(faces, f)[170, :, 0]
        assert (row[edge[f]:440] == 50).all() and (row[150:edge[f] - 6] == 200).all()    # two cells of border
        assert (np.diff(row[150:edge[f] + 1].astype(int)) <= 0).all()                    # and one soft step


def test_the_order_holds_through_a_tie_and_through_single_wrong_frames():
    edge = np.full(30, 303)
    edge[10:20] = 320                                            # cheek to cheek: the pixels say nothing
    edge[[5, 25]] = 337                                          # one bad mask each
    assert [in_front(kiss(edge), f) for f in range(30)] == [False] * 30


def test_the_order_changes_once_when_they_really_change_places():
    order = [in_front(kiss(np.r_[np.full(15, 303), np.full(15, 337)]), f) for f in range(30)]
    assert order == [False] * 15 + [True] * 15


@pytest.mark.parametrize("share,visible,size,want", [
    (0.05, -0.5, 0.4, False),                                    # her points vanish where they touch: she is behind
    (0.05, 0.5, -0.4, True),
    (0.05, np.nan, 0.4, True),                                   # nothing but size left: the larger face is nearer
    (0.6, -0.5, -0.4, True),                                     # pixels come first
])
def test_what_decides_when_pixels_do_not(share, visible, size, want):
    n = 12
    got = face_contact.front_order(np.full(n, share), np.full(n, visible), np.full(n, size))
    assert got.tolist() == [want] * n


def test_two_swapped_faces_each_keep_their_own_pixels_and_the_front_one_has_the_soft_edge():
    for edge, front in ((305, 1), (335, 0)):
        faces = kiss(edge, ben_swapped=True)
        assert in_front(faces, 4) is (front == 0)
        row = paint(faces, 4)[170, :, 0].astype(int)
        assert (row[200:edge - 4] == 200).all() and (row[edge + 4:440] == 120).all()
        rim = row[edge - 4:edge + 4]
        assert set(rim[:4] if front == 0 else rim[4:]) == {200 if front == 0 else 120}     # nothing taken from the front one
        order = fc.paint_order(faces[4], [front, 1 - front])
        assert order == [1 - front, front]


def test_a_mask_that_was_only_carried_on_counts_while_that_person_is_in_front():
    faces = {f: [face(1, BOX_A, ANNA), face(2, BOX_B, BEN)] for f in range(20)}
    masks = {f: {1: seen(1, TARGET, 200, 303), 2: seen(2, BYSTANDER, 303, 440, coasted=8 <= f < 11)} for f in range(20)}
    fc.mark(faces, {1: (0, ANNA), 2: (None, BEN)}, None, 20, masks, (H, W), zorder=True)
    assert all(fc.CUTOUT in faces[f][0] for f in range(20))


def test_people_apart_get_no_order_and_the_setting_brings_the_old_way_back():
    faces = {f: [face(1, (20, 80, 160, 270), ANNA), face(2, BOX_B, BEN)] for f in range(5)}
    masks = {f: {1: seen(1, TARGET, 20, 160), 2: seen(2, BYSTANDER, 300, 440)} for f in range(5)}
    fc.mark(faces, {1: (0, ANNA), 2: (None, BEN)}, None, 5, masks, (H, W), zorder=True)
    assert not any(fc.CONTACT in x or fc.CUTOUT in x for some in faces.values() for x in some)
    faces = {f: [face(1, BOX_A, ANNA), face(2, BOX_B, BEN)] for f in range(5)}
    masks = {f: {1: seen(1, TARGET, 200, 335), 2: seen(2, BYSTANDER, 335, 440)} for f in range(5)}
    fc.mark(faces, {1: (0, ANNA), 2: (None, BEN)}, None, 5, masks, (H, W), zorder=False)
    assert all(fc.CUTOUT in faces[f][0] and fc.CONTACT not in faces[f][0] for f in range(5))


def compositor(paints):
    """The real compositing of a frame with a stand-in for the swap of one face."""
    import threading
    from types import SimpleNamespace
    from roop import procmgr_masking
    from roop.ProcessMgr import ProcessMgr
    pm = object.__new__(ProcessMgr)
    pm._tls = threading.local()
    pm._tls.frame_idx = 4
    pm._dispatch_epoch = 1
    pm.options = SimpleNamespace(show_face_area_overlay=False)

    def process_face(source, x, frame, plate=None, region=None):
        matte = np.zeros(frame.shape[:2], np.float32)
        x0, x1 = (int(v) for v in x["bbox"][[0, 2]])
        matte[60:290, x0 - 50:x1 + 50] = 1.0
        if region is not None:
            region.trim_frame(matte)
        paints.append((int(x["_track_id"]), matte))
        frame[:] = np.rint(frame + (200 - 80 * source - frame.astype(np.float32)) * matte[..., None]).astype(np.uint8)
        return frame
    pm.process_face = process_face
    return pm


@pytest.mark.parametrize("edge,front", [(305, 2), (335, 1)])
def test_the_render_paints_the_nearer_of_two_swapped_faces_last_and_cuts_neither_in_half(edge, front):
    faces = kiss(edge, ben_swapped=True)[4]
    faces[2 - front]["bbox"][3] += 40                            # the one behind is larger, so size alone gets it wrong
    paints, plate = [], np.full((H, W, 3), 50, np.uint8)
    out = compositor(paints)._composite_faces([(0, faces[0]), (1, faces[1])], plate, plate.copy())
    assert [tid for tid, _ in paints] == [3 - front, front]
    row = out[170, :, 0]
    assert (row[200:edge - 4] == 200).all() and (row[edge + 4:440] == 120).all()


def test_a_bystander_behind_does_not_take_a_bite_out_of_the_swap():
    faces = kiss(335)[4]
    plate = np.full((H, W, 3), 50, np.uint8)
    out = compositor([])._composite_faces([(0, faces[0])], plate, plate.copy(), [faces[1]])
    assert (out[170, 200:332, 0] == 200).all() and (out[80:270, 339:440] == 50).all()
    # in front the bystander keeps, besides every pixel seen, what the face outlines give them, as before
    faces = kiss(305)[4]
    out = compositor([])._composite_faces([(0, faces[0])], plate, plate.copy(), [faces[1]])
    assert (out[80:270, 305:440] == 50).all()


# ── sharpness ────────────────────────────────────────────────────────────────────────────────────────
def burst():
    """Sharpness of a face against its usual one, through a fast move that smears it."""
    ratio = np.ones(40)
    ratio[15:25] = [0.7, 0.3, 0.1, 0.06, 0.05, 0.05, 0.07, 0.12, 0.35, 0.8]
    return ratio


@pytest.mark.parametrize("user", (1.0, 0.8))
def test_the_restorer_fades_down_and_back_in_small_steps(user):
    from roop import enhance_blend as eb
    weight = np.array([eb.restorer_weight(user, s) for s in eb.steady_sharpness(burst())])
    assert np.abs(np.diff(weight)).max() <= 0.15 + 1e-9
    assert weight.min() == pytest.approx(0.15) and weight[0] == weight[-1] == user
    low = int(np.argmin(weight))
    assert (np.diff(weight[:low + 1]) <= 1e-12).all() and (np.diff(weight[low:]) >= -1e-12).all()


def test_the_usual_wobble_of_a_clear_face_does_not_touch_the_restorer():
    from roop import enhance_blend as eb
    ratio = 0.85 + 0.2 * np.sin(np.arange(60) * 0.7)             # 0.65 to 1.05, as measured on ordinary clips
    assert all(eb.restorer_weight(1.0, s) == 1.0 for s in eb.steady_sharpness(ratio))
    assert np.isfinite(eb.steady_sharpness(np.full(5, np.nan))).all()
    assert eb.restorer_weight(0.1, 0.0) == 0.1                   # already under the floor: the user's value stays


def edges(size=96):
    rng = np.random.default_rng(5)
    return np.repeat(np.repeat(rng.integers(40, 215, (size // 4, size // 4, 3)), 4, 0), 4, 1).astype(np.float32)


def test_a_swap_is_blurred_along_the_motion_as_far_as_the_picture_is():
    from roop import motion_blur as mb
    sharp, matte = edges(), np.ones((96, 96), np.float32)
    plate = mb.apply_motion_blur(sharp, mb.shutter_kernel(10.0, 0.0))
    got = mb.follow_motion(sharp, plate, matte, (20.0, 0.0), 0.2)
    across = np.abs(np.diff(got, axis=1)).mean() / np.abs(np.diff(plate, axis=1)).mean()
    down = np.abs(np.diff(got, axis=0)).mean() / np.abs(np.diff(plate, axis=0)).mean()
    assert 0.8 < across < 1.25 and 0.8 < down < 1.25
    # already as soft as the picture, a face that stands still, or a clear picture: nothing happens
    for args in ((plate, plate, matte, (20.0, 0.0), 0.2), (sharp, plate, matte, (0.4, 0.0), 0.2),
                 (sharp, sharp, matte, (20.0, 0.0), 1.0)):
        assert mb.follow_motion(*args) is args[0]


def test_the_blur_grows_without_steps():
    from roop import motion_blur as mb
    sharp = edges()
    made = [mb.apply_motion_blur(sharp, mb.shutter_kernel(length, 0.3 * length)) for length in np.arange(0, 12, 0.25)]
    change = [np.abs(b - a).mean() for a, b in zip(made, made[1:])]
    assert max(change) < 0.12 * np.abs(made[-1] - made[0]).mean()
    assert mb.shutter_kernel(500.0, 0.0).shape[0] <= mb.DEFAULT_MAX_KERNEL_SIZE


# ── colour ───────────────────────────────────────────────────────────────────────────────────────────
KPS = np.array([(98, 131), (157, 131), (128, 164), (104, 210), (152, 210)], np.float32)      # about the 256 px template


def skin(light=0.0):
    """A face crop with shading, eyes and a mouth, and what a swapper with another skin makes of it."""
    y, x = np.mgrid[0:256, 0:256].astype(np.float32)
    crop = np.stack([110 + 0.10 * x, 140 + 0.12 * x - 0.05 * y, 185 + 0.14 * x - 0.06 * y], -1)
    crop += np.random.default_rng(2).normal(0, 3, crop.shape)
    for cx in (98, 157):
        crop[(x - cx) ** 2 + 3 * (y - 131) ** 2 < 150] = (60, 60, 70)
    crop[(x - 128) ** 2 / 6 + (y - 210) ** 2 < 90] = (90, 80, 170)
    return np.clip(crop + light, 0, 255).astype(np.uint8)


def swapped(crop):
    return np.clip(crop.astype(np.float32) * (1.08, 0.95, 0.90) + (6, 4, -10), 0, 255).astype(np.uint8)


def cheeks(crop):
    import cv2
    lab = cv2.cvtColor(np.concatenate([crop[150:180, 60:85], crop[150:180, 170:195]], 1).astype(np.float32) / 255,
                       cv2.COLOR_BGR2LAB)
    return lab.reshape(-1, 3).mean(0)


def grade(crop, tone, weight, mode, made=None):
    from types import SimpleNamespace
    import roop.globals as g
    from roop import temporal_color as tc
    from roop.procmgr_color import ColorTransferMixin
    swap = swapped(crop if made is None else made)
    M = np.array([[1, 0, 0], [0, 1, 0]], np.float32)
    cover = None if tone is None else tc.find_cover(crop, tone, weight, KPS, M)
    old, g.color_transfer_mode = getattr(g, "color_transfer_mode", None), mode
    try:
        return type("Colour", (ColorTransferMixin,), {})().apply_color_transfer(swap, crop if cover is None else cover.target, cover=cover)
    finally:
        g.color_transfer_mode = old


@pytest.mark.parametrize("mode", ("lct", "rct", "mkl"))
@pytest.mark.parametrize("light", (0.0, -18.0))
def test_a_yellow_banana_over_half_the_face_does_not_change_the_cheeks(mode, light):
    from roop import temporal_color as tc
    tone = tc.face_tone(skin(), KPS)
    clean = skin(light)
    covered = clean.copy()
    covered[141:] = (30, 225, 250)                               # 45 % of the crop
    covered[150:180, 60:85], covered[150:180, 170:195] = clean[150:180, 60:85], clean[150:180, 170:195]
    want = cheeks(grade(clean, None, 0.0, mode))
    # a swapper that paints skin over the banana, as it mostly does, and one that paints the banana again
    assert np.linalg.norm(cheeks(grade(covered, None, 0.0, mode, clean)) - want) > 5.0          # what happened before
    for made in (clean, covered):
        assert np.linalg.norm(cheeks(grade(covered, tone, 1.0, mode, made)) - want) <= 1.5


@pytest.mark.parametrize("mode", ("lct", "rct", "mkl"))
def test_another_face_beside_it_does_not_make_the_swap_brighter(mode, monkeypatch):
    """The two pictures must be measured at the same pixels: a bright face at the edge made the swap too bright."""
    from roop import temporal_color as tc
    y, x = np.mgrid[0:256, 0:256]
    clean = skin()
    clean[(x - 128) ** 2 / 0.6 + (y - 140) ** 2 > 105 ** 2] = (12, 12, 14)
    clean[(x < 50) & (y > 60)] = (150, 175, 245)                 # there all the time
    crop = clean.copy()
    crop[190:, 100:156] = (30, 225, 250)
    monkeypatch.setitem(globals(), "swapped", lambda made: (made * 0.98 + 3).astype(np.uint8))
    out = grade(crop, tc.face_tone(clean, KPS), 1.0, mode)
    want = grade(clean, None, 0.0, mode)
    assert np.abs(cheeks(out) - cheeks(want)).max() <= 0.8


def test_an_uncovered_face_is_graded_from_itself():
    from roop import temporal_color as tc
    clean = skin()
    a, b = grade(clean, None, 0.0, "lct"), grade(clean, tc.face_tone(clean, KPS), 1.0, "lct")
    assert np.abs(a.astype(int) - b).mean() < 0.6


# ── which source face ────────────────────────────────────────────────────────────────────────────────
def test_a_head_that_wavers_around_a_boundary_keeps_its_source():
    from roop.pose_source_selector import steady_pose
    yaw = np.where(np.arange(40) % 2, 31.0, 29.0)
    pose = np.stack([yaw, np.zeros(40), np.zeros(40)], 1)
    held = steady_pose(pose, np.zeros(40, bool), 6.0)
    assert len(set((held[:, 0] > 30.0).tolist())) == 1
    turn = np.stack([np.linspace(0, 80, 40), np.zeros(40), np.zeros(40)], 1)
    held = steady_pose(turn, np.zeros(40, bool), 6.0)
    assert np.count_nonzero(np.diff(held[:, 0] > 30.0)) == 1 and np.abs(held - turn).max() <= 6.0 + 1e-6


def test_the_source_is_held_while_the_face_is_covered_or_smeared():
    from roop.pose_source_selector import steady_pose
    pose = np.zeros((30, 3))
    pose[10:20, 0] = 70.0
    frozen = np.zeros(30, bool)
    frozen[8:22] = True
    assert (steady_pose(pose, frozen, 6.0) == 0).all()
    late = np.zeros(30, bool)
    late[:12] = True                                             # covered from the start: the first clear look counts
    assert (steady_pose(pose, late, 6.0)[:12, 0] == 70.0).all()
    assert steady_pose(pose, late, 6.0, starts=[5])[:, 0][[0, 4, 5, 11]].tolist() == [0.0, 0.0, 70.0, 70.0]
    assert np.array_equal(steady_pose(pose, frozen, 0.0), pose)  # 0 turns it off


# ── what the lock step notes on each face for the render ─────────────────────────────────────────────
def locked(faces, n, **more):
    from roop import track_lock
    track_lock.apply(faces, {1: (0, None)}, set(), n, **more)
    return [faces[f][0] for f in range(n)]


def moving(n, speed=9.0, **more):
    from test_rts_hysteresis import five_points
    from test_track_lock import record
    centre = np.stack([200.0 + speed * np.arange(n), np.full(n, 240.0)], 1)
    return {f: [record(k, **more)] for f, k in enumerate(five_points(centre, 0.0))}


def test_a_blurred_moving_face_carries_its_speed_and_fades_its_restorer():
    from roop.enhance_blend import restorer_weight
    faces = moving(60)
    for f in range(28, 33):
        faces[f][0]["_sharp"] = 5.0
    got = locked(faces, 60)
    share = np.array([restorer_weight(0.8, x.get("_sharpness", 1.0)) for x in got])
    assert share[30] == pytest.approx(0.15) and share[0] == share[-1] == 0.8 and "_sharpness" not in got[5]
    assert np.abs(np.diff(share)).max() <= 0.15 + 1e-6
    assert got[30]["_velocity"] == pytest.approx((9.0, 0.0), abs=0.3)


def test_a_soft_hand_over_a_still_face_is_not_a_blur():
    faces = moving(60, speed=0.0)
    for f in range(20, 40):
        faces[f][0]["_sharp"] = 30.0
    got = locked(faces, 60, points={1: {f: (0.9, 0.5) for f in range(20, 40)}})
    assert all("_sharpness" not in x for x in got)


def test_the_clean_colours_are_handed_to_the_covered_frames_only():
    faces = moving(60, speed=0.0)
    for f in range(60):
        faces[f][0]["_tone"] = np.full((16, 16, 3), 200 if 20 <= f < 40 else 90, np.uint8)
    got = locked(faces, 60, points={1: {f: (0.9, 0.5) for f in range(20, 40)}})
    assert all((x["_clean_tone"] == 90).all() for x in got if "_clean_tone" in x)
    # there in full on the first covered frame and gone without a step: it comes in before and fades out after
    weight = np.array([x.get("_clean_weight", 0.0) for x in got])
    assert (weight[20:40] == 1.0).all() and np.abs(np.diff(weight)).max() < 0.25 and weight[0] == weight[59] == 0.0
    assert (np.diff(weight[:21]) >= 0).all() and (np.diff(weight[39:]) <= 0).all()
    assert not any("_tone" in x for x in got)


@pytest.mark.parametrize("mode", ("lct", "rct", "mkl"))
def test_the_correction_comes_in_without_a_step(mode):
    from roop import temporal_color as tc
    clean = skin()
    tone, covered = tc.face_tone(clean, KPS), clean.copy()
    covered[141:] = (30, 225, 250)
    made = [cheeks(grade(covered, tone, w, mode, clean)) for w in np.linspace(0, 1, 9)]
    whole = np.linalg.norm(made[-1] - made[0])
    assert max(np.linalg.norm(b - a) for a, b in zip(made, made[1:])) < 0.35 * whole
    assert np.linalg.norm(made[0] - cheeks(grade(covered, None, 0, mode, clean))) < 0.02 * whole


def test_the_source_angles_wait_for_a_clear_look():
    from test_rts_hysteresis import five_points
    from test_track_lock import record
    kps = five_points(np.tile((300.0, 240.0), (60, 1)), 0.0)
    faces = {f: [record(k)] for f, k in enumerate(kps)}
    assert all(x["_source_pose"].shape == (3,) for x in locked(faces, 60))


@pytest.mark.parametrize("key", ["VELOCITY_MOTION_BLUR", "ENHANCER_ATTENUATION", "OCCLUSION_COLOR_LOCK"])
def test_each_protection_can_be_turned_off(monkeypatch, key):
    monkeypatch.setenv("ROOP_" + key, "0")
    monkeypatch.setenv("ROOP_SOURCE_ANGLE_HYSTERESIS", "0")
    faces = moving(60)
    for f in range(28, 33):
        faces[f][0].update(_sharp=5.0, _tone=np.zeros((16, 16, 3), np.uint8))
    got = locked(faces, 60, points={1: {30: (0.9, 0.5)}})
    gone = {"VELOCITY_MOTION_BLUR": "_velocity", "OCCLUSION_COLOR_LOCK": "_clean_tone"}.get(key)
    assert "_source_pose" not in got[30] and (gone is None or gone not in got[30])


# ── the paste ────────────────────────────────────────────────────────────────────────────────────────
def pasted(target_face, blend_ratio=1.0, gate=None, smear=0.0):
    import threading
    from types import SimpleNamespace
    from roop import procmgr_masking as pm

    class Paste(pm.MaskingMixin):
        def __init__(self):
            self.options = SimpleNamespace(show_face_area_overlay=False, blend_ratio=blend_ratio)
            self._tls, self._enhance_gate = threading.local(), gate
    y, x = np.mgrid[0:512, 0:512]
    fake = np.repeat(np.uint8(128 + 60 * ((x // 32 + y // 32) % 2))[..., None], 3, 2)
    restored = np.repeat(np.uint8(60 + 60 * ((x // 32 + y // 32) % 2))[..., None], 3, 2)
    frame = np.full((480, 640, 3), 110, np.uint8)
    if smear:                                                    # the camera saw the same pattern in motion
        from roop.motion_blur import line_blur
        frame = line_blur(np.repeat(np.float32(80 + 60 * ((x // 14 + y // 14) % 2))[:480, :, None], 3, 2), smear, 0.0)
        frame = np.pad(frame, ((0, 0), (0, 128), (0, 0)), mode="edge").astype(np.uint8)
    s = 512 * 0.8 / 230.0
    M = np.array([[s, 0, 256 - s * 320], [0, s, 256 - s * 240]], np.float32)
    a = np.linspace(0, 2 * np.pi, 106, endpoint=False)
    lm = np.stack([320 + 105 * np.cos(a), 240 + 125 * np.sin(a)], 1).astype(np.float32)
    return Paste().paste_upscale(fake, restored, M, frame, 1, [0, 0, 0, 0, 25.0, 10.0], face_landmarks=lm,
                                 target_face=target_face)[200:280, 280:360].astype(float)


def test_the_paste_fades_the_restorer_and_blurs_along_the_movement():
    from roop.enhance_gate import EnhanceGate
    base = {"bbox": np.array([215, 115, 425, 365], np.float32)}
    clear, smeared = pasted(base), pasted({**base, "_sharpness": 0.2})
    assert smeared.mean() - clear.mean() == pytest.approx(0.85 * 68, abs=3)         # 15 % of the restorer is left
    moved = pasted({**base, "_sharpness": 0.3, "_velocity": (24.0, 0.0)}, smear=12.0)
    still = pasted({**base, "_sharpness": 0.3}, smear=12.0)
    across, along = (lambda p: np.abs(np.diff(p, axis=0)).max()), (lambda p: np.abs(np.diff(p, axis=1)).max())
    assert along(moved) < 0.4 * along(still) and across(moved) > 0.8 * across(still)
    # a face just above the size limit gets a part of the restorer, one well above it all of it
    small = pasted(base, gate=EnhanceGate(200)).mean()
    assert clear.mean() < small < clear.mean() + 60 and pasted(base, gate=EnhanceGate(100)).mean() == clear.mean()


def test_the_size_limit_of_the_restorer_has_no_step():
    from roop.enhance_gate import EnhanceGate
    gate = EnhanceGate(100)
    share = [gate.share({"bbox": (0, 0, s, s + 30)}) for s in range(90, 130)]
    assert share[0] == share[10] == 0.0 and share[-1] == 1.0 and max(np.diff(share)) < 0.08
    assert [gate.should_skip({"bbox": (0, 0, s, s + 30)}, 1, fade=True) for s in (90, 110, 90, 110)] == [True, False] * 2


def test_the_bypass_of_the_restorer_has_no_step():
    from roop.smart_restorer_bypass import restorer_share
    share = [restorer_share({"bbox": (0, 0, 200, h)}, 320.0) for h in range(310, 380)]
    assert share[0] == share[10] == 0.0 and share[-1] == 1.0 and max(np.diff(share)) < 0.03


def test_the_cut_out_lands_on_the_same_place_in_the_crop():
    faces = kiss(300)
    M = np.array([[0.5, 0, -100.0], [0, 0.5, -30.0]], np.float32)            # a 100 px crop of 200..400, 60..260
    front = fc.over_crop(faces[0][0], M, 100)
    want = np.zeros((100, 100), np.uint8)
    want[10:, 50:] = 255
    assert front.shape == (100, 100)
    assert np.mean(front[10:] != want[10:]) < 0.03      # the rows above are in nobody's mask: test_foreground_cutout has the hair
    assert fc.over_crop(face(1, BOX_A, ANNA), M, 100) is None


def test_the_steady_angles_choose_the_source_vector():
    from types import SimpleNamespace
    from roop import source_portfolio as sp
    from roop.angle_portfolio import AngleBin
    front, side = np.eye(4, dtype=np.float32)[:2]
    book = SimpleNamespace(fused=front, dim=4, refs={AngleBin.BIN_6_PROFILE_RIGHT: SimpleNamespace(embedding=side)})
    kinds = {sp.route(book, KPS, (60, 60, 200, 240), pose=pose).kind for pose in ((10.0, 0, 0), (12.0, 0, 0))}
    assert kinds == {"fused"} and sp.route(book, KPS, (60, 60, 200, 240), pose=(80.0, 0, 0)).kind == "profile"


# ── the Studio preview and a repaired range ──────────────────────────────────────────────────────────
@pytest.fixture
def scanned(tmp_path):
    """A clip with the trajectory of its render: thirty frames of the kiss, from decoder frame 100 on."""
    from roop import trajectory_cache as tc
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"x" * 100)
    faces = kiss(300)
    for f, (anna, _) in faces.items():
        anna.update(swap_weight=0.4 + 0.01 * f, _source_pose=np.array([10.0, 0.0, 0.0], np.float32), _sharpness=0.5,
                    _velocity=(3.0, 1.0))
    faces[12][0]["_interpolated"] = True
    cache = tc.TrajectoryCache.build(faces, frame_start=100, total_frames=30, source=str(clip))
    tc.set_active(cache)
    yield str(clip), faces, cache
    tc.clear_active()
    tc.clear_active()


def found(box, look, shift=3.0):
    """What the preview's own detector says: a little beside the smoothed place, with an outline."""
    it = face(None, box, look)
    it["kps"], it["bbox"] = it["kps"] + shift, it["bbox"] + shift
    it["landmark_2d_106"] = np.tile(it["kps"], (22, 1))[:106]
    return it


def test_the_preview_takes_the_place_opacity_and_cut_out_of_the_render(scanned):
    from roop import preview_provider as pp
    clip, faces, _ = scanned
    for f, order in ((0, 1), (7, -1), (29, 1)):
        tracked = pp.rendered_faces(clip, 100 + f + 1)                    # the preview counts from 1
        got = pp.as_rendered([found(BOX_B, BEN), found(BOX_A, ANNA)][::order], tracked)
        anna, was = next(x for x in got if x["_track_id"] == 1), faces[f][0]
        assert np.array_equal(anna["kps"], was["kps"]) and np.array_equal(anna["bbox"], was["bbox"])
        assert anna["swap_weight"] == pytest.approx(was["swap_weight"]) and tuple(anna["_velocity"]) == was["_velocity"]
        for key in (fc.CUTOUT, fc.CONTACT, "_source_pose", "_sharpness"):
            assert np.array_equal(anna[key], was[key]), key
        assert np.abs(anna["landmark_2d_106"][:5] - was["kps"]).max() < 0.01 and len(got) == 2


def test_the_preview_shows_a_face_that_only_tracking_found(scanned):
    from roop import preview_provider as pp
    clip, faces, _ = scanned
    got = pp.as_rendered([found(BOX_B, BEN)], pp.rendered_faces(clip, 113))
    assert sorted(x["_track_id"] for x in got) == [1, 2]
    assert len(pp.as_rendered([found(BOX_B, BEN)], pp.rendered_faces(clip, 114))) == 1      # there the detector saw her


def test_another_clip_an_edited_one_or_another_frame_gets_nothing(scanned, tmp_path):
    from roop import preview_provider as pp
    clip, _, _ = scanned
    assert pp.rendered_faces(clip, 100) == pp.rendered_faces(clip, 131) == [] != pp.rendered_faces(clip, 130)
    assert pp.rendered_faces(str(tmp_path / "other.mp4"), 110) == []
    Path(clip).write_bytes(b"y" * 101)
    assert pp.rendered_faces(clip, 110) == []
    mine = [found(BOX_A, ANNA)]
    assert pp.as_rendered(mine, []) is mine


def test_a_repaired_range_replaces_its_own_frames_only(scanned):
    from roop import trajectory_cache as tc
    clip, _, whole = scanned
    again = {f: [face(9, BOX_A, ANNA, swap_weight=0.9), face(8, BOX_B, BEN), face(7, (20, 20, 60, 60), BEN)] for f in range(14)}
    for f in again:
        again[f][0]["kps"] = again[f][0]["kps"] + 1.0
        again[f][0][fc.CONTACT] = np.array([(8, 0, 1)], np.int32)
        again[f][0][fc.CUTOUT] = np.arange(9, dtype=np.uint32)
    tc.clear_active()                                                      # a repair is a job of its own
    tc.set_active(tc.TrajectoryCache.build(again, frame_start=108, total_frames=14, source=clip))
    assert tc.patch_active(110, 120)
    now = tc.active()
    for f in range(100, 130):
        here, before = now.at(f), whole.at(f)
        if 110 <= f < 120:
            assert here["track"].tolist() == [1, 2, 3] and here["opacity"][0] == pytest.approx(0.9)      # known people keep their number
            assert np.array_equal(now.cutout(here[0]), np.arange(9)) and now.notes[f, 1][fc.CONTACT][0, 0] == 2
        else:
            assert all(np.array_equal(here[k], before[k]) for k in ("track", "kps", "opacity"))
            assert np.array_equal(now.cutout(here[0]), whole.cutout(before[0]))
    assert now.meta["frame_start"] == 100 and now.meta["total_frames"] == 30 and now.meta["faces"] == len(now) == 70
    tc.clear_active()
    tc.set_active(tc.TrajectoryCache.build(again, frame_start=108, total_frames=14, source=__file__))
    assert not tc.patch_active(110, 120)                                   # another clip


def manager(chosen=(0,), looks=(ANNA, BEN), source=0, mode="selected"):
    from types import SimpleNamespace
    from roop.ProcessMgr import ProcessMgr
    it = ProcessMgr.__new__(ProcessMgr)
    it.options = SimpleNamespace(swap_mode=mode, selected_index=source)
    it.target_face_datas = [SimpleNamespace(embedding=look) for look in looks]
    it.target_face_groups, it.selected_target_groups = list(range(len(looks))), set(chosen)
    it.input_face_datas, it.rendered_faces = [object()] * 3, None
    return it


def test_the_preview_paints_whom_the_render_painted(scanned):
    """A single blurred frame may not look like anybody; the render knew the person from the whole track."""
    from types import SimpleNamespace
    from roop import preview_provider as pp
    clip, _, cache = scanned
    render = manager()
    render._trajectory, render.face_ledger, cache.people = cache, None, render._people_key()
    for frame, rows in ((7, [(1, 0), (2, None)]), (8, [(1, None), (2, None)])):
        render._tls = SimpleNamespace(face_rows=[SimpleNamespace(track=t, source=s) for t, s in rows])
        render._record_faces(frame)
    nobody = np.eye(4, dtype=np.float32)[3]

    def settled(frame, who):
        who.rendered_faces = pp.rendered_faces(clip, 100 + frame + 1)
        got = who._settled_by_render(pp.as_rendered([found(BOX_B, nobody), found(BOX_A, nobody)], who.rendered_faces))
        return None if got is None else [(source, face["_track_id"]) for source, face in got]
    assert settled(7, manager()) == [(0, 1)] and settled(8, manager()) == []
    assert settled(7, manager(source=2)) == [(2, 1)]                     # another source face for the same person
    assert settled(9, manager()) is None                                 # the render did not get there
    assert settled(7, manager(chosen=(1,))) is None and settled(7, manager(mode="all")) is None      # others are chosen now


@pytest.mark.parametrize("line", [(9.0, 4.0), (24.0, -7.0), (3.0, 27.0), (90.0, 10.0)])
def test_the_fast_long_blur_is_the_same_blur(line):
    from roop import motion_blur as mb
    sharp = edges().astype(np.float32)
    slow = mb.apply_motion_blur(sharp, mb.shutter_kernel(*line))
    fast = mb.line_blur(sharp, *line)
    assert np.abs(slow - fast).mean() < 0.04 * np.abs(slow - sharp).mean() and fast.dtype == np.float32
