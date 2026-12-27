"""SAMURAI sentry tracker (`roop/samurai_sentry.py`) and its shot feed (`roop/shot_feed.py`), written from the spec.

Part A is pure numpy and runs without a GPU. Part B needs CUDA and `app/models/sam2/sam2.1_hiera_tiny.pt`; part C is
the perf gate (`perf` + `gpu`). Scenes are two of the owner's local face photos (`app/facesets`) moved over the seeded
background of `synthetic_scenes`, so the true centre of every face in every frame is known. Photo names are read at
run time and never written here.
"""
import gc
import math
import os
import sys
import time
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

APP = Path(__file__).resolve().parents[1]
FACE_DIR = APP / "facesets"
SAM2 = APP / "models" / "sam2" / "sam2.1_hiera_tiny.pt"
for _p in (str(APP), str(APP / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

FACES = sorted(p.stem for p in FACE_DIR.glob("*.png")) if FACE_DIR.is_dir() else []
# synthetic_scenes unpacks three names at import; only sprite/background/paste/ta_full_alpha are used here.
if len([n for n in os.environ.get("ROOP_TEST_FACESETS", "").split(",") if n]) < 3:
    _a, _b = (FACES + ["a", "b"])[:2]
    os.environ["ROOP_TEST_FACESETS"] = f"{_a},{_b},{_a}"

from roop import samurai_sentry as ss  # noqa: E402
from roop.shot_feed import ArrayFeed, windows  # noqa: E402
import synthetic_scenes as sc  # noqa: E402

W, H, SIZE = sc.W, sc.H, sc.SIZE
CENTRE = (480, 270)
TARGET_ROLE, BYSTANDER_ROLE = ss.TARGET, ss.BYSTANDER


# --------------------------------------------------------------------------------------------------------------------
# shared scene helpers
# --------------------------------------------------------------------------------------------------------------------
HALF_W, HALF_H = 0.27 * SIZE, 0.40 * SIZE          # a face box, as a detector gives it: inside the head


def _box(c):
    return np.array([c[0] - HALF_W, c[1] - HALF_H, c[0] + HALF_W, c[1] + HALF_H], np.float32)


def _centre(box):
    b = np.asarray(box, float)
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


@lru_cache(maxsize=None)
def _sprite(name):
    """The head alone. sc.sprite's disc also holds the black bars and the backdrop of the photo, and SAM 2 then follows
    those instead of the person."""
    photo = cv2.imread(sc.faceset_png(name))
    size = photo.shape[0]
    cols = np.nonzero(photo.max(2).mean(0) > 12)[0]
    half = min(cols.max() - cols.min(), 0.62 * size) / 2 - 2
    alpha = np.zeros((size, size), np.float32)
    centre = ((cols.min() + cols.max()) / 2, 0.55 * size)
    cv2.ellipse(alpha, tuple(int(round(v)) for v in centre), (int(half), int(0.42 * size)), 0, 0, 360, 1.0, -1)
    move = np.array([[SIZE / size, 0, SIZE / 2 - centre[0] * SIZE / size],
                     [0, SIZE / size, SIZE / 2 - centre[1] * SIZE / size]])
    photo = cv2.warpAffine(photo, move, (SIZE, SIZE), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return photo, cv2.GaussianBlur(cv2.warpAffine(alpha, move, (SIZE, SIZE)), (0, 0), 1.0)


def _draw(k, paths, names, order):
    """Frame k: `paths[p][k]` is person p's centre (None = not drawn); `order` draws last = in front.
    Returns (frame, visible fraction per person)."""
    f = sc.background()
    alpha = {}
    for p in order:
        c = paths[p][k]
        if c is not None:
            im, a = _sprite(names[p])
            alpha[p] = sc.paste(f, im, a, c[0], c[1]) > 0.5
    vis = [0.0] * len(paths)
    for p in alpha:
        hidden = np.zeros((H, W), bool)
        for q in order[order.index(p) + 1:]:
            if q in alpha:
                hidden |= alpha[q]
        full = (_sprite(names[p])[1] > 0.5).sum()
        vis[p] = float((alpha[p] & ~hidden).sum()) / full
    return f, vis


def _render(paths, names, order=None):
    order = list(order if order is not None else range(len(paths)))
    frames, vis = [], [[] for _ in paths]
    for k in range(len(paths[0])):
        f, v = _draw(k, paths, names, order)
        frames.append(f)
        for p, x in enumerate(v):
            vis[p].append(x)
    return frames, vis


def _crossing_paths(n, peak_iou=0.75):
    """Person 0 stays at CENTRE; person 1 slides past it, 30 px a frame, offset vertically so IoU peaks at peak_iou."""
    dy = 2 * HALF_H * (1 - peak_iou) / (1 + peak_iou)
    a = [CENTRE] * n
    b = [(CENTRE[0] + 30 * (k - (n // 2 - 1)), CENTRE[1] - dy) for k in range(n)]
    return [a, b]


class _LazySeq:
    """A frame list that draws each frame when it is sliced, so a long shot never sits in RAM. ArrayFeed takes it
    as it takes a list: len(), [0] for the shape, and slices for each window."""

    def __init__(self, n, make):
        self._n, self._make = n, make

    def __len__(self):
        return self._n

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self._make(k) for k in range(*i.indices(self._n))]
        return self._make(i % self._n)


def _track(feed, persons, seeds, last, first=0):
    """Run the tracker over `feed` frames first..last; returns ({frame: {person_id: TrackedFace}}, sequence, stats)."""
    tr = ss.SamuraiSentryTracker(size="tiny", input_size=512)
    out, seq = {}, []
    try:
        for f, faces in tr.track_shot(feed, first, last, persons, seeds):
            out[f] = faces
            seq.append(f)
        return out, seq, tr.stats
    finally:
        tr.close()


def _array_feed(frames):
    return ArrayFeed(frames, size=512, device="cuda")


def _head(name, c):
    ys, xs = np.nonzero(_sprite(name)[1] > 0.5)
    x0, y0 = c[0] - SIZE / 2, c[1] - SIZE / 2
    return [x0 + xs.min(), y0 + ys.min(), x0 + xs.max() + 1, y0 + ys.max() + 1]


def _identity_errors(out, truth, vis, names, min_vis=0.6):
    """Persons (index = person id - 1) visible at >= min_vis: switched, too far off, or missing."""
    switches, far, missing, checked = [], [], [], 0
    for k, faces in out.items():
        for p, v in enumerate(vis):
            if v[k] < min_vis:
                continue
            checked += 1
            face = faces.get(p + 1)
            if face is None:
                missing.append(k)
                continue
            c = _centre(face.box)
            own = _dist(c, truth[p][k])
            fits = [ss.box_iou(face.box, _head(names[q], truth[q][k])) for q in range(len(truth))]
            if max(fits) > fits[p]:
                switches.append(k)
            if own > 0.35 * SIZE:
                far.append((k, round(own, 1)))
    return checked, switches, far, missing


def _assert_identity(out, truth, vis, names):
    checked, switches, far, missing = _identity_errors(out, truth, vis, names)
    assert checked > 0, "no frame had a face >= 60% visible: the scene is wrong"
    assert not missing, f"visible faces with no box: {len(missing)} of {checked} checked, first {missing[:10]}"
    assert not switches, f"identity switches in {len(switches)} of {checked} checked frames, first {switches[:10]}"
    assert not far, f"{len(far)} boxes further than 0.35*SIZE from their face, first {far[:5]}"


@pytest.fixture
def ready():
    """Skip unless CUDA, the SAM2 weights and two faceset photos are all on this machine; returns the two names."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    if not SAM2.is_file():
        pytest.skip("sam2.1_hiera_tiny.pt is not on this machine")
    if len(FACES) < 2:
        pytest.skip("two faceset photos are needed in app/facesets")
    return FACES[:2]


# --------------------------------------------------------------------------------------------------------------------
# A. no GPU
# --------------------------------------------------------------------------------------------------------------------
def test_kalman_predicts_constant_velocity_within_2px():
    kb = ss.KalmanBox(np.array([100, 50, 200, 150], np.float32))
    for t in range(1, 11):
        kb.predict()
        kb.update(np.array([100 + 5 * t, 50, 200 + 5 * t, 150], np.float32))
    pred = np.asarray(kb.predict(), float)
    assert np.allclose(pred, [155, 50, 255, 150], atol=2.0), pred


def test_kalman_dt_two_moves_two_steps():
    kb = ss.KalmanBox(np.array([100, 50, 200, 150], np.float32))
    for t in range(1, 11):
        kb.predict()
        kb.update(np.array([100 + 5 * t, 50, 200 + 5 * t, 150], np.float32))
    pred = np.asarray(kb.predict(dt=2.0), float)
    assert abs(pred[0] - (150 + 10)) <= 2.0, pred


def test_kalman_keeps_moving_on_predict_alone_and_never_shrinks_to_nothing():
    kb = ss.KalmanBox(np.array([100, 50, 200, 150], np.float32))
    for t in range(1, 11):
        kb.predict()
        kb.update(np.array([100 + 5 * t, 50, 200 + 5 * t, 150], np.float32))
    xs = [float(np.asarray(kb.predict(), float)[0]) for _ in range(5)]
    assert all(b > a for a, b in zip(xs, xs[1:])), xs
    assert abs(xs[-1] - (150 + 5 * 5)) <= 3.0, xs
    kb2 = ss.KalmanBox(np.array([0, 0, 100, 100], np.float32))
    for t in range(200):
        kb2.predict()
        h = max(100 - t, 1)                       # observations shrink towards zero height
        kb2.update(np.array([0, 0, 100, h], np.float32))
        b = np.asarray(kb2.box, float)
        assert b[2] > b[0] and b[3] > b[1], (t, b)


def test_hybrid_scores_match_hand_numbers():
    boxes = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]], np.float32)   # IoU 1, 1/3, 0
    aff = np.array([0.2, 0.9, 0.5], np.float32)
    got = np.asarray(ss.hybrid_scores(boxes, aff, np.array([0, 0, 10, 10], np.float32), 0.25), float)
    assert np.allclose(got, [0.25 * 1 + 0.75 * 0.2, 0.25 / 3 + 0.75 * 0.9, 0.75 * 0.5], atol=1e-5), got
    pred = np.array([0, 0, 10, 10], np.float32)
    assert np.allclose(ss.hybrid_scores(boxes, aff, pred, 0.0), aff, atol=1e-6)
    assert np.allclose(ss.hybrid_scores(boxes, aff, pred, 1.0), [1, 1 / 3, 0], atol=1e-6)


def test_alpha_iou_limits_and_monotonic():
    assert ss.alpha_iou(0.0) == pytest.approx(0.25)
    assert ss.alpha_iou(1000.0) == pytest.approx(0.45, abs=1e-3)
    vals = [ss.alpha_iou(s) for s in np.linspace(0, 20, 50)]
    assert all(b >= a - 1e-12 for a, b in zip(vals, vals[1:])), vals
    assert all(0.25 - 1e-9 <= v <= 0.45 + 1e-9 for v in vals)


@pytest.mark.parametrize("kwargs, reason", [
    (dict(iou=0.49), "iou"),
    (dict(presence=-0.01), "presence"),
    (dict(sharpness=9.99), "blur"),
    (dict(overlap=0.20), "overlap"),
])
def test_admit_each_condition_alone_refuses_with_its_reason(kwargs, reason):
    good = dict(iou=0.9, presence=0.5, sharpness=10.0, floor=10.0, overlap=0.0)
    good.update(kwargs)
    assert ss.admit(**good) == (False, reason)


def test_admit_borders_and_all_good():
    base = dict(iou=0.9, presence=0.5, sharpness=10.0, floor=10.0, overlap=0.0)
    assert ss.admit(**base) == (True, "")
    assert ss.admit(**{**base, "iou": 0.50})[0] is True           # iou inclusive
    assert ss.admit(**{**base, "presence": 0.0})[0] is True       # presence inclusive
    assert ss.admit(**{**base, "sharpness": 10.0})[0] is True     # sharpness == floor admitted
    assert ss.admit(**{**base, "overlap": 0.199})[0] is True      # overlap strictly below 0.20


@pytest.mark.parametrize("field", ["iou", "presence", "sharpness", "overlap"])
def test_admit_nan_never_admits(field):
    base = dict(iou=0.9, presence=0.5, sharpness=10.0, floor=10.0, overlap=0.0)
    base[field] = float("nan")
    assert ss.admit(**base)[0] is False


def test_ring_is_bounded_and_keeps_the_newest_over_10000_adds():
    ring = ss.MemoryRing(capacity=7)
    rng = np.random.default_rng(1)
    for f in range(10000):
        ring.add(f, float(rng.uniform(0, 1)))
        assert len(ring) <= 7
        assert f in ring.frames
    assert len(ring) == 7


def test_ring_drops_a_poor_frame_before_a_good_one_of_the_same_age():
    ring = ss.MemoryRing(capacity=7)
    for f in range(7):
        ring.add(f, 0.2 if f == 3 else 1.0)
    ring.add(7, 1.0)
    assert 3 not in ring.frames
    assert set(ring.frames) == {0, 1, 2, 4, 5, 6, 7}


def test_ring_does_not_freeze_on_ancient_frames():
    ring = ss.MemoryRing(capacity=7)
    for f in range(10000):
        ring.add(f, 1.0)
    assert min(ring.frames) >= 10000 - 20, ring.frames


@pytest.mark.parametrize("cand, own, others, expected", [
    # jump of 200 px on a 100 px box, candidate sits on the other box: a hijack
    ([200, 0, 300, 100], [0, 0, 100, 100], [[200, 0, 300, 100]], 0),
    # jump of 100 px, but no other box is under the candidate (IoU 0 with both): not a jump
    ([100, 0, 200, 100], [0, 0, 100, 100], [[300, 0, 400, 100]], None),
    # 40 px is under 0.6 * width: small move, never a jump even onto another box
    ([40, 0, 140, 100], [0, 0, 100, 100], [[40, 0, 140, 100]], None),
    # 70 px jump but the other box does not overlap the candidate better than own prediction
    ([70, 0, 170, 100], [0, 0, 100, 100], [[300, 0, 400, 100]], None),
    # the jumped-onto box is the second in the list
    ([200, 0, 300, 100], [0, 0, 100, 100], [[500, 0, 600, 100], [200, 0, 300, 100]], 1),
    ([200, 0, 300, 100], [0, 0, 100, 100], [], None),
])
def test_jumped_onto_truth_table(cand, own, others, expected):
    got = ss.jumped_onto(np.array(cand, np.float32), np.array(own, np.float32),
                         [np.array(o, np.float32) for o in others])
    assert got == expected


def test_whole_box_grows_back_only_where_a_neighbour_covers():
    front = np.array([60, 0, 160, 100], float)
    assert np.allclose(ss.whole_box([0, 0, 60, 100], (100, 100), [front]), [0, 0, 100, 100])
    assert np.allclose(ss.whole_box([0, 0, 60, 100], (100, 100), []), [0, 0, 60, 100])             # turned, not hidden
    assert np.allclose(ss.whole_box([160, 0, 220, 100], (100, 100), [front]), [120, 0, 220, 100])
    assert np.allclose(ss.whole_box([0, 0, 98, 100], (100, 100), [front]), [0, 0, 98, 100])


@pytest.mark.parametrize("mask", [
    np.random.default_rng(3).random((37, 53)) > 0.6,
    np.zeros((9, 11), bool),
    np.ones((9, 11), bool),
    np.zeros((5, 7), bool),
], ids=["random", "empty", "full", "one_pixel"])
def test_rle_round_trip(mask):
    if mask.shape == (5, 7):
        mask = mask.copy()
        mask[2, 3] = True
    rle = ss.rle_encode(mask)
    assert list(rle["size"]) == list(mask.shape)
    counts = [int(c) for c in rle["counts"]]
    assert counts[0] >= 0 and sum(counts) == mask.size
    assert np.array_equal(np.asarray(ss.rle_decode(rle), bool), mask)


# --------------------------------------------------------------------------------------------------------------------
# B. GPU
# --------------------------------------------------------------------------------------------------------------------
@pytest.mark.gpu
@pytest.mark.parametrize("front", ["bystander", "target"])
def test_crossing_has_no_identity_switch(ready, front):
    paths = _crossing_paths(120)
    order = [0, 1] if front == "bystander" else [1, 0]
    frames, vis = _render(paths, ready, order)
    peak = max(ss.box_iou(_box(paths[0][k]), _box(paths[1][k])) for k in range(120))
    assert 0.70 <= peak <= 0.80, f"scene IoU peak {peak:.3f}"
    persons = [ss.Person(id=1, role=TARGET_ROLE, source_face_id=7),
               ss.Person(id=2, role=BYSTANDER_ROLE, source_face_id=None)]
    seeds = [ss.Seed(person_id=1, frame=0, box=_box(CENTRE)), ss.Seed(person_id=2, frame=47, box=_box(paths[1][47]))]
    out, seq, stats = _track(_array_feed(frames), persons, seeds, last=119)
    assert seq == list(range(120))
    masks = [ss.rle_decode(out[59][p].rle) for p in (1, 2) if out[59][p].rle]           # one face, one owner
    assert len(masks) < 2 or (masks[0] & masks[1]).sum() < 0.2 * min(m.sum() for m in masks)
    _assert_identity(out, paths, vis, ready)


@pytest.mark.gpu
def test_target_versus_target_has_no_identity_switch(ready):
    paths = _crossing_paths(120)
    frames, vis = _render(paths, [ready[0], ready[1]], [0, 1])
    persons = [ss.Person(id=1, role=TARGET_ROLE, source_face_id=7), ss.Person(id=2, role=TARGET_ROLE, source_face_id=8)]
    seeds = [ss.Seed(person_id=1, frame=0, box=_box(CENTRE)), ss.Seed(person_id=2, frame=47, box=_box(paths[1][47]))]
    out, seq, _ = _track(_array_feed(frames), persons, seeds, last=119)
    assert seq == list(range(120))
    _assert_identity(out, paths, vis, ready)


@pytest.mark.gpu
def test_memory_gate_refuses_corrupted_frames_and_the_face_survives(ready):
    n = 60
    paths = [[(480 + 1.5 * k, 270) for k in range(n)]]
    frames, _ = _render(paths, ready[:1])
    rng = np.random.default_rng(5)
    bad = []
    for k in range(30, 40):                                   # textured block sweeping across the face
        x = int(480 + 12 * (k - 34))
        frames[k][180:360, x - 90:x + 90] = rng.integers(0, 255, (180, 180, 3), dtype=np.uint8)
        bad.append(k)
    for k in range(50, 55):                                   # heavy horizontal motion blur
        frames[k] = cv2.blur(frames[k], (61, 1))
        bad.append(k)
    persons = [ss.Person(id=1, role=TARGET_ROLE, source_face_id=7)]
    seeds = [ss.Seed(person_id=1, frame=0, box=_box((480, 270)))]
    out, seq, stats = _track(_array_feed(frames), persons, seeds, last=n - 1)
    assert seq == list(range(n))
    refused = sum(stats["refused"].values())
    assert refused >= len(bad), f"refused {refused} of {len(bad)} corrupted frames: {stats['refused']}"
    for k in (44, 59):                                        # five frames after the last bad frame of each burst
        face = out[k].get(1)
        assert face is not None and _dist(_centre(face.box), paths[0][k]) <= 0.35 * SIZE, (k, face)


@pytest.mark.gpu
def test_backward_recovery_through_a_hidden_stretch(ready):
    n = 80
    paths = [[(480 + 2 * (k - 60), 270) for k in range(n)]]
    frames, _ = _render(paths, ready[:1])
    for k in range(20):                                       # a block hides the face on frames 0-19
        frames[k][70:470, 180:780] = 128
    persons = [ss.Person(id=1, role=TARGET_ROLE, source_face_id=7)]
    seeds = [ss.Seed(person_id=1, frame=60, box=_box((480, 270)))]
    out, seq, _ = _track(_array_feed(frames), persons, seeds, last=n - 1)
    assert seq == list(range(n))
    wrong = [k for k in range(25, 60) if out[k].get(1) is None
             or _dist(_centre(out[k][1].box), paths[0][k]) > 0.35 * SIZE]
    assert not wrong, f"frames 25-59 with a wrong or missing box: {wrong}"
    hidden = [k for k in range(20) if out[k].get(1) is None or not out[k][1].occluded]
    assert not hidden, f"fully hidden frames not marked occluded: {hidden}"


@pytest.mark.gpu
def test_long_shot_is_chunked_once_ascending_with_stable_ids(ready):
    n = 1000
    paths = [[(300 + 0.3 * k, 270) for k in range(n)]]

    def make(k):
        return _draw(k, paths, ready[:1], [0])[0]

    feed = _array_feed(_LazySeq(n, make))
    persons = [ss.Person(id=1, role=TARGET_ROLE, source_face_id=7)]
    seeds = [ss.Seed(person_id=1, frame=0, box=_box((300, 270)))]
    out, seq, stats = _track(feed, persons, seeds, last=n - 1)
    assert seq == list(range(n)), f"{len(seq)} frames, first {seq[:5]}"
    assert stats["windows"] >= len(list(windows(0, n - 1, size=450, overlap=15)))
    bad = [k for k in range(n) if out[k].get(1) is None or _dist(_centre(out[k][1].box), paths[0][k]) > 0.35 * SIZE]
    assert not bad, f"{len(bad)} frames with a missing or wrong box, first {bad[:10]}"


@pytest.mark.gpu
def test_a_cut_forgets_the_last_shot(ready):
    """Two shots in one go give what each gives alone, also when the clip ends early."""
    paths = [[(300 + 4 * k, 270) for k in range(30)] + [(700 - 4 * k, 200) for k in range(30)]]
    frames, _ = _render(paths, ready[:1])
    person = [ss.Person(id=1, role=TARGET_ROLE, source_face_id=7)]
    shots = [(0, 29, person, [ss.Seed(1, 10, _box(paths[0][10]))]),
             (30, 80, person, [ss.Seed(1, 40, _box(paths[0][40]))])]
    tr = ss.SamuraiSentryTracker()
    try:
        together = list(tr.track_shots(_array_feed(frames), shots))
        alone = [x for shot in shots for x in tr.track_shot(_array_feed(frames), *shot)]
    finally:
        tr.close()
    assert [f for f, _ in together] == [f for f, _ in alone] == list(range(60))
    assert all(np.allclose(a[1].box, b[1].box, atol=0.5) for (_, a), (_, b) in zip(together, alone))


@pytest.mark.gpu
def test_rle_mask_matches_box_and_true_ellipse(ready):
    n = 30
    paths = [[(480 + k, 270) for k in range(n)]]
    frames, _ = _render(paths, ready[:1])
    persons = [ss.Person(id=1, role=TARGET_ROLE, source_face_id=7)]
    seeds = [ss.Seed(person_id=1, frame=0, box=_box((480, 270)))]
    out, seq, _ = _track(_array_feed(frames), persons, seeds, last=n - 1)
    _, alpha = _sprite(ready[0])
    ious = []
    for k in range(n):
        face = out[k][1]
        assert face.rle is not None, f"frame {k} has no mask"
        m = np.asarray(ss.rle_decode(face.rle), bool)
        assert max(m.shape) == min(max(H, W), ss.MASK_SIDE), m.shape          # masks are kept on a smaller grid
        m = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
        x0, y0, x1, y1 = np.rint(face.box).astype(int)              # tight, and all but a few stray pixels inside
        assert m[y0:y1, x0:x1].sum() >= 0.99 * m.sum(), (k, face.box)
        assert all(edge.any() for edge in (m[y0:y0 + 6, x0:x1], m[y1 - 6:y1, x0:x1], m[y0:y1, x0:x0 + 6],
                                           m[y0:y1, x1 - 6:x1])), (k, face.box)
        t = sc.ta_full_alpha(alpha, paths[0][k]) > 0.5
        ious.append((m & t).sum() / max((m | t).sum(), 1))
    assert min(ious) >= 0.7, f"mask IoU min {min(ious):.3f}, mean {np.mean(ious):.3f}"


@pytest.mark.gpu
def test_three_persons_keep_their_ids(ready):
    n = 120
    p1 = [(150 + (810 - 150) * k / (n - 1), 400) for k in range(n)]      # target, sweeps right
    p3 = [(810 - (810 - 150) * k / (n - 1), 400) for k in range(n)]      # bystander, sweeps left: crosses p1
    p2 = [(800, 110)] * n                                                 # target, far lane
    paths = [p1, p2, p3]
    names = [ready[0], ready[1], ready[1]]
    frames, vis = _render(paths, names, [0, 1, 2])
    persons = [ss.Person(id=1, role=TARGET_ROLE, source_face_id=7),
               ss.Person(id=2, role=TARGET_ROLE, source_face_id=8),
               ss.Person(id=3, role=BYSTANDER_ROLE, source_face_id=None)]
    seeds = [ss.Seed(person_id=i + 1, frame=0, box=_box(paths[i][0])) for i in range(3)]
    out, seq, _ = _track(_array_feed(frames), persons, seeds, last=n - 1)
    assert seq == list(range(n))
    _assert_identity(out, paths, vis, names)


# --------------------------------------------------------------------------------------------------------------------
# C. perf (GPU, 1920x1080)
# --------------------------------------------------------------------------------------------------------------------
@pytest.mark.perf
@pytest.mark.gpu
def test_hd_speed_and_memory(ready):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or not SAM2.is_file():
        pytest.skip("needs CUDA and the SAM2 weights")
    n, base = 300, cv2.resize(sc.background(), (1920, 1080), interpolation=cv2.INTER_CUBIC)
    paths = [[(300 + 4 * k, 360) for k in range(n)], [(1500 - 4 * k, 760) for k in range(n)]]
    sprites = [_sprite(ready[0]), _sprite(ready[1])]

    def make(k):
        f = base.copy()
        for p, (im, a) in enumerate(sprites):
            cx, cy = paths[p][k]
            x0, y0 = int(cx - SIZE / 2), int(cy - SIZE / 2)
            sub = f[y0:y0 + SIZE, x0:x0 + SIZE].astype(np.float32)
            aa = a[..., None]
            f[y0:y0 + SIZE, x0:x0 + SIZE] = (aa * im + (1 - aa) * sub).astype(np.uint8)
        return f

    persons = [ss.Person(id=1, role=TARGET_ROLE, source_face_id=7),
               ss.Person(id=2, role=BYSTANDER_ROLE, source_face_id=None)]
    # a clear sight now and then, as the detector gives it; the tracker picks where to start
    seeds = [ss.Seed(person_id=p + 1, frame=k, box=_box(paths[p][k])) for p in (0, 1) for k in range(5, n, 20)]
    _track(_array_feed(_LazySeq(30, make)), persons, seeds, last=29)           # warm-up shot, not timed
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    feed = _array_feed(_LazySeq(n, make))
    tr = ss.SamuraiSentryTracker(size="tiny", input_size=512)
    alloc = {}
    try:
        t0 = time.perf_counter()
        count = 0
        for f, _faces in tr.track_shot(feed, 0, n - 1, persons, seeds):
            count += 1
            if f in (100, n - 1):
                torch.cuda.synchronize()
                alloc[f] = torch.cuda.memory_allocated()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
    finally:
        tr.close()
    assert count == n
    fps = tr.stats["frames"] / tr.stats["seconds"]            # drawing the test frames is not part of the tracker
    peak = torch.cuda.max_memory_reserved()
    name = torch.cuda.get_device_name(0)
    if "4070" in name:
        limit = 60.0
    elif "3060" in name:
        limit = 40.0
    else:
        limit = 20.0                                          # unknown GPU: scaled down from 60 fps, reported as such
    print(f"\nwith drawing the frames {n / elapsed:.1f} fps")
    print(f"SAMURAI HD: {fps:.1f} fps on {name} (limit {limit:.0f}), reserved peak {peak / 2**30:.2f} GB, "
          f"allocated f100 {alloc[100] / 2**20:.1f} MB, f{n - 1} {alloc[n - 1] / 2**20:.1f} MB")
    assert fps >= limit, f"{fps:.1f} fps below {limit:.0f}"
    assert peak <= 2.5 * 2**30, f"reserved peak {peak / 2**30:.2f} GB"
    assert abs(alloc[n - 1] - alloc[100]) < 20 * 2**20, alloc
    gc.collect()
    torch.cuda.empty_cache()
    left = torch.cuda.memory_allocated()
    print(f"after close(): {left / 2**20:.1f} MB still allocated by torch")
    assert left < 100 * 2**20


# --------------------------------------------------------------------------------------------------------------------
# lane batches and substage timings: no model, the network steps are stubs and the bookkeeping is the real code
# --------------------------------------------------------------------------------------------------------------------
def _bare_tracker(torch, max_lanes=8):
    it = object.__new__(ss.SamuraiSentryTracker)
    it._t, it.device, it.dtype, it.size, it.grid = torch, torch.device("cpu"), torch.bfloat16, 512, 32
    it.model = SimpleNamespace()                                  # not None: track_shots checks it, nothing else reads it
    it.max_lanes = max_lanes
    it.stats = {"frames": 0, "windows": 0, "admitted": 0, "refused": {}, "rejected_jumps": 0, "coasted": 0,
                "seconds": 0.0, "feed_wait_s": 0.0, "encode_s": 0.0, "propagate_s": 0.0, "finish_s": 0.0}
    it._sharpness = lambda window, frame, box: 1.0
    it._encode = lambda images: None
    return it


def _plain_lanes(count, last=99):
    """`count` lanes in the middle of a 100-frame window, forward and backward, as `_start` makes them."""
    lanes = []
    for i in range(count):
        step = 1 if i % 2 == 0 else -1
        start = ss._Found(1.0, np.array([100.0, 100, 180, 200]), 1.0, False, False, None)
        lanes.append(ss._Lane(ss.Person(1 + i // 6, ss.BYSTANDER), ss._Note(50, None, None), start, step,
                              last if step > 0 else 0, 500.0))
    return lanes


def test_max_lanes_is_16_on_a_card_with_10_gb_or_more_and_8_otherwise(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.delenv("ROOP_SAM2_MAX_LANES", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    for gb, want in ((12, 16), (10, 16), (9.9, 8), (6, 8)):
        monkeypatch.setattr(torch.cuda, "get_device_properties",
                            lambda d, gb=gb: SimpleNamespace(total_memory=int(gb * 2 ** 30)))
        assert ss._max_lanes(torch.device("cuda:0")) == want, gb
    assert ss._max_lanes(torch.device("cpu")) == ss.MAX_LANES == 8
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert ss._max_lanes(torch.device("cuda:0")) == 8


def test_the_env_override_sets_the_lane_batch(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setenv("ROOP_SAM2_MAX_LANES", "4")
    assert ss._max_lanes(torch.device("cpu")) == 4
    for junk in ("0", "many", "-2"):
        monkeypatch.setenv("ROOP_SAM2_MAX_LANES", junk)
        assert ss._max_lanes(torch.device("cpu")) == ss.MAX_LANES, junk


def test_advance_takes_16_lanes_per_batch_on_a_big_card_and_8_on_a_small_one():
    torch = pytest.importorskip("torch")
    from collections import deque
    for cap, want in ((16, [16, 16, 4]), (8, [8, 8, 8, 8, 4])):
        it = _bare_tracker(torch, max_lanes=cap)
        it._seeds = {1: {10: (np.array([100.0, 100, 180, 200]), 0.9)}}
        it._usual = {1: deque(maxlen=300)}
        it._start = lambda window, starts, persons, found: _plain_lanes(36)   # 36 directional lanes, one start
        it._plan_lanes = lambda lanes, first, last: None
        sizes = []

        def advance(window, batch, found):
            sizes.append(len(batch))
            for lane in batch:
                lane.frame = lane.stop + lane.step               # done after this one call

        it._advance = advance
        it._window(SimpleNamespace(images=[], times=None), 0, 99, {}, {})
        assert sizes == want, (cap, sizes)


def test_substage_timings_are_counted_and_printed(capsys):
    torch = pytest.importorskip("torch")
    it = _bare_tracker(torch)
    it._start = lambda window, starts, persons, found: []            # no lanes: encode and finish still run
    it._encode = lambda images: time.sleep(0.02)
    it._finish = lambda frames, found, persons, shape: (time.sleep(0.01), [(f, {}) for f in frames])[1]

    class Feed:
        shape = (270, 480)

        def read(self, first, last):
            time.sleep(0.01)
            n = last - first + 1
            return SimpleNamespace(first=first, images=[None] * n, times=np.arange(first, last + 1) / 25.0)

    persons = [ss.Person(1, ss.TARGET)]
    seeds = [ss.Seed(1, 3, np.array([200.0, 100, 280, 220]), 0.9)]
    out = list(it.track_shots(Feed(), [(0, 9, persons, seeds)]))
    assert [f for f, _ in out] == list(range(10))
    s = it.stats
    assert s["feed_wait_s"] >= 0.009 and s["encode_s"] >= 0.015 and s["finish_s"] >= 0.009, s
    assert s["propagate_s"] >= 0.0 and s["seconds"] >= s["finish_s"]
    line = capsys.readouterr().out
    assert "[SAM2] timing: feed=" in line and " encode=" in line and " prop=" in line and " finish=" in line, line


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
