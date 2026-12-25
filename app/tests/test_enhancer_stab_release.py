"""EnhancerStabilizer structure release (profile ghost audit, 2026-12-06).

The scalar motion term reads the kps centroid, which a head turning in place
does not move, so on a turn into profile the filter dragged earlier frames'
nose and lip line into the current one. The release compares coarse structure
(64 px, blurred) of the crop against the stored history and lets the current
frame through where - and only where - that structure moved.

Pinned here:
* texture-only flicker on a still face never triggers it: output is
  bit-identical to the scalar blend (the flicker reduction is untouched);
* a feature that moved is taken from the current frame at both its old and
  new position (no second edge), while a region whose structure did not move
  keeps the scalar smoothing;
* release_knee <= 0 is the old filter exactly.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from roop.one_euro import EnhancerStabilizer, _alpha  # noqa: E402

KPS = np.array([[180, 200], [330, 200], [256, 280], [195, 370], [318, 370]], np.float32)
SIZE = 512


def _textured(rng, base=128.0):
    """A flat face plate plus per-pixel restorer-style shimmer (+-12 levels)."""
    return np.clip(base + rng.uniform(-12, 12, (SIZE, SIZE, 3)), 0, 255).astype(np.uint8)


def _with_nose(img, x0):
    out = img.copy()
    out[180:330, x0:x0 + 60] = 40          # a dark, high-contrast "nose" block
    return out


def _scalar(stab, frames):
    """Reference: the same filter with the release switched off."""
    ref = EnhancerStabilizer(strength=stab.strength, release_knee=0.0, shift_beta=0.0)
    return [ref.apply(f, KPS, t, track_id=1) for t, f in enumerate(frames)]


def test_texture_flicker_alone_never_releases():
    rng = np.random.default_rng(0)
    frames = [_with_nose(_textured(rng), 230) for _ in range(12)]
    stab = EnhancerStabilizer(strength=1.0)
    got = [stab.apply(f, KPS, t, track_id=1) for t, f in enumerate(frames)]
    ref = _scalar(stab, frames)
    for g, r in zip(got, ref):
        assert np.array_equal(g, r)
    assert stab.release_stats['frames'] == 11
    assert stab.release_stats['released'] == 0
    # and the smoothing is real: the output shimmers far less than the input
    flat = (slice(20, 120), slice(20, 120))
    assert np.std(got[-1][flat].astype(float)) < 0.6 * np.std(frames[-1][flat].astype(float))


def test_moved_feature_is_released_where_it_moved_only():
    rng = np.random.default_rng(1)
    frames = [_with_nose(_textured(rng), 230) for _ in range(10)]
    frames.append(_with_nose(_textured(rng), 300))   # the nose moves 70 px; kps do not
    stab = EnhancerStabilizer(strength=1.0, shift_beta=0.0)   # the release alone
    got = [stab.apply(f, KPS, t, track_id=1) for t, f in enumerate(frames)]
    cur = frames[-1].astype(np.float32)
    out = got[-1].astype(np.float32)

    # new nose position: the dark block is there in full, not faded in
    assert np.abs(out[200:310, 310:350] - cur[200:310, 310:350]).mean() < 3.0
    # old nose position: no dark ghost left behind
    assert out[200:310, 235:285].mean() > 110.0
    # an unmoved region (top-left, flat plate) still gets the scalar blend:
    # same mean as the reference filter there
    ref = _scalar(stab, frames)[-1].astype(np.float32)
    assert np.abs(out[20:120, 20:120] - ref[20:120, 20:120]).mean() < 0.5
    assert stab.release_stats['released'] == 1


def test_scalar_filter_leaves_a_ghost_the_release_removes():
    """The defect itself, on the reference filter: with the release off the
    old nose position stays visibly dark after the move."""
    rng = np.random.default_rng(2)
    frames = [_with_nose(_textured(rng), 230) for _ in range(10)]
    frames.append(_with_nose(_textured(rng), 300))
    ref = EnhancerStabilizer(strength=1.0, release_knee=0.0, shift_beta=0.0)
    out = [ref.apply(f, KPS, t, track_id=1) for t, f in enumerate(frames)][-1].astype(np.float32)
    a = max(0.15, _alpha(1, ref.base_cutoff))
    assert out[200:310, 235:285].mean() < 128 - 0.5 * (1 - a) * (128 - 40)


def test_both_off_is_the_old_filter():
    rng = np.random.default_rng(3)
    frames = [_with_nose(_textured(rng), 230 + 7 * t) for t in range(8)]
    off = EnhancerStabilizer(strength=0.5, release_knee=0.0, shift_beta=0.0)
    got = [off.apply(f, KPS, t, track_id=1) for t, f in enumerate(frames)]
    # hand-rolled scalar EMA with the shipped motion term (kps fixed -> motion 0)
    prev = frames[0].astype(np.float32)
    for t in range(1, len(frames)):
        a = max(0.15, _alpha(1, off.base_cutoff))
        prev = a * frames[t].astype(np.float32) + (1 - a) * prev
        assert np.array_equal(got[t], np.clip(prev, 0, 255).astype(np.uint8))
    assert off.release_stats['released'] == 0 and off.release_stats['shifted'] == 0


def _strands(rng):
    """Fine vertical strands (2 px wide), like hair at profile: a smear
    target that a coarse comparison cannot see."""
    img = np.full((SIZE, SIZE, 3), 120, np.float32)
    for x in rng.choice(np.arange(8, SIZE - 8), 90, replace=False):
        img[:, x:x + 2] = 200
    return img


def test_crop_wobble_backs_the_filter_off():
    """The aligned crop drifts a pixel or two per frame at profile while the
    head's centroid stays put. The centroid term reads that as still and the
    EMA smears the strands; the crop-shift term reads the wobble and backs off."""
    import cv2
    rng = np.random.default_rng(4)
    base = _strands(rng)
    frames = []
    x = 0.0
    for t in range(16):
        x += 1.5 * (1 if t % 4 < 2 else -1)        # wobble, no net travel
        M = np.float32([[1, 0, x], [0, 1, 0]])
        frames.append(np.clip(cv2.warpAffine(base, M, (SIZE, SIZE), borderMode=cv2.BORDER_REFLECT)
                              + rng.uniform(-4, 4, base.shape), 0, 255).astype(np.uint8))
    on = EnhancerStabilizer(strength=1.0, release_knee=0.0)
    old = EnhancerStabilizer(strength=1.0, release_knee=0.0, shift_beta=0.0)
    g_on = [on.apply(f, KPS, t, track_id=1) for t, f in enumerate(frames)][-1].astype(np.float32)
    g_old = [old.apply(f, KPS, t, track_id=1) for t, f in enumerate(frames)][-1].astype(np.float32)
    cur = frames[-1].astype(np.float32)
    inner = (slice(40, -40), slice(40, -40))
    err_on = np.abs(g_on - cur)[inner].mean()
    err_old = np.abs(g_old - cur)[inner].mean()
    assert on.release_stats['shifted'] == 15
    assert err_on < 0.5 * err_old, (err_on, err_old)


@pytest.mark.parametrize('freq_split', [False, True])
def test_what_a_hand_hid_does_not_come_back_on_the_cheek(freq_split):
    """The thin dark line between two fingers stayed on the cheek for three frames after the hand had moved on
    (2026-12-25): too thin for the coarse comparison, and nobody told the filter that it was a hand."""
    rng = np.random.default_rng(6)
    frames = [_with_nose(_textured(rng), 330) for _ in range(6)]
    mask = np.zeros((SIZE // 2, SIZE // 2), np.float32)
    for hand in frames[:4]:
        hand[300:460, 200:202] = 83
    mask[140:240, 60:200] = 1.0                          # the mask's own size, 1 = something is in front
    stab, clean = (EnhancerStabilizer(strength=1.0, freq_split=freq_split) for _ in range(2))
    got = []
    for t, f in enumerate(frames):
        got.append(stab.apply(f, KPS, t, track_id=1).astype(np.float32))
        stab.hide(mask if t < 4 else np.zeros_like(mask))
    line, beside = (slice(320, 440), slice(200, 202)), (slice(320, 440), slice(240, 280))
    for t in (4, 5):
        assert abs(got[t][line].mean() - got[t][beside].mean()) < 3.0
    # everywhere else the smoothing is what it was
    want = [clean.apply(f, KPS, t, track_id=1).astype(np.float32) for t, f in enumerate(frames)]
    assert np.abs(got[4][:240] - want[4][:240]).max() <= 1.0


def test_hair_that_stays_over_the_face_keeps_its_smoothing():
    """Hair and glasses are in the mask on every frame. The rim beside them may not shimmer because of that."""
    rng = np.random.default_rng(7)
    base = _with_nose(_textured(rng), 330).astype(np.float32)
    frames = [np.clip(base + rng.uniform(-6, 6, base.shape), 0, 255).astype(np.uint8) for _ in range(12)]
    mask = np.zeros((SIZE, SIZE), np.float32)
    mask[:120] = 1.0
    told, plain = (EnhancerStabilizer(strength=1.0) for _ in range(2))
    got, want = [], []
    for t, f in enumerate(frames):
        got.append(told.apply(f, KPS, t, track_id=1).astype(np.float32))
        told.hide(mask)
        want.append(plain.apply(f, KPS, t, track_id=1).astype(np.float32))
    shimmer = [np.mean([np.abs(b[100:126] - a[100:126]).mean() for a, b in zip(x[4:], x[5:])]) for x in (got, want)]
    assert shimmer[0] < 1.1 * shimmer[1], shimmer


def test_shared_stats_and_summary_line():
    shared = {}
    a = EnhancerStabilizer(strength=1.0, stats=shared)
    b = EnhancerStabilizer(strength=1.0, stats=shared)
    assert 'no matched face' in a.summary_line()
    rng = np.random.default_rng(5)
    for t in range(3):
        a.apply(_textured(rng), KPS, t, track_id=1)
        b.apply(_textured(rng), KPS, t, track_id=2)
    assert shared['frames'] == 4
    assert '4 blends' in b.summary_line()


def load_tests(loader, tests, pattern):
    from tests.unittest_shim import load_tests_for
    return load_tests_for(globals())
