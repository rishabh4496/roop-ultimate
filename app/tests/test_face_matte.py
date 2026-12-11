"""face_matte: ownership decided from BOTH silhouettes (profile ghost audit, F1).

Synthetic crops with known, different silhouettes. Face pixels are bright, the
background dark, and the segmenter is a threshold, so every region is exact:

* region B (the swap's longer nose, outside the target) is handed to the swap;
* region A (the target's longer nose, outside the swap) is filled with background;
* a hole in the TARGET (an occluder the face encloses) is never reclaimed;
* a hole in the SWAP (its open mouth) is never filled;
* frontal heads, and segmentations that disagree wholesale, change nothing.
"""

import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from roop.face_matte import FaceMatte, Stats, build_matte, strength_for_yaw  # noqa: E402

N = 256
FACE, BG = 200, 60


def _face(nose_len=0, hole=None):
    """A profile-ish face: an ellipse plus a nose bump to the right."""
    m = np.zeros((N, N), np.uint8)
    cv2.ellipse(m, (110, 128), (70, 95), 0, 0, 360, 255, -1)
    if nose_len:
        cv2.rectangle(m, (170, 115), (170 + nose_len, 140), 255, -1)
    if hole is not None:
        x0, y0, x1, y1 = hole
        m[y0:y1, x0:x1] = 0
    return m > 0


def _img(face, bg_value=BG):
    img = np.full((N, N, 3), bg_value, np.uint8)
    img[face] = FACE
    return img


def _passthrough_swap(plate):
    """The swap's face has the SHORTER nose. Outside its face the net passes its
    input through, imperfectly: the target's nose tip is still there, dimmed
    enough that the segmenter no longer calls it face (as measured: swap vs plate
    11-22 levels in region A)."""
    swap = plate.copy()
    swap[_face(22) & ~_face(10)] = 110
    swap[_face(10)] = 190
    return swap


def seg(crop):
    """XSeg convention: 1 = keep original (not face), 0 = face."""
    g = crop.mean(axis=2)
    return (g < 128).astype(np.float32)


def test_frontal_is_the_identity():
    plate = _img(_face(10))
    swap = _img(_face(22))
    for yaw in (0.0, 12.0, -24.9):
        m = build_matte(plate, swap, yaw_deg=yaw, segment=seg)
        assert not m.active
        k = seg(plate)
        assert m.keep(k) is k
        assert m.fill(swap) is swap
    assert strength_for_yaw(35.0) == 0.5 and strength_for_yaw(-80.0) == 1.0


def test_the_swaps_longer_nose_is_owned_by_the_swap():
    plate = _img(_face(10))
    swap = _img(_face(22))                 # the source's nose reaches 12 px further
    m = build_matte(plate, swap, yaw_deg=80.0, segment=seg)
    keep = m.keep(seg(plate))
    assert keep[120:136, 182:190].max() < 0.05          # the extra nose: swap
    assert keep[20:40, 220:240].min() > 0.99            # far background: untouched
    assert m.extend[120:136, 182:190].min() > 0.95      # and the paste reaches it


def test_the_targets_longer_nose_is_replaced_by_background():
    plate = _img(_face(22))
    swap = _passthrough_swap(plate)
    m = build_matte(plate, swap, yaw_deg=80.0, segment=seg, fill=True)
    out = m.fill(swap)
    tip = out[120:136, 183:190].astype(float)
    assert abs(tip.mean() - BG) < 15                    # background, not the target's nose
    inner = (slice(100, 160), slice(80, 140))
    assert np.array_equal(out[inner], swap[inner])       # the face itself is untouched
    assert m.extend[120:136, 183:190].min() > 0.95


def test_an_occluder_the_target_face_encloses_is_never_reclaimed():
    hand = (90, 110, 130, 150)              # a hole in the target face
    plate = _img(_face(10, hole=hand))
    swap = _img(_face(10))                  # the swap painted face over it
    m = build_matte(plate, swap, yaw_deg=80.0, segment=seg)
    keep = m.keep(seg(plate))
    assert keep[112:148, 92:128].min() > 0.99


def test_the_swaps_open_mouth_is_never_filled():
    mouth = (120, 160, 150, 175)            # a hole in the swap face only
    plate = _img(_face(10))
    swap = _img(_face(10, hole=mouth), bg_value=BG)
    m = build_matte(plate, swap, yaw_deg=80.0, segment=seg, fill=True)
    out = m.fill(swap)
    assert np.array_equal(out[162:173, 122:148], swap[162:173, 122:148])


def test_wholesale_disagreement_is_treated_as_a_failed_segmentation():
    plate = _img(_face(10))
    swap = np.full_like(plate, BG)          # the segmenter found no face in the swap
    st = {}
    m = build_matte(plate, swap, yaw_deg=80.0, segment=seg, stats=st)
    assert not m.active and st['rejected'] == 1
    m2 = build_matte(plate, swap, yaw_deg=80.0, segment=None)
    assert not m2.active


def test_feature_cores_keep_the_paste_feather_off_the_nose():
    plate = _img(_face(10))
    swap = plate.copy()
    lm = np.zeros((106, 2), np.float32)
    lm[:] = (110, 128)
    lm[[72, 73, 74, 86, 78, 79, 80, 85, 84]] = [(160, 100), (170, 110), (178, 125), (176, 130),
                                                (165, 140), (170, 138), (174, 135), (160, 135), (155, 138)]
    m = build_matte(plate, swap, yaw_deg=80.0, segment=seg, landmarks_crop=lm)
    assert m.extend[112:132, 162:174].min() > 0.95       # the nose core, inside the target
    assert m.extend[10:30, 10:30].max() == 0.0


def test_strength_ramps_with_yaw_and_target_keep_skips_a_segmenter_call():
    plate = _img(_face(10))
    swap = _img(_face(22))
    calls = []

    def counting(crop):
        calls.append(1)
        return seg(crop)

    half = build_matte(plate, swap, yaw_deg=35.0, segment=counting, target_keep=seg(plate))
    assert len(calls) == 1                                # only the swap crop
    full = build_matte(plate, swap, yaw_deg=80.0, segment=seg)
    assert abs(half.extend.max() - 0.5) < 1e-6 and abs(full.extend.max() - 1.0) < 1e-6


def test_keep_and_fill_follow_the_size_they_are_given():
    plate = _img(_face(22))
    swap = _passthrough_swap(plate)
    m = build_matte(plate, swap, yaw_deg=80.0, segment=seg, fill=True)
    big = cv2.resize(swap, (512, 512), interpolation=cv2.INTER_LINEAR)
    out = m.fill(big)
    assert out.shape == big.shape and abs(out[250:262, 367:378].mean() - BG) < 20
    k3 = m.keep(seg(_img(_face(10)))[..., None])
    assert k3.shape == (N, N, 1)


def test_stats_summary_line():
    st = Stats()
    assert 'no face past' in st.summary_line()
    local = {}
    build_matte(_img(_face(10)), _img(_face(22)), yaw_deg=80.0, segment=seg, stats=local)
    st.merge(local)
    assert '1 turned faces' in st.summary_line() and 'claimed on 1' in st.summary_line()
    assert isinstance(FaceMatte.none(), FaceMatte)


def test_the_targets_soft_rim_is_released_where_the_swap_face_carries_on():
    """XSeg's edge on the target is a ramp, not a step: a pixel it scores 0.4
    'keep' is still 40% plate. Where the swap's face carries on past that rim,
    the plate must not show through; deep inside the target face, the mask
    engine's verdict is left alone."""
    plate = _img(_face(10))
    swap = _img(_face(22))
    tk = seg(plate)
    edge = _face(10) & (cv2.erode(_face(10).astype(np.uint8), np.ones((5, 5), np.uint8)) == 0)
    tk[edge] = 0.4                                        # a soft target edge
    tk[100:110, 100:110] = 0.6                            # an interior verdict (say, glasses)
    m = build_matte(plate, swap, yaw_deg=80.0, segment=seg, target_keep=tk)
    keep = m.keep(tk)
    nose_edge = edge.copy()
    nose_edge[:, :172] = False                            # the rim along the nose tip, inside the swap
    assert nose_edge.any() and keep[nose_edge].max() < 0.05
    assert abs(keep[100:110, 100:110].mean() - 0.6) < 1e-6


def test_protections_beyond_the_silhouette_survive_the_release():
    """A glasses frame on the nose bridge, as RealityUX composites it: XSeg calls
    it face (keep ~0), the fused mask keeps it (1). Releasing the target's
    silhouette must not release that."""
    plate = _img(_face(10))
    swap = _img(_face(22))
    tk = seg(plate)
    fused = tk.copy()
    fused[118:124, 150:176] = 1.0                         # the frame, up to the silhouette rim
    m = build_matte(plate, swap, yaw_deg=80.0, segment=seg, target_keep=tk)
    keep = m.keep(fused)
    assert keep[118:124, 150:176].min() > 0.99
    assert keep[126:136, 182:190].max() < 0.05            # the swap's nose below it is still owned


def test_soft_dip_inside_feature_core_is_released_while_enclosed_occluder_stays():
    """Soft profile highlight dips (kt < 0.5) inside the mouth/nose feature core
    are released to the swap while enclosed occluders (kt >= 0.5) remain kept."""
    plate = _img(_face(10))
    swap = _img(_face(22))
    tk = seg(plate)
    lm = np.zeros((106, 2), np.float32)
    lm[:] = (110, 128)
    # Place mouth core landmarks around (125, 165) deep inside the face core
    mouth_pts = [(118, 162), (132, 162), (132, 170), (118, 170), (125, 166)]
    for idx, pt in zip([52, 55, 61, 65, 68, 70], mouth_pts + [(125, 166)]):
        lm[idx] = pt
    tk[163:169, 120:130] = 0.25                          # soft highlight inside mouth core
    tk[95:115, 95:115] = 1.0                              # enclosed occluder outside mouth
    m = build_matte(plate, swap, yaw_deg=80.0, segment=seg, target_keep=tk, landmarks_crop=lm)
    keep = m.keep(tk)
    assert keep[164:168, 121:129].max() < 0.05
    assert keep[97:113, 97:113].min() > 0.99


def test_the_background_fill_is_opt_in():
    plate = _img(_face(22))
    swap = _passthrough_swap(plate)
    m = build_matte(plate, swap, yaw_deg=80.0, segment=seg)
    assert m.fill_alpha is None and m.fill(swap) is swap


def test_protected_classes_are_never_handed_to_the_swap():
    """A lens rim standing out past the profile: outside the target face, and the
    swap segmentation calls it face. The parser's glasses class keeps it."""
    plate = _img(_face(10))
    swap = _img(_face(22))
    prot = np.zeros((N, N), np.float32)
    prot[115:142, 188:194] = 1.0
    m = build_matte(plate, swap, yaw_deg=80.0, segment=seg, protect=prot)
    keep = m.keep(seg(plate))
    assert keep[118:139, 189:192].min() > 0.99
    assert keep[120:136, 181:184].max() < 0.05            # the rest of the swap's nose is still owned


# ── MatteSmoother (audit F2b): temporal state for the ownership edge ────────

from roop.face_matte import MatteSmoother  # noqa: E402


def _matte_at(dx, x_edge=190):
    """A matte whose ownership strip sits at a fixed FRAME position, cut by a
    crop shifted dx px (M maps frame -> crop): in the crop the strip moves."""
    own = np.zeros((N, N), np.float32)
    own[100:160, int(x_edge - dx):int(x_edge - dx) + 6] = 1.0
    M = np.float32([[1, 0, -dx], [0, 1, 0]])
    return FaceMatte(own_swap=own.copy(), extend=own.copy(), strength=1.0, reason='t'), M


def test_crop_wobble_is_registered_away_not_averaged_in():
    sm = MatteSmoother(alpha=0.5)
    for t, dx in enumerate([0, 2, -1, 3, 0, 2]):         # the crop wobbles, the face does not
        m, M = _matte_at(dx)
        out = sm.apply(m, key=7, t=t, M=M, crop_size=N)
    ref, _ = _matte_at(2)
    # registered through the frame: the strip stays where it is, full strength
    assert np.abs(out.own_swap - ref.own_swap).max() < 1e-4
    assert sm.stats['smoothed'] == 5


def test_a_jittering_edge_is_steadied():
    sm = MatteSmoother(alpha=0.5)
    raw, smooth = [], []
    for t in range(12):
        m, M = _matte_at(0, x_edge=190 + (3 if t % 2 else 0))   # the edge itself flips
        raw.append(m.own_swap.copy())
        smooth.append(sm.apply(m, key=1, t=t, M=M, crop_size=N).own_swap.copy())
    d_raw = np.mean([np.abs(raw[i] - raw[i - 1]).sum() for i in range(4, 12)])
    d_s = np.mean([np.abs(smooth[i] - smooth[i - 1]).sum() for i in range(4, 12)])
    assert d_s < 0.5 * d_raw


def test_an_outline_that_moved_away_is_not_left_behind():
    """A turning head: the strip sweeps 20 px a frame across the crop while M is
    still (alignment cancels the face, not the outline). Before the reach gate
    every old position survived at 50%, 25%, ... - the stacked ghost contours."""
    sm = MatteSmoother(alpha=0.5)
    for t, x in enumerate([200, 180, 160, 140]):
        m, M = _matte_at(0, x_edge=x)
        out = sm.apply(m, key=3, t=t, M=M, crop_size=N)
    assert out.own_swap[120, 142] >= 0.5          # where the outline IS

    for old in (160, 180, 200):
        assert out.own_swap[120, old + 2] == 0.0, old
        assert out.extend[120, old + 2] == 0.0, old


def test_a_matte_that_drops_out_for_a_frame_still_fades():
    sm = MatteSmoother(alpha=0.5)
    m, M = _matte_at(0)
    sm.apply(m, key=4, t=0, M=M, crop_size=N)
    empty = FaceMatte(own_swap=None, extend=np.zeros((N, N), np.float32), strength=1.0, reason='t')
    out = sm.apply(empty, key=4, t=1, M=M, crop_size=N)
    assert abs(out.own_swap[120, 192] - 0.5) < 1e-6


def test_gaps_tracks_and_inactive_frames_start_over():
    sm = MatteSmoother(alpha=0.5)
    m0, M = _matte_at(0)
    sm.apply(m0, key=1, t=0, M=M, crop_size=N)
    m2, _ = _matte_at(0, x_edge=150)
    out = sm.apply(m2, key=1, t=2, M=M, crop_size=N)       # t jumped: no blend
    assert out.own_swap[120, 152] == 1.0 and out.own_swap[120, 192] == 0.0
    out = sm.apply(_matte_at(0, x_edge=120)[0], key=2, t=3, M=M, crop_size=N)   # other track
    assert out.own_swap[120, 122] == 1.0
    sm.apply(FaceMatte.none(), key=1, t=3, M=M, crop_size=N)                 # turned frontal
    out = sm.apply(_matte_at(0)[0], key=1, t=4, M=M, crop_size=N)
    assert out.own_swap[120, 192] == 1.0 and 'smoothed' not in sm.stats
    sm.reset()
    assert not sm._prev


def load_tests(loader, tests, pattern):
    from tests.unittest_shim import load_tests_for
    return load_tests_for(globals())

