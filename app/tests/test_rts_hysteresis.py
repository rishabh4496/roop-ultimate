"""Tracking stage 4: two-way smoothing of the face position, swaps that do not blink, and when identity may veto.

Numbers only: no model, no video, no picture.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pytest

APP = Path(__file__).resolve().parents[1]
for _p in (str(APP), str(APP / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from roop import association_cost as ac  # noqa: E402
from roop import identity_lock as il  # noqa: E402
from roop import temporal_state_machine as tsm  # noqa: E402
from roop.temporal_smoother import BidirectionalRTSSmoother, frame_quality  # noqa: E402
from roop.trajectory_cache import similarity_matrices, template_points  # noqa: E402

TEMPLATE = template_points(112)
MIDDLE = TEMPLATE.mean(0)
CLEAN, OCCLUDED, BLURRED, FADING, ABSENT = (tsm.SwapState.LOCKED_CLEAN, tsm.SwapState.LOCKED_OCCLUDED,
                                            tsm.SwapState.LOCKED_MOTION_BLUR, tsm.SwapState.EXIT_FADING,
                                            tsm.SwapState.ABSENT)


# ── a face whose true position is known ───────────────────────────────────────────────────────────────

def five_points(centre, roll, scale=1.5):
    """(N, 5, 2): the template's points turned by `roll` degrees, `scale` times as large, around `centre`."""
    a = np.radians(np.broadcast_to(roll, len(centre)))
    turn = np.stack([np.stack([np.cos(a), -np.sin(a)], -1), np.stack([np.sin(a), np.cos(a)], -1)], -2)
    return np.asarray(centre)[:, None] + scale * np.einsum("nij,kj->nki", turn, TEMPLATE - MIDDLE)


def roll_of(matrices):
    """Degrees the crop matrix undoes: the roll of the face."""
    return -np.degrees(np.arctan2(matrices[:, 1, 0], matrices[:, 0, 0]))


def apart(a, b):
    return np.abs((np.asarray(a) - b + 180.0) % 360.0 - 180.0)


def shaking_head(n=144, period=48):
    """One shake every 2 s at 24 fps: up to 3.9 degrees and 7.9 pixels a frame."""
    phase = 2 * np.pi * np.arange(n) / period
    return np.column_stack([300 + 60 * np.sin(phase), 240 + 10 * np.cos(phase)]), 30 * np.sin(phase)


# ── the smoother ──────────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("start", [58, 63, 68, 73, 79])         # from the turning point to the fastest part
@pytest.mark.parametrize("wrong", [False, True], ids=["nothing found", "found in the wrong place"])
def test_blur_dropout_in_a_fast_turn_is_crossed_without_lag_or_snap_back(start, wrong):
    centre, roll = shaking_head()
    n, gap = len(centre), slice(start, start + 10)
    rng = np.random.default_rng(1)
    kps = five_points(centre, roll) + rng.normal(0, 0.15, (n, 5, 2))        # 0.3 % of the eye distance, as measured
    pose = np.column_stack([roll, np.zeros(n), roll]) + rng.normal(0, 0.2, (n, 3))
    quality = np.ones(n)
    if wrong:                                                   # the finder stays where it saw the face last
        kps[gap], pose[gap], quality[gap] = kps[start - 1], pose[start - 1], frame_quality(0.1, 0.3)
    else:
        kps[gap], pose[gap], quality[gap] = np.nan, np.nan, 0.0
    r = BidirectionalRTSSmoother().smooth(np.arange(n), kps, quality, pose)
    around = slice(start - 5, start + 15)                       # with the frames where a snap-back would show
    assert np.linalg.norm(r.state[around, :2] - centre[around], axis=1).max() <= 1.0
    assert apart(roll_of(r.matrices), roll)[around].max() <= 1.0
    assert apart(r.pose[around, 0], roll[around]).max() <= 1.0


def test_smoothing_calms_a_still_face():
    n = 200
    kps = five_points(np.tile([300.0, 240.0], (n, 1)), 0.0) + np.random.default_rng(2).normal(0, 0.15, (n, 5, 2))
    r = BidirectionalRTSSmoother().smooth(np.arange(n), kps)

    def shake(x):
        return np.sqrt(np.mean(np.diff(x, 2, axis=0) ** 2))
    assert shake(r.kps) < 0.25 * shake(kps)


@pytest.mark.parametrize("sign", [1, -1])
def test_roll_passes_180_degrees_without_a_spike(sign):
    n = 120
    roll = 180 + sign * np.linspace(-60, 60, n)
    kps = five_points(np.tile([300.0, 240.0], (n, 1)), roll) + np.random.default_rng(3).normal(0, 0.25, (n, 5, 2))
    pose = np.column_stack([np.zeros(n), np.zeros(n), (roll + 180) % 360 - 180])
    r = BidirectionalRTSSmoother().smooth(np.arange(n), kps, pose=pose)
    assert apart(roll_of(r.matrices), roll).max() <= 1.0
    assert apart(r.pose[:, 2], roll).max() <= 1.0 and np.abs(r.pose[:, 2]).max() <= 180.0
    step = apart(roll_of(r.matrices)[1:], roll_of(r.matrices)[:-1])
    assert step.max() <= 2 * 120 / (n - 1)
    assert np.allclose(np.hypot(r.state[:, 3], r.state[:, 4]), 1.0)


def test_nothing_crosses_a_shot_cut():
    n, cut = 100, 50
    centre = np.where(np.arange(n)[:, None] < cut, [200.0, 200.0], [500.0, 260.0])
    roll = np.where(np.arange(n) < cut, 0.0, 40.0)
    kps = five_points(centre, roll)
    r = BidirectionalRTSSmoother().smooth(np.arange(n), kps, cuts={cut})
    assert np.abs(r.kps - kps).max() < 1e-3
    # what one shot measured does not change a number of the other
    other = kps.copy()
    other[cut:] += np.random.default_rng(4).normal(0, 30, (n - cut, 5, 2))
    again = BidirectionalRTSSmoother().smooth(np.arange(n), other, cuts={cut})
    assert np.allclose(again.kps[:cut], r.kps[:cut], atol=1e-9)


def two_pass_rts(z, weight, q):
    """The textbook filter and smoother for one coordinate (position, change, change of the change), frame by frame."""
    F, Q = np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]]), np.diag([0.0, 0.0, q])
    x, P = np.zeros(3), np.eye(3) * 1e7
    seen, ahead = [], []
    for k in range(len(z)):
        if k:
            x, P = F @ x, F @ P @ F.T + Q
        ahead.append((x, P))
        if weight[k] > 0:
            gain = P[:, 0] / (P[0, 0] + 1 / weight[k])
            x, P = x + gain * (z[k] - x[0]), P - np.outer(gain, P[0])
        seen.append((x, P))
    out = [seen[-1][0]]
    for k in range(len(z) - 2, -1, -1):
        G = seen[k][1] @ F.T @ np.linalg.inv(ahead[k + 1][1])
        out.append(seen[k][0] + G @ (out[-1] - ahead[k + 1][0]))
    return np.array(out[::-1])[:, 0]


def test_it_is_the_rts_smoother():
    """Solved as one banded system instead of two loops; the answer is the same."""
    rng = np.random.default_rng(5)
    z, weight = np.cumsum(rng.normal(0, 1, 80)), rng.uniform(0.2, 1, 80)
    weight[30:38] = 0.0
    got = BidirectionalRTSSmoother.solve(z[:, None], weight, np.full(77, 0.05))[:, 0]
    assert np.allclose(got, two_pass_rts(z, weight, 0.05), atol=1e-3)


def test_quality_is_the_product_and_unmeasured_parts_do_not_count():
    assert frame_quality(0.9, 0.9, 0.9) == pytest.approx(frame_quality(0.9 ** 3))
    assert frame_quality(1.0, np.nan, np.nan) == 1.0 == frame_quality(3.0)
    q = frame_quality(np.linspace(0, 1, 50))
    assert np.all(np.diff(q) >= 0) and q[0] == 0.0


def test_matrix_and_points_belong_together_also_with_wide_pixels():
    centre, roll = shaking_head(60)
    kps = five_points(centre, roll)
    for sar in (1.0, 4 / 3):
        r = BidirectionalRTSSmoother().smooth(np.arange(60), kps, template=TEMPLATE, sar=sar)
        assert np.abs(similarity_matrices(r.kps, TEMPLATE, sar) - r.matrices).max() < 0.02
        assert np.abs(r.kps - kps).max() < 1.0


def test_frames_without_any_measurement_and_single_frames():
    s = BidirectionalRTSSmoother()
    assert not np.isfinite(s.smooth([4, 5], np.full((2, 5, 2), np.nan)).kps).any()
    one = five_points(np.array([[300.0, 240.0]]), 10.0)
    assert np.allclose(s.smooth([7], one).kps, one, atol=1e-3)
    assert len(s.smooth([], np.zeros((0, 5, 2))).kps) == 0


def test_a_thousand_frames_take_at_most_10_ms():
    n = 1000
    centre, roll = shaking_head(n)
    kps, pose = five_points(centre, roll), np.column_stack([roll, np.zeros(n), roll])
    s, best = BidirectionalRTSSmoother(), np.inf
    for _ in range(10):
        t = time.perf_counter()
        s.smooth(np.arange(n), kps, np.ones(n), pose, cuts={300, 700})
        best = min(best, time.perf_counter() - t)
    print("RTS, 1000 frames: %.2f ms" % (best * 1000))
    assert best <= 0.010


# ── the swap stays on ─────────────────────────────────────────────────────────────────────────────────

def test_fifteen_lost_frames_with_low_cosine_behind_a_hand_never_unswap():
    n, gap = 60, slice(20, 35)
    seen, mask, points, anchors = np.ones(n, bool), np.ones(n), np.ones(n), np.ones(n)
    seen[gap], mask[gap], points[gap], anchors[gap] = False, 0.4, 0.6, 0.4
    t = tsm.swap_timeline(seen, mask, points, anchors=anchors)
    assert np.all(t.opacity == 1.0) and t.active.all()
    assert set(t.states[gap]) == {OCCLUDED} and set(t.states[:20]) == {CLEAN}
    # and the bad cosine of those frames is not asked: distance 0.95, far over any gate
    assert il.verification_frozen(anchors=anchors)[gap].all()
    lock = il.TrackLock()
    for f in range(n):
        frozen = il.verification_frozen(anchors=anchors)[f]
        assert not (gap.start <= f < gap.stop and not frozen), "a veto would have been possible here"
        lock.update(1, f, (0, 0, 10, 10), instant_veto=False)


@pytest.mark.parametrize("mask, points", [(0.16, 0.0), (0.0, 0.16), (0.16, np.nan), (np.nan, 0.16)])
def test_one_of_the_two_trackers_is_enough_to_hold(mask, points):
    seen = np.ones(200, bool)
    seen[50:150] = False
    m, p = np.ones(200), np.ones(200)
    m[50:150], p[50:150] = mask, points
    assert np.all(tsm.swap_timeline(seen, m, p).opacity == 1.0)


def test_two_frames_gone_hold_and_the_third_one_starts_the_fade():
    def run(length):
        seen, gone = np.ones(60, bool), np.ones(60)
        seen[30:30 + length], gone[30:30 + length] = False, 0.0
        return tsm.swap_timeline(seen, gone, gone)
    assert np.all(run(2).opacity == 1.0)
    t = run(20)
    assert np.all(t.opacity[:32] == 1.0)
    assert list(t.states[32:36]) == [FADING] * 4 and set(t.states[36:50]) == {ABSENT}
    assert np.all(t.opacity[36:50] == 0.0) and not t.active[36:50].any()
    down, up = t.opacity[32:36], t.opacity[50:54]
    want = 0.5 * (1 + np.cos(np.pi * np.arange(1, 5) / 5))
    assert np.allclose(down, want) and np.allclose(up, want[::-1])
    assert np.all(t.opacity[54:] == 1.0)
    assert np.abs(np.diff(t.opacity)).max() < 0.35                # never a jump


def test_a_face_that_simply_ends_fades_on_the_frames_it_still_has():
    """Without a tracker nothing can be painted after the last sighting, so the fade has to end there."""
    seen = np.zeros(80, bool)
    seen[10:50] = True
    t = tsm.swap_timeline(seen, paintable=seen)
    assert np.all(t.opacity[14:46] == 1.0)
    assert np.all(np.diff(t.opacity[45:51]) < 0) and t.opacity[49] > 0 and t.opacity[50] == 0
    assert np.all(np.diff(t.opacity[9:15]) > 0)


def test_a_shot_that_begins_and_ends_on_the_face_does_not_fade():
    assert np.all(tsm.swap_timeline(np.ones(30, bool)).opacity == 1.0)


def test_states_name_what_is_wrong_with_the_frame():
    n = 6
    t = tsm.swap_timeline(np.ones(n, bool), overlap=np.array([0, .06, 0, 0, 0, .06]),
                          anchors=np.array([1, 1, .69, 1, np.nan, 1]), blur=np.array([1, 1, 1, .59, np.nan, .1]))
    assert list(t.states) == [CLEAN, OCCLUDED, OCCLUDED, BLURRED, CLEAN, OCCLUDED]


# ── when identity may veto ────────────────────────────────────────────────────────────────────────────

def test_each_sign_freezes_the_veto_at_its_limit():
    f = il.verification_frozen
    assert not f() and not f(overlap=0.05, anchors=0.70, blur=0.60, yaw=55.0)
    assert f(overlap=0.051) and f(anchors=0.69) and f(blur=0.59) and f(yaw=-55.1)
    assert not f(overlap=np.nan, anchors=np.nan, blur=np.nan, yaw=np.nan)        # not measured is no sign
    assert f(overlap=np.array([0.0, 0.2])).tolist() == [False, True]


def test_a_frozen_face_stays_on_its_track_but_the_right_face_is_still_cheaper():
    far, near = 0.95, 0.2
    assert ac.legacy_cost(0.8, far, False, 0.2, 0.7) is None
    held = ac.legacy_cost(0.8, far, False, 0.2, 0.7, frozen=True)
    assert held is not None and held > ac.legacy_cost(0.8, near, False, 0.2, 0.7, frozen=True)
    assert ac.legacy_cost(0.1, far, False, 0.2, 0.7, frozen=True) is None         # position still decides
    assert ac.legacy_cost(0.8, near, False, 0.2, 0.7) == ac.legacy_cost(0.8, near, False, 0.2, 0.7, frozen=True)


def test_a_frozen_frame_teaches_the_identity_state_nothing():
    from roop.temporal_identity import TemporalIdentityStabilizer
    s = TemporalIdentityStabilizer(enabled=True, switch_frames=3)
    own, other = np.eye(2, 512, dtype=np.float32)
    s.propose_identity(1, 0)
    s.update_geometry(1, 0, target_embedding=own, confidence=1.0)
    for f in range(1, 10):
        assert s.propose_identity(1, 5, frozen=True) == 0
        s.update_geometry(1, f, target_embedding=other, confidence=1.0, frozen=True)
    assert np.allclose(s._state(1).target_embedding, own)
    assert [s.propose_identity(1, 5) for _ in range(3)] == [0, 0, 5]            # clean frames still decide


# ── what goes with the five points, and the wiring into the face records ──────────────────────────────

def test_dense_points_and_box_ride_along_and_are_calmed_too():
    centre, roll = shaking_head(96)
    rng = np.random.default_rng(6)
    spread = rng.uniform(-60, 60, (30, 2))
    a = np.radians(roll)
    turn = np.stack([np.stack([np.cos(a), -np.sin(a)], -1), np.stack([np.sin(a), np.cos(a)], -1)], -2)
    true = centre[:, None] + np.einsum("nij,kj->nki", turn, spread)
    noisy = true + rng.normal(0, 0.3, true.shape)
    noisy[40] = np.nan                                           # one frame without them
    r = BidirectionalRTSSmoother().smooth(np.arange(96), five_points(centre, roll), dense=noisy)
    ok = np.arange(96) != 40
    assert np.abs(r.dense - true)[5:-5].max() < 1.5
    assert np.std((r.dense - true)[ok]) < 0.75 * 0.3


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
