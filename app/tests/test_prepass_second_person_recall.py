"""A person the ROI cannot see must still be detected every frame (d1.mp4, the kiss).

Two people are selected. One face is easy; the other is lying sideways against it, so the
full-frame partial-miss rescue is the only detector call that sees it. Once that person's
track is lost the temporal pre-pass drew its ROI around the OTHER, live face alone: the ROI
"succeeded" every frame, the full frame ran only on the periodic recovery pass, and the person
was un-detected - then un-swapped - in between. Measured on d1.mp4 (418 frames): the full-frame
path with expected_count=2 finds both faces on 209 of 209 sampled frames, while the pre-pass
observed the second face on about a quarter of them and the render left it unswapped on 110.

These drive the real pre-pass (`_precompute_temporal`) with a counted detector stub, the same
way test_prepass_interval_pipeline.py does.
"""
import contextlib
import io
import os
import sys
from unittest import mock

import numpy as np
import pytest

cv2 = pytest.importorskip('cv2')
pytestmark = pytest.mark.gpu            # imports the pre-pass module (insightface / the ML stack), like its siblings

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if APP not in sys.path:
    sys.path.insert(0, APP)

from insightface.app.common import Face                                  # noqa: E402

import roop.globals                                                      # noqa: E402
from roop import face_util                                               # noqa: E402
from roop.procmgr_tracking import TrackingMixin                          # noqa: E402,F401
from tests.test_prepass_interval_pipeline import (                       # noqa: E402
    FACE_H, FACE_W, H, W, Mgr, _blur_noise, _path)


def load_tests(loader, tests, pattern):
    from tests.unittest_shim import load_tests_for
    return load_tests_for(globals())


N = 40
SECOND_X0, SECOND_Y0 = 215, 60           # right of the first face's whole path at N = 40


def _embedding(seed):
    emb = np.random.default_rng(seed).normal(size=512).astype(np.float32)
    return emb / np.linalg.norm(emb)


EMB_A, EMB_B = _embedding(7), _embedding(11)


def _face(x0, y0, emb):
    cx, cy = x0 + FACE_W / 2.0, y0 + FACE_H / 2.0
    kps = np.array([[cx - 20, cy - 18], [cx + 20, cy - 18], [cx, cy], [cx - 16, cy + 28], [cx + 16, cy + 28]],
                   np.float32)
    ang = np.linspace(0, 2 * np.pi, 106, endpoint=False)
    lm = np.stack([cx + 34 * np.cos(ang), cy + 46 * np.sin(ang)], 1).astype(np.float32)
    return Face(bbox=np.array([x0, y0, x0 + FACE_W, y0 + FACE_H], np.float32), kps=kps, landmark_2d_106=lm,
                det_score=0.95, embedding=emb.copy())


def _frames():
    bg = _blur_noise(H, W, 1, sigma=3.0)
    face_a = _blur_noise(FACE_H, FACE_W, 2, sigma=1.6)
    face_b = _blur_noise(FACE_H, FACE_W, 3, sigma=1.6)
    frames, truth = [], []
    for t in range(N):
        cx, cy = _path(t)
        x0, y0 = int(round(cx - FACE_W / 2)), int(round(cy - FACE_H / 2))
        g = bg.copy()
        g[y0:y0 + FACE_H, x0:x0 + FACE_W] = face_a
        g[SECOND_Y0:SECOND_Y0 + FACE_H, SECOND_X0:SECOND_X0 + FACE_W] = face_b
        frames.append(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR))
        truth.append((x0, y0))
    return frames, truth


def run_prepass(*, roi_sees_both, monkeypatch, full_sees=2, full_finds_only_second=False):
    monkeypatch.setenv('ROOP_PREPASS_DETECT_INTERVAL', '1')
    monkeypatch.delenv('ROOP_TEMPORAL_ROI_INTERVAL', raising=False)
    monkeypatch.setattr(roop.globals, 'TARGET_FACE_GROUP', [0, 1], raising=False)
    frames, truth = _frames()
    by_id = {id(f): i for i, f in enumerate(frames)}
    full_frames = set()

    def both(i):
        return [_face(*truth[i], EMB_A), _face(SECOND_X0, SECOND_Y0, EMB_B)]

    def full(frame, *a, **kw):
        i = by_id[id(frame)]
        full_frames.add(i)
        found = both(i)[:full_sees if i >= 3 else 2]      # the first frames establish the tracks
        if full_finds_only_second and i >= 3:
            found = both(i)[1:]
        # What the real get_all_faces reports to the pre-pass's RescueBackoff: the partial-miss
        # rescue ran (the first pass finds one face of two) and gained whatever it added.
        ran = kw.get('rescue', True) and len(found) < 2
        face_util._RESCUE_TL.outcome = (ran, max(0, len(found) - 1) if ran else 0)
        return found

    def roi(frame, crop, *a, **kw):
        i = by_id[id(frame)]
        return both(i) if roi_sees_both else both(i)[:1]

    mgr = Mgr()
    mgr.target_face_datas = [mock.Mock(embedding=EMB_A), mock.Mock(embedding=EMB_B)]
    mgr.target_face_groups = [0, 1]
    patches = [mock.patch('roop.face_util.get_all_faces', full),
               mock.patch('roop.face_util.get_all_faces_in_roi', roi),
               mock.patch('roop.procmgr_tracking.session_pool.detmask_pooling_enabled', lambda: False),
               mock.patch('roop.procmgr_tracking.session_pool.detmask_pool_size', lambda *a, **kw: 1)]
    was, roop.globals.processing = roop.globals.processing, True
    try:
        with contextlib.ExitStack() as stack:
            for p in patches:
                stack.enter_context(p)
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            mgr._precompute_temporal(None, frames, 0, N, N)
    finally:
        roop.globals.processing = was
    return mgr, full_frames


def _second_person_observed(mgr):
    """Frames on which the second person holds a REAL detection, not a gap-fill."""
    return {f for f, faces in mgr._temporal_faces.items()
            for face in faces
            if abs(float(face.bbox[0]) - SECOND_X0) < 20 and not face.get('_interpolated')}


def test_a_person_the_roi_cannot_see_is_detected_on_every_frame(monkeypatch):
    mgr, _ = run_prepass(roi_sees_both=False, monkeypatch=monkeypatch)
    observed = _second_person_observed(mgr)
    # Before the fix: the periodic full pass only, a frame in eight plus the start-up frames.
    assert len(observed) >= 0.9 * N, sorted(set(range(N)) - observed)


def test_the_roi_stays_the_fast_path_while_it_sees_everybody(monkeypatch):
    mgr, full_frames = run_prepass(roi_sees_both=True, monkeypatch=monkeypatch)
    assert len(_second_person_observed(mgr)) >= 0.9 * N
    # The periodic recovery pass and the start-up frames only: no full-frame call per frame.
    assert len(full_frames) <= N // 4, sorted(full_frames)


def _first_person_observed(mgr):
    return {f for f, faces in mgr._temporal_faces.items()
            for face in faces
            if abs(float(face.bbox[0]) - SECOND_X0) >= 20 and not face.get('_interpolated')}


def test_a_person_who_is_simply_not_in_shot_does_not_cost_a_full_frame_call_per_frame(monkeypatch):
    """Two selected, one on screen: the full-frame rescue is futile, so the backoff stands the fallback down."""
    mgr, full_frames = run_prepass(roi_sees_both=False, monkeypatch=monkeypatch, full_sees=1)
    assert len(full_frames) <= N // 2, sorted(full_frames)
    assert len(_first_person_observed(mgr)) >= 0.9 * N


def test_a_face_the_roi_found_is_never_traded_for_a_full_frame_miss(monkeypatch):
    """The ROI carries the roll hint; a full-frame call that comes back empty must not discard its face."""
    mgr, _ = run_prepass(roi_sees_both=False, monkeypatch=monkeypatch, full_sees=0)
    assert len(_first_person_observed(mgr)) >= 0.9 * N


def test_a_roi_face_survives_a_full_frame_that_found_a_different_face_instead(monkeypatch):
    """Equal counts are not equal faces: the ROI found person A, the full frame found only B."""
    mgr, _ = run_prepass(roi_sees_both=False, monkeypatch=monkeypatch, full_finds_only_second=True)
    assert len(_first_person_observed(mgr)) >= 0.9 * N


def test_frames_that_stay_short_of_the_selected_people_are_reported_for_review(monkeypatch):
    """Rescued or not, a frame with fewer faces than people is named with its reason, never dropped silently."""
    mgr, _ = run_prepass(roi_sees_both=False, monkeypatch=monkeypatch, full_sees=1)
    review = mgr._needs_review
    assert set(review) == {'partial_miss', 'rescue_skipped'}       # rescued in vain, then backed off
    assert sorted(review['partial_miss'] + review['rescue_skipped']) == list(range(3, N))


def test_a_clip_where_everybody_is_found_needs_no_review(monkeypatch):
    mgr, _ = run_prepass(roi_sees_both=True, monkeypatch=monkeypatch)
    assert mgr._needs_review == {}
