"""Regression tests for impossible face positions produced by tracking/smoothing.

Covers the failure modes observed in a real multi-minute Stage 2 cache:
1. BidirectionalRTSSmoother zeroing/collapsing short or low-weight runs to (0, 0).
2. BidirectionalRTSSmoother quadratic log-scale explosion at low-weight run edges.
3. BidirectionalRTSSmoother dense bbox/landmark inversion and blow-up across gaps.
4. FaceTracker Kalman coasting collapsing aspect to < 1 px, exploding height, or
   coasting from a degenerate (<= 1 px) last observation.
5. _safe_bbox_alignment zooming 60x on inverted or 1-px profile detector boxes
   (while preserving extreme profile faces with valid keypoints).
6. ProcessMgr.process_face isolating an unalignable face instead of failing the
   whole frame.

Pure CPU / NumPy tests: no models, no GPU, no video.
"""
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

APP = Path(__file__).resolve().parents[1]
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

from roop import face_analyser, track_lock  # noqa: E402
from roop.temporal_smoother import BidirectionalRTSSmoother  # noqa: E402
from roop.tracker import FaceTracker  # noqa: E402
from roop.trajectory_cache import template_points  # noqa: E402

TEMPLATE = template_points(112)
MIDDLE = TEMPLATE.mean(0)


def _kps_at(cx, cy, scale=1.5):
    return (np.asarray([cx, cy], np.float64) + scale * (TEMPLATE - MIDDLE)).astype(np.float64)


def _bbox_around(kps, pad=40.0):
    kps = np.asarray(kps, np.float64)
    return np.array([
        kps[:, 0].min() - pad, kps[:, 1].min() - pad,
        kps[:, 0].max() + pad, kps[:, 1].max() + pad,
    ], np.float64)


def _face_dict(cx, cy=200.0, w=80.0, h=110.0, emb=(1.0, 0.0, 0.0, 0.0), score=0.9):
    kps = np.array([
        [cx - w * 0.2, cy - h * 0.15],
        [cx + w * 0.2, cy - h * 0.15],
        [cx, cy],
        [cx - w * 0.15, cy + h * 0.18],
        [cx + w * 0.15, cy + h * 0.18],
    ], dtype=np.float32)
    return {
        'bbox': np.array([cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5], dtype=np.float32),
        'kps': kps,
        'embedding': np.asarray(emb, dtype=np.float32),
        'det_score': np.float32(score),
    }


def _track_record(kps, bbox=None, tid=1, sharp=100.0, **more):
    kps = np.asarray(kps, np.float32)
    lm = (kps.mean(0) + 1.4 * (np.tile(kps, (22, 1))[:106] - kps.mean(0))).astype(np.float32)
    box = np.asarray(_bbox_around(kps, pad=30.0) if bbox is None else bbox, np.float32)
    return {
        'kps': kps.copy(),
        'landmark_2d_106': lm.copy(),
        'bbox': box.copy(),
        'det_score': 0.9,
        '_track_id': tid,
        '_sharp': sharp,
        track_lock.RAW: (kps.copy(), lm.copy(), box.copy()),
        **more,
    }


# ── 1. BidirectionalRTSSmoother: zero/tiny-weight collapse ──────────────────────────────────────────

def test_rts_cut_isolated_three_frame_run_never_outputs_origin():
    """Frames with w=0 in a cut-isolated <4-frame run used to solve to exact [0, 0]."""
    sm = BidirectionalRTSSmoother()
    kps = np.stack([_kps_at(820 + i * 5, 560 + i * 5) for i in range(4)])
    dense = np.array([[[700.0, 500.0], [1000.0, 640.0]]] * 4)
    pose = np.array([[46.0, -8.0, -41.0], [-18.0, 5.0, 43.0], [-15.0, -17.0, 37.0], [30.0, 0.0, 0.0]])
    r = sm.smooth(
        [100, 101, 102, 103], kps, quality=[1.0, 0.0, 0.0, 1.0],
        pose=pose, cuts={100, 103}, dense=dense,
    )
    for idx in (1, 2):
        # Must decline (NaN) instead of writing exact (0, 0) geometry.
        assert not np.isfinite(r.kps[idx]).any(), f'frame {idx} collapsed to {r.kps[idx]}'
        assert not np.isfinite(r.dense[idx]).any()
        assert not np.isfinite(r.pose[idx]).any()
    # Trusted endpoints stay intact.
    assert np.allclose(r.kps[0], kps[0], atol=1e-2)
    assert np.allclose(r.kps[3], kps[3], atol=1e-2)


def test_rts_single_frame_tiny_quality_never_shrinks_toward_origin():
    """When w << 1e-9, ab[3] = w + 1e-9 dominated and shrank face/pose toward (0, 0)."""
    sm = BidirectionalRTSSmoother()
    kps = np.stack([_kps_at(800.0, 500.0, scale=0.8)])
    dense = np.array([[[700.0, 400.0], [900.0, 600.0]]])
    pose = np.array([[45.0, -10.0, -40.0]])
    r = sm.smooth([10], kps, quality=[1e-4], pose=pose, dense=dense)
    if np.isfinite(r.kps[0]).any():
        assert np.allclose(r.kps[0], kps[0], atol=1.0), r.kps[0]
        assert np.allclose(r.dense[0], dense[0], atol=1.0), r.dense[0]
    else:
        assert not np.isfinite(r.kps[0]).any()


def test_rts_short_run_without_cuts_not_pulled_to_zero_by_padding():
    """Trailing dummy frames (T = at[-1] + 4) pulled short zero-weight tails to (0, 0)."""
    sm = BidirectionalRTSSmoother()
    kps = np.stack([_kps_at(820 + i * 5, 560 + i * 5) for i in range(3)])
    dense = np.array([[[700.0, 500.0], [1000.0, 640.0]]] * 3)
    r = sm.smooth([10, 11, 12], kps, quality=[1.0, 0.0, 0.0], dense=dense)
    for idx in (1, 2):
        assert not np.isfinite(r.kps[idx]).any(), f'frame {idx} pulled to {r.kps[idx]}'


# ── 2. BidirectionalRTSSmoother: quadratic log-scale / position / dense explosion ───────────────────

def test_rts_low_weight_edge_never_explodes_log_scale():
    """A low-weight leading tail before a curving trusted segment extrapolated exp(log_scale) wildly."""
    sm = BidirectionalRTSSmoother()
    # Frames 0..36 are missing/untrusted; frames 37..44 shrink smoothly with slight positive curvature.
    t_tail = np.arange(8, dtype=np.float64)
    log_s = 1.0 - 0.12 * t_tail + 0.008 * (t_tail ** 2)
    scales = np.exp(log_s)
    kps_list = [_kps_at(900.0 + 6.0 * t, 500.0 + 3.0 * t, scale=s) for t, s in zip(t_tail, scales)]
    frames = np.concatenate([[0, 13], np.arange(37, 45)])
    kps = np.stack([_kps_at(870.0, 480.0, scale=1.8), _kps_at(885.0, 490.0, scale=1.9)] + kps_list)
    quality = np.array([0.05, 0.05] + [1.0] * 8)
    dense = np.stack([_bbox_around(k).reshape(2, 2) for k in kps])

    r = sm.smooth(frames, kps, quality=quality, dense=dense)
    ref_iod = float(np.linalg.norm(kps[2, 1] - kps[2, 0]))
    for idx in (0, 1):
        if np.isfinite(r.kps[idx]).any():
            iod = float(np.linalg.norm(r.kps[idx, 1] - r.kps[idx, 0]))
            assert 0.45 * ref_iod <= iod <= 2.2 * ref_iod, f'idx={idx} iod={iod} ref={ref_iod}'
            cx, cy = r.kps[idx].mean(0)
            assert abs(cx - kps[idx].mean(0)[0]) < 400.0
            assert abs(cy - kps[idx].mean(0)[1]) < 400.0


def test_rts_collapsing_scale_gap_never_collapses_kps_to_point():
    """Steeply shrinking scale across a 20-frame gap collapsed kps to a single point (iod ~ 5e-7)."""
    sm = BidirectionalRTSSmoother()
    frames = [0, 1, 2, 3, 20]
    scales = [0.5, 0.4, 0.3, 0.2, 0.05]
    kps = np.stack([_kps_at(800.0 + i * 10, 500.0 + i * 10, scale=s) for i, s in enumerate(scales)])
    quality = [1.0, 1.0, 1.0, 1.0, 0.05]
    dense = np.stack([_bbox_around(k, pad=20.0).reshape(2, 2) for k in kps])
    r = sm.smooth(frames, kps, quality=quality, dense=dense)
    if np.isfinite(r.kps[-1]).any():
        span = float(np.ptp(r.kps[-1], axis=0).max())
        assert span > 1.0, f'collapsed kps at last frame: {r.kps[-1]}'


def test_track_lock_refuses_inverted_or_exploded_bbox_from_smoother():
    """track_lock must never overwrite a valid tracked bbox with an inverted or zero bbox."""
    faces = {}
    for f in range(8):
        kps = _kps_at(680.0 + f * 2.0, 260.0, scale=1.5)
        faces[f] = [_track_record(kps, bbox=[620.0, 40.0, 900.0, 390.0])]
    # Force a bogus smoother path whose bbox is inverted on frames 3 and 4.
    real_smooth = BidirectionalRTSSmoother.smooth

    def bad_smooth(self, frames, kps, *args, **kwargs):
        res = real_smooth(self, frames, kps, *args, **kwargs)
        bad_dense = res.dense.copy()
        bad_dense[3, 174:] = [[1100.0, -179.0], [431.0, 843.0]]  # inverted width (-669)
        bad_dense[4, 174:] = [[500.0, 500.0], [500.0, 500.0]]    # zero size
        return res._replace(dense=bad_dense)

    before_3 = faces[3][0]['bbox'].copy()
    before_4 = faces[4][0]['bbox'].copy()
    with mock.patch.object(BidirectionalRTSSmoother, 'smooth', bad_smooth):
        track_lock.apply(faces, {1: (0, None)}, set(), 8)
    assert np.array_equal(faces[3][0]['bbox'], before_3)
    assert np.array_equal(faces[4][0]['bbox'], before_4)
    assert '_stage2_geometry' not in faces[3][0]
    assert '_stage2_geometry' not in faces[4][0]
    assert faces[2][0].get('_stage2_geometry') is True


# ── 3. FaceTracker.coast: runaway aspect/height and degenerate source box ────────────────────────────

def test_tracker_coast_refuses_collapsed_aspect_width():
    """Rapid negative aspect velocity drove w -> 1e-3 * h (0.2 x 224 px) during coast."""
    tracker = FaceTracker(max_age=30, max_coast=15, min_hits_to_coast=3)
    # Rapidly narrowing face box gives Kalman strong negative da velocity.
    widths = [110.0, 95.0, 75.0, 55.0, 35.0]
    for i, w in enumerate(widths):
        tracker.update([_face_dict(400.0, 300.0, w=w, h=120.0)], i)
    for step in range(len(widths), len(widths) + 10):
        tracker.update([], step)
        for f in tracker.coast(step, frame_shape=(720, 1280, 3)):
            bb = f['bbox']
            w, h = float(bb[2] - bb[0]), float(bb[3] - bb[1])
            assert w > 1.0 and h > 1.0, f'step={step} degenerate coasted box {bb}'
            assert 0.45 * widths[-1] <= w <= 2.2 * widths[-1], f'step={step} w={w} last={widths[-1]}'


def test_tracker_coast_refuses_exploded_height():
    """Rapid positive height velocity exploded coasted box height past 2.2x."""
    tracker = FaceTracker(max_age=30, max_coast=15, min_hits_to_coast=3)
    heights = [80.0, 110.0, 145.0, 185.0, 230.0]
    for i, h in enumerate(heights):
        tracker.update([_face_dict(600.0, 360.0, w=120.0, h=h)], i)
    for step in range(len(heights), len(heights) + 15):
        tracker.update([], step)
        for f in tracker.coast(step, frame_shape=(720, 1280, 3)):
            bb = f['bbox']
            w, h = float(bb[2] - bb[0]), float(bb[3] - bb[1])
            assert w > 1.0 and h > 1.0
            assert h <= 2.2 * heights[-1], f'step={step} exploded h={h} last={heights[-1]}'


def test_tracker_coast_refuses_degenerate_last_bbox():
    """A detector box clamped to 1 px tall at the frame bottom must never seed a coast."""
    tracker = FaceTracker(max_age=30, max_coast=15, min_hits_to_coast=3)
    for i in range(4):
        thin = _face_dict(600.0, 719.5, w=110.0, h=1.0)
        thin['bbox'] = np.array([545.0, 719.0, 655.0, 720.0], dtype=np.float32)
        tracker.update([thin], i)
    tracker.update([], 4)
    assert tracker.coast(4, frame_shape=(720, 1280, 3)) == []
    assert tracker.stats['coast_refused_geom'] == 1


def test_tracker_coast_healthy_track_unchanged():
    """Normal steady-size motion still coasts cleanly."""
    tracker = FaceTracker(max_age=30, max_coast=15, min_hits_to_coast=3)
    for i in range(6):
        tracker.update([_face_dict(200.0 + i * 4.0, 300.0, w=80.0, h=100.0)], i)
    tracker.update([], 6)
    coasted = tracker.coast(6, frame_shape=(720, 1280, 3))
    assert len(coasted) == 1
    bb = coasted[0]['bbox']
    assert 70.0 < float(bb[2] - bb[0]) < 90.0
    assert 90.0 < float(bb[3] - bb[1]) < 110.0


# ── 4. _safe_bbox_alignment: extreme profile & inverted/zero boxes ───────────────────────────────────

def test_safe_bbox_alignment_handles_inverted_and_zero_bbox_using_kps():
    """Inverted or 0-size bbox must fall back to valid kps spread, not 60x zoom."""
    from roop.visibility_alignment import regularize_alignment

    kps = _kps_at(640.0, 340.0, scale=1.0)
    for bad_bbox in (
        np.array([700.0, 420.0, 580.0, 260.0], np.float32),   # inverted x & y
        np.array([640.0, 340.0, 640.0, 340.0], np.float32),   # zero size
        np.array([616.0, 344.0, 677.0, 345.0], np.float32),   # 1-px height (real profile det)
    ):
        M = face_analyser._safe_bbox_alignment(kps, bad_bbox, TEMPLATE)
        reg = regularize_alignment(M)
        assert reg is not None, f'unregularizable M={M} for bbox={bad_bbox}'
        scale = float(np.hypot(reg[0, 0], reg[1, 0]))
        assert 0.1 < scale < 10.0, f'bad scale={scale} for bbox={bad_bbox}'


def test_safe_bbox_alignment_keeps_collinear_profile_with_valid_bbox():
    """Full-profile collinear kps with a valid positive bbox must remain alignable."""
    from roop.visibility_alignment import regularize_alignment

    collinear = np.array([[550, 320], [550, 340], [550, 360], [550, 380], [550, 400]], np.float32)
    valid_bbox = np.array([500.0, 300.0, 600.0, 450.0], np.float32)
    M = face_analyser._safe_bbox_alignment(collinear, valid_bbox, TEMPLATE)
    assert regularize_alignment(M) is not None


# ── 5. ProcessMgr.process_face last safety net ───────────────────────────────────────────────────────

def test_process_face_withholds_unalignable_face_without_raising():
    """One unalignable face must be withheld instead of aborting the whole frame."""
    from roop.ProcessMgr import ProcessMgr

    mgr = object.__new__(ProcessMgr)
    mgr._tls = SimpleNamespace(frame_idx=17683, withheld=0, unpainted_reason=None)
    mgr.total_swaps = 0
    mgr.total_withheld = 0
    mgr.processors = []
    mgr.input_face_datas = []
    mgr.options = SimpleNamespace(subsample_size=128)
    mgr._dispatch_epoch = 1
    mgr._permission_frame = lambda: 17683
    mgr._temporal_track_id = lambda f: f.get('_track_id')
    mgr._cur_mask_stab = lambda: None
    mgr._temporal_engine = lambda name: None

    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    face = {'bbox': np.array([-16367, 3471, 21897, 6881], np.float32),
            'kps': np.zeros((5, 2), np.float32), '_track_id': 65}

    with mock.patch('roop.ProcessMgr.canonicalize_face_alignment',
                    side_effect=ValueError('could not construct a finite face alignment matrix')), \
         mock.patch('roop.ProcessMgr.bar_write'):
        out = mgr.process_face(0, face, frame, plate=frame)

    assert out is frame
    assert mgr._tls.withheld == 1
