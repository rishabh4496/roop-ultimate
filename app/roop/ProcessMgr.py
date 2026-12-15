from roop.degrade import swallowed as _swallowed
from roop import gpu_recovery as _gpu_recovery
from roop import stage_telemetry as _stage_telemetry
import gc
import os
from copy import copy
import cv2
try:
    cv2.setNumThreads(1)
except Exception as _degrade_error:
    _swallowed("roop/ProcessMgr.py:6", _degrade_error, "fallback continued")
    pass
import time
import numpy as np
if int(np.__version__.split(".")[0]) >= 2:
    raise RuntimeError(f"Unsupported NumPy version {np.__version__}. roop-ultimate requires numpy<2.0.0")
import psutil

from roop.ProcessOptions import ProcessOptions

from roop.face_util import get_first_face, get_all_faces, rotate_anticlockwise, rotate_clockwise, rotate_image_180, analysis_pooled
from roop.face_util import face_rotation_action, rotation_improves_upright
from roop.face_util import swap_moved_the_face, SWAP_MOVED_TOL
from roop import face_util
from roop.processors.FaceSwapInsightFace import (verify_tol_for as _swap_verify_tol_for,
                                                  batch_swap_enabled as _batch_swap_enabled)
from roop import orientation
from roop import stage0_preflight as _stage0
from roop import runtime_banner as _runtime_banner
from roop import baseline_probe as _bp
from roop import restore_regions
from roop import synthetic_label as _synthetic_label
from roop import selected_routing
from roop.face_util import estimate_norm, solve_pose_5pt, solve_pose_jaw_5pt
from roop.face_util import offaxis_deg, swap_template_points
from roop.face_analyser import FaceTracker, canonicalize_face_alignment
from roop.lipsync_audio import frame_time
from roop import mouth_custody
from roop import linear_blend as _linear_blend
import roop.util_ffmpeg as util_ffmpeg
from roop.utilities import compute_cosine_distance, get_device, str_to_class
import roop.vr_util as vr

from typing import Any, List, Callable
from roop.typing import Frame, Face
from roop.procmgr_masking import (MaskingMixin, nonfrontal_routing_enabled,
                                  _DEBUG_ANGLE)
from roop.procmgr_color import ColorTransferMixin
from roop.procmgr_merger import MergerMixin
from roop.identity_detail import (restore_identity_detail,
                                  warn_identity_detail_unavailable)
from roop.appearance_conditioning import (TargetAppearanceStabilizer,
                                           analyze_target_appearance,
                                           protect_restorer_output)
from roop.temporal_compositing import TemporalCompositeController
from roop.temporal_quality import (TemporalQualityController, make_observation,
                                   merge_decisions)
from roop.adaptive_enhancer import evaluate_face_frame
from roop.procmgr_tiling import PixelBoostMixin
from roop.procmgr_tracking import TrackingMixin, track_source_index
from roop.procmgr_batch import BatchProcessingMixin, should_emit_frame
from roop.procmgr_stabilization import StabilizationSchedulingMixin
from roop.face_overlap import build_regions as build_face_regions, FaceRegion
from roop import face_contact
from roop import recognizer_adaface as _ada
from roop.target_selection import (normalize_target_selection, resolve_processing_selection,
                                   selection_group_ids)
from roop import live_preview as _live_preview
from roop.procmgr_runtime import selected_hold_dist as _selected_hold_dist
from roop.procmgr_runtime import AUDIT_BOUND_CHILD as _BOUND_CHILD, AUDIT_UNBOUND_CHILD as _UNBOUND_CHILD, _PROFILE, _SELECTED_HOLD_DIST, _UNBOUND_SAME_PERSON, _TRACK_VETO_DIST, _TRACK_VETO_MARGIN, _TRACK_VETO_SINGLE, _TRACK_EMB_MAX, _DEBUG_MATCH, COLOR_RESET, COLOR_CYAN, COLOR_YELLOW, COLOR_PURPLE, _prof, _prof_report, _prof_reset, _gpu_guard, PROGRESS_BAR_FORMAT, wait_while_paused, pause_controller, pause_scope, pause_aware, ChunkedProgress, bar_write, publish_eta as _publish_eta, _audit_hit, audit_over_threshold as _audit_over_threshold, audit_frame_seen, audit_detect_frame_begin, audit_detect_miss, audit_face_begin, _audit_swapped_gapfill, _audit_reset, _audit_report, audit_frame_failed, VETO_SOURCE_REUSED, VETO_SINGLE_ABS, VETO_OTHER_FITS, VETO_FAR_FROM_OWN, AUDIT_SWAP_MOVED, AUDIT_CONF_BY_TRACK, AUDIT_OCC_CARRY, VERIFY_MIN_OFFAXIS, VERIFY_SWAP, VERIFY_AWAY_YAW, VERIFY_AWAY_MOVED_TOL, VERIFY_AWAY_SHAPE_TOL, LOCK_MIN_DET, set_runtime_monitor, set_detailed_profiler
from roop.stage_profiler import StageProfiler
from roop.runtime_optimizer import RuntimeOptimizer, RuntimeMonitor, SafeAdaptiveController
from roop.runtime_scheduler import UnifiedRuntimeScheduler
from roop.video_stream import NVHardwareVideoReader, open_video_capture
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Thread, Lock, local, get_ident, Event
import threading

# Per-worker FaceTracker storage. Module-level rather than on the ProcessMgr
# so no instance attribute can be mistaken for the tracker a worker should
# read; the ONLY way to a tracker from a worker is `get_thread_tracker()`.
_local_tracking_context = threading.local()


def _flag(name):
    """True / False for an explicit 1/0 (on/off, true/false, yes/no) env value, None otherwise."""
    v = os.environ.get(name, '').strip().lower()
    if v in ('1', 'on', 'true', 'yes'):
        return True
    if v in ('0', 'off', 'false', 'no'):
        return False
    return None


def _hf_band_residual():
    """Stage 5: does the flow-guided HF stabiliser carry the restorer's residual (restored - swap) instead of
    the crop's sigma-1 band? ROOP_HF_FLOW_BAND=residual/hf wins; else `roop.globals.hf_flow_band`, else the
    config's `hf_flow_band`."""
    v = (os.environ.get('ROOP_HF_FLOW_BAND', '').strip().lower()
         or str(getattr(roop.globals, 'hf_flow_band', None)
                or getattr(getattr(roop.globals, 'CFG', None), 'hf_flow_band', None)
                or 'hf').strip().lower())
    return v == 'residual'


def _enhancer_freq_split_enabled(options):
    """Stage 4: does the enhancer stabiliser blend the low band only?

    ROOP_ENHANCER_FREQ_SPLIT=0/1 wins; else `roop.globals.enhancer_freq_split`
    when set; else OFF for every restorer.

    It was on by default with UltraMax (Stage 4, to keep the smoothing from
    softening pores). Measured on the Stage 5 gate clip (500 frames 1080p, live
    config, motion-compensated high-band flicker in excess of the source's):
    UltraMax 0.145 with the split, 0.119 without (no restorer: 0.112), for 1.7%
    less face high-band energy (1.744 -> 1.715; source 1.613). Passing the
    current frame's high band through is passing the restorer's pore boil
    through, which was the larger part of UltraMax's flicker. `options` is kept
    for the signature."""
    env = _flag('ROOP_ENHANCER_FREQ_SPLIT')
    if env is not None:
        return env
    g = getattr(roop.globals, 'enhancer_freq_split', None)
    if g is not None:
        return bool(g)
    return False


def _owned_fallback_frame(frame):
    """Snapshot the unswapped target before processors can mutate it in place."""
    try:
        return np.ascontiguousarray(frame).copy()
    except Exception as _degrade_error:
        _swallowed("roop/ProcessMgr.py:71", _degrade_error, "fallback continued")
        return frame


def _face_occluded_frac(face):
    """Safely extract _occluded_landmark_frac from an InsightFace Face or dict.
    InsightFace's Face.__getattr__ returns None for missing attributes instead of
    raising AttributeError, which causes getattr(face, 'key', 0) to yield None.
    """
    if face is None:
        return 0.0
    val = face.get('_occluded_landmark_frac') if isinstance(face, dict) else getattr(face, '_occluded_landmark_frac', None)
    if val is None:
        return 0.0
    try:
        return float(val)
    except (TypeError, ValueError):
        return 0.0


def get_thread_tracker(shared=None, epoch=None, fresh=False):
    """Return the calling thread's own ``FaceTracker``, never another worker's.

    The tracker is order-dependent (Kalman predict + missed-count per call),
    so one instance read by N workers on N different frames extrapolates
    velocity N-fold and coasts phantom faces onto empty background -- see
    `ProcessMgr._dispatch_tracker` for the full account. Every worker
    therefore gets its own instance here, keyed on:

      shared  the run's authority tracker; the thread's copy is a
              `clone_for_block()` of it, so a block starts primed by its
              warm-up frames instead of cold. ``None`` -> a fresh tracker.
      epoch   `ProcessMgr._dispatch_epoch`, bumped per run. Worker threads
              outlive runs and thread-local storage is never cleared, so
              without this a thread would carry last run's tracks into this
              one. A strong ref to `shared` is kept alongside, so its id
              cannot be recycled onto a new run's tracker.
      fresh   force a re-clone even if the key matches: a parallel block
              must start from ITS warm-up, not the previous block's state.
    """
    ctx = _local_tracking_context
    tracker = getattr(ctx, "tracker", None)
    stale = (tracker is None or fresh
             or getattr(ctx, "shared", None) is not shared
             or getattr(ctx, "epoch", None) != epoch)
    if stale:
        tracker = shared.clone_for_block() if shared is not None else FaceTracker(max_age=30)
        ctx.tracker = tracker
        ctx.shared = shared
        ctx.epoch = epoch
    return tracker

# Guards the list of per-thread Stage 5B expression smoothers (see _restore_expression).
_EXPR_SMOOTHERS_LOCK = threading.Lock()
# Guards the one-time build of the expression restorer (see _expression_restorer).
_EXPR_BUILD_LOCK = Lock()
# Guards the one-time build of the lip-sync restorer (see _lipsync_restorer).
_LIPSYNC_BUILD_LOCK = Lock()
from queue import Queue, Full as _QueueFull, Empty as _QueueEmpty


def _configure_opencv_worker_threads(workers):
    """Avoid multiplying frame workers by OpenCV's internal thread pool."""
    raw = os.environ.get('ROOP_CV_THREADS')
    if raw is None or str(raw).strip().lower() in ('', 'auto', 'default'):
        raw = os.environ.get('ROOP_RUNTIME_CV_THREADS', 'auto')
    raw = str(raw).strip().lower()
    try:
        if raw != 'auto':
            value = max(1, min(4, int(raw)))
        else:
            import psutil
            physical = psutil.cpu_count(logical=False) or max(1, int(workers))
            value = 2 if physical // max(1, workers) >= 2 else 1
    except (TypeError, ValueError):
        value = 1
    try:
        # Keep OpenCV's dispatched kernels enabled while bounding its internal
        # pool.  Frame workers, ORT and FFmpeg are configured separately, so
        # this prevents nested oversubscription without disabling SIMD paths.
        if hasattr(cv2, 'setUseOptimized'):
            cv2.setUseOptimized(True)
        cv2.setNumThreads(value)
    except Exception as _degrade_error:
        _swallowed("roop/ProcessMgr.py:127", _degrade_error, "fallback continued")
        pass
    try:
        optimized = bool(cv2.useOptimized()) if hasattr(cv2, 'useOptimized') else None
    except Exception as _degrade_error:
        _swallowed("roop/ProcessMgr.py:131", _degrade_error, "fallback continued")
        optimized = None
    print(f'[CPU] OpenCV kernel threads={value} optimized={optimized} '
          f'across {max(1, workers)} frame workers',
          flush=True)
    return value

# Above this, a stabilizer's warm-up is longer than any block we would be willing
# to hold in memory, so parallel stabilization cannot be made seam-free and the
# scheduler stays sequential instead. Same cap the derivation saturates at.
from roop.one_euro import (_MAX_WARMUP as _MAX_STAB_WARMUP,
                           StreamingStabilizationHistory)


# frame_idx -> [(bbox, source_index), ...] for the faces actually swapped.
# `None` (the default) records nothing at all; tests/two_face_video.py sets it
# to a dict before a run and reads it back. Never touched by the app.
#
# It exists because "which faceset ended up on which person" cannot be measured
# from the output on the frames where it matters: two faces in contact share a
# recognition crop, so re-detecting the result reports each of them as the other
# (see roop/face_contact.py). The decision is the only trustworthy witness.
_SWAP_LOG = None


# Per-frame diagnostic pose logging. Computing source yaw/pitch (estimate_pose)
# every frame purely to print a line is wasted CPU in the hot loop and starves
# the GPU. Off by default; flip to True only when debugging pose correction.
_DEBUG_POSE_LOG = False

# Per-face angle/mask-routing diagnostic (ROOP_DEBUG_ANGLE=1). Prints the yaw and
# pitch proxies, the non-frontal verdict, which masking path was taken, and how
# much of the canonical crop the unwarped box actually covers. Use on a single
# preview frame — it prints per face per processor, so it is noisy on a video.
# `_DEBUG_ANGLE` is imported from procmgr_masking (see the import block above)
# rather than re-read from the environment, so both halves of the diagnostic —
# the mask routing there and the off-axis fade here — are governed by one switch
# and cannot end up half on.

# ── Optional per-stage timing probe (enable with env ROOP_PROFILE=1) ─────────
# Sums wall-clock per pipeline stage across all worker threads. "share" is each
# stage's slice of total CPU work; "ms/call" is the real per-frame / per-face
# cost. Zero overhead when disabled, so it never affects normal runs. A report
# is printed once per video at the end of run_batch_inmem.
# Opt-in batched swap: run the pixel-boost tiles through one inference call.
_BATCH_SWAP = _batch_swap_enabled()

# Opt-in per-frame Selected-Face routing log (assertion 8): identity distance
# for every detected candidate. Off by default -- it is one line per frame.
_LOG_SELECTED_ROUTE = os.environ.get('ROOP_LOG_SELECTED_ROUTE', '0').strip().lower() in ('1', 'true', 'yes', 'on')

# On by default: when the full-frame detect pass in the multi-face branch
# below finds SOME faces but fewer than last frame had (one person went
# small/lateral/occluded while their partner still detected cleanly — the
# side-by-side / interacting-faces flicker case), ROI-redetect just the
# unmatched last-known box(es) instead of accepting the miss. Kill switch kept
# for clean A/B benchmarking and as an escape hatch, same pattern as
# ROOP_TEST_NO_AUTOANGLES.
_PARTIAL_MISS_RESCUE = os.environ.get('ROOP_NO_PARTIAL_MISS_RESCUE', '0') != '1'

# On by default: in the track-mode identity-lock branch, when a face's spatial
# entry match is CONTESTED (more than one track's predicted position is
# plausibly this face — two people standing/leaning close), prefer the
# candidate whose bound source is the better identity match over the
# candidate that is merely closer in position. Position is the least
# reliable signal precisely in this scenario, and doing nothing here is what
# six prior fix attempts converged on as the real gap (see the comment at the
# identity-lock branch's `best_j` loop in ProcessMgr.py and the
# interacting-faces-recall-fixes-rejected memory). Uncontested faces (0 or 1
# gate-passing candidate) are completely unaffected. Kill switch for a clean
# A/B and as an escape hatch.
_TRACK_ENTRY_IDENTITY = os.environ.get('ROOP_TRACK_ENTRY_IDENTITY', '1') != '0'

# The identity-confidence gate on a tracked face also accepts the TRACK's mean
# identity (see the gate in swap_faces). 0 = the frame-only gate, which drops a
# bound person's face on every blurred or occluded frame. A/B switch only.
_ID_CONF_TRACK = os.environ.get('ROOP_ID_CONF_TRACK', '1') != '0'



# ── Jaw / chin reshape warp ──────────────────────────────────────────────────
# inswapper-family swappers transfer identity but keep the TARGET's face
# geometry — the swapped face is bounded by the target's jaw/chin outline. This
# post-composite pass warps the lower-face silhouette toward the SOURCE person's
# jaw/chin shape using a smooth thin-plate-spline displacement field applied with
# cv2.remap (liquify style): neighbouring pixels are dragged continuously so no
# inpainting / gap-filling is needed. Off unless the user enables it.
#
# The 106-pt face-silhouette landmarks (indices 0..32) of the source and target
# are aligned into a shared canonical space via their 5-pt arcface transforms so
# the pure shape difference is isolated from pose / scale / position, then mapped
# back to the target frame. Central features (5 kps) and the ROI border are
# pinned (zero displacement) so only the jaw region moves and the periphery is
# untouched, giving a seamless paste-back.
_JAW_CONTOUR_IDX = np.arange(0, 33)


def _jaw_tps_solve(P, V):
    """Thin-plate-spline weights for control points P (K,2), scalar values V (K,)."""
    K = P.shape[0]
    r = np.sqrt(np.sum((P[:, None, :] - P[None, :, :]) ** 2, axis=2))
    with np.errstate(divide='ignore', invalid='ignore'):
        U = (r ** 2) * np.log(r + 1e-6)
    U[~np.isfinite(U)] = 0.0
    Ph = np.hstack([np.ones((K, 1)), P])
    A = np.zeros((K + 3, K + 3), dtype=np.float64)
    A[:K, :K] = U
    A[:K, K:] = Ph
    A[K:, :K] = Ph.T
    b = np.zeros((K + 3,), dtype=np.float64)
    b[:K] = V
    sol = np.linalg.solve(A, b)
    return sol[:K], sol[K:]


def _jaw_tps_eval(P, w, a, G):
    """Evaluate a TPS field (from _jaw_tps_solve) at grid points G (M,2)."""
    r = np.sqrt(np.sum((G[:, None, :] - P[None, :, :]) ** 2, axis=2))
    with np.errstate(divide='ignore', invalid='ignore'):
        U = (r ** 2) * np.log(r + 1e-6)
    U[~np.isfinite(U)] = 0.0
    return U @ w + a[0] + a[1] * G[:, 0] + a[2] * G[:, 1]


def reshape_jaw_frame(result, tgt106, src106, tgt_kps, src_kps, strength,
                      grid=48, roi_margin=0.5):
    """Warp `result` so the target face shape moves toward the source: the jaw
    silhouette plus the cheeks and lower face (interior expansion below the eye
    line). Central features (eyes/nose/mouth) are pinned so identity/expression
    are preserved.

    Returns the warped frame (or the original on any degenerate input). Pure
    numpy/cv2 — no model inference — so it is cheap and thread-safe.
    """
    try:
        from roop.face_util import estimate_norm

        s = float(strength)
        if s <= 0.0:
            return result
        if tgt106 is None or src106 is None or tgt_kps is None or src_kps is None:
            return result
        tgt106 = np.asarray(tgt106, dtype=np.float32)
        src106 = np.asarray(src106, dtype=np.float32)
        if tgt106.shape[0] < 33 or src106.shape[0] < 33:
            return result
        tgt_kps = np.asarray(tgt_kps, dtype=np.float32).reshape(-1, 2)
        src_kps = np.asarray(src_kps, dtype=np.float32).reshape(-1, 2)
        if tgt_kps.shape[0] != 5 or src_kps.shape[0] != 5:
            return result

        S = 256
        Mt = estimate_norm(tgt_kps, S)   # frame(target) → canonical
        Ms = estimate_norm(src_kps, S)   # source-image → canonical

        def _aff(M, pts):
            return pts @ M[:, :2].T + M[:, 2]

        tgt_c = _aff(Mt, tgt106)
        src_c = _aff(Ms, src106)

        # Silhouette (jaw + cheeks + chin) displacement toward the source shape,
        # computed in the shared canonical space.
        cont_c = tgt_c[_JAW_CONTOUR_IDX]
        disp_c = s * (src_c[_JAW_CONTOUR_IDX] - cont_c)

        IMt = cv2.invertAffineTransform(Mt)
        A = IMt[:, :2]                     # linear part only (transforms displacements)
        tgt_f = _aff(IMt, tgt_c)

        H, W = result.shape[:2]
        x0, y0 = tgt_f.min(axis=0)
        x1, y1 = tgt_f.max(axis=0)
        bw, bh = x1 - x0, y1 - y0
        mx, my = bw * roi_margin, bh * roi_margin
        rx0 = int(max(0, np.floor(x0 - mx)))
        ry0 = int(max(0, np.floor(y0 - my)))
        rx1 = int(min(W, np.ceil(x1 + mx)))
        ry1 = int(min(H, np.ceil(y1 + my)))
        if rx1 - rx0 < 8 or ry1 - ry0 < 8:
            return result

        # ── Cheek / lower-face expansion ──────────────────────────────────────
        # The silhouette reshape alone only tugs the outer edge. Carry it inward
        # across the cheeks and lower face with interior control points that
        # follow each below-the-eye-line contour point toward the face centre,
        # fading to zero so the pinned central features (eyes/nose/mouth) stay
        # put. Points landing near a pinned kp are dropped (TPS conditioning).
        canon_kps = _aff(Mt, tgt_kps)      # == the arcface template positions
        eye_y = 0.5 * (canon_kps[0, 1] + canon_kps[1, 1])
        center = canon_kps[2]              # nose tip — inward anchor
        lower = cont_c[:, 1] > eye_y       # cheeks + jaw + chin (exclude temples)

        pts_c = [cont_c]
        dsp_c = [disp_c]
        if np.any(lower):
            int_c, int_d = [], []
            for t in (0.35, 0.6):
                int_c.append(cont_c[lower] + t * (center - cont_c[lower]))
                int_d.append((1.0 - t) * disp_c[lower])
            int_c = np.vstack(int_c)
            int_d = np.vstack(int_d)
            int_f = _aff(IMt, int_c)
            dmin = np.min(np.linalg.norm(int_f[:, None, :] - tgt_kps[None, :, :], axis=2), axis=1)
            keep = dmin > 0.05 * max(bw, 1.0)
            if np.any(keep):
                pts_c.append(int_c[keep])
                dsp_c.append(int_d[keep])

        moved_c = np.vstack(pts_c)
        moved_dsp = np.vstack(dsp_c)

        # Map the moved points and their displacement back to the target frame.
        tgt_move = _aff(IMt, moved_c)
        delta_move = moved_dsp @ A.T
        dst_move = tgt_move + delta_move
        if np.max(np.abs(delta_move)) < 0.5:
            return result  # shapes already match — nothing to do

        ring = np.array([
            [rx0, ry0], [(rx0 + rx1) / 2, ry0], [rx1, ry0],
            [rx1, (ry0 + ry1) / 2], [rx1, ry1], [(rx0 + rx1) / 2, ry1],
            [rx0, ry1], [rx0, (ry0 + ry1) / 2],
        ], dtype=np.float32)

        P = np.vstack([dst_move, tgt_kps, ring]).astype(np.float64)
        n_anchor = len(tgt_kps) + len(ring)
        Vx = np.concatenate([delta_move[:, 0], np.zeros(n_anchor)])
        Vy = np.concatenate([delta_move[:, 1], np.zeros(n_anchor)])

        P_local = P - np.array([rx0, ry0])
        wx, ax = _jaw_tps_solve(P_local, Vx)
        wy, ay = _jaw_tps_solve(P_local, Vy)

        roi_h, roi_w = ry1 - ry0, rx1 - rx0
        gxs = np.linspace(0, roi_w - 1, grid)
        gys = np.linspace(0, roi_h - 1, grid)
        GX, GY = np.meshgrid(gxs, gys)
        G = np.stack([GX.ravel(), GY.ravel()], axis=1)
        ux = _jaw_tps_eval(P_local, wx, ax, G).reshape(grid, grid).astype(np.float32)
        uy = _jaw_tps_eval(P_local, wy, ay, G).reshape(grid, grid).astype(np.float32)

        ux_full = cv2.resize(ux, (roi_w, roi_h), interpolation=cv2.INTER_LINEAR)
        uy_full = cv2.resize(uy, (roi_w, roi_h), interpolation=cv2.INTER_LINEAR)

        xx, yy = np.meshgrid(np.arange(roi_w, dtype=np.float32),
                             np.arange(roi_h, dtype=np.float32))
        map_x = (xx - ux_full).astype(np.float32)
        map_y = (yy - uy_full).astype(np.float32)

        roi = result[ry0:ry1, rx0:rx1]
        warped = cv2.remap(roi, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REPLICATE)
        result[ry0:ry1, rx0:rx1] = warped
        return result
    except Exception as e:
        bar_write(f"[ProcessMgr] jaw reshape failed: {e}")
        return result






from roop.ffmpeg_writer import FFMPEG_VideoWriter
from roop.StreamWriter import StreamWriter
from roop import swap_batcher
import roop.globals





# Poor man's enum to be able to compare to int
class eNoFaceAction():
    USE_ORIGINAL_FRAME = 0
    RETRY_ROTATED = 1
    SKIP_FRAME = 2
    # NB: no trailing comma — `3,` makes this a tuple and every `==` against the
    # int no_face_action silently fails ("Skip Frame if no similar face" never fired).
    SKIP_FRAME_IF_DISSIMILAR = 3
    USE_LAST_SWAPPED = 4





def create_queue(temp_frame_paths: List[str]) -> Queue[str]:
    queue: Queue[str] = Queue()
    for frame_path in temp_frame_paths:
        queue.put(frame_path)
    return queue


def pick_queue(queue: Queue[str], queue_per_future: int) -> List[str]:
    queues = []
    for _ in range(queue_per_future):
        if not queue.empty():
            queues.append(queue.get())
    return queues


def _detect_face_in_roi(frame: np.ndarray, last_bbox: np.ndarray):
    """When full-frame detection misses, crop last-known face region and retry.

    Remaps the detected face's 2-D coordinates back to full-frame space so the
    result can be used in process_face() without any special casing.
    Returns a Face object in full-frame coords, or None.
    """
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = last_bbox.astype(int)
    face_w = max(1, x2 - x1)
    face_h = max(1, y2 - y1)
    pad = int(max(face_w, face_h) * 0.5)          # 50 % padding on each side

    rx1 = max(0, x1 - pad)
    ry1 = max(0, y1 - pad)
    rx2 = min(w, x2 + pad)
    ry2 = min(h, y2 + pad)

    crop = frame[ry1:ry2, rx1:rx2]
    if crop.size == 0 or crop.shape[0] < 32 or crop.shape[1] < 32:
        return None

    # Upscale small crops so the detector can resolve them
    crop_size = max(rx2 - rx1, ry2 - ry1)
    scale = max(1.0, 320.0 / crop_size)
    if scale > 1.1:
        new_w = int((rx2 - rx1) * scale)
        new_h = int((ry2 - ry1) * scale)
        crop = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    else:
        scale = 1.0

    try:
        # Hybrid detector mode deliberately removes buffalo_l's det_model after
        # startup because the selected alternate detector owns detection.  Calling
        # fa.get() here therefore reaches None.detect(); use the public entry point
        # so SCRFD and all hybrid engines follow the same configured path.
        faces = get_all_faces(crop) or []
        if not faces:
            return None
        # The face being recovered is the one where `last_bbox` was, not the
        # leftmost in the crop: with 50% padding a neighbour is often in it too,
        # and `min(bbox[0])` handed back the bystander (audit M6). Judge in crop
        # coordinates, where last_bbox maps by the same offset and scale.
        _lb = np.array([(x1 - rx1) * scale, (y1 - ry1) * scale,
                        (x2 - rx1) * scale, (y2 - ry1) * scale], np.float32)
        _lc = np.array([(_lb[0] + _lb[2]) * 0.5, (_lb[1] + _lb[3]) * 0.5], np.float32)

        def _closeness(f):
            bb = np.asarray(f.bbox, np.float32)
            ix = max(0.0, min(bb[2], _lb[2]) - max(bb[0], _lb[0]))
            iy = max(0.0, min(bb[3], _lb[3]) - max(bb[1], _lb[1]))
            inter = ix * iy
            union = ((bb[2] - bb[0]) * (bb[3] - bb[1]) + (_lb[2] - _lb[0]) * (_lb[3] - _lb[1]) - inter)
            iou = inter / union if union > 0 else 0.0
            dc = float(np.hypot((bb[0] + bb[2]) * 0.5 - _lc[0], (bb[1] + bb[3]) * 0.5 - _lc[1]))
            return (-iou, dc)

        face = min(faces, key=_closeness)
    except Exception as _degrade_error:
        _swallowed("roop/ProcessMgr.py:478", _degrade_error, "fallback continued")
        return None

    # Remap all 2-D coordinates from (scaled) crop space to full-frame space
    def _remap2d(pts):
        if pts is None:
            return None
        pts = pts.copy().astype(np.float32)
        pts[:, 0] = pts[:, 0] / scale + rx1
        pts[:, 1] = pts[:, 1] / scale + ry1
        return pts

    face.bbox = face.bbox.copy().astype(np.float32)
    face.bbox[0] = face.bbox[0] / scale + rx1
    face.bbox[1] = face.bbox[1] / scale + ry1
    face.bbox[2] = face.bbox[2] / scale + rx1
    face.bbox[3] = face.bbox[3] / scale + ry1

    if face.kps is not None:
        face.kps = _remap2d(face.kps)
    if getattr(face, 'landmark_2d_106', None) is not None:
        face.landmark_2d_106 = _remap2d(face.landmark_2d_106)
    if getattr(face, 'landmark_3d_68', None) is not None:
        lm3d = face.landmark_3d_68.copy().astype(np.float32)
        lm3d[:, 0] = lm3d[:, 0] / scale + rx1
        lm3d[:, 1] = lm3d[:, 1] / scale + ry1
        lm3d[:, 2] = lm3d[:, 2] / scale          # depth scales with image scale
        face.landmark_3d_68 = lm3d

    return face


def _invert_affine(M):
    """Inverse of a 2x3 affine, as a 2x3."""
    return cv2.invertAffineTransform(np.asarray(M, dtype=np.float64))


def _compose_affine(A, B):
    """The 2x3 affine that applies B and then A.

    cv2 has no 2x3 matmul, and getting this wrong is silent: a composition in
    the other order still produces a plausible-looking crop, just of the wrong
    part of the face. Promoting both to 3x3, multiplying, and taking the top
    two rows is the version that reads unambiguously.
    """
    A3 = np.vstack([np.asarray(A, dtype=np.float64), [0.0, 0.0, 1.0]])
    B3 = np.vstack([np.asarray(B, dtype=np.float64), [0.0, 0.0, 1.0]])
    return (A3 @ B3)[:2, :]


def _copy_face_fields(face):
    """Copy a Face's fields for a single render pass, sharing its read-only arrays."""
    if not isinstance(face, dict):
        return copy(face)
    view = face.__class__.__new__(face.__class__)
    dict.update(view, face)
    state = getattr(face, '__dict__', None)
    if state:
        view.__dict__.update(state)
    return view


def _face_view_for_enhancer(face, aligned_img, aligned_M):
    """A private shallow view of ``face`` carrying this call's crop and frame->crop matrix.

    The enhancer reads ``aligned_img`` / ``_aligned_M`` (Stage 7 mouth / occlusion,
    UltraMax's eye placement). Writing them onto the shared Face meant a face
    reachable from two worker threads could hand one worker the other's crop, and
    an exception in ``Run()`` left both stale on the face. The view copies the
    item table without re-running insightface's ``Face.__setattr__`` (which would
    re-wrap list values), so every other attribute is the same object as the
    original's. A non-dict face (a test double) gets the attributes set directly.
    """
    if isinstance(face, dict):
        view = _copy_face_fields(face)
        for key, value in (('aligned_img', aligned_img), ('_aligned_M', aligned_M)):
            dict.__setitem__(view, key, value)
            object.__setattr__(view, key, value)
        return view
    face.aligned_img = aligned_img
    face._aligned_M = aligned_M
    return face


def _with_unit_embedding(inputface, unit):
    """A copy of the source Face conditioned on ``unit`` (an L2-normalised
    identity vector): ``embedding`` keeps the original vector's NORM, because
    the converter-MLP swappers read ``embedding`` and were trained on that
    magnitude; ``normed_embedding`` becomes ``unit``; cached ``_latent_*``
    derivations of the old vector are dropped so nothing reuses them. Shared by
    the Identity Blender and pose-adaptive source routing."""
    _raw = inputface.get('embedding') if hasattr(inputface, 'get') else None
    _norm = float(np.linalg.norm(np.asarray(_raw, dtype=np.float32))) if _raw is not None else 1.0
    out = type(inputface)(inputface)
    out['embedding'] = (np.asarray(unit, dtype=np.float32) * (_norm if _norm > 1e-6 else 1.0)).astype(np.float32)
    _unit_normed = np.asarray(unit, dtype=np.float32)
    if 'normed_embedding' in out:
        out['normed_embedding'] = _unit_normed
    if hasattr(out, 'normed_embedding'):
        try:
            out.normed_embedding = _unit_normed
        except (AttributeError, TypeError):
            pass
    for key in list(out.keys()):
        if str(key).startswith('_latent_') or str(key) == '_normed_embedding':
            del out[key]
    if hasattr(out, '_normed_embedding'):
        try:
            delattr(out, '_normed_embedding')
        except (AttributeError, TypeError):
            pass
    return out


class ProcessMgr(BatchProcessingMixin, StabilizationSchedulingMixin, MaskingMixin, ColorTransferMixin, MergerMixin, PixelBoostMixin, TrackingMixin):
    plugins = {
        'faceswap'          : 'FaceSwapInsightFace',
        'mask_clip2seg'     : 'Mask_Clip2Seg',
        'mask_xseg'         : 'Mask_XSeg',
        'mask_xseg3'        : 'Mask_XSeg3',
        'mask_occluder'     : 'Mask_Occluder',
        'mask_faceparser'   : 'Mask_FaceParser',
        'mask_realityux'    : 'Mask_RealityUX',
        'mask_mobilesam'    : 'Mask_MobileSAM',
        'mask_fastsam'      : 'Mask_FastSAM',
        'mask_sam2'         : 'Mask_SAM2',
        'codeformer'        : 'Enhance_CodeFormer',
        'gfpgan'            : 'Enhance_GFPGAN',
        'dmdnet'            : 'Enhance_DMDNet',
        'gpen'              : 'Enhance_GPEN',
        'gpen_ultimate'     : 'Enhance_GPENUltimate',
        'gpen_256_pro'      : 'Enhance_GPEN256Pro',
        'gpen_realistic'    : 'Enhance_GPENRealistic',
        'ultramax'          : 'Enhance_UltraMax',
        'restoreformer++'   : 'Enhance_RestoreFormerPPlus',
        'restore_ultra'     : 'Enhance_RestoreUltra',
        'keep'              : 'Enhance_KEEP',
        'adaptive_enhancer' : 'AdaptiveEnhancer',
        'tile_diffusion'    : 'Enhance_TileDiffusion',
        'colorizer'         : 'Frame_Colorizer',
        'filter_generic'    : 'Frame_Filter',
        'removebg'          : 'Frame_Masking',
        'upscale'           : 'Frame_Upscale'
    }

    def __init__(self, progress):
        # FIX: All mutable state as instance attributes (previously class-level,
        # which caused processor/model references to persist across ProcessMgr instances
        # and prevented VRAM from being released between runs).
        self.input_face_datas = []
        self.target_face_datas = []
        self.target_face_groups = []   # parallel to target_face_datas: person id per face
        self.processing_request = None
        self.target_selection = normalize_target_selection()
        self.selected_target_groups = set()
        self.imagemask = None
        self.processors = []
        self.options = None
        self.num_threads = 1
        self.current_index = 0
        self.processing_threads = 1
        self.buffer_wait_time = 0.1
        self.lock = Lock()
        self.frames_queue = None
        self.processed_queue = None
        self.videowriter = None
        self.streamwriter = None
        # Exceptions raised by the sole output consumer happen on its daemon
        # thread, so they must be handed back to run_batch_inmem explicitly.
        # Otherwise workers stop on processing=False and a valid-looking partial
        # temp video is left for core.py to publish.
        self._writer_error = None
        self.progress_gradio = None
        self.total_frames = 0
        # Cumulative count of target faces handed to process_face — used by the
        # learned runtime estimator to derive average faces/frame (density).
        self.total_swaps = 0
        # Set by core.live_swap on the shared preview ProcessMgr: preview
        # renders must not be published to the batch live-view frame.
        self.is_preview = False
        self._psutil_proc = None       # cached psutil.Process for the progress bar
        self._memory_stage_log = []    # phase 3/4 RSS + VRAM checkpoints
        # Phase 15 is deliberately opt-in. These fields are always present so
        # worker and writer code can keep a single cheap branch in normal runs.
        self._runtime_monitor = None
        self._stage_profiler = None
        self._stage_profile_report = None
        self._runtime_adaptive = None
        self._runtime_scheduler = None
        self._runtime_scheduler_summary = None
        self._runtime_read_queue = None
        self._runtime_write_queue = None
        self._runtime_worker_busy = set()
        self._gpu_busy = set()          # workers inside a frame right now (pipeline monitor's GPU level)
        self._runtime_summary = None
        self.num_frames_no_face = 0
        self.last_swapped_frame = None
        self.output_to_file = None
        self.output_to_cam = None
        # Per-frame detector output is not guaranteed to retain a stable order.
        # This light CPU-only tracker supplies persistent IDs before source
        # dispatch; temporal pre-pass faces already arrive stamped and bypass it.
        #
        # NEVER read this attribute from a worker. It is only correct while ONE
        # thread advances it in frame order; every reader goes through
        # `_dispatch_tracker()`, which hands a block or a round-robin worker its
        # own instance from `get_thread_tracker()`. See that method for what
        # sharing it does.
        self._dispatch_face_tracker = FaceTracker(max_age=30)
        # Bumped whenever the tracker above is replaced, so a worker thread that
        # outlives a run cannot keep using the previous run's per-thread clone.
        self._dispatch_epoch = 0
        # Does the frame dispatch for this run hand each worker CONTIGUOUS frames
        # in order? True for the sequential encoder loop and for a parallel
        # stabilization block; False for round-robin, where worker i sees frames
        # i, i+N, i+2N and a Kalman prediction across that stride is fiction.
        self._dispatch_ordered = True
        # One Euro stabilizers (video only); active flag is set per-run.
        self.kps_stabilizer = None    # smooths face keypoints (anti-wobble)
        self.enh_stabilizer = None    # smooths enhancer output (anti-flicker)
        self.mask_stabilizer = None   # smooths the mask edge (anti-flicker)
        self._stab_active = False
        self._stab_t = 0
        # 2-pass parallel stabilization: when only kps stabilization is on, pass 1
        # precomputes the (order-dependent) smoothed kps sequentially, then pass 2
        # swaps in parallel using a per-frame lookup (no temporal dependency), so
        # stabilized video keeps multi-thread speed.
        # {frame_idx: [(raw_centroid(2,), smoothed_kps(5,2)), ...]}
        self._precomputed_kps = None
        self._precomputed_mode = False
        # Parallel-stabilization warm-up dedup (roop.stab_dedup): the raw swap /
        # restore / mask of frames two neighbouring blocks both process. None
        # outside a parallel stabilized run, and whenever the run is not eligible.
        self._stab_raw = None
        # Cross-frame swap batcher (Phase 2): coalesces concurrent swap calls
        # from worker threads into one batched inference. Set per video run.
        self._swap_batcher = None
        # Parallel stabilization (opt-in): per-thread stabilizer instances via
        # thread-local storage so the (order-dependent) enhancer/kps stabilizers
        # can run multi-threaded on contiguous frame blocks instead of forcing
        # single-thread. Factories rebuild fresh instances per worker block.
        self._parallel_stab = False
        self._tls = local()
        self._kps_stab_factory = None
        self._matte_smooth_factory = None
        self.matte_smoother = None
        self._enh_stab_factory = None
        self._mask_stab_factory = None
        # Smallest block a parallel run may use, as a multiple of the warm-up it
        # discards. 1 is the historical behaviour and keeps the shipped geometry
        # bit-identical; the opt-in temporal engines raise it (see
        # _stab_parallel_geometry). Held on the instance rather than passed, so
        # the site that DECIDES to go parallel and the site that EXECUTES the
        # blocks cannot be given different values -- they read the same field.
        self._stab_min_block_multiple = 1
        # Chunk-sized stabilization buffers use a dedicated bounded depth. The
        # frame scheduler's queue depth is not safe to reuse for whole chunks.
        self._stab_chunk_queue_capacity = None
        # Latches the non-frontal mask-routing verdict per face across frames so
        # it cannot chatter on detector noise. Unlike the stabilizers above this
        # is NOT opt-in and NOT per-thread: the routing decision has to agree
        # between ADJACENT frames, and adjacent frames go to different workers
        # (round-robin), so the state is shared and internally locked. Built
        # here rather than per-run so the attribute always exists; reset() is
        # what clears it between clips.
        from roop.nonfrontal import NonFrontalRouter
        self._nonfrontal_router = NonFrontalRouter()
        # Opt-in per-track identity/pose/output state. The existing temporal
        # tracker and One Euro filters remain the default authorities when this
        # feature is disabled.
        from roop.temporal_identity import TemporalIdentityStabilizer
        self._temporal_identity = TemporalIdentityStabilizer.from_env()
        from roop.temporal_occlusion import TemporalOcclusionEngine
        self._temporal_occlusion = TemporalOcclusionEngine.from_env()
        from roop.temporal_expression import TemporalExpressionEngine
        self._temporal_expression = TemporalExpressionEngine.from_env()
        # Boundary/texture stability (roop/temporal_smoother.py). Both are
        # contiguity-GUARDED: out of frame order they decline and count it
        # rather than producing wrong output, so unlike the identity/occlusion
        # engines they must NOT join `_want_temporal_ordered` -- forcing
        # `threads = 1` for a filter that degrades safely would cost ~3x
        # throughput and buy nothing. They DO join the warm-up worst-case and
        # the per-block clone list, because a block still has to prime them.
        # Constructed disabled; `initialize()` turns them on from the options.
        from roop.temporal_smoother import (AdaptiveLandmarkSmoother,
                                            HighFrequencyFlowStabilizer)
        self._landmark_smoother = AdaptiveLandmarkSmoother.from_env(enabled=False)
        self._hf_stabilizer = HighFrequencyFlowStabilizer.from_env(enabled=False)
        # Target-conditioned appearance is a separate, lightweight ordered
        # recurrence. It shares the existing contiguous-block lifecycle, but it
        # never enables temporal identity output or changes the user's custom
        # look settings by itself.
        self._target_appearance = TargetAppearanceStabilizer(
            enabled=bool(getattr(roop.globals,
                                 'target_conditioned_appearance', False)),
            alpha=float(getattr(roop.globals,
                                'target_conditioned_appearance_temporal_alpha',
                                0.30) or 0.30),
            cache_size=int(getattr(roop.globals,
                                   'target_conditioned_appearance_cache_size',
                                   256) or 256))
        self._temporal_compositing = TemporalCompositeController.from_config(
            roop.globals)
        self._temporal_quality = TemporalQualityController.from_config(roop.globals)
        # Temporal detection (anti-flicker): when active, swap_faces consumes
        # the pre-pass faces per frame instead of re-detecting.
        # _temporal_faces: {frame_idx (0-based within trim): [Face, ...]}
        # _temporal_covered: how many frames the pre-pass actually scanned — the
        # cache is only authoritative below this index.
        self._temporal_mode = False
        self._temporal_faces = None
        self.stage2_frame_plan = {}
        self._temporal_covered = 0
        self._track_scanned = 0
        # Stage 0: the frozen source-identity table (roop/stage0_preflight.py), built by run_batch_inmem
        # before the first frame is read. None everywhere else (preview, single image), where the live
        # selection in process_face runs as it always did.
        self._stage0 = None
        # Per-faceset canvas masks: {faceset_idx (int): {'exclude_mask': arr, 'include_mask': arr,
        #                                                  'ref_kps': arr, 'is_canonical': bool}}
        self.face_masks = {}

        if progress is not None:
            self.progress_gradio = progress

    def _log_memory_stage(self, stage):
        """Record the live residency at a phase boundary.

        RSS is measured in this process (the same quantity shown by the
        progress UI), while CUDA free/total memory comes from the active
        device.  Keeping both values together makes the RTX 3060 gate
        actionable: a host-RSS failure can be separated from a VRAM admission
        failure without borrowing a result from the RTX 4070 profile.
        """
        enabled = os.environ.get('ROOP_MEMORY_TELEMETRY', '1').strip().lower()
        if enabled in ('0', 'false', 'no', 'off'):
            return
        try:
            process = self._psutil_proc or psutil.Process(os.getpid())
            self._psutil_proc = process
            rss_gb = process.memory_info().rss / 2**30
        except Exception as _degrade_error:
            _swallowed("roop/ProcessMgr.py:717", _degrade_error, "fallback continued")
            rss_gb = None
        vram_free_gb = vram_total_gb = None
        try:
            import torch
            device_id = int(getattr(roop.globals, 'cuda_device_id', 0) or 0)
            if torch.cuda.is_available():
                free_b, total_b = torch.cuda.mem_get_info(device_id)
                vram_free_gb = int(free_b) / 2**30
                vram_total_gb = int(total_b) / 2**30
        except Exception as _degrade_error:
            _swallowed("roop/ProcessMgr.py:727", _degrade_error, "fallback continued")
            pass
        if vram_free_gb is not None and vram_total_gb:
            try:
                from roop.vram_governor import warn_if_vram_critical
                warn_if_vram_critical((vram_total_gb - vram_free_gb) * 1024.0,
                                      vram_total_gb * 1024.0, str(stage))
            except Exception as _degrade_error:
                _swallowed("roop/ProcessMgr.py:vram_critical", _degrade_error, "no warning")
        entry = {
            'stage': str(stage),
            'rss_gb': round(rss_gb, 4) if rss_gb is not None else None,
            'vram_free_gb': round(vram_free_gb, 4) if vram_free_gb is not None else None,
            'vram_total_gb': round(vram_total_gb, 4) if vram_total_gb is not None else None,
            'timestamp': time.time(),
        }
        self._memory_stage_log.append(entry)
        print(f"[Memory] stage={entry['stage']} "
              f"rss={entry['rss_gb'] if entry['rss_gb'] is not None else 'n/a'}GB "
              f"vram_free={entry['vram_free_gb'] if entry['vram_free_gb'] is not None else 'n/a'}GB "
              f"vram_total={entry['vram_total_gb'] if entry['vram_total_gb'] is not None else 'n/a'}GB",
              flush=True)
        # Measurement only (ROOP_PROFILE): torch + nvidia-smi at every phase
        # boundary, so pre-pass start / after pre-pass are on the record.
        _bp.vram_snapshot(entry['stage'])

    def _runtime_worker_enter(self, threadindex):
        # Always on (the pipeline monitor's GPU level reads it): set.add is atomic under the GIL, so
        # unlike the monitor's own set below it takes no lock on the per-frame path.
        self._gpu_busy.add(int(threadindex))
        monitor = getattr(self, '_runtime_monitor', None)
        if monitor is None or not monitor.enabled:
            return
        with self.lock:
            self._runtime_worker_busy.add(int(threadindex))

    def _runtime_worker_exit(self, threadindex):
        self._gpu_busy.discard(int(threadindex))
        monitor = getattr(self, '_runtime_monitor', None)
        if monitor is None or not monitor.enabled:
            return
        with self.lock:
            self._runtime_worker_busy.discard(int(threadindex))

    def _runtime_worker_utilization(self):
        monitor = getattr(self, '_runtime_monitor', None)
        if monitor is None or not monitor.enabled:
            return None
        with self.lock:
            active = len(self._runtime_worker_busy)
        return 100.0 * active / max(1, int(self.num_threads or 1))

    def _runtime_queue_snapshot(self):
        def depth(queues):
            total = 0
            for queue in queues or ():
                try:
                    total += int(queue.qsize())
                except Exception as _degrade_error:
                    _swallowed("roop/ProcessMgr.py:771", _degrade_error, "fallback continued")
                    pass
            return total
        def one(queue):
            try:
                return int(queue.qsize()) if queue is not None else 0
            except Exception as _degrade_error:
                _swallowed("roop/ProcessMgr.py:777", _degrade_error, "fallback continued")
                return 0
        # `frames_queue`/`processed_queue` belong to the SEQUENTIAL path. On
        # the parallel stabilization path they do not exist, so both depths
        # read a structural 0 -- which the bottleneck classifier could not
        # distinguish from genuinely idle queues. Report the parallel writer's
        # own queue when that is the path in use.
        snapshot = {
            'input': depth(getattr(self, 'frames_queue', None)),
            'output': depth(getattr(self, 'processed_queue', None)),
        }
        if not snapshot['input']:
            snapshot['input'] = one(getattr(self, '_runtime_read_queue', None))
        if not snapshot['output']:
            snapshot['output'] = one(getattr(self, '_runtime_write_queue', None))
        return snapshot

    def _pipeline_queue_state(self):
        """{'input': (depth, capacity), 'output': (depth, capacity)} for the path
        THIS render is running, for the pipeline monitor.

        The per-thread ``frames_queue``/``processed_queue`` lists are created for
        every render but only USED by the threaded worker path, so they cannot be
        read blindly: on the parallel-stabilization and one-owner-stream paths
        they are structural zeros, which would read as "starved" forever.
        """
        def group(queues):
            depth = cap = 0
            for queue in queues:
                depth += int(queue.qsize())
                cap += int(queue.maxsize)
            return depth, cap

        scheduler = getattr(self, '_runtime_scheduler', None)
        live = getattr(scheduler, 'live_queues', None)
        if live:                                  # one-owner stream
            state = {'input': group([live[0]]), 'output': group([live[1]])}
        elif getattr(self, '_runtime_read_queue', None) is not None:   # parallel stab
            # One slot here is a whole stabilization CHUNK, not a frame.
            state = {'input': group([self._runtime_read_queue]),
                     'output': group([self._runtime_write_queue])
                     if getattr(self, '_runtime_write_queue', None) is not None else (0, 0),
                     'unit': 'chunks'}
        else:
            state = {'input': group(self.frames_queue or ()),            # threaded workers
                     'output': group(self.processed_queue or ())}
        # The middle stage has no queue of its own: it is the workers. "GPU 3/4" = 3 of 4 workers are inside a
        # frame (detect, swap, restore, composite) at this instant - the same count a queue's fill would give.
        # The parallel-stabilization path never enters `_runtime_worker_enter`, so its count would read a
        # structural 0 ("workers idle"). The monitor shows the chunk queue depths without inferring a wait.
        busy = getattr(self, '_gpu_busy', None)
        if busy is not None and 'unit' not in state:
            state['gpu'] = (len(busy), max(1, int(getattr(self, 'num_threads', 0) or 0)))
        return state

    def _runtime_adaptive_boundary(self):
        monitor = getattr(self, '_runtime_monitor', None)
        controller = getattr(self, '_runtime_adaptive', None)
        scheduler = getattr(self, '_runtime_scheduler', None)
        if scheduler is not None:
            try:
                scheduler.safe_boundary(self._runtime_queue_snapshot())
            except Exception as _degrade_error:
                # Scheduler telemetry/admission is advisory; it must never
                # change the established frame result or stop a render.
                _swallowed("roop/ProcessMgr.py:801", _degrade_error, "fallback continued")
                pass
        if monitor is None or controller is None or not monitor.enabled:
            return
        sample = monitor.record_frame(
            queue_depths=self._runtime_queue_snapshot(),
            worker_utilization_pct=self._runtime_worker_utilization())
        if sample is None:
            return
        action = controller.update(monitor.summary(), safe_boundary=True)
        if not action:
            return
        # These knobs are read for future work items. No active session/pool is
        # rebuilt here; queue geometry and codec transitions are explicitly
        # deferred to the next run/segment by the controller.
        changes = action.get('changes', {})
        if 'batch_size' in changes:
            self._runtime_swap_batch_size = int(changes['batch_size'])
        if 'tile_batch_size' in changes:
            self._runtime_swap_tile_batch_size = int(changes['tile_batch_size'])
        if 'in_flight_frames' in changes:
            self._runtime_in_flight_frames = int(changes['in_flight_frames'])
        if 'queue_depth' in changes:
            self._runtime_queue_depth = int(changes['queue_depth'])
        if 'ram_buffer_mb' in changes:
            self._runtime_ram_buffer_mb = int(changes['ram_buffer_mb'])
        if monitor.diagnostics:
            print('[RuntimeAdaptive] ' + str(action), flush=True)

    def _release_replayed_analysis(self, frame_count):
        """Drop the analysis sessions once a complete temporal replay exists.

        The temporal pre-pass has already materialized the detector,
        recognition, and landmark results that the swap pass consumes. Releasing
        auxiliary analysis sessions (recognition, landmark, genderage) reclaims
        substantial VRAM and host RAM before main processing begins. Release is
        allowed only when the replay covers the whole clip. 3D reconstruction
        and frontalization consume cached landmarks and do not require live
        auxiliary neural sessions during replay. Verification and autorotation keep
        the detector-only portion of the analyser, while recognition and
        landmark sessions are released.
        """
        if not getattr(self, '_temporal_mode', False) or self._temporal_faces is None:
            return False
        if int(getattr(self, '_temporal_covered', 0) or 0) < int(frame_count or 0):
            return False
        try:
            # The main pass consumes the replayed Face objects. Keep the
            # detector-only portion needed by autorotation/verification, while
            # dropping recognition and landmark sessions beside the swap/mask
            # processors. Do not change g_desired_face_analysis here: doing so
            # would rebuild the analyser without its landmark contract during
            # the main pass and can alter autorotation quality.
            face_util.release_face_analyser_aux()
            _released = 'auxiliary analysis sessions'
            self._replay_analysis_released = True
            gc.collect()
            self._log_memory_stage(
                f'phase3:{_released.replace(" ", "-")}-for-replay')
            # The pools' width was for the pre-pass, which is over: the swap phase
            # needs one detector for verification and rescue. Ends with the pool
            # (see face_util.shrink_analysis_pools).
            try:
                _shrunk = face_util.shrink_analysis_pools(1)
                if _shrunk['analyser'] or _shrunk['detectors']:
                    print(f"[Runtime] analysis pools shrunk to width 1 for the swap phase: "
                          f"{_shrunk['analyser']} analyser and {_shrunk['detectors']} "
                          f"detector instance(s) released", flush=True)
                    self._log_memory_stage('phase3:analysis-pools-shrunk')
            except Exception as exc:
                print(f'[Runtime] analysis pool shrink skipped: {exc}', flush=True)
            return True
        except Exception as exc:
            print(f'[Runtime] analysis replay release skipped: {exc}', flush=True)
            return False

    def reuseOldProcessor(self, name:str):
        for p in self.processors:
            if p.processorname == name:
                return p
        return None


    def initialize(self, input_faces, target_faces, options):
        self.input_face_datas = input_faces
        self.target_face_datas = target_faces
        from roop import stage4_settings
        self.stage4_settings = stage4_settings.Stage4Settings.from_values(
            stage4_settings.values(getattr(roop.globals, 'stage4_overrides', {}),
                                   getattr(roop.globals, 'CFG', None)))
        # Small-face restorer gate (ROOP_ENHANCE_MIN_FACE_PX, 0 = off). One per
        # run: it carries per-track hysteresis and the skip counters that the
        # end-of-render summary reads.
        from roop.enhance_gate import EnhanceGate
        self._enhance_gate = EnhanceGate()
        # Decide ONCE per run whether AdaFace drives identity matching, and warm
        # every captured target face. All-or-nothing: a run must not compare some
        # pairs on one metric and some on another against a single threshold.
        # No-op unless ROOP_ADAFACE is set. Swap identity is never affected —
        # w600k still feeds the swapper.
        try:
            _ada.begin_run(target_faces)
        except Exception as e:
            print(f'[AdaFace] init skipped ({e})')
        # Multi-angle target groups: person id per target face (default = each its
        # own person). Multiple angles of one person share an id; matching uses
        # the min distance across a person's angles → robust to pose (anti-flicker).
        self.processing_request = (
            getattr(options, 'processing_request', None)
            if isinstance(getattr(options, 'processing_request', None), dict)
            else None
        )
        # The API-normalized request is authoritative for both preview and
        # render. It contains ranked person ids, not source/reference/frame
        # indices. Keep the globals fallback for direct legacy callers. The
        # resolution itself lives in roop.target_selection so it is tested
        # against the code that runs here (Stage 15: a stable-id selection
        # once normalized to "selection_required" and selected nobody).
        options.legacy_target_face_groups = list(roop.globals.TARGET_FACE_GROUP)
        (self.target_face_groups, self.target_selection,
         self.selected_target_groups) = resolve_processing_selection(
            options, len(target_faces))
        self.num_frames_no_face = 0
        self.last_swapped_frame = None
        # No `last_found_bboxes` here: the ROI-rescue cache is per worker and
        # lives in `self._tls`. A ProcessMgr-level attribute would look wired
        # and be read by nobody.
        self._reset_dispatch_tracker()
        self.options = options
        import os
        self.identity_confidence_threshold = float(
            os.environ.get('ROOP_IDENTITY_CONFIDENCE_THRESHOLD',
                           getattr(options, 'identity_confidence_threshold', 0.0) or 0.0)
        )
        # Stage 3: source <-> target identity interpolation (roop/identity_strength.py).
        from roop.identity_strength import strength_from
        _strength_src = (options if getattr(options, 'swap_identity_strength', None) is not None
                         else getattr(roop.globals, 'CFG', None))
        self.swap_identity_strength = strength_from(_strength_src)
        self._identity_strength_applied = 0
        # Stage 3 addendum: dense piecewise warp of the swap crop onto target geometry (roop/dense_warp.py).
        from roop import dense_warp as _dense_warp
        _cfg = getattr(roop.globals, 'CFG', None)
        self.dense_piecewise_warp = _dense_warp.enabled_from(
            options if getattr(options, 'dense_piecewise_warp', None) is not None else _cfg)
        self.swap_contour_morph = _dense_warp.contour_morph_from(
            options if getattr(options, 'swap_contour_morph', None) is not None else _cfg)
        if self.dense_piecewise_warp:
            print(f"[Geometry] dense piecewise warp ON (40-75 deg turns, open mouths); "
                  f"contour morph {self.swap_contour_morph:.2f}", flush=True)
        if self.swap_identity_strength < 0.999:
            print(f"[Identity] swap_identity_strength={self.swap_identity_strength:.2f}: "
                  f"source identity slerped toward the target's track identity", flush=True)
        from roop.temporal_identity import TemporalIdentityStabilizer
        self._temporal_identity = TemporalIdentityStabilizer.from_env()
        from roop.temporal_occlusion import TemporalOcclusionEngine
        self._temporal_occlusion = TemporalOcclusionEngine.from_env()
        from roop.temporal_expression import TemporalExpressionEngine
        self._temporal_expression = TemporalExpressionEngine.from_env()
        self._temporal_compositing = TemporalCompositeController.from_config(
            roop.globals)
        self._temporal_quality = TemporalQualityController.from_config(roop.globals)
        # Identity Blender recipe (React dock -> /api/identity/blend). A queued
        # job's snapshot on options wins over the live global. Resolved once
        # here against this run's facesets and the gallery, by `_source_id`.
        self._identity_blend = None
        self._stage0 = None          # a table from an earlier run belongs to that run's sources
        from roop.source_portfolio import RouteStats
        self._angle_route_stats = RouteStats()
        try:
            from roop.identity_algebra import BlendRecipe, resolve_recipe
            _recipe = BlendRecipe.from_payload(
                getattr(options, 'identity_blend', None)
                or getattr(roop.globals, 'identity_blend', None))
            self._identity_blend = resolve_recipe(
                _recipe, list(input_faces or []) + list(roop.globals.INPUT_FACESETS))
            _b = self._identity_blend
            _line = None if _b is None else (
                f"[IdentityBlend] {len(_b.facesets)} source(s) "
                f"weights={[round(float(w), 3) for w in _b.weights]} "
                f"dials={ {k: v for k, v in _recipe.dials.items() if v} } mode={_b.mode} "
                f"keyframes={len(_b._kf)} deid_refs={len(_b.deid_refs)} "
                f"directions={'yes' if _b.directions is not None else 'MISSING'}"
                + (f" missing={list(_b.missing_ids)}" if _b.missing_ids else ""))
            # live_swap re-initializes on every preview frame: say it once
            # per recipe, not once per scrub.
            if _line != getattr(ProcessMgr, '_identity_blend_last_line', None):
                ProcessMgr._identity_blend_last_line = _line
                if _line:
                    print(_line)
        except Exception as e:
            print(f"[IdentityBlend] recipe ignored: {e}")
        devicename = get_device()

        # A measured 6GB end-to-end run with an enhancer exceeds the strict
        # 2.5GB descendant-RSS gate even with one worker and all model pools
        # disabled.  Resolve this from detected VRAM before loading processors;
        # never load GPEN and then hope a late guard can reclaim its footprint.
        # Operators can set ROOP_SMALL_CARD_ENHANCER=keep for an explicitly
        # accepted quality experiment. Larger cards are untouched.
        try:
            from roop.runtime_optimizer import (shared_hardware_profile,
                                                 small_card_enhancer_policy)
            # Shared, not HardwareProfiler(): this runs on every /api/preview
            # via live_swap, and a fresh probe costs 4-6 s of TensorRT Builder
            # construction against a 0.65 s frame swap.
            _small_hw = shared_hardware_profile(
                getattr(roop.globals, 'cuda_device_id', 0) or 0)
            _requested_enhancer = getattr(roop.globals, 'selected_enhancer', None)
            _policy = small_card_enhancer_policy(_small_hw, _requested_enhancer)
            self._small_card_enhancer_policy = _policy
            if _policy.get('changed'):
                _enhancer_keys = {
                    'codeformer', 'gfpgan', 'dmdnet', 'gpen', 'gpen_ultimate',
                    'gpen_256_pro', 'gpen_realistic', 'ultramax',
                    'restoreformer++', 'restore_ultra', 'keep',
                }
                options.processors = {
                    key: value for key, value in options.processors.items()
                    if key not in _enhancer_keys
                }
                roop.globals.selected_enhancer = 'None'
                print('[RuntimeOptimizer] sub-7GB RSS safety: '
                      f"enhancer '{_policy['requested']}' -> 'None'; "
                      f"{_policy['reason']}. Set ROOP_SMALL_CARD_ENHANCER=keep "
                      'to run the measured experimental path.', flush=True)
        except Exception as _exc:
            print(f'[RuntimeOptimizer] small-card enhancer policy unavailable: {_exc}',
                  flush=True)

        # Build the One Euro stabilizers when requested. They only take effect in
        # the sequential video path (run_batch_inmem sets _stab_active).
        # Factories rebuild fresh, independent stabilizer instances (used to give
        # each worker its own state in the parallel-stabilization path).
        if getattr(options, 'stabilize_face', False):
            method = getattr(options, 'stabilize_method', 'one_euro')
            if method == 'ema':
                from roop.one_euro import EmaKpsStabilizer
                self._kps_stab_factory = lambda: EmaKpsStabilizer(alpha=0.3)
            elif method == 'kalman':
                from roop.one_euro import KalmanKpsStabilizer
                self._kps_stab_factory = lambda: KalmanKpsStabilizer()
            else:
                from roop.one_euro import KpsStabilizer
                _mc = getattr(options, 'stabilize_min_cutoff', 0.05)
                _bt = getattr(options, 'stabilize_beta', 0.02)
                self._kps_stab_factory = lambda: KpsStabilizer(min_cutoff=_mc, beta=_bt)
            self.kps_stabilizer = self._kps_stab_factory()
        else:
            self.kps_stabilizer = None
            self._kps_stab_factory = None
        if getattr(options, 'stabilize_enhancer', False):
            from roop.one_euro import EnhancerStabilizer
            _st = getattr(options, 'stabilize_enhancer_strength', 0.5)
            # One stats dict for every per-block instance, so the end-of-run
            # line (_report_smoother_summaries) counts the whole render.
            _es_stats = {}
            # Stage 4: frequency-split blend (low band only) -- default on for
            # UltraMax, `enhancer_freq_split` (globals) opts any enhancer in or
            # out, ROOP_ENHANCER_FREQ_SPLIT=0/1 overrides both (A/B lever). It
            # changes only what each instance blends: no thread or worker rule.
            _fs = _enhancer_freq_split_enabled(options)
            self._enh_stab_factory = lambda: EnhancerStabilizer(strength=_st, stats=_es_stats,
                                                                freq_split=_fs)
            self.enh_stabilizer = self._enh_stab_factory()
        else:
            self.enh_stabilizer = None
            self._enh_stab_factory = None
        if getattr(options, 'stabilize_mask', False):
            from roop.one_euro import MaskStabilizer
            _mst = getattr(options, 'stabilize_mask_strength', 0.5)
            # motion_beta=0 (unlike the enhancer's default 8.0): the parent
            # class raises its cutoff — i.e. backs off smoothing — in
            # proportion to how fast the kps CENTROID moves in full-frame
            # coordinates, which is right for enhancer texture (real motion
            # legitimately changes what the pixels should look like, so
            # blending through it causes ghosting) but wrong for the mask.
            # The mask lives in the ALIGNED crop, which already cancels head
            # translation/rotation/scale — its residual jitter is segmentation
            # edge noise (a hairline landing a pixel differently frame to
            # frame), essentially uncorrelated with how fast the head is
            # moving in the original frame. Measured on a kissing close-up
            # (continuous real head motion): motion_beta=8.0 (inherited
            # default) reduced frame-to-frame delta in the mask-edge region by
            # only 2.9%, because the stabilizer read the ordinary head motion
            # as "moving fast, back off" and mostly passed the raw mask
            # through. motion_beta=0 uses a constant cutoff derived from
            # strength alone, unaffected by head speed.
            # Experimental occlusion response. A value in (0, 1] makes the
            # mask reveal the original plate faster when an occluder enters,
            # while leaving the normal smoothing on the way back to the swap.
            # It is opt-in so existing output and the 3060/4070 defaults remain
            # bit-for-bit unchanged. See MaskStabilizer for the directionality.
            try:
                _fast_restore = float(os.environ.get(
                    'ROOP_MASK_OCCLUSION_FAST_RESTORE', '0') or 0.0)
            except (TypeError, ValueError):
                _fast_restore = 0.0
            _fast_restore = min(1.0, max(0.0, _fast_restore))
            if _fast_restore > 0.0:
                print('[Stabilize] occlusion fast-restore enabled: '
                      f'alpha={_fast_restore:.2f}', flush=True)
            # mask_flow_warp: motion-compensate the previous mask before the
            # blend (see MaskStabilizer.__init__). One stats dict for every
            # per-chunk instance so the end-of-run line covers the render.
            _flow_warp = bool(getattr(roop.globals, 'mask_flow_warp', False))
            _flow_stats = {'applied': 0, 'declined': 0, 'reset': 0}
            _fusion = os.environ.get('ROOP_MASK_FUSION', '0').strip().lower() in ('1', 'on', 'true', 'guided')
            if _fusion:
                from roop.mask_fusion import FusionMaskStabilizer
                _guided = os.environ.get('ROOP_MASK_FUSION', '').strip().lower() == 'guided'
                print('[Stabilize] mask fusion (flow-advected + hysteresis%s) replaces the mask EMA'
                      % (' + guided matte' if _guided else ''), flush=True)
                self._mask_stab_factory = lambda: FusionMaskStabilizer(
                    strength=_mst, motion_beta=0.0,
                    fast_restore_alpha=_fast_restore,
                    flow_warp=_flow_warp, flow_stats=_flow_stats, guided=_guided)
            else:
                from roop.temporal_stabilizer import enabled as _stage2_enabled
                self._mask_stab_factory = lambda: MaskStabilizer(
                    strength=_mst, motion_beta=0.0,
                    fast_restore_alpha=_fast_restore,
                    flow_warp=_flow_warp, flow_stats=_flow_stats,
                    confidence_flow=_stage2_enabled())
            self.mask_stabilizer = self._mask_stab_factory()
        else:
            self.mask_stabilizer = None
            self._mask_stab_factory = None
        # roop.face_matte's ownership edge (audit F2b): same per-block contract
        # as the three filters above, on whenever any of them is, because it is
        # driven by the same frame clock. ROOP_FACE_MATTE_SMOOTH=0 turns it off.
        if ((self._kps_stab_factory or self._enh_stab_factory or self._mask_stab_factory)
                and os.environ.get('ROOP_FACE_MATTE_SMOOTH', '1').strip().lower()
                not in ('0', 'false', 'no', 'off')):
            from roop.face_matte import MatteSmoother, Stats as _FMStats
            self._face_matte_stats_obj = _FMStats()      # per run, like the F2a counters
            _fm_counts = self._face_matte_stats_obj.d
            try:
                _fm_alpha = float(os.environ.get('ROOP_FACE_MATTE_SMOOTH_ALPHA', '0.55'))
            except ValueError:
                _fm_alpha = 0.55
            _fm_alpha = min(1.0, max(0.05, _fm_alpha))
            # 0 = the pre-2026-12-09 unlimited EMA (see MatteSmoother "REACH").
            try:
                _fm_reach = max(0.0, float(os.environ.get('ROOP_FACE_MATTE_SMOOTH_REACH', '0.03')))
            except ValueError:
                _fm_reach = 0.03
            self._matte_smooth_factory = lambda: MatteSmoother(
                alpha=_fm_alpha, stats=_fm_counts, reach=_fm_reach)
            self.matte_smoother = self._matte_smooth_factory()
        else:
            self._matte_smooth_factory = None
            self.matte_smoother = None
            self._face_matte_stats_obj = None

        # ── Dense-landmark smoothing and flow-warped HF carry ────────────────
        # `_apply_stab` above replaces `face.kps` only, so the ALIGNMENT was
        # stabilised while `landmark_2d_106` -- the array `landmark_hull` draws
        # the paste polygon from -- was left raw. The two then disagreed by a
        # jittering pixel or two every frame, which IS the boundary crawl at
        # the jaw/hairline rather than a symptom of it. This closes that, under
        # a beta derived from the (already smoothed) 5-point velocity so the
        # crop and its own outline cannot settle at different rates.
        #
        # Rides on `stabilize_face`: it is the same temporal-geometry feature,
        # and a user who turned face stabilization off has said they do not want
        # landmark filtering.
        self._landmark_smoother.enabled = bool(
            getattr(options, 'stabilize_face', False)
            and getattr(options, 'stabilize_landmarks', True))
        # The HF carry additionally needs an enhancer to have RUN, which cannot
        # be decided here -- `self.processors` is not built until the loader
        # below, and the small-card policy may still strip the enhancer. It is
        # therefore switched on after that, at the `processors-ready` mark.
        self._hf_stabilizer.enabled = False
        self._want_hf_stabilize = bool(
            getattr(options, 'stabilize_hf_texture', False))
        try:
            self._hf_stabilizer.weight = min(0.9, max(0.0, float(
                getattr(options, 'stabilize_hf_texture_weight', 0.15))))
        except (TypeError, ValueError):
            pass
        self._landmark_smoother.reset()
        self._hf_stabilizer.reset()

        self._stab_active = False
        self._stab_t = 0
        self._stab_warmup = 0
        self._stab_history = None
        self._stab_frame_bytes = None   # set once the clip's dimensions are known
        self._nonfrontal_router.reset()

        # Only request the analysis sub-models actually needed → faster detection.
        # landmark_3d_68 (the 1k3d68 model, run per face on every frame) is consumed
        # ONLY by the optional pose features (3D recon / source bank / frontalization),
        # all of which are off by default and guard their use with hasattr(). Skipping
        # it when they're all off removes one per-face model inference every frame with
        # no quality change. It is re-added automatically when any of those is enabled.
        #
        # AUTOROTATE also requires it, and that is not a quality preference —
        # it is the only trustworthy orientation signal this pipeline has. On a
        # head rolled past ~140 degrees the detector does not fail: it reports
        # ~0.98 confidence and hallucinates an UPRIGHT face, putting the two
        # "mouth" keypoints on the forehead. Measured over a full turn
        # (tests/frontal_roll_video.py), the worst error of each candidate axis
        # is 172 deg for the 5 detector keypoints, 179 deg for the 2D-106
        # chin->forehead midline, and 5.4 deg for the 3D-68 midline. The first
        # two also fail in the SAME direction, so their agreement proves
        # nothing. Nothing derivable from the 5 keypoints separates the two
        # cases either — the arcface fit residual, the eye-to-mouth ratio, the
        # nose offset and the bbox placement were all measured across the turn
        # and every one of them overlaps the healthy range at roll 180.
        # Without this model autorotate declines to turn an inverted face and
        # the swapper is handed a crop with the eyes where the mouth belongs.
        #
        # But autorotate is a different KIND of consumer from the other four,
        # and that difference is worth 19% of detection throughput. The pose
        # features read the landmarks of the face they are working on, every
        # time, so for them the model belongs in the per-face loop. Autorotate
        # asks a yes/no question about orientation whose answer, on the
        # overwhelming majority of footage, is the same on every frame — and the
        # model costs 2.23 ms per face to keep re-answering it (230 -> 187
        # detections/s over 4 threads, RTX 4070 / TensorRT / retinaface_r50
        # @640). So when autorotate is the only requester the model is still
        # LOADED but taken out of the loop, and face_util runs it on the frames
        # whose orientation is actually in doubt. See face_util's
        # _lm68_should_measure for when those are, and why the cheap axis is
        # allowed to decide when to ask but never to answer.
        pose_features_need_68 = (getattr(options, 'use_3d_recon', False)
                                 or getattr(options, 'use_source_bank', False)
                                 or getattr(options, 'use_frontalization', False)
                                 or getattr(roop.globals, 'refine_landmarks', False))
        modules = ["landmark_2d_106", "detection", "recognition"]
        if pose_features_need_68 or getattr(roop.globals, 'autorotate_faces', False):
            modules.insert(0, "landmark_3d_68")
        roop.globals.lm68_lazy = (not pose_features_need_68
                                  and bool(getattr(roop.globals, 'autorotate_faces', False)))
        face_util.reset_lm68_state()
        face_util.reset_merged_count()
        roop.globals.g_desired_face_analysis = modules
        if options.swap_mode == "all_female" or options.swap_mode == "all_male":
            roop.globals.g_desired_face_analysis.append("genderage")

        # ── Foreground-occluder masking ──────────────────────────────────────
        # M_composite = M_face_blend * (1 - M_occluder), and appending IS that
        # product: every mask processor blends the swapped crop back toward the
        # untouched plate wherever its mask says "not face", so running them in
        # sequence multiplies the keeps. See roop/occlusion_mask.py for the
        # algebra and for why the occluder must go LAST.
        #
        # This has to happen HERE rather than in `get_processing_plugins`,
        # because the mask stage is what protects the SWAP and only ProcessMgr
        # knows the run actually has one — the preview mask editor builds a
        # mask-only chain with no swap to protect, and injecting there would
        # have made it fight itself.
        #
        # It was previously written and never called from anywhere: the shipped
        # default is mask_engine RealityUX / mask_engine_2 None, so on a default
        # render nothing in the chain had been trained to recognise a hand, a mug
        # or a microphone in front of a face.
        try:
            from roop.occlusion_mask import inject_occlusion_engine
            _updated, _note = inject_occlusion_engine(
                options.processors,
                enabled=False if getattr(options, 'disable_occlusion_injection',
                                         False) else None)
            if _updated is not options.processors:
                options.processors = _updated
                print(f'[Occlusion] {_note}', flush=True)
        except Exception as _exc:
            print(f'[Occlusion] occluder injection unavailable: {_exc}', flush=True)

        for p in self.processors:
            newp = next((x for x in options.processors.keys() if x == p.processorname), None)
            if newp is None:
                p.Release()
                del p

        newprocessors = []
        for key, extoption in options.processors.items():
            p = self.reuseOldProcessor(key)
            if p is None:
                classname = self.plugins[key]
                module = 'roop.processors.' + classname
                p = str_to_class(module, classname)
            if p is not None:
                extoption.update({"devicename": devicename})
                if key == 'adaptive_enhancer':
                    try:
                        import torch as _torch
                        if _torch.cuda.is_available():
                            extoption.setdefault('vram_gb', float(
                                _torch.cuda.get_device_properties(
                                    int(getattr(roop.globals, 'cuda_device_id', 0) or 0)
                                ).total_memory) / (1024 ** 3))
                    except Exception as _degrade_error:
                        _swallowed("roop/ProcessMgr.py:1155", _degrade_error, "fallback continued")
                        pass
                p.Initialize(extoption)
                _bp.vram_snapshot(f'initialize:{key}')
                newprocessors.append(p)
            else:
                print(f"Not using {module}")
        self.processors = newprocessors
        self._log_memory_stage('phase4:processors-ready')

        # Freeze the selection layer's outputs and print them beside the live
        # runtime state. The runtime layer (provider, precision, batch path)
        # may still change after this point -- a TensorRT rebuild, a model
        # declining batching -- and every later banner re-checks that the
        # selection did NOT move with it. See roop/runtime_banner.py.
        self._selection_snapshot = _runtime_banner.snapshot_selection(self)
        print(_runtime_banner.runtime_selection_line(self, 'init'), flush=True)

        # The flow-warped HF carry damps a generative restorer's per-frame
        # texture hallucination, so it is meaningless without one. Decided here
        # rather than from the requested settings because the small-card policy
        # above can strip the enhancer after the user asked for it: reading the
        # REQUEST would leave a filter enabled with nothing to filter, reporting
        # activity while doing nothing -- the defect class this project keeps
        # finding. `.type` is read off the constructed processors so it cannot
        # drift from a hardcoded name list the way the small-card key set can.
        if getattr(self, '_want_hf_stabilize', False):
            _has_enhancer = any(getattr(p, 'type', None) == 'enhance'
                                for p in newprocessors)
            from roop.temporal_stabilizer import enabled as _stage2_enabled
            self._hf_stabilizer.enabled = _has_enhancer or _stage2_enabled()
            print('[HFStabilize] request=%s enhancer_processors=%s active=%s '
                  'backend=%s vram_filter=%s' % (
                      bool(self._want_hf_stabilize),
                      [getattr(p, 'processorname', type(p).__name__)
                       for p in newprocessors if getattr(p, 'type', None) == 'enhance'],
                      bool(self._hf_stabilizer.enabled),
                      getattr(self._hf_stabilizer, 'backend', 'unknown'),
                      getattr(self._hf_stabilizer, 'vram_filter', 'unknown')),
                  flush=True)
            if not self._hf_stabilizer.enabled:
                print('[HFStabilize] stabilize_hf_texture is on but no enhancer '
                      'is in the chain; the filter has nothing to damp and '
                      'stays off.', flush=True)
            elif not (getattr(self.options, 'stabilize_enhancer', False)
                      or getattr(self.options, 'stabilize_mask', False)):
                # Said up front, because `active=True` above reads as 'working'. The carry blends with the PREVIOUS
                # frame of the same track, and without enhancer/mask smoothing the frames are dealt to workers
                # round-robin, so a worker almost never holds two consecutive frames. Measured 7.5-15% of faces.
                print('[HFStabilize] note: enhancer and mask smoothing are off, so frames are not processed in runs '
                      'and this filter will only reach a small share of faces (the end-of-run line reports the '
                      'real figure). Turn on enhancer smoothing for it to apply to ~85-90%.', flush=True)

        # ── Parse manual mask JSON (written by the canvas masking modal) ──────
        # New format: {"0": {"exclude": "data:...", "canonical": true}, "1": {...}}
        # Old format: {"exclude": "data:...", "canonical": true}  (treated as faceset 0)
        # face_masks: {faceset_idx (int): {'exclude_mask': arr, 'include_mask': arr,
        #                                   'ref_kps': arr, 'is_canonical': bool}}
        self.face_masks = {}
        mask_src = self.options.imagemask
        if isinstance(mask_src, str) and mask_src.strip().startswith('{'):
            try:
                import json as _json, base64 as _b64
                raw = _json.loads(mask_src)
                blend_amount = 20.0
                if self.input_face_datas and len(self.input_face_datas[0].faces) > 0:
                    blend_amount = self.input_face_datas[0].faces[0].mask_offsets[4]

                def _decode_mask(data_url):
                    if not data_url:
                        return None
                    try:
                        _, b64 = data_url.split(',', 1)
                        arr = np.frombuffer(_b64.b64decode(b64), dtype=np.uint8)
                        img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
                        if img is None or not np.any(img):
                            return None
                        img = self.blur_area(img, blend_amount)
                        return img.astype(np.float32) / 255.0
                    except Exception as _degrade_error:
                        _swallowed("roop/ProcessMgr.py:1207", _degrade_error, "fallback continued")
                        return None

                def _parse_one_faceset_entry(mask_data):
                    """Decode one faceset's mask dict → face_masks entry, or None."""
                    exclude_mask = _decode_mask(mask_data.get('exclude'))
                    include_mask = _decode_mask(mask_data.get('include'))
                    if exclude_mask is None and include_mask is None:
                        return None
                    ref_kps = None
                    raw_kps = mask_data.get('ref_kps')
                    if raw_kps:
                        try:
                            ref_kps = np.array(raw_kps, dtype=np.float32)
                        except Exception as _degrade_error:
                            _swallowed("roop/ProcessMgr.py:1221", _degrade_error, "fallback continued")
                            pass
                    return {
                        'exclude_mask': exclude_mask,
                        'include_mask': include_mask,
                        'ref_kps': ref_kps,
                        'is_canonical': bool(mask_data.get('canonical', False)),
                    }

                # Detect format: new = all top-level keys are digit strings.
                top_keys = list(raw.keys())
                is_new_format = bool(top_keys) and all(k.isdigit() for k in top_keys)
                if is_new_format:
                    for k, v in raw.items():
                        if isinstance(v, dict):
                            entry = _parse_one_faceset_entry(v)
                            if entry is not None:
                                self.face_masks[int(k)] = entry
                else:
                    # Old flat format → treat as faceset 0
                    entry = _parse_one_faceset_entry(raw)
                    if entry is not None:
                        self.face_masks[0] = entry

            except Exception as e:
                print(f"[ProcessMgr] Failed to parse mask JSON: {e}")
                self.face_masks = {}
        # Clear legacy imagemask — we only use face_masks now
        self.options.imagemask = None

        self.options.frame_processing = False
        for p in self.processors:
            if p.type.startswith("frame_"):
                self.options.frame_processing = True

        # ── Pose-aware source crop warping ───────────────────────────────────
        # Cache a 512-px align_crop of each source face for use each frame.
        # No network inference at this stage — the crop is stored as face_3d.
        if getattr(self.options, 'use_3d_recon', False):
            try:
                from roop.face_util import align_crop, get_first_face
                for fs in self.input_face_datas:
                    if fs.face_3d_bank is not None:
                        continue   # already cached from a previous run
                    # Cache a 512-px align_crop for EVERY source face (parallel to
                    # fs.faces / fs.ref_images), so the per-frame 3D recon can warp
                    # whichever face the source bank selects — not just face[0].
                    bank = []
                    for idx in range(len(fs.faces)):
                        entry = None
                        try:
                            src_img = fs.ref_images[idx] if idx < len(fs.ref_images) else None
                            if src_img is not None:
                                src_face = get_first_face(src_img)
                                if src_face is not None and getattr(src_face, 'kps', None) is not None:
                                    src_crop, src_M = align_crop(src_img, src_face.kps, 512)
                                    # Store the crop, the source → crop affine M, and the 3D landmarks
                                    src_lm68 = None
                                    if getattr(src_face, 'landmark_3d_68', None) is not None:
                                        src_lm68 = src_face.landmark_3d_68[:, :2].astype(np.float32)
                                    entry = {'src_crop': src_crop, 'src_M': src_M, 'src_lm68': src_lm68}
                        except Exception as e:
                            print(f"[ProcessMgr] Pose-aware source cache (idx {idx}) failed: {e}")
                        bank.append(entry)
                    fs.face_3d_bank = bank
                    # Back-compat: face_3d points at the first valid cached crop.
                    fs.face_3d = next((e for e in bank if e is not None), None)
            except Exception as e:
                print(f"[ProcessMgr] Pose-aware source cache failed: {e}")

        # ── Multi-angle source bank: precompute per-face poses ────────────────
        # For each face in every FaceSet, estimate its head yaw/pitch from
        # landmark_3d_68 so process_face() can select the closest-angle source.
        if getattr(self.options, 'use_source_bank', False):
            try:
                import math as _math
                from roop.face_3d_recon import estimate_pose, decompose_yaw_pitch
                for fs in self.input_face_datas:
                    if fs.face_poses is not None:
                        continue   # already computed from a previous initialize() call
                    if len(fs.faces) < 2:
                        # Single-face facesets don't need pose selection
                        fs.face_poses = None
                        continue
                    poses = []
                    for idx, face in enumerate(fs.faces):
                        yaw_d = pitch_d = None
                        curr_face = face
                        if not hasattr(curr_face, 'landmark_3d_68') or curr_face.landmark_3d_68 is None:
                            if idx < len(fs.ref_images) and fs.ref_images[idx] is not None:
                                from roop.face_util import get_first_face
                                redetected = get_first_face(fs.ref_images[idx])
                                if redetected is not None:
                                    curr_face = redetected
                                    if hasattr(redetected, 'landmark_3d_68'):
                                        face.landmark_3d_68 = redetected.landmark_3d_68
                                        face['landmark_3d_68'] = redetected.landmark_3d_68
                                        if hasattr(redetected, 'embedding'):
                                            face.embedding = redetected.embedding
                                            face['embedding'] = redetected.embedding

                        if (hasattr(curr_face, 'landmark_3d_68')
                                and curr_face.landmark_3d_68 is not None):
                            try:
                                lm = curr_face.landmark_3d_68[:, :2].astype(np.float32)
                                rvec, _ = estimate_pose(lm, 512)
                                y, p = decompose_yaw_pitch(rvec)
                                yaw_d = _math.degrees(y)
                                pitch_d = _math.degrees(p)
                            except Exception as _degrade_error:
                                _swallowed("roop/ProcessMgr.py:1330", _degrade_error, "fallback continued")
                                pass
                        poses.append((yaw_d, pitch_d))
                    fs.face_poses = poses
                    valid = [(y, p) for (y, p) in poses if y is not None]
                    print(f"[SourceBank] FaceSet with {len(fs.faces)} faces — "
                          f"poses: {[(f'{y:.1f}°', f'{p:.1f}°') for y,p in valid]}")
            except Exception as e:
                print(f"[ProcessMgr] Source bank pose precomputation failed: {e}")
        self._log_memory_stage('phase3:initialize-complete')


    def _checkpoint_at_safe_output(self, frame_idx=None):
        """Seal the current video segment after the output queue is drained."""
        callback = getattr(roop.globals, '_checkpoint_segment_callback', None)
        if self.output_to_file and self.videowriter is not None:
            self.videowriter.flush_checkpoint()
        elif callback is not None:
            try:
                callback(None, frame_idx=frame_idx, manager=self)
            except Exception as exc:
                bar_write(f'[Resume] checkpoint callback failed: {exc}')
        # A checkpoint is a deliberate queue flush boundary.  This is the only
        # in-run collection point; never run GC on an arbitrary frame cadence.
        gc.collect()

    def run_batch(self, source_files, target_files, threads:int = 1):
        progress_bar_format = PROGRESS_BAR_FORMAT
        self.total_frames = len(source_files)
        self.num_threads = threads
        _hot_loop_gc_was_enabled = gc.isenabled()
        if _hot_loop_gc_was_enabled:
            gc.disable()
        # Files are handed to workers in slices, so a worker's frames are not
        # the video's consecutive frames; see `_dispatch_tracker`.
        self._dispatch_ordered = (threads <= 1)
        try:
            with ChunkedProgress(total=self.total_frames, desc='Processing', unit='frame', dynamic_ncols=True, bar_format=progress_bar_format) as progress:
                with ThreadPoolExecutor(max_workers=threads) as executor:
                    futures = []
                    queue = create_queue(source_files)
                    queue_per_future = max(len(source_files) // threads, 1)
                    while not queue.empty():
                        future = executor.submit(self.process_frames, source_files, target_files, pick_queue(queue, queue_per_future), lambda: self.update_progress(progress))
                        futures.append(future)
                    for future in as_completed(futures):
                        future.result()
        finally:
            if _hot_loop_gc_was_enabled:
                gc.enable()
            gc.collect()


    @staticmethod
    def _bake_grade(frame):
        """Still outputs get the colour grade here; video outputs get it from the writer's lut3d filter."""
        if not getattr(roop.globals, 'lut_bake', False):
            return frame
        from roop import color_grade
        return color_grade.apply_bgr(frame, getattr(roop.globals, 'lut_path', ''))

    def process_frames(self, source_files: List[str], target_files: List[str], current_files, update: Callable[[], None]) -> None:
        try:
            from core.cpu_topology import pin_current_thread_to_p_cores
            pin_current_thread_to_p_cores(high_priority=True)
        except (ImportError, OSError, RuntimeError, AttributeError):
            pass
        if gc.isenabled():
            gc.disable()
        for idx, f in enumerate(current_files):
            wait_while_paused()
            if not roop.globals.processing:
                return
            temp_frame = cv2.imdecode(np.fromfile(f, dtype=np.uint8), cv2.IMREAD_COLOR)
            resimg = None
            if temp_frame is not None:
                try:
                    if self.options.frame_processing:
                        with pause_scope(lambda: bool(roop.globals.processing)) as allowed:
                            if not allowed:
                                return
                            with _gpu_guard():
                                frame = temp_frame
                                for p in self.processors:
                                    frame = p.Run(frame)
                                resimg = frame
                            if resimg is not None:
                                pause_controller.pending_output(1)
                                try:
                                    i = source_files.index(f)
                                    cv2.imwrite(target_files[i], _synthetic_label.maybe_stamp(self._bake_grade(resimg)))
                                finally:
                                    pause_controller.pending_output(-1)
                    else:
                        # process_frame serialises only its GPU primitives (under
                        # TensorRT); CPU work overlaps across threads.
                        resimg = self.process_frame(temp_frame, output_pending=True)
                        if resimg is not None:
                            pause_controller.pending_output(-1)
                except RuntimeError as exc:
                    # Catch per-frame GPU failures (CUDA error 999, OOM, etc.) so a
                    # single bad frame does not abort the entire batch.  Write the
                    # unprocessed original frame instead so the output is continuous.
                    err_str = str(exc)
                    if 'CUDA' in err_str or 'cuda' in err_str or 'onnxruntime' in err_str.lower():
                        bar_write(f'[ProcessMgr] GPU error on {f} — writing original frame: {err_str[:200]}')
                        resimg = temp_frame   # fall back to unmodified frame
                    else:
                        raise   # non-GPU errors propagate normally
                if resimg is not None and not self.options.frame_processing:
                    i = source_files.index(f)
                    cv2.imwrite(target_files[i], _synthetic_label.maybe_stamp(self._bake_grade(resimg)))
                if pause_controller.snapshot()["acknowledged"]:
                    self._checkpoint_at_safe_output(source_files.index(f) if resimg is not None else idx)
                del temp_frame
                del resimg
            if update:
                update()


    def _post_sentinels(self, queues, num_threads, tag, give_up_after=300.0):
        """Tell each worker its queue is finished, without being able to hang.

        This used to be a bare `put(None)`. A bare put has no timeout, and at
        threads=1 the queue depth is 1, so if the consumer was already gone the
        reader blocked here forever — a non-daemon thread that `join(timeout=5)`
        then gave up on, leaving it alive with a decoded frame for the life of
        the process. Caught with py-spy: MainThread in `_shutdown`, this thread
        in `queue.put`. In a long-lived server that is one leaked thread and one
        1080p frame per render.

        A worker that is still alive drains within its normal per-frame time;
        deadline is per-worker so multi-threaded renders with full queues have
        enough time to drain without prematurely abandoning sentinels.
        """
        for i in range(num_threads):
            deadline = time.perf_counter() + float(give_up_after)
            while True:
                try:
                    queues[i].put(None, timeout=0.1)
                    break
                except _QueueFull:
                    if not roop.globals.processing:
                        break
                    if time.perf_counter() > deadline:
                        bar_write(f'[{tag}] worker {i} never drained its queue; '
                                  f'abandoning its sentinel so this thread can exit')
                        roop.globals.processing = False
                        break

    def read_frames_thread(self, cap, frame_start, frame_end, num_threads):
        num_frame = 0
        total_num = frame_end - frame_start
        # Bind the queues this run owns. `self.frames_queue` is REPLACED by the
        # next run_batch_inmem, so a straggler reader that resolved the attribute
        # late would post its leftover sentinel into the NEXT render's queue and
        # retire one of its workers early.
        queues = self.frames_queue
        if frame_start > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_start)

        while True and roop.globals.processing:
            # Pause the reader; consumers drain the queue then block on get(),
            # so the whole pipeline pauses and resumes from the same frame.
            wait_while_paused()
            if not roop.globals.processing:
                break
            with _prof('decode'):
                ret, frame = cap.read()
            if not ret:
                break
            _thr = num_frame % num_threads
            while True:
                try:
                    queues[_thr].put((num_frame, frame), timeout=0.1)
                    break
                except _QueueFull:
                    if not roop.globals.processing:
                        break
            num_frame += 1
            if num_frame == total_num:
                break

        self._post_sentinels(queues, num_threads, 'ProcessMgr')


    def read_frames_webp_thread(self, bgr_frames, frame_start, frame_end, num_threads):
        """Feed pre-decoded BGR frames (from animated webp via PIL) into the processing queue."""
        subset = bgr_frames[frame_start:frame_end] if frame_end > frame_start else bgr_frames[frame_start:]
        queues = self.frames_queue   # bind this run's queues; see read_frames_thread
        for num_frame, frame in enumerate(subset):
            wait_while_paused()
            if not roop.globals.processing:
                break
            _thr = num_frame % num_threads
            while True:
                try:
                    queues[_thr].put((num_frame, frame), timeout=0.1)
                    break
                except _QueueFull:
                    if not roop.globals.processing:
                        break
        self._post_sentinels(queues, num_threads, 'ProcessMgr/webp')


    def _temporal_engine(self, name):
        """The temporal engine this worker must use for `name`.

        In the parallel-stabilization path each contiguous block runs its own
        clone, so a per-track output history advances in order inside the block
        and never across blocks. Everywhere else -- the sequential encoder loop,
        the tracking pre-pass -- this is the single shared instance.

        Every site that MUTATES temporal state has to come through here. Reading
        `self._temporal_identity` directly inside a block would advance the
        shared history from several workers at once, which is the race the old
        `threads = 1` was avoiding by brute force.
        """
        local = getattr(self._tls, name, None)
        if local is not None:
            return local
        return getattr(self, '_' + name, None)

    def _reset_dispatch_tracker(self):
        """Start a fresh dispatch tracker and invalidate every per-thread clone.

        Worker threads outlive a single run on some paths, and their clones live
        in thread-local storage that nothing else clears. The epoch is what makes
        a stale clone detectable without having to reach into other threads.
        """
        self._dispatch_face_tracker = FaceTracker(max_age=30)
        self._dispatch_epoch = getattr(self, '_dispatch_epoch', 0) + 1
        # Assume ordered until a dispatch loop says otherwise, so a previous
        # round-robin run cannot leave the next one permanently un-coasted.
        self._dispatch_ordered = True

    def _cast_slots(self, faces):
        """`all_input` source slot for each pre-pass face, or None to keep list order.

        `all_input` gives the n-th person the n-th source. The pre-pass hands a
        frame's faces over sorted by their CURRENT x (_build_temporal_faces), and
        the loop used the list index as the source, so the source belonged to a
        screen position, not to a person. Scripted on the real pre-pass + real
        swap_faces: two people crossing swapped sources at the crossing and kept
        them (16 of 30 frames on the wrong person), and while one was hidden the
        other took source 0 (4 frames). The live tracker path already sorts by
        track id for the same reason.

        Slots are given to TRACKS, once per clip, in order of appearance: a track
        takes the lowest slot not held by a track whose span (first..last frame,
        gap-filled holes included) covers the frame it appears on; tracks that
        appear on the same frame are taken left to right. So two people present
        from the start are 0/1 left to right exactly as before; a hidden person's
        slot is not given away; a slot is reused only after its holder's track
        has ended (a cut that retires the tracks re-deals left to right). A face
        without a track id (none is expected from the pre-pass) returns None and
        the frame keeps the old list order.
        """
        tids = [f.get('_track_id') if isinstance(f, dict) else None for f in faces]
        if any(t is None for t in tids) or len(set(tids)) != len(tids):
            return None
        temporal = self._temporal_faces or {}
        cache = getattr(self, '_cast_order_cache', None)
        if cache is None or cache[0] is not temporal:
            span, appear = {}, {}
            for f_idx in sorted(temporal):
                for fc in temporal[f_idx] or ():
                    t = fc.get('_track_id') if isinstance(fc, dict) else None
                    if t is None:
                        continue
                    if t not in span:
                        span[t] = [f_idx, f_idx]
                        appear.setdefault(f_idx, []).append((float(fc.bbox[0]), t))
                    else:
                        span[t][1] = f_idx
            slot = {}
            for f_idx in sorted(appear):
                for _x, t in sorted(appear[f_idx], key=lambda e: (e[0], e[1])):
                    held = {slot[u] for u in slot if span[u][0] <= f_idx <= span[u][1]}
                    k = 0
                    while k in held:
                        k += 1
                    slot[t] = k
            cache = (temporal, slot)
            self._cast_order_cache = cache
        slot = cache[1]
        if any(t not in slot for t in tids):
            return None
        return [slot[t] for t in tids]

    def _dispatch_tracker(self):
        """Return ``(tracker, may_coast)`` for the worker calling this.

        THE TRACKER IS ORDER-DEPENDENT AND WAS BEING SHARED. `update` predicts
        every track forward by `dt`, then increments `missed` on all of them and
        clears it only on the tracks IT matched; `coast` then invents a face for
        every track whose `missed` is above zero. One instance shared by N
        workers sitting on N different frames therefore means:

          * the Kalman state is stepped N times per frame index, so a track's
            velocity is extrapolated N-fold;
          * every worker reads the other N-1 workers' matches as misses, so
            `coast` fires on frames where the face WAS detected, off a state
            belonging to a frame hundreds of frames away;
          * `coasted_run` is reset by any worker's real match, so
            MAX_COAST_FRAMES stops bounding the run at all.

        The result is a swapped face pasted onto empty background at an
        arbitrary position -- and, because each phantom is a real face to the
        rest of the pipeline, a full swap + mask + enhance paid for it.
        Reproduced in `tests/test_dispatch_tracker_ordering.py`: four
        interleaved block workers produce 78 phantoms on face-free frames from
        the same detections that produce none once each block owns a tracker.

        So the instance follows the dispatch:

          parallel block   its own clone, primed by the block's warm-up frames
                           exactly as the stabilizers are. Coasting allowed --
                           the block's frames are contiguous and in order.
          sequential loop  the shared instance; there is only one worker.
          round-robin      a per-thread clone, coasting REFUSED. Worker i sees
                           frames i, i+N, i+2N; association over that subsample
                           is still coherent for that thread, but a prediction
                           across a stride of N frames is a guess, and the guard
                           set that makes coasting safe assumes consecutive
                           frames.
        """
        shared = getattr(self, '_dispatch_face_tracker', None)
        if shared is None:
            return None, False
        ordered = bool(getattr(self._tls, 'temporal_block', False)) or bool(
            getattr(self, '_dispatch_ordered', True))
        if ordered and not getattr(self._tls, 'temporal_block', False):
            return shared, True
        epoch = getattr(self, '_dispatch_epoch', 0)
        return get_thread_tracker(shared, epoch), ordered

    def _worker_done(self, threadindex):
        """Retire this worker: tell the writer, and never block doing it.

        The writer is the only consumer of processed_queue. When it has died —
        which is the case every other guard here exists for — an unbounded put of
        this end-marker parks the worker for good, and the main thread sits in
        as_completed behind it. The marker only matters to a writer that is still
        running, and a running writer drains within milliseconds.
        """
        self.processing_threads -= 1
        deadline = time.perf_counter() + 10.0
        while True:
            try:
                self.processed_queue[threadindex].put((False, None), timeout=0.1)
                return
            except _QueueFull:
                if not roop.globals.processing or time.perf_counter() > deadline:
                    return

    def process_videoframes(self, threadindex, progress) -> None:
        try:
            from core.cpu_topology import pin_current_thread_to_p_cores
            pin_current_thread_to_p_cores(high_priority=True)
        except (ImportError, OSError, RuntimeError, AttributeError):
            pass
        if gc.isenabled():
            gc.disable()
        frame_counter = 0
        while True:
            # Bounded, because a sentinel is not guaranteed to arrive.
            # _post_sentinels gives up after its deadline when nothing is
            # draining — which is right, it must not park the reader forever —
            # but an unbounded get here would then turn that into a hung worker
            # and a main thread waiting on as_completed for good. A cleared
            # `processing` flag is treated as end-of-stream, same as a sentinel.
            item = None
            while True:
                try:
                    item = self.frames_queue[threadindex].get(timeout=0.5)
                    break
                except _QueueEmpty:
                    if not roop.globals.processing:
                        break
            if item is None:
                self._worker_done(threadindex)
                return
            else:
                frame_idx, frame = item
                del item
                resimg = None
                fallback_frame = _owned_fallback_frame(frame)
                self._runtime_worker_enter(threadindex)
                try:
                    with _prof('frame_total'):
                        if self.options.frame_processing:
                            with _gpu_guard():
                                out = frame
                                for p in self.processors:
                                    out = p.Run(out)
                                resimg = out
                            if resimg is not None:
                                pause_controller.pending_output(1)
                        else:
                            # process_frame serialises only its GPU primitives (under
                            # TensorRT), so CPU work overlaps across threads.
                            # A device out-of-memory error reruns the frame ALONE after the caches
                            # are flushed (roop/gpu_recovery.py); the retry gets a fresh copy because
                            # the failed attempt may have mutated `frame` in place.
                            resimg = _gpu_recovery.run_frame(
                                lambda: self.process_frame(frame, frame_idx=frame_idx,
                                                           output_pending=True),
                                lambda: self._process_frame_uncounted(fallback_frame.copy(), frame_idx=frame_idx,
                                                                      output_pending=True),
                                site='process_videoframes',
                                abort=lambda: not roop.globals.processing)
                except Exception as exc:
                    # A bad frame must not discard the rest of a long video.  The
                    # processor may have mutated `frame` before failing, so use
                    # the snapshot taken above rather than the partially swapped
                    # array. This also covers CUDA/ORT, OpenCV, and model errors.
                    err_str = str(exc)
                    audit_frame_failed(exc)
                    if _gpu_recovery.is_fatal_cuda_error(exc):
                        roop.globals.processing = False
                        bar_write(
                            f'[ProcessMgr] fatal GPU error at frame {frame_idx} '
                            f'({type(exc).__name__}): {err_str[:200]} — aborting render'
                        )
                        self._runtime_worker_exit(threadindex)
                        self._worker_done(threadindex)
                        raise
                    bar_write(
                        f'[ProcessMgr] frame {frame_idx} processing failed '
                        f'({type(exc).__name__}): {err_str[:200]} — '
                        'writing original/interpolated target frame'
                    )
                    resimg = fallback_frame
                    pause_controller.pending_output(1)
                if resimg is None:
                    bar_write(
                        f'[ProcessMgr] frame {frame_idx} produced no output — '
                        'writing original/interpolated target frame'
                    )
                    resimg = fallback_frame
                    pause_controller.pending_output(1)
                # Bounded: the writer is the only consumer, and if it has died
                # this is where every worker would otherwise park forever.
                pending = resimg is not None
                self._runtime_worker_exit(threadindex)
                while True:
                    try:
                        self.processed_queue[threadindex].put((True, resimg), timeout=0.5)
                        break
                    except _QueueFull:
                        if not roop.globals.processing:
                            if pending:
                                pause_controller.pending_output(-1)
                            break
                del frame
                del resimg
                progress()
                frame_counter += 1


    def write_frames_thread(self):
        nextindex = 0
        num_producers = self.num_threads

        def _release_queued_outputs():
            """Release reservations for frames discarded after cancellation."""
            try:
                for q in self.processed_queue:
                    while True:
                        try:
                            item = q.get_nowait()
                        except _QueueEmpty:
                            break
                        if (isinstance(item, tuple) and len(item) > 1
                                and item[1] is not None):
                            pause_controller.pending_output(-1)
            except Exception as _degrade_error:
                _swallowed("roop/ProcessMgr.py:1723", _degrade_error, "fallback continued")
                pass

        try:
            while True:
                # Bounded so this thread reliably ENDS. run_batch_inmem joins it
                # with a timeout and then closes the videowriter — and its own
                # comment warns that closing the pipe while a write_frame is in
                # flight corrupts the temp file. A worker that failed to deliver
                # its end-marker would leave this get() blocked past that join,
                # which is exactly the race the join was meant to prevent.
                process = frame = None
                got = False
                while not got:
                    try:
                        process, frame = self.processed_queue[
                            nextindex % self.num_threads].get(timeout=0.5)
                        got = True
                    except _QueueEmpty:
                        if not roop.globals.processing:
                            return
                nextindex += 1
                if frame is not None:
                    try:
                        with _prof('encode'):
                            if self.output_to_file and should_emit_frame(
                                    getattr(self, '_distributed_emit', None), nextindex - 1):
                                self.videowriter.write_frame(frame)
                                self._encoded_frame_count = (getattr(self, '_encoded_frame_count', None) or 0) + 1
                            if self.output_to_cam:
                                self.streamwriter.WriteToStream(frame)
                            if self.output_to_file or self.output_to_cam:
                                _stage_telemetry.retire()
                            if self._temporal_faces is not None:
                                self._temporal_faces.pop(nextindex - 1, None)
                            if hasattr(self, '_track_assignments') and self._track_assignments is not None:
                                self._track_assignments.pop(nextindex - 1, None)
                            if hasattr(self, '_precomputed_kps') and self._precomputed_kps is not None:
                                self._precomputed_kps.pop(nextindex - 1, None)
                    finally:
                        pause_controller.pending_output(-1)
                    self._runtime_adaptive_boundary()
                    pause_controller.checkpoint(
                        lambda: bool(roop.globals.processing), wait_for_ack=False)
                    if pause_controller.snapshot()["acknowledged"]:
                        self._checkpoint_at_safe_output(nextindex - 1)
                        pause_controller.wait_until_resumed(
                            lambda: bool(roop.globals.processing))
                    del frame
                elif process == False:
                    num_producers -= 1
                    if num_producers < 1:
                        return
        except Exception as exc:
            # This is the ONLY consumer of processed_queue. If it dies, every
            # worker blocks on a bounded put() and the main thread waits on
            # as_completed forever — a render that stops dead with no message.
            # Seen for real: a decorative character in a resume log line raised
            # UnicodeEncodeError on a non-UTF-8 console and took the encoder with
            # it, at 58% of a 2400-frame clip.
            bar_write(f'[ProcessMgr] write thread failed: '
                      f'{type(exc).__name__}: {exc}')
            self._writer_error = exc
            roop.globals.processing = False
            # Unblock the producers rather than leave them parked forever. They
            # check `processing` and exit; draining is what lets them get there.
        finally:
            _release_queued_outputs()


    def _run_unified_scheduler(self, cap, awebp_frames, frame_start, frame_end,
                               frame_count, progress_cb, threads):
        """Run the safe frame-level decode/process/encode pipeline.

        ``process_frame`` already contains the ordered preprocess, detection,
        tracking, swap, enhancement, stabilization, and compositing work.  The
        scheduler owns the boundaries around that operation and keeps decode
        and encode asynchronous without splitting stateful model operations.
        """
        scheduler = self._runtime_scheduler
        if scheduler is None:
            raise RuntimeError('unified runtime scheduler is not initialized')
        state = {'remaining': max(0, int(frame_count or 0)), 'next': 0}
        state_lock = Lock()

        if awebp_frames is not None:
            frames = iter(awebp_frames[
                frame_start:frame_end] if frame_end > frame_start
                else awebp_frames[frame_start:])

            def decode():
                # Instrumented like the sequential reader at _prof('decode') and
                # the stabilization reader at the same name. Without this the
                # scheduler's frame pipeline reports no decode stage at all, and
                # Phase 13 reads the absence as "decode costs nothing".
                with _prof('decode'):
                    try:
                        with state_lock:
                            if state['remaining'] <= 0:
                                return None
                            state['remaining'] -= 1
                        return next(frames)
                    except StopIteration:
                        return None
        else:
            if frame_start > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_start)

            def decode():
                with _prof('decode'):
                    with state_lock:
                        if state['remaining'] <= 0:
                            return None
                        state['remaining'] -= 1
                    ret, frame = cap.read()
                    return frame if ret else None

        def process(frame, frame_idx):
            if gc.isenabled():
                gc.disable()
            worker_id = get_ident()
            self._runtime_worker_enter(worker_id)
            fallback_frame = _owned_fallback_frame(frame)
            try:
                with _prof('frame_total'):
                    if self.options.frame_processing:
                        if not pause_controller.begin(lambda: bool(roop.globals.processing)):
                            return frame
                        try:
                            with _gpu_guard():
                                result = frame
                                for processor in self.processors:
                                    result = processor.Run(result)
                                if result is not None:
                                    pause_controller.pending_output(1)
                                return result
                        finally:
                            pause_controller.end()
                    result = _gpu_recovery.run_frame(
                        lambda: self.process_frame(frame, frame_idx=frame_idx, output_pending=True),
                        lambda: self._process_frame_uncounted(fallback_frame.copy(), frame_idx=frame_idx,
                                                              output_pending=True),
                        site='scheduler', abort=lambda: not roop.globals.processing)
                    if result is not None:
                        return result
                    bar_write('[ProcessMgr] scheduler frame %s produced no output — '
                              'writing original/interpolated target frame' % frame_idx)
                    pause_controller.pending_output(1)
                    return fallback_frame
            except Exception as exc:
                message = str(exc)
                audit_frame_failed(exc)
                if _gpu_recovery.is_fatal_cuda_error(exc):
                    roop.globals.processing = False
                    bar_write('[ProcessMgr] fatal GPU error at scheduler frame %s '
                              '(%s): %s — aborting render'
                              % (frame_idx, type(exc).__name__, message[:200]))
                    raise
                bar_write('[ProcessMgr] scheduler frame %s processing failed '
                          '(%s): %s — writing original/interpolated target frame'
                          % (frame_idx, type(exc).__name__, message[:200]))
                pause_controller.pending_output(1)
                return fallback_frame
            finally:
                self._runtime_worker_exit(worker_id)

        def encode(frame, frame_idx):
            # The encode stage MUST be timed here as well as in the scheduler's
            # own record_stage(): that one feeds the runtime monitor, while
            # ROOP_PROFILE -- which Phase 13's encoder table reads -- is fed only
            # by _prof. With the scheduler defaulted on, every encoder metric in
            # that table read 0.0/None while the sequential path reported 0.79s
            # and 759 fps for the identical arm.
            with _prof('encode'):
                if self.output_to_file and should_emit_frame(
                        getattr(self, '_distributed_emit', None), frame_idx):
                    self.videowriter.write_frame(frame)
                if self.output_to_cam:
                    self.streamwriter.WriteToStream(frame)
                if self.output_to_file or self.output_to_cam:
                    _stage_telemetry.retire()
            # These caches are frame-lifetime resources.  Release each entry at
            # the encode boundary so queue depth cannot retain the whole clip.
            if self._temporal_faces is not None:
                self._temporal_faces.pop(frame_idx, None)
            if getattr(self, '_track_assignments', None) is not None:
                self._track_assignments.pop(frame_idx, None)
            if getattr(self, '_precomputed_kps', None) is not None:
                self._precomputed_kps.pop(frame_idx, None)
            pause_controller.pending_output(-1)
            pause_controller.checkpoint(
                lambda: bool(roop.globals.processing), wait_for_ack=False)
            if pause_controller.snapshot()["acknowledged"]:
                self._checkpoint_at_safe_output(frame_idx)
                pause_controller.wait_until_resumed(
                    lambda: bool(roop.globals.processing))

        def on_frame(_frame_idx):
            self._runtime_adaptive_boundary()
            if progress_cb:
                progress_cb()

        scheduler.run(decode, process, encode,
                      should_continue=lambda: bool(roop.globals.processing),
                      on_frame=on_frame, workers=threads)



    def _report_smoother_summaries(self):
        """One line each for the landmark smoother and the HF carry.

        Unconditional on success, and printed beside the SWAP AUDIT on purpose.
        The audit counts INTENT -- which faces the pipeline decided to swap --
        so it reads 100% whether these filters ran on every face or declined on
        every face, and the two are indistinguishable in the rendered output
        until something else goes wrong. The applied/non-contiguous split is
        the only thing that separates them. (Session Log 2026-08-30 section 0:
        four enhancers failed on 60 of 60 frames while the audit read 100%.)
        """
        _es = getattr(self, 'enh_stabilizer', None)
        if _es is not None and hasattr(_es, 'summary_line'):
            print(_es.summary_line(), flush=True)
        _fms = getattr(self, '_face_matte_stats_obj', None)
        if _fms is not None:
            print(_fms.summary_line(), flush=True)
        _ms = getattr(self, 'mask_stabilizer', None)
        if _ms is not None and hasattr(_ms, 'flow_summary_line'):
            _line = _ms.flow_summary_line()
            if _line:
                print(_line, flush=True)
        _xs = getattr(self, '_expr_smoothers', None)
        if _xs:
            # Stage 5B: per-thread One-Euro over the expression keypoint delta. `filtered` = faces
            # whose delta was blended with the same track's previous frame; `seeded` = first frame
            # of a track, after a gap or a cut (unfiltered).
            _f = sum(x.stats.get('filtered', 0) for x in _xs)
            _sd = sum(x.stats.get('seeded', 0) for x in _xs)
            print(f'[Expression] region restorer keypoint smoothing: {_f} of {_f + _sd} faces '
                  f'filtered, {_sd} seeded (track start, gap or cut)', flush=True)
        for name in ('_landmark_smoother', '_hf_stabilizer'):
            engine = getattr(self, name, None)
            if engine is None or not getattr(engine, 'enabled', False):
                continue
            try:
                line = engine.summary_line()
            except Exception as _degrade_error:
                _swallowed("roop/ProcessMgr.py:2796", _degrade_error, "fallback continued")
                continue
            if line:
                print(line, flush=True)
            else:
                # ENABLED, and never called once. `summary_line` returns None
                # only when the filter saw no faces at all, which is a
                # different failure from "declined on all of them" and must not
                # look the same as "switched off" -- silence in all three cases
                # is how a feature reports success while not running. Naming
                # the call site is deliberate: the reachable causes are that
                # the run never took a stabilizing path, or that the engine the
                # worker read was not this one.
                print('[%s] ENABLED BUT NEVER INVOKED on this run: no face '
                      'reached it. The filter had no effect; this is not the '
                      'same as it declining. Check that the run took a '
                      'stabilizing path (stabilize_face) and that the swap '
                      'phase reached ProcessMgr._apply_stab.'
                      % name.strip('_'), flush=True)


    def _make_swap_batcher(self, threads):
        """Build the cross-frame swap batcher when opted in. Requires >1 thread,
        a swapper exposing RunBatchMulti, and the batch-dynamic session
        (ROOP_BATCH_SWAP). Returns None otherwise (→ normal per-call swap)."""
        # What this render actually batches at (1 = no batcher), for the
        # auto-tuner's "did the arm run as labelled" check.
        roop.globals.last_swap_batch_max = 1
        if not swap_batcher.xframe_enabled(default=_BATCH_SWAP) or threads <= 1:
            return None
        if not _BATCH_SWAP:
            print("[BatchSwap] ROOP_BATCH_SWAP_XFRAME needs ROOP_BATCH_SWAP=1 "
                  "(batch-dynamic session) — skipping cross-frame batching.")
            return None
        swap_p = next((p for p in self.processors if getattr(p, 'type', None) == 'swap'), None)
        if swap_p is None or not hasattr(swap_p, 'RunBatchMulti'):
            return None
        if getattr(swap_p, '_batch_unsupported', False):
            # A model can explicitly reject batching after its first failed
            # dynamic-shape inference. RealSwap is no longer included here:
            # FaceSwapInsightFace.RunBatchMulti coalesces both its HyperSwap and
            # HifiFace branches before performing the existing per-face mix.
            return None
        # The cross-frame batcher coalesces tiles from several worker threads
        # into one inference, so a mask cannot be attributed back to the request
        # that produced it — this path drops the swap net's own face mask (see
        # where _swap_masks stays None below). That is a fine trade while the
        # mask is unused, but it is NOT one to make silently on behalf of a user
        # who has explicitly asked for the mask: they would raise the slider,
        # see no change, and have nothing to tell them why. Batching is the
        # optional half here, so batching is what yields.
        if (float(getattr(roop.globals, 'swap_model_mask_strength', 0.0) or 0.0) > 0
                and getattr(swap_p, 'model_has_mask', False)):
            print("[BatchSwap] cross-frame batching OFF — it cannot attribute the "
                  "swap model's face mask back to a frame, and that mask is on "
                  "(swap_model_mask_strength > 0).")
            return None
        pooled = getattr(swap_p, 'pool', None) is not None
        _auto_batch_cap = max(1, int(getattr(
            self, '_runtime_swap_batch_size', threads) or threads))
        try:
            max_b = int(os.environ.get(
                'ROOP_BATCH_SWAP_MAX',
                str(_auto_batch_cap)))
        except ValueError:
            max_b = _auto_batch_cap
        if 'ROOP_BATCH_SWAP_MAX' in os.environ and max_b <= 1:
            # Batch 1 is "no cross-frame batching": the floor of 2 below would
            # otherwise turn an explicit 1 into 2 without a word.
            print("[BatchSwap] cross-frame batching OFF (ROOP_BATCH_SWAP_MAX=1).")
            return None
        if 'ROOP_BATCH_SWAP_MAX' not in os.environ:
            # Cross-frame batching and independent contexts are alternatives
            # for the same swap stage. Once the desktop batch path is enabled,
            # the single batcher owns that stage, so its B=4 default need not
            # be limited by the two independent TRT contexts in the normal
            # pool. The 4070's measured B=8 setting is safe to use by default,
            # but do not carry it onto the sub-7GB laptop tier: that profile's
            # single-context/global-guard policy deliberately keeps the old
            # bounded default. An explicit ROOP_BATCH_SWAP_MAX always wins.
            if _BATCH_SWAP:
                max_b = max(4, max_b)
                hardware = getattr(getattr(self, 'runtime_profile', None),
                                   'hardware', None)
                try:
                    desktop_vram = float(getattr(hardware, 'vram_total_gb', 0.0) or 0.0)
                except (TypeError, ValueError):
                    desktop_vram = 0.0
                if desktop_vram >= 11.5:
                    max_b = max(8, max_b)
            else:
                max_b = min(max_b, max(2, int(
                    getattr(self, '_runtime_face_concurrency', max_b) or max_b)))
        max_b = max(2, min(max_b, threads))
        # The VRAM governor's cap applies AFTER an explicit ROOP_BATCH_SWAP_MAX:
        # an explicit value is a policy choice, free VRAM is physics (see the
        # pools that bypassed the VRAM guard, 2026-09-06). A cap of 1 means no
        # cross-frame batching at all.
        from roop.vram_governor import governed_batch_cap
        governed = governed_batch_cap(max_b)
        if governed < max_b:
            print(f"[BatchSwap] VRAM governor capped max_batch {max_b} -> {governed}.")
            if governed < 2:
                return None
            max_b = governed
        try:
            wait_ms = float(os.environ.get('ROOP_BATCH_SWAP_WAIT_MS', '4.0'))
        except ValueError:
            wait_ms = 4.0
        if hasattr(swap_p, 'warmup_batch'):
            with _gpu_guard(pooled=pooled, owner='swap'):
                swap_p.warmup_batch(max_b)
        b = swap_batcher.SwapBatcher(
            swap_p.RunBatchMulti, lambda: _gpu_guard(pooled=pooled, owner='swap'),
            max_batch=max_b, max_wait_ms=wait_ms)
        print(f"[BatchSwap] cross-frame batching ON (max_batch={max_b}, threads={threads}, wait={wait_ms}ms).")
        roop.globals.last_swap_batch_max = max_b
        # The runtime governor lowers this batcher's ceiling under VRAM pressure (vram_governor.runtime_step_down).
        from roop.vram_governor import register_batcher
        register_batcher(b)
        return b



    def _run_stab_parallel(self, source_video, awebp_frames, frame_start, frame_end,
                           frame_count, threads, progress_cb):
        """Parallel stabilization — the default path for a stabilized render.

        Decodes the clip in chunks sequentially into memory (no seek → HEVC-safe),
        splits each chunk into contiguous sub-blocks, and runs each sub-block IN
        ORDER with its own stabilizer instances. A warm-up overlap primes each
        block's filter from the frames just before it (carried across the chunk
        boundary too), so block boundaries are seam-free — with the warm-up
        LENGTH solved from the filter's smoothing factor rather than fixed, which
        is what makes that claim true at every strength setting rather than only
        the weak ones. Frames are written in order through the already-open
        videowriter. Uses bounded chunk queues with cancellation-aware handoffs
        so decode, processing, and encode overlap without unbounded buffering
        or shutdown hangs."""
        # NOT `n_blocks`: the per-chunk dispatch below binds that name itself, and
        # this value has to survive the whole run.
        WU, block, stab_width, blocks_per_chunk = self._stab_parallel_geometry(threads)
        CHUNK = blocks_per_chunk * block
        try:
            explicit_chunk = int(os.environ.get('ROOP_STAB_CHUNK', '0') or '0')
            # The runtime profile's chunk value is a bounded recommendation for
            # generic queue sizing. Stabilization has a stricter invariant: the
            # chunk must be a whole number of warm-up-amortising blocks derived
            # from the current frame bytes and available RAM. Only the explicit
            # stabilization override may replace that geometry, and it is
            # rounded down to a whole block so a manual chunk value cannot move
            # the block grid (which would change the warm-up frames and output).
            if explicit_chunk > 0:
                CHUNK = max(block, (explicit_chunk // block) * block)
        except ValueError:
            pass
        if stab_width < threads:
            print(f"[Stabilize] warm-up {WU}f needs {block}f blocks; the memory "
                  f"budget fits {stab_width} of them, so this run stabilises "
                  f"{stab_width}-wide instead of {threads}. "
                  f"Raise ROOP_STAB_CHUNK_MB to widen it.")
        elif os.environ.get('ROOP_STAB_WARMUP'):
            # Don't repeat the <=1% claim for a hand-set value: the bound comes
            # from the derivation, and an override is exactly how you break it.
            print(f"[Stabilize] parallel: {stab_width} workers, "
                  f"{blocks_per_chunk} blocks x {block}f per chunk, warm-up "
                  f"{WU}f (ROOP_STAB_WARMUP override — seam-freeness not guaranteed).")
        else:
            print(f"[Stabilize] parallel: {stab_width} workers, "
                  f"{blocks_per_chunk} blocks x {block}f per chunk "
                  f"({blocks_per_chunk / max(1, stab_width):.1f} per worker, so an "
                  f"idle worker has one to steal), warm-up {WU}f "
                  f"(<=1% seed residual at boundaries).")
        # Measurement only: the same geometry as one key=value line, with the
        # redundant fraction and the RAM it was derived from beside it.
        _geo = dict(getattr(self, '_stab_geometry_info', None) or {})
        _geo.update(getattr(self, '_stab_budget_info', None) or {})
        _geo.update({'workers': int(stab_width), 'blocks_per_chunk': int(blocks_per_chunk),
                     'block': int(block), 'wu': int(WU), 'chunk_frames': int(CHUNK),
                     'chunk_mb': round(CHUNK * float(_geo.get('frame_mb', 0.0)), 1),
                     'ROOP_STAB_CHUNK_override': os.environ.get('ROOP_STAB_CHUNK', 'unset'),
                     'ROOP_STAB_WARMUP_override': os.environ.get('ROOP_STAB_WARMUP', 'unset')})
        _bp.log_stab_geometry(_geo)

        # Warm-up dedup: whichever of two neighbouring blocks reaches an overlap frame first computes its raw
        # swap / restore / mask; the other takes it and only replays its own filters. See roop.stab_dedup and
        # docs/perf/stab_warmup.md. None (today's behaviour exactly) unless the raw stage is provably state-free.
        self._stab_raw, _dedup_why = self._stab_dedup_plan(block, WU, frame_count)
        print(f"[StabDedup] {'ON' if self._stab_raw is not None else 'off'}: {_dedup_why}", flush=True)

        self._parallel_stab = True
        self._stab_active = True
        cap = None

        def _gen_frames():
            nonlocal cap
            if awebp_frames is not None:
                subset = awebp_frames[frame_start:frame_end] if frame_end > frame_start else awebp_frames[frame_start:]
                for fr in subset:
                    yield fr
            else:
                from roop import hdr_pipeline as _hdr_pipeline
                _hdr_spec = _hdr_pipeline.active_for(source_video)
                if _hdr_spec is not None:
                    # The OpenCV probe is not reliable for 10/12-bit HEVC;
                    # the managed spec is already authoritative.
                    source_width, source_height = _hdr_spec.width, _hdr_spec.height
                    source_fps = getattr(self, '_lipsync_fps', 0.0)
                    cap = None
                else:
                    cap = cv2.VideoCapture(source_video)
                    source_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    source_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    source_fps = cap.get(cv2.CAP_PROP_FPS)
                cap = open_video_capture(
                    source_video,
                    source_width,
                    source_height,
                    source_fps,
                    fallback_capture=cap,
                    start_frame=frame_start,
                    tag='stabilized decode',
                )
                if frame_start > 0:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_start)
                produced = 0
                while produced < frame_count:
                    # Instrumented like the sequential reader at _prof('decode').
                    # Without this the stage table has no `decode` row on the
                    # STABILIZED path -- which is the path production takes, so
                    # Phase 2's "decode FPS" was unmeasurable on the real
                    # pipeline while looking fine on the path nobody runs.
                    with _prof('decode'):
                        ret, fr = cap.read()
                    if not ret or fr is None:
                        break
                    yield fr
                    produced += 1

        gen = _gen_frames()
        carry = []
        chunk_start = 0
        # One bounded slot lets decode overlap the current processing chunk
        # without multiplying the multi-hundred-MB chunk buffers.
        # Cancellation is handled by timed puts plus explicit queue draining
        # during shutdown, so the reader cannot be stranded on a full queue.
        # The scheduler depth is only a fallback for direct helper calls; a
        # profiled stabilized render sets this capacity to one at the geometry
        # decision point above.
        _runtime_scheduler = getattr(self, '_runtime_scheduler', None)
        _scheduler_capacity = getattr(self._runtime_scheduler, 'queue_capacity', 2)
        _stab_queue_capacity = getattr(self, '_stab_chunk_queue_capacity', None)
        if _stab_queue_capacity is None:
            _stab_queue_capacity = _scheduler_capacity
        try:
            _stab_queue_capacity = max(1, int(_stab_queue_capacity))
        except (TypeError, ValueError):
            _stab_queue_capacity = 1
        prefetch_q = Queue(_stab_queue_capacity)
        self._runtime_read_queue = prefetch_q
        _reader_exc = [None]
        _reader_done = Event()
        _consumer_done = Event()

        def _reader():
            # Everything below is wrapped so the sentinel in the finally is sent
            # on EVERY exit path. Decoding can raise — a corrupt frame, a cv2
            # error, an ffmpeg pipe that closed — and without this the thread
            # would die silently with the consumer parked on prefetch_q.get()
            # forever. Same hang as a dropped sentinel, reached from the other
            # direction.
            try:
                _read_loop()
            except Exception as exc:
                _reader_exc[0] = exc
                bar_write(f'[Stabilize] frame reader failed: '
                          f'{type(exc).__name__}: {exc}')
                roop.globals.processing = False
            finally:
                _send_sentinel()
                _reader_done.set()

        def _read_loop():
            while roop.globals.processing:
                # Pause: stop reading new frames while paused
                while getattr(roop.globals, 'pause', False) and roop.globals.processing:
                    time.sleep(0.05)
                if not roop.globals.processing:
                    break
                chunk = []
                _decode_started = time.perf_counter()
                for fr in gen:
                    chunk.append(fr)
                    if len(chunk) >= CHUNK:
                        break
                if not chunk:
                    break
                if _runtime_scheduler is not None:
                    _runtime_scheduler.record_progress(decoded=len(chunk))
                    _runtime_scheduler.record_stage(
                        'decode', time.perf_counter() - _decode_started,
                        calls=len(chunk))
                # Bounded for the same reason as the write queue: if the consumer
                # stops (writer death, cancel), an unbounded put parks this thread
                # holding a whole decoded chunk — ~1.1GB at 192 1080p frames.
                while True:
                    try:
                        prefetch_q.put(chunk, timeout=0.5)
                        break
                    except _QueueFull:
                        if not roop.globals.processing:
                            break
                if not roop.globals.processing:
                    break

        def _send_sentinel():
            # The sentinel is how the consumer learns the stream ended, so it must
            # be DELIVERED, not merely attempted. A bounded attempt that gives up
            # is worse than a blocking one: the reader exits, and the consumer
            # waits on an end-of-stream that will never arrive. That is a
            # guaranteed hang traded for a conditional one — measured, on a
            # 2400-frame clip, after the queue stayed full for the timeout while
            # the tail chunks were still being processed.
            #
            # Retrying forever is safe here precisely because the consumer is the
            # one draining this queue: it frees a slot every chunk. `processing`
            # going false is the only way out, which is what cancel sets.
            while not _consumer_done.is_set():
                try:
                    prefetch_q.put(None, timeout=0.5)
                    return
                except _QueueFull:
                    if not roop.globals.processing:
                        try:
                            while True:
                                prefetch_q.get_nowait()
                        except _QueueEmpty:
                            pass

        rt = Thread(target=_reader, name='stab_reader', daemon=True)
        rt.start()

        # Background write thread: chunk N results are queued here immediately
        # after workers join, so the sequential FFMPEG write overlaps with workers
        # processing chunk N+1 instead of stalling between chunks.
        # One chunk can be in-flight; main blocks only when write is
        # slower than processing (correct back-pressure; prevents unbounded RAM).
        _write_q = Queue(_stab_queue_capacity)
        # Expose it so runtime telemetry can report a real output-queue depth
        # on this path instead of the sequential path's absent queues.
        self._runtime_write_queue = _write_q

        _writer_exc = [None]  # propagate write errors back to the main thread
        _worker_exc = [None]  # propagate processing-worker errors back to the main thread
        _writer_stop = Event()
        _written_indices = set()

        def _release_pending_results(results):
            """Release output reservations for frames that will not be encoded.

            ``process_frame(..., output_pending=True)`` reserves one output
            before the result is handed to the parallel writer.  Normal writes
            release that reservation at the encode boundary.  Cancellation or
            writer failure can discard a whole result dictionary before that
            boundary, which otherwise leaves ``PauseController`` permanently
            seeing one pending output and makes a real pause request unable to
            acknowledge.
            """
            if not isinstance(results, dict):
                return
            pending = sum(1 for frame in results.values() if frame is not None)
            if pending:
                pause_controller.pending_output(-pending)
            results.clear()

        def _writer():
            results = None
            try:
                while True:
                    try:
                        # Ordered reassembly: the writer can only take the NEXT
                        # chunk in output order, so time spent here is the encoder
                        # starved by the workers (ROOP_PROFILE row; the `wait_`
                        # prefix keeps it out of the HUD's work columns).
                        with _prof('wait_reorder'):
                            item = _write_q.get(timeout=0.25)
                    except _QueueEmpty:
                        if _writer_stop.is_set():
                            return
                        continue
                    if item is None:
                        break
                    cs, res, clen = item
                    results = res
                    _encode_started = time.perf_counter()
                    _encoded_count = 0
                    for gi in range(cs, cs + clen):
                        fr = res.pop(gi, None)  # pop frees the frame ref immediately after write
                        if fr is None:
                            continue
                        try:
                            if gi in _written_indices:
                                continue
                            if not roop.globals.processing:
                                continue
                            if self.output_to_file and should_emit_frame(
                                    getattr(self, '_distributed_emit', None), gi):
                                # Same reason as the decode probe above: the stage
                                # table had no `encode` row on the stabilized path.
                                with _prof('encode'):
                                    self.videowriter.write_frame(fr)
                            if self.output_to_cam:
                                self.streamwriter.WriteToStream(fr)
                            if self.output_to_file or self.output_to_cam:
                                _stage_telemetry.retire()
                            _written_indices.add(gi)
                            _encoded_count += 1
                            if _runtime_scheduler is not None:
                                _runtime_scheduler.record_progress(encoded=1)
                            # Real-time progress is reported directly by worker threads in _process_block
                            # as frames complete on GPU, avoiding bursty FPS and frozen terminal bars.
                            # Evict trailing frames outside the warm-up window so block-0 warm-up of the next
                            # chunk can still access recent temporal faces and track assignments.
                            _evict_gi = gi - max(64, int(WU * 2))
                            if _evict_gi >= 0:
                                if self._temporal_faces is not None:
                                    self._temporal_faces.pop(_evict_gi, None)
                                if hasattr(self, '_track_assignments') and self._track_assignments is not None:
                                    self._track_assignments.pop(_evict_gi, None)
                                if hasattr(self, '_precomputed_kps') and self._precomputed_kps is not None:
                                    self._precomputed_kps.pop(_evict_gi, None)
                            # The frame/queue hook lived ONLY in the sequential
                            # encoder loop, while production runs this parallel
                            # stabilization writer. That left the monitor with
                            # frames=0 and no queue/worker telemetry, and made the
                            # adaptive controller unreachable on the path the user
                            # actually renders with. Same call, same safe boundary
                            # (immediately after a frame is written).
                            self._runtime_adaptive_boundary()
                            pause_controller.checkpoint(
                                lambda: bool(roop.globals.processing), wait_for_ack=False)
                            if pause_controller.snapshot()["acknowledged"]:
                                self._checkpoint_at_safe_output(gi)
                                pause_controller.wait_until_resumed(
                                    lambda: bool(roop.globals.processing))
                        finally:
                            # Every popped frame owns exactly one reservation,
                            # including frames skipped during cancellation and
                            # frames whose encoder write raises.
                            pause_controller.pending_output(-1)
                    if _runtime_scheduler is not None and _encoded_count:
                        _runtime_scheduler.record_stage(
                            'encode', time.perf_counter() - _encode_started,
                            calls=_encoded_count)
                    res.clear()
                    results = None
            except Exception as exc:
                _release_pending_results(results)
                _writer_exc[0] = exc
                # Say so HERE. This used to be recorded silently and re-raised in
                # the caller's `finally` — which the caller could not reach,
                # because it was parked in _write_q.put() waiting for this very
                # thread. The render simply stopped, with no message.
                bar_write(f'[Stabilize] write thread failed: '
                          f'{type(exc).__name__}: {exc}')

        _wt = Thread(target=_writer, name='stab_writer', daemon=True)
        _wt.start()

        _chunk_no = 0
        current_results = None

        def _process_stab_frame(frame, frame_idx, output_pending=False, pristine=None, before_wait=None):
            """Run one stabilized frame without parking a chunk worker.

            The normal ``process_frame`` wrapper waits for a requested pause.
            A parallel stabilization worker must instead return its partial
            chunk so the writer can drain reservations and acknowledge the
            pause.  Calling the wrapped implementation inside this bounded,
            nonblocking scope preserves the same accounting without blocking
            the chunk join.
            """
            with pause_scope(lambda: bool(roop.globals.processing), wait=False) as allowed:
                if not allowed:
                    return False, None
                frame_fn = self.process_frame
                implementation = getattr(frame_fn, '__wrapped__', None)

                def _once(src, counted=True):
                    # Warm-up priming and an OOM retry re-run frames the report has already counted (or will
                    # not count): the flag keeps `_count_stage3` from counting them again.
                    self._tls.stage_count_off = not counted
                    try:
                        if implementation is not None:
                            return implementation(self, src, frame_idx=frame_idx)
                        return frame_fn(src, frame_idx=frame_idx, output_pending=output_pending)
                    finally:
                        self._tls.stage_count_off = False
                if pristine is None:
                    result = _once(frame, counted=False)   # warm-up priming: its frames are discarded, nothing to rescue
                else:
                    # A device out-of-memory error reruns the frame alone after the caches are flushed
                    # (roop/gpu_recovery.py). `pristine` is the caller's untouched snapshot - the failed
                    # attempt may have mutated `frame` in place. The retry can advance this block's temporal
                    # filters a second time on that one frame; without it the frame is written untouched
                    # AND the filters were left half-advanced anyway. `before_wait` releases the warm-up
                    # dedup slot this thread holds so its neighbour is not made to wait for a frame that
                    # is about to be redone.
                    result = _gpu_recovery.run_frame(
                        lambda: _once(frame), lambda: _once(pristine.copy(), counted=False), site='stabilization',
                        abort=lambda: not roop.globals.processing, before_wait=before_wait)
                if output_pending and result is not None:
                    pause_controller.pending_output(1)
                return True, result

        # ── Persistent worker pool, chunks overlapped ─────────────────────────
        # This used to spawn `stab_width` threads per chunk and join them all
        # before the next chunk could start. Every chunk therefore ended in a
        # tail where the workers that drew cheap blocks idled until the
        # unluckiest block finished (py-spy dump of a live 720p render: all 8
        # workers alive for ~16 of every 17 samples, then 1-4 of them, then 0 at
        # the join; GPU util dropped to 13-17% in that gap every ~10 s while the
        # CPU sat at 24%), and every per-thread buffer (restorer IO bindings,
        # CLAHE/LCT scratch, CUDA-graph state) was rebuilt for the new threads
        # every ~10 s.
        #
        # Now `stab_width` threads live for the whole render and drain ONE FIFO
        # queue of (chunk, block) items. The dispatcher below queues chunk N+1's
        # blocks as soon as its frames are decoded, so a worker that finishes
        # the last block of chunk N takes a block of chunk N+1 instead of
        # idling. Block grid, warm-up and per-block filter state are untouched:
        # each block still primes itself from raw frames carried in `combined`,
        # and the FIFO order guarantees every block of chunk N has STARTED
        # before any of chunk N+1 (so a dedup wait can never form a cycle).
        #
        # Output order is unchanged: chunks are retired strictly oldest-first
        # into `_write_q`. A pause/interrupt retires every in-flight chunk
        # together (see `_settle_oldest`).
        _stab_depth = self._stab_overlap_depth(CHUNK)
        print(f"[Stabilize] chunk overlap {'ON' if _stab_depth > 1 else 'off'}: persistent pool of "
              f"{max(1, int(stab_width))} workers, up to {_stab_depth} chunk(s) in flight "
              f"(ROOP_STAB_OVERLAP=0 restores one chunk at a time).", flush=True)
        work_q = Queue()
        inflight = []                  # _StabChunk, oldest first; touched only by this (coordinator) thread
        _inflight_lock = Lock()        # guards ctx.remaining / ctx.busy, written by workers
        _requeued_any = [False]

        class _StabChunk:
            __slots__ = ('chunk', 'combined', 'results', 'start', 'carry_in', 'no', 'fn', 'remaining',
                         'done', 'interrupted', 't0', 't_done', 'busy', 'read_wait')

            def __init__(self, chunk, combined, results, start, carry_in, no, interrupted, read_wait):
                self.chunk, self.combined, self.results = chunk, combined, results
                self.start, self.carry_in, self.no = start, carry_in, no
                self.fn = None
                self.remaining = 0
                self.done = Event()
                self.interrupted = interrupted
                self.t0 = time.perf_counter()
                self.t_done = None
                self.busy = {}
                self.read_wait = read_wait

        def _stab_worker(_wi):
            try:
                from core.cpu_topology import pin_current_thread_to_p_cores
                pin_current_thread_to_p_cores(high_priority=True)
            except (ImportError, OSError, RuntimeError, AttributeError):
                pass
            if gc.isenabled():
                gc.disable()
            while True:
                # A worker idle for want of a block: decode not keeping up, or
                # the in-flight chunk limit holding the next chunk back.
                with _prof('wait_work'):
                    item = work_q.get()
                if item is None:
                    return
                ctx, a, b = item
                _w0 = time.perf_counter()
                try:
                    if roop.globals.processing:
                        ctx.fn(a, b)
                except Exception as exc:
                    # A processing worker used to die silently here. The
                    # coordinator then joined a partial worker set, marked
                    # the run stopped, and the API reported no traceback or
                    # actionable error. Preserve the first failure, wake
                    # the reader/writer, and let the caller's normal
                    # exception path mark the project FAILED.
                    if _worker_exc[0] is None:
                        _worker_exc[0] = exc
                        bar_write(f'[Stabilize] processing worker failed: '
                                  f'{type(exc).__name__}: {exc}')
                    roop.globals.processing = False
                finally:
                    _now = time.perf_counter()
                    with _inflight_lock:
                        ctx.busy[_wi] = ctx.busy.get(_wi, 0.0) + (_now - _w0)
                        ctx.remaining -= 1
                        if ctx.remaining <= 0:
                            ctx.t_done = _now
                            ctx.done.set()

        pool = [Thread(target=_stab_worker, args=(i,), name=f'stab_proc{i}', daemon=True)
                for i in range(max(1, int(stab_width)))]

        def _wait_done(ctx):
            while not ctx.done.wait(0.25):
                if not any(w.is_alive() for w in pool):
                    break

        def _enqueue(ctx):
            """Hand a finished chunk to the writer. (queued, seconds stalled on back-pressure)."""
            # Queue the chunk for the background write thread.
            # Blocks only when FFMPEG is slower than frame processing
            # (correct back-pressure; prevents unbounded memory growth).
            # Bounded, and aware of whether anyone is still draining.
            #
            # A bounded _write_q can fill when a writer has stopped consuming
            # blocks this put forever — and the `_wt.is_alive()` guard in the
            # finally below is then unreachable, because reaching a finally
            # requires leaving the try. A writer that raised recorded its
            # exception and RETURNED, so that is exactly what happened: this
            # thread parked in put(), the reader parked behind it, memory
            # climbed, and the render stopped with no error. Observed at 58%
            # of a 2400-frame clip.
            _t_put0 = time.perf_counter()
            queued = False
            while True:
                try:
                    _write_q.put((ctx.start, ctx.results, len(ctx.chunk)), timeout=0.5)
                    queued = True
                    break
                except _QueueFull:
                    if (_writer_exc[0] is not None or not _wt.is_alive()
                            or not roop.globals.processing):
                        break
            if not queued:
                _release_pending_results(ctx.results)
            # Ownership moved to _write_q. The writer or queue drain now
            # owns all reservations in this dictionary.
            return queued, time.perf_counter() - _t_put0

        def _after_chunk(ctx, stall):
            if _PROFILE:
                _bts = list(ctx.busy.values())
                _imbal = (max(_bts) - min(_bts)) if _bts else 0.0
                _t_proc = (ctx.t_done or time.perf_counter()) - ctx.t0
                _fps = len(ctx.chunk) / _t_proc if _t_proc > 0 else 0.0

                reset = "\033[0m"
                bold = "\033[1m"
                cyan = "\033[96m"
                green = "\033[92m"
                yellow = "\033[93m"
                magenta = "\033[95m"

                fps_color = green if _fps >= 30 else (yellow if _fps >= 15 else "\033[91m")
                stall_color = yellow if (stall * 1000) > 100 else cyan
                wait_color = yellow if (ctx.read_wait * 1000) > 100 else cyan

                print(f"{magenta}{bold}[STAB CHUNK {ctx.no:3d}]{reset} "
                      f"frames={bold}{green}{len(ctx.chunk):4d}{reset} | "
                      f"read_wait={wait_color}{ctx.read_wait*1000:6.0f}ms{reset} | "
                      f"in-flight={bold}{fps_color}{_t_proc:6.2f}s ({_fps:5.1f} FPS){reset} | "
                      f"write_stall={stall_color}{stall*1000:6.0f}ms{reset} | "
                      f"imbalance={yellow}{_imbal:5.2f}s{reset} "
                      f"(slow={max(_bts) if _bts else 0:.2f}s / fast={min(_bts) if _bts else 0:.2f}s)",
                      flush=True)
            if self._stab_raw is not None:
                # Everything older than the carried tail has had both of its visits (or never will).
                self._stab_raw.drop_before(ctx.start + len(ctx.chunk) - WU)
            ctx.chunk = ctx.combined = ctx.results = ctx.fn = None

        def _pause_boundary():
            # A parallel worker returns as soon as a pause is requested,
            # leaving the writer as the only owner of the current chunk's
            # output reservations. Wait here for that writer to drain them
            # and acknowledge the pause before trying to consume another
            # input chunk. Without this boundary the coordinator spins on
            # an input reader that is correctly waiting for resume.
            pause_controller.checkpoint(
                lambda: bool(roop.globals.processing), wait_for_ack=True)
            if pause_controller.snapshot()["acknowledged"]:
                pause_controller.wait_until_resumed(
                    lambda: bool(roop.globals.processing))

        def _settle_oldest():
            """Retire the oldest in-flight chunk. 'ok' | 'requeued' | 'stop'."""
            nonlocal carry, chunk_start
            ctx = inflight[0]
            _wait_done(ctx)
            if _worker_exc[0] is not None:
                raise RuntimeError(
                    f'stabilization worker failed: {type(_worker_exc[0]).__name__}: '
                    f'{_worker_exc[0]}') from _worker_exc[0]
            if not (pause_controller.snapshot()["requested"] or ctx.interrupted.is_set()):
                inflight.pop(0)
                queued, stall = _enqueue(ctx)
                if not queued:
                    return 'stop'
                _after_chunk(ctx, stall)
                if _writer_exc[0] is not None or not _wt.is_alive():
                    return 'stop'   # leave the chunk loop; finally drains and re-raises
                if not inflight:
                    # Nothing else of ours holds an output reservation, so the
                    # blocking boundary cannot strand one.
                    _pause_boundary()
                return 'ok'

            # A pause was requested (or a worker stopped on one). Workers return
            # their partial results rather than parking, and an acknowledgement
            # needs EVERY output reservation drained -- including those of the
            # chunks queued behind this one. Retire them all together, in order:
            # chunks up to and including the first interrupted one are written
            # (the interrupted one partially, exactly as before); anything after
            # it is released and re-queued whole, because writing it now would
            # put later frames ahead of the first chunk's unfinished ones.
            retry = []
            bad = False
            while inflight:
                c = inflight[0]
                _wait_done(c)
                if _worker_exc[0] is not None:
                    raise RuntimeError(
                        f'stabilization worker failed: {type(_worker_exc[0]).__name__}: '
                        f'{_worker_exc[0]}') from _worker_exc[0]
                inflight.pop(0)
                if bad:
                    _release_pending_results(c.results)
                    retry.append(c)
                    continue
                if c.interrupted.is_set() and roop.globals.processing:
                    # Every worker stopped at ITS next frame, so the results hold a prefix of
                    # each block. Writing those now and the rest after the retry would emit
                    # an earlier block's remainder AFTER a later block's prefix -- frames out
                    # of order in the video. Keep only the run that is contiguous from the
                    # chunk start; the retry recomputes the rest and the writer skips what it
                    # has already written.
                    _k = c.start
                    while _k in c.results:
                        _k += 1
                    _stray = [g for g in c.results if g >= _k]
                    for g in _stray:
                        if c.results.pop(g, None) is not None:
                            pause_controller.pending_output(-1)
                queued, stall = _enqueue(c)
                if not queued:
                    return 'stop'
                if c.interrupted.is_set() and roop.globals.processing:
                    bad = True
                    retry.append(c)
                else:
                    _after_chunk(c, stall)
            if _writer_exc[0] is not None or not _wt.is_alive():
                return 'stop'
            _pause_boundary()
            # A nonblocking worker stops admitting new frames as soon as
            # the request arrives. The part it already produced is now
            # durable, but the rest of this input chunk is still pending.
            # Put the chunk back ahead of the reader sentinel and retry it
            # after resume. The writer de-duplicates indices already
            # emitted from the first partial attempt.
            if retry and roop.globals.processing:
                carry = retry[0].carry_in
                chunk_start = retry[0].start
                with prefetch_q.mutex:
                    for c in reversed(retry):
                        prefetch_q.queue.appendleft(c.chunk)
                _requeued_any[0] = True
                return 'requeued'
            return 'ok'

        try:
            for _w in pool:
                _w.start()
            while True:
                # Retire whatever has already finished, oldest first, without waiting.
                _leave = False
                while inflight and inflight[0].done.is_set():
                    if _settle_oldest() == 'stop':
                        _leave = True
                        break
                if _leave:
                    break
                # Pool full: the next chunk has to wait for the oldest one.
                if len(inflight) >= _stab_depth:
                    if _settle_oldest() == 'stop':
                        break
                    continue
                _t_get0 = time.perf_counter()
                try:
                    # Short poll while chunks are in flight so a finished one is written promptly.
                    chunk = prefetch_q.get(timeout=0.05 if inflight else 0.25)
                except _QueueEmpty:
                    if not inflight and (not roop.globals.processing or _reader_done.is_set()):
                        break
                    continue
                _t_get = time.perf_counter() - _t_get0   # read-starvation wait
                if chunk is None:
                    # End of stream. Finish what is in flight FIRST: a pause can send
                    # chunks back, and they must be ahead of this sentinel.
                    _requeued_any[0] = False
                    _leave = False
                    while inflight:
                        if _settle_oldest() == 'stop':
                            _leave = True
                            break
                    if _leave:
                        break
                    if _requeued_any[0]:
                        with prefetch_q.mutex:
                            prefetch_q.queue.append(None)
                        continue
                    break
                if not roop.globals.processing:
                    break

                combined = carry + chunk
                base = len(carry)
                base_global = chunk_start - base
                # stab_width, not threads: the chunk was sized to hold exactly
                # this many warm-up-amortising blocks. Splitting it `threads` ways
                # instead would hand back blocks shorter than the warm-up they
                # each have to pay for.
                results = {}
                pause_interrupted = Event()

                # ── Closure-capture fix ──────────────────────────────────────
                # _process_block is re-defined each loop iteration. Without default-arg
                # capture, every thread closure shares the same `combined`,
                # `base`, `base_global` and `results` variables — dangerous when
                # Python advances the outer loop before threads finish reading them.
                # Binding them as default args freezes the values per chunk.
                def _process_block(a, b,
                                    _combined=combined, _base=base,
                                    _base_global=base_global, _results=results,
                                    _progress_cb=progress_cb,
                                    _pause_interrupted=pause_interrupted):
                    _dedup = self._stab_raw
                    # The pool's threads outlive a block; this block was written for a thread that
                    # started empty. Clearing only this thread's dict reproduces that exactly.
                    self._tls.__dict__.clear()
                    self._tls.kps = self._kps_stab_factory() if self._kps_stab_factory else None
                    self._tls.enh = self._enh_stab_factory() if self._enh_stab_factory else None
                    self._tls.mask = self._mask_stab_factory() if self._mask_stab_factory else None
                    self._tls.matte = (self._matte_smooth_factory()
                                       if getattr(self, '_matte_smooth_factory', None) else None)
                    # Same contract as the three filters above, for the same
                    # reason: this block owns its per-track output history, so it
                    # advances in frame order within the block and cannot be
                    # interleaved with another block's. Read back through
                    # `_temporal_engine`, never off `self` directly.
                    # `landmark_smoother` / `hf_stabilizer` are cloned here for
                    # the state reason only, not the ordering one: both decline
                    # when frames are non-contiguous, but two blocks sharing one
                    # dict would still thrash a track's entry between two frame
                    # indices, and the HF filter would additionally share cv2
                    # DIS handles across threads (silent buffer corruption).
                    for _tname in ('temporal_identity', 'temporal_occlusion',
                                   'target_appearance', 'temporal_compositing',
                                   'temporal_quality', 'landmark_smoother',
                                   'hf_stabilizer'):
                        _shared = getattr(self, '_' + _tname, None)
                        setattr(self._tls, _tname,
                                _shared.clone_for_block()
                                if _shared is not None and _shared.enabled else None)
                    # Same contract, no `enabled` flag: the dispatch tracker is
                    # always live. A block owns its own so `coast` cannot invent
                    # a face from another block's Kalman state -- see
                    # `_dispatch_tracker`. Re-cloned per block, so a stolen block
                    # starts from its own warm-up rather than the previous one.
                    _dt_shared = getattr(self, '_dispatch_face_tracker', None)
                    if _dt_shared is not None:
                        get_thread_tracker(_dt_shared, getattr(self, '_dispatch_epoch', 0), fresh=True)
                    # The ROI-rescue cache is "the frame before this one"; the
                    # frame before a block's first frame is its warm-up, not the
                    # last frame of whatever block this thread ran previously.
                    self._tls.last_found_bboxes = None
                    self._tls.temporal_block = True
                    ca = _base + a
                    # Measured, not derived: the warm-up frames this block actually
                    # runs (the first block of a clip has fewer than WU) against the
                    # frames it outputs. baseline_probe.report() turns them into the
                    # redundant share; the counts below are split out as "main+warmup".
                    _bp.count('stab.blocks')
                    _bp.count('stab.warmup_frames', ca - max(0, ca - WU))
                    _bp.count('stab.output_frames', b - a)
                    _bp.warmup_enter()
                    try:
                        for ci in range(max(0, ca - WU), ca):   # warm-up: prime filter, discard
                            if not roop.globals.processing:
                                return
                            self._tls.t = _base_global + ci
                            try:
                                # Pass the real frame index so the temporal-detection /
                                # SAM2 / identity-track caches stay usable in this path.
                                allowed, _ = _process_stab_frame(
                                    _combined[ci], frame_idx=_base_global + ci)
                                if not allowed:
                                    _pause_interrupted.set()
                                    return
                            except Exception as _degrade_error:
                                _swallowed("roop/ProcessMgr.py:3521", _degrade_error, "fallback continued")
                                if _gpu_recovery.is_fatal_cuda_error(_degrade_error):
                                    raise
                                pass
                            finally:
                                if _dedup is not None:
                                    _dedup.abandon()
                    finally:
                        _bp.warmup_exit()
                    # Warm-up frames paint faces too, but they are discarded: do not
                    # let the first real frame report them as its own.
                    self._tls.faces_reported = getattr(self._tls, 'faces_painted', 0)
                    _process_started = time.perf_counter()
                    for ci in range(ca, _base + b):
                        if not roop.globals.processing:
                            return
                        gi = _base_global + ci
                        self._tls.t = gi
                        fallback_frame = _owned_fallback_frame(_combined[ci])
                        try:
                            # The counted per-frame unit on this path, matching
                            # _prof('frame_total') in the sequential encoder loop.
                            # The warm-up frames above are deliberately NOT
                            # counted: they are primed twice by design, and
                            # including them would inflate the frame count and
                            # deflate ms/frame on exactly the path production uses.
                            with _prof('frame_total'):
                                allowed, out = _process_stab_frame(
                                    _combined[ci], frame_idx=gi, output_pending=True,
                                    pristine=fallback_frame,
                                    before_wait=_dedup.abandon if _dedup is not None else None)
                            if not allowed:
                                _pause_interrupted.set()
                                return
                        except Exception as _degrade_error:
                            audit_frame_failed(_degrade_error)
                            if _gpu_recovery.is_fatal_cuda_error(_degrade_error):
                                roop.globals.processing = False
                                bar_write(
                                    f'[ProcessMgr] fatal GPU error at stabilization frame {gi} '
                                    f'({type(_degrade_error).__name__}): '
                                    f'{_degrade_error} — aborting render'
                                )
                                raise
                            bar_write(
                                f'[ProcessMgr] stabilization frame {gi} processing '
                                f'failed ({type(_degrade_error).__name__}): '
                                f'{_degrade_error} — writing original/interpolated '
                                'target frame'
                            )
                            out = fallback_frame
                            pause_controller.pending_output(1)
                        finally:
                            if _dedup is not None:
                                _dedup.abandon()
                        if out is None:
                            bar_write(
                                f'[ProcessMgr] stabilization frame {gi} produced no '
                                'output — writing original/interpolated target frame'
                            )
                            out = fallback_frame
                            pause_controller.pending_output(1)
                        _results[gi] = out
                        del out
                        if _progress_cb and gi not in _written_indices:
                            _progress_cb()
                    if _runtime_scheduler is not None and b > a:
                        _runtime_scheduler.record_progress(processed=b - a)
                        _runtime_scheduler.record_stage(
                            'process', time.perf_counter() - _process_started,
                            calls=b - a)

                # ── Block dispatch ────────────────────────────────────────────
                # Per-frame cost varies a lot (face count/size, masking, close-up
                # rescue paths) and isn't temporally uniform, so statically handing
                # each thread one fixed contiguous range let one "unlucky" thread's
                # range dominate the chunk's wall time while the others sat idle.
                # Blocks therefore go through one shared FIFO queue that a
                # persistent pool drains, so an idle worker takes the next block --
                # of THIS chunk, or, once this chunk's queue is empty, of the next.
                # That last part is what removes the end-of-chunk tail that more
                # blocks per chunk could only amortise. Block size is deliberately
                # NOT reduced to create slack: a block is 4x the warm-up it discards.
                # Blocks are laid out at their FIXED size from the chunk start,
                # not by dividing the chunk into equal parts. That is what
                # keeps the block grid over the video identical no matter how
                # many blocks a chunk happens to hold, so enlarging the chunk
                # changes scheduling only and never the frames a block is primed
                # from. A short final chunk simply yields a short last block.
                _bounds = []
                for bi in range(max(1, min(-(-len(chunk) // block), len(chunk)))):
                    a = bi * block
                    b = min(len(chunk), a + block)
                    if b > a:
                        _bounds.append((a, b))
                ctx = _StabChunk(chunk, combined, results, chunk_start, carry,
                                 _chunk_no, pause_interrupted, _t_get)
                ctx.fn = _process_block
                ctx.remaining = len(_bounds)
                inflight.append(ctx)
                for a, b in _bounds:
                    work_q.put((ctx, a, b))
                _chunk_no += 1
                # Input bookkeeping happens at dispatch: the carried tail is RAW frames,
                # so the next chunk can be primed before this one has finished.
                carry = combined[-WU:] if WU > 0 else []
                chunk_start += len(chunk)
                # Drop this iteration's references so `ctx` is the only owner of the chunk
                # (the closure's default arguments would otherwise pin it until the next
                # iteration rebinds `_process_block`).
                chunk = combined = results = _process_block = ctx = None
        finally:
            # Tell the reader's sentinel loop that the consumer is leaving.
            # Set this before draining so shutdown cannot race back into a
            # blocked sentinel put.
            _consumer_done.set()
            # Stop the worker pool: discard blocks nobody started, wake every worker, wait for
            # the ones mid-block (they stop at the next frame once `processing` is false).
            try:
                while True:
                    work_q.get_nowait()
            except _QueueEmpty:
                pass
            for _w in pool:
                work_q.put(None)
            for _w in pool:
                if _w.is_alive():
                    _w.join(timeout=60)
            for _c in inflight:
                _release_pending_results(_c.results)
            del inflight[:]
            # Drain _write_q before sending the sentinel when:
            #  - cancel: discard queued frames so the writer exits promptly.
            #  - writer died (IOError / broken pipe): the queue may still hold an
            #    item that nobody will ever consume; put(None) would block forever
            #    on a full queue without this drain.
            _release_pending_results(current_results)
            current_results = None
            if _writer_exc[0] is not None or not _wt.is_alive():
                roop.globals.processing = False
            if not roop.globals.processing or not _wt.is_alive():
                try:
                    while True:
                        item = _write_q.get_nowait()
                        if isinstance(item, tuple) and len(item) > 1:
                            _release_pending_results(item[1])
                except _QueueEmpty:
                    # An empty queue is the normal end state while draining
                    # cancelled work. It is not a degraded fallback and must
                    # not appear in the user's terminal as an error.
                    pass
                except Exception as _degrade_error:
                    _swallowed("roop/ProcessMgr.py:3663", _degrade_error, "fallback continued")
                    pass
            if _wt.is_alive():
                try:
                    _write_q.put(None, timeout=1.0)   # sentinel
                except _QueueFull:
                    _writer_stop.set()
            else:
                _writer_stop.set()
            _wt.join(timeout=15)

            # Interrupt a decode call before waiting for the reader. This is
            # important on cancellation and writer failure: a pipe read can
            # otherwise outlive the queue handoff and consume the whole join
            # timeout while holding its current frame.
            if cap is not None:
                try:
                    cap.release()
                except Exception as _degrade_error:
                    _swallowed("roop/ProcessMgr.py:3681", _degrade_error, "fallback continued")
                    pass
                cap = None

            # Drain the prefetch queue so _reader's put() can't block
            try:
                while not prefetch_q.empty():
                    prefetch_q.get_nowait()
            except _QueueEmpty:
                # `empty()` is only a hint and another cleanup path can win the
                # race between the check and get_nowait(). That race is expected
                # during shutdown, not a processing failure.
                pass
            except Exception as _degrade_error:
                _swallowed("roop/ProcessMgr.py:3689", _degrade_error, "fallback continued")
                pass
            rt.join(timeout=5)
            if self._stab_raw is not None:
                print(self._stab_raw.summary_line(), flush=True)
                self._stab_raw.clear()
                self._stab_raw = None
            self._parallel_stab = False
            self._stab_chunk_queue_capacity = None
            self._runtime_read_queue = None
            self._runtime_write_queue = None
            if self._temporal_faces is not None:
                self._temporal_faces.clear()
            if hasattr(self, '_track_assignments') and self._track_assignments is not None:
                self._track_assignments.clear()
            if hasattr(self, '_precomputed_kps') and self._precomputed_kps is not None:
                self._precomputed_kps.clear()
            for _a in ('kps', 'enh', 't'):
                if hasattr(self._tls, _a):
                    delattr(self._tls, _a)
            # Re-raise write / worker / read errors AFTER all cleanup so cap/prefetch are always freed
            if _writer_exc[0] is not None:
                raise _writer_exc[0]
            if _worker_exc[0] is not None:
                import sys as _sys
                if _sys.exc_info()[1] is None:
                    raise RuntimeError(
                        f'stabilization worker failed: {type(_worker_exc[0]).__name__}: '
                        f'{_worker_exc[0]}') from _worker_exc[0]
            if _reader_exc[0] is not None:
                raise _reader_exc[0]


    def update_progress(self, progress: Any = None) -> None:
        # Every path (threaded workers, parallel stabilization, the one-owner
        # stream) calls this once per finished frame, so it is the one place the
        # pipeline monitor can count frames without knowing which path runs.
        _bp.frame_tick()
        monitor = getattr(self, '_pipeline_monitor', None)
        if monitor is not None:
            # Faces painted by THIS thread since its last report: on the stabilized
            # path that is exactly the frame it just finished (the block's warm-up
            # frames are written off in `_process_block`), so fps can be read
            # beside faces/s -- fps alone falls whenever the footage gets busier.
            tls = getattr(self, '_tls', None)
            painted = getattr(tls, 'faces_painted', 0)
            faces = painted - getattr(tls, 'faces_reported', 0)
            if tls is not None:
                tls.faces_reported = painted
            monitor.frame_done(work=faces)
        if progress is None:
            return
        # Throttle psutil memory probe to 500ms to avoid Windows syscall overhead in worker loops
        _now = time.perf_counter()
        if _now - getattr(self, '_last_mem_probe_t', 0.0) >= 0.5:
            self._last_mem_probe_t = _now
            process = self._psutil_proc
            if process is None:
                process = self._psutil_proc = psutil.Process(os.getpid())
            try:
                mem_gb = process.memory_info().rss / 1024 / 1024 / 1024
                self._cached_mem_str = f"{COLOR_CYAN}{mem_gb:.2f}GB{COLOR_RESET}"
            except Exception as _degrade_error:
                _swallowed("roop/ProcessMgr.py:3719", _degrade_error, "fallback continued")
                pass
            try:
                import torch
                if torch.cuda.is_available():
                    free_b, total_b = torch.cuda.mem_get_info()
                    used_gb = (total_b - free_b) / (1024**3)
                    self._cached_vram_str = f"{COLOR_PURPLE}{used_gb:.1f}GB{COLOR_RESET}"
            except Exception:
                pass
        mem_str = getattr(self, '_cached_mem_str', f"{COLOR_CYAN}0.00GB{COLOR_RESET}")
        active_workers = getattr(self, '_active_inference_workers', None)
        thread_str = f"{COLOR_YELLOW}{active_workers or self.num_threads}{COLOR_RESET}"
        # refresh=False: this fires once per FRAME, and a refreshing set_postfix
        # re-renders the whole bar each time on top of the render update() is
        # about to do anyway. The values are picked up by the next draw.
        postfix_dict = {
            'memory_usage': mem_str,
            'execution_threads': thread_str
        }
        vram_str = getattr(self, '_cached_vram_str', None)
        if vram_str:
            postfix_dict['vram'] = vram_str
        progress.set_postfix(postfix_dict, refresh=False)
        progress.update(1)
        if self.progress_gradio is not None:
            n = progress.n
            total = self.total_frames or 1
            _now = time.perf_counter()
            _last_g = getattr(self, '_last_gradio_t', 0.0)
            # Match the terminal's fixed 500-ms cadence.  Do not force an update
            # on frame-count boundaries: a completed stabilization block would
            # otherwise reintroduce the bursty FPS display this throttling avoids.
            if (_now - _last_g >= 0.5) or (n >= total):
                self._last_gradio_t = _now
                rate = getattr(progress, 'rolling_rate', None)
                if not rate:
                    rate = progress.format_dict.get('rate', 0.0) if hasattr(progress, 'format_dict') else 0.0
                avg = getattr(progress, 'average_rate', None)
                fps_str = ((f" ({rate:.1f} FPS, avg {avg:.1f})" if avg else f" ({rate:.1f} FPS)")
                           if rate and rate > 0 else "")
                desc = f"Processing frame {n} / {total}{fps_str}"
                _publish_eta(progress)
                self.progress_gradio((n, total), desc=desc, total=total, unit='frames')


    def _publish_live(self, frame):
        # Feed the processing box's live view. This used to keep a full-frame
        # COPY per frame for the UI, which is why it was turned off; the module
        # now throttles to ~2 frames a second and downscales + encodes once, so
        # the cost no longer scales with frame rate. See roop/live_preview.py.
        #
        # `is_preview` marks the shared ProcessMgr that core.live_swap uses for
        # single-frame previews. It was set for exactly this reason and then
        # never read, so scrubbing the timeline or re-rendering the preview while
        # a batch ran overwrote the batch's live frame — the processing box would
        # show whatever frame the user was inspecting instead of the render.
        if getattr(self, 'is_preview', False):
            return
        _live_preview.publish(frame)

    def _count_stage3(self, key):
        """One Stage 3 frame event for the per-job report (stage_telemetry).

        Counted per FRAME WRITTEN, not per call: a parallel stabilization block re-runs its warm-up frames
        through `process_frame` to prime its filters and throws the results away (`_process_stab_frame`,
        pristine=None), and a device-OOM recovery reruns a frame it already counted. Both set
        `_tls.stage_count_off`; counting inside `process_frame` without it read 624 frames for a 600-frame
        trim (tests/verify_stage4_report.py R1)."""
        if getattr(self._tls, 'stage_count_off', False):
            return
        _stage_telemetry.add(_stage_telemetry.STAGE_3_MAIN_SWAP, key)

    @staticmethod
    def _faces_bound_to_sources(faces, track_source_map, allowed_source_indices):
        """Faces whose Stage 2 track is bound to one of `allowed_source_indices`."""
        n = 0
        for f in faces or ():
            tid = f.get('_track_id') if isinstance(f, dict) else None
            if tid is not None and track_source_index(
                    (track_source_map or {}).get(tid)) in allowed_source_indices:
                n += 1
        return n

    def _zero_swap_expected(self, frame_idx):
        """How many swaps the zero-swap watchdog should expect on `frame_idx`.

        Only faces the active mode is meant to swap. The selected-person modes
        stash their count in `swap_faces` (faces whose Stage 2 track is bound to
        a selected person's source). The every-face modes expect what Stage 2
        found. Anything that cannot tell a target from a bystander -- selected
        mode without track binding, the gender modes -- expects nothing, so it
        never warns rather than warning about people it was told to skip."""
        stashed = getattr(self._tls, 'zero_swap_expected', None)
        if stashed is not None:
            return int(stashed)
        temporal = getattr(self, '_temporal_faces', None)
        if temporal is None:
            return 0
        n = len(temporal.get(frame_idx) or ())
        mode = self.options.swap_mode
        if mode == "all":
            return n
        if mode == "all_input":
            # Pre-pass faces take their PERSON's slot (_cast_slots), so the faces
            # expected are those whose person has a source, not the first n.
            _slots_of = getattr(self, '_cast_slots', None)
            slots = _slots_of(list(temporal.get(frame_idx) or ())) if (n and _slots_of) else None
            if slots is not None:
                return sum(1 for s in slots if s < len(self.input_face_datas))
            return min(n, len(self.input_face_datas))
        if mode == "first":
            return min(n, 1)
        return 0

    def _process_frame_uncounted(self, frame, **kwargs):
        """`process_frame` for a RERUN of a frame the report already counted (device-OOM recovery)."""
        self._tls.stage_count_off = True
        try:
            return self.process_frame(frame, **kwargs)
        finally:
            self._tls.stage_count_off = False

    @pause_aware
    def process_frame(self, frame:Frame, frame_idx=None):
        """Process one frame inside the shared pause-safe work boundary."""
        if getattr(roop.globals, 'throttle_mode', False):
            import time as _t_time
            delay = float(getattr(roop.globals, 'throttle_delay_s', 0.05) or 0.05)
            _t_time.sleep(delay)
        # Pause admission is owned by the wrapper above; this implementation
        # runs only after the controller has granted the frame's work scope.
        if len(self.input_face_datas) < 1 and not self.options.show_face_masking:
            return frame

        # Sparse auto-range passthrough fast-path: if frame is outside active ranges,
        # skip GPU face detection, swap, enhancement, and stabilization entirely.
        active_mask = getattr(self, '_active_ranges_mask', None)
        if active_mask is not None and frame_idx is not None:
            if 0 <= frame_idx < len(active_mask):
                if not active_mask[frame_idx]:
                    self._count_stage3('passthrough_frames')
                    return frame
                # Active range entry: flush temporal buffers if previous frame was inactive
                if frame_idx > 0 and not active_mask[frame_idx - 1]:
                    try:
                        from roop.scene_detector import flush_pipeline_temporal_buffers
                        flush_pipeline_temporal_buffers(self)
                    except Exception as _flush_err:
                        _swallowed("ProcessMgr:active_range_flush", _flush_err, "flush fallback")
        # `ordered` asks "is this worker seeing frames in order", and the answer
        # is yes on BOTH ordered paths: the sequential encoder loop, and a
        # contiguous parallel block, which runs its frames in order on one thread
        # with its own cloned engine. It used to be derived as
        # `not self._parallel_stab`, which made the occlusion engine return
        # `disabled` for every frame of a parallel run -- correct only because
        # the run was pinned to one worker and so never took that path.
        #
        # The unordered case is plain round-robin dispatch, which the gate in
        # run_batch_inmem now prevents outright for these engines rather than
        # silently degrading them here.
        _ordered = (not getattr(self, '_parallel_stab', False)) or bool(
            getattr(self._tls, 'temporal_block', False))
        for _tname in ('temporal_identity', 'temporal_occlusion',
                       'temporal_expression', 'target_appearance',
                       'temporal_compositing', 'temporal_quality'):
            _engine = self._temporal_engine(_tname)
            if _engine is not None:
                _engine.set_ordered(_ordered)
        if frame_idx is not None:
            try:
                from roop import watchdog
                watchdog.enter_frame(frame_idx, stage="Stage 3 (Swap / Restoration)")
            except Exception:
                pass
        # Fast-path: avoid frame.copy() before face detection & target matching
        self._count_stage3('gpu_frames')
        self._tls.roto_faces = []
        self._tls.zero_swap_expected = None
        num_swapped, resimg = self.swap_faces(frame, None, stabilize=True, frame_idx=frame_idx)
        if frame_idx is not None and not getattr(self._tls, 'stage_count_off', False):
            # Not on a stabilizer warm-up rerun or an OOM retry: that frame was
            # (or will be) checked once already, and a second look from another
            # block would split or double its streak.
            try:
                from roop import watchdog
                watchdog.check_zero_swap(frame_idx, self._zero_swap_expected(frame_idx), num_swapped)
            except Exception:
                pass
        if num_swapped > 0:
            self._count_stage3('swapped_frames')
            temp_frame = self._apply_roto_exclusions(resimg, frame, frame_idx)
            if roop.globals.no_face_action == eNoFaceAction.SKIP_FRAME_IF_DISSIMILAR:
                if len(self.input_face_datas) > num_swapped:
                    return None
            self.num_frames_no_face = 0
            # A last-frame copy is only observable for USE_LAST_SWAPPED. Avoid
            # retaining and copying a full-resolution frame for the other
            # no-face policies; the returned composite already owns its buffer.
            if roop.globals.no_face_action == eNoFaceAction.USE_LAST_SWAPPED:
                self.last_swapped_frame = temp_frame.copy()
            else:
                self.last_swapped_frame = None
            self._publish_live(temp_frame)
            try:
                from roop import debug_snapshot
                debug_snapshot.set_latest_frame_data(
                    frame_idx=frame_idx if frame_idx is not None else 0,
                    original=frame,
                    raw_swap=resimg,
                    restored=temp_frame,
                )
                if debug_snapshot.is_snapshot_requested():
                    debug_snapshot.dump_snapshot(frame_idx=frame_idx if frame_idx is not None else 0)
            except Exception as _snap_err:
                _swallowed("ProcessMgr:debug_snapshot", _snap_err)
            return temp_frame
        if roop.globals.no_face_action == eNoFaceAction.USE_LAST_SWAPPED:
            if self.last_swapped_frame is not None and self.num_frames_no_face < self.options.max_num_reuse_frame:
                self.num_frames_no_face += 1
                ret = self.last_swapped_frame.copy()
                self._publish_live(ret)
                return ret
            self._publish_live(frame)
            return frame
        elif roop.globals.no_face_action == eNoFaceAction.USE_ORIGINAL_FRAME:
            self._publish_live(frame)
            return frame
        # Both skip policies drop the frame. SKIP_FRAME_IF_DISSIMILAR had no
        # branch of its own here, so it fell through to the retry below: picking
        # "Skip Frame if no similar face" silently behaved as "Retry rotated" on
        # every frame where NOTHING was swapped — which is precisely the case
        # the setting exists to decide, and it paid a second full detection pass
        # per frame to do the opposite of what was asked. (The partially swapped
        # case — some sources matched, some did not — is handled above, under
        # num_swapped > 0.)
        if roop.globals.no_face_action in (eNoFaceAction.SKIP_FRAME,
                                           eNoFaceAction.SKIP_FRAME_IF_DISSIMILAR):
            return None
        if self._prepass_scanned(frame_idx):
            # The temporal pre-pass already detected this frame - upright, with its
            # roll-aware ROI and rescue ladder - and found nothing it could swap.
            # Retrying rotated would run up to two more full detections plus swap
            # attempts on a frame that has been looked at. Measured with "Retry
            # rotated" on (docs/perf/stage3_plan): 221 of 240 Love frames and 217 of
            # 300 Monica frames took this retry and none recovered a swap; swapped
            # frame counts were identical with it off on Love, Monica, Weeds, angle and
            # angle_inverted. Frames past the scan still retry.
            self._retry_skipped_prepass = getattr(self, '_retry_skipped_prepass', 0) + 1
            if self._retry_skipped_prepass == 1:
                print('[Stage3] "Retry rotated" is skipped for frames the temporal pre-pass '
                      'already scanned (it would repeat that detection).', flush=True)
            self._publish_live(frame)
            return frame
        ret = self.retry_rotated(frame)
        self._publish_live(ret)
        return ret

    # ── Stage 11 helpers ──────────────────────────────────────────────────────
    @staticmethod
    def _roto_frame_ui(frame_idx):
        """The UI's 1-based absolute frame number: a render maps its 0-based clip-relative index
        through the clip's start frame, a preview (no index) uses the frame it was asked to draw."""
        if frame_idx is not None:
            return int(frame_idx) + int(getattr(roop.globals, 'roto_frame_base', 1) or 1)
        return getattr(roop.globals, 'roto_preview_frame', None)

    def _apply_roto_exclusions(self, result, plate, frame_idx):
        """Restore the plate inside the user's roto exclusion zones, once per frame."""
        polys = getattr(roop.globals, 'roto_polygons', None)
        if not polys:
            return result
        try:
            from roop import roto_polygons
            faces = list(getattr(self._tls, 'roto_faces', None) or [])
            return roto_polygons.apply_exclusions(
                result, plate, polys, self._roto_frame_ui(frame_idx), faces)
        except Exception as _degrade_error:
            _swallowed("roop/ProcessMgr.py:roto_exclusions", _degrade_error,
                       "roto exclusion skipped for this frame")
            return result

    def _identity_lock(self):
        """This worker's `TrackLock`, or None when the lock is off. Rebuilt if the settings changed."""
        if not getattr(roop.globals, 'identity_lock', False):
            return None
        from roop import identity_lock as _il
        cfg = _il.LockConfig(
            margin=float(getattr(roop.globals, 'identity_lock_margin', 0.08)),
            hold=int(getattr(roop.globals, 'identity_lock_hold', 3)))
        bank = getattr(self, '_identity_lock_bank', None)
        if bank is None or bank.cfg != cfg:
            bank = self._identity_lock_bank = _il.LockBank(cfg)
        return bank.lock()

    def retry_rotated(self, frame):
        # `swap_faces` records the faces found by the initial detector pass in
        # TLS. A rotated retry cannot improve an already-upright detection and
        # costs two more full detection/swap passes, so use the detector's own
        # roll trigger as a conservative admission test. An empty detection is
        # deliberately NOT filtered: it is the one case where rotation may be
        # the only way to recover a face, and correctness wins over saved work.
        detected = getattr(self._tls, 'retry_detected_faces', None)
        if detected:
            try:
                if not any(face_rotation_action(face, frame.shape[:2]) is not None
                           for face in detected):
                    return frame
            except Exception as _degrade_error:
                # An incomplete detector object must not suppress recovery.
                _swallowed("roop/ProcessMgr.py:3848", _degrade_error, "fallback continued")
                pass

        # rotate_* returns a read-only view; swap_faces only reads its plate and
        # writes the separate destination below.  The old input copy was
        # therefore immediately superseded by the destination copy, costing a
        # full frame per retry (6 MB at 1080p / 24 MB at 4K).
        copyframe = rotate_clockwise(frame)
        temp_frame = copyframe.copy()
        num_swapped, temp_frame = self.swap_faces(copyframe, temp_frame)
        if num_swapped > 0:
            return rotate_anticlockwise(temp_frame)

        del temp_frame, copyframe
        copyframe = rotate_anticlockwise(frame)
        temp_frame = copyframe.copy()
        num_swapped, temp_frame = self.swap_faces(copyframe, temp_frame)
        if num_swapped > 0:
            return rotate_clockwise(temp_frame)
        del copyframe
        return frame

















    # ── Stabilizer accessors: in the parallel path each worker has its own
    #    instances + frame-time via thread-local storage; otherwise the shared
    #    single-thread instances are used. ─────────────────────────────────────
    def _expression_restorer(self):
        """Lazily built and shared across worker threads.

        The models are ~537 MB and stateless per call, so one instance is right
        unless ROOP_EXPR_POOL asks for more; the restorer handles its own
        exclusion (a lock when unpooled, a slot lease when pooled).

        Construction is locked because this is now called OUTSIDE the GPU guard —
        the guard has to know whether the restorer is pooled before it can decide
        whether to serialise, so it can no longer be what protects the build.
        """
        r = getattr(self, '_expr_restorer', None)
        if r is not None:
            return r
        with _EXPR_BUILD_LOCK:
            r = getattr(self, '_expr_restorer', None)
            if r is None:
                from roop.processors.Expression_LivePortrait import Expression_LivePortrait
                from roop.utilities import get_device
                r = Expression_LivePortrait()
                r.Initialize({"devicename": get_device()})
                self._expr_restorer = r
        return r

    def _lipsync_restorer(self):
        """Lazily built and shared across worker threads, mirroring
        _expression_restorer's construction-locking rationale."""
        model_choice = str(getattr(roop.globals, 'lipsync_model', 'wav2lip') or 'wav2lip').lower()
        r = getattr(self, '_lipsync_restorer_inst', None)
        if r is not None and getattr(r, 'processorname', '') == f'lipsync_{model_choice}':
            return r
        with _LIPSYNC_BUILD_LOCK:
            r = getattr(self, '_lipsync_restorer_inst', None)
            if r is None or getattr(r, 'processorname', '') != f'lipsync_{model_choice}':
                from roop.utilities import get_device
                if model_choice == 'musetalk':
                    from roop.processors.Lipsync_MuseTalk import Lipsync_MuseTalk
                    r = Lipsync_MuseTalk()
                else:
                    from roop.processors.Lipsync_Wav2Lip import Lipsync_Wav2Lip
                    r = Lipsync_Wav2Lip()
                r.Initialize({"devicename": get_device()})
                self._lipsync_restorer_inst = r
        return r

    def _finish_lipsync_coart(self, result, plate, target_face, audio_cache, t_s, mode, region=None):
        if mode == 'redub_sync' and audio_cache is not None:
            p_en = getattr(audio_cache, 'phoneme_energy_for_time', lambda t: 0.0)(t_s)
            v_op = getattr(audio_cache, 'viseme_openness_for_time', lambda t: 0.0)(t_s)
            from roop.oral_cavity import coarticulate_jawline_frame
            result = coarticulate_jawline_frame(result, target_face, phoneme_energy=p_en,
                                               viseme_openness=v_op,
                                               strength=float(getattr(roop.globals, 'jaw_coarticulation_strength', 0.6) or 0.6))
        if getattr(roop.globals, 'oral_cavity_restore', True):
            from roop.oral_cavity import reconstruct_inner_mouth_geometry
            p_en = getattr(audio_cache, 'phoneme_energy_for_time', lambda t: 0.0)(t_s) if audio_cache else 0.0
            v_op = getattr(audio_cache, 'viseme_openness_for_time', lambda t: 0.0)(t_s) if audio_cache else 0.0
            result = reconstruct_inner_mouth_geometry(result, plate, target_face,
                                                     phoneme_energy=p_en, viseme_openness=v_op, region=region)
        return result


    def _cur_kps_stab(self):
        return getattr(self._tls, 'kps', None) if self._parallel_stab else self.kps_stabilizer


    def _restore_expression(self, crop, aligned_img, target_face, kps_crop=None):
        """Put the target's expression back on `crop` (an aligned swap / restored crop) with LivePortrait.

        `aligned_img` is the untouched target crop in the same face-template space, so it is the driving
        face: no extra detection or alignment. Two paths:

        * Stage 5B region restorer (`expression_restorer` on, roop/expression_restorer.py): eyes / brows /
          lips factors, relative anchoring, eye retarget / normalise, per-track One-Euro smoothing of the
          keypoint delta.
        * the legacy controls (`expression_restore_strength` / region / gaze follow / blink sync), exactly
          as before, when the region restorer is off.

        `kps_crop`: the target's five keypoints in `crop`'s pixels. The region restorer keeps the LivePortrait
        render only over the regions it moves (expression_restorer.composite_mask); without them it keeps the
        whole render.

        Returns `crop` unchanged when neither is active or anything fails (an expression tweak must never
        cost a frame); a fatal CUDA error is re-raised."""
        from roop import expression_restorer as _er
        _cfg = _er.config()
        _plan = None
        if _cfg.active:
            _smoother = getattr(self._tls, 'expr_smoother', None)
            if _smoother is None:
                _smoother = self._tls.expr_smoother = _er.DeltaSmoother()
                with _EXPR_SMOOTHERS_LOCK:
                    self._expr_smoothers = getattr(self, '_expr_smoothers', [])
                    self._expr_smoothers.append(_smoother)
            _tid = self._temporal_track_id(target_face)
            if _tid is None and isinstance(target_face, dict):
                _tid = target_face.get('_stage2_track')
            _plan = _er.ExpressionPlan(_cfg, _smoother, _tid, getattr(self._tls, 'frame_idx', None))
            _ex, _gz, _bk = 0.0, None, _plan.needs_eye_mlp
        else:
            _ex = float(getattr(roop.globals, 'expression_restore_strength', 0.0) or 0.0)
            # Eye-Gaze Follow Ratio (None = eyes follow _ex, the pre-split
            # behaviour) and Blink Sync. Either alone is enough to run the stage.
            _gz = getattr(roop.globals, 'expression_gaze_follow', None)
            _gz = None if _gz is None else float(_gz)
            _bk = bool(getattr(roop.globals, 'expression_blink_sync', False))
            if not (_ex > 0.0 or (_gz is not None and _gz > 0.0) or _bk):
                return crop
        try:
            # Built before the guard because the restorer decides the guard:
            # self_excluding is true when it already keeps its own TensorRT
            # contexts exclusive (a slot lease when pooled, its own lock when
            # not), which is the only thing the global lock is for. Taking it
            # anyway would serialise this stage against unrelated ones.
            restorer = self._expression_restorer()
            _region = getattr(roop.globals, 'expression_restore_region', 'all')
            with _prof('expression'):
                # Lock ONLY the session runs. The crop->tensor conversion and
                # the 512x512 float->uint8->BGR->resize on the way back are
                # pure CPU; holding the global GPU lock through them made
                # every other worker thread wait on work that never touched
                # the GPU. Same split as the swap path above, which keeps
                # prepare_crop_frame / normalize_swap_frame outside the guard.
                _prepared = restorer.prepare(crop, aligned_img, _bk)
                _landmark_kwargs = {}
                _stage2 = getattr(self._tls, 'stage2_stabilizer', None)
                _tid = self._temporal_track_id(target_face)
                if _tid is None and isinstance(target_face, dict):
                    _tid = target_face.get('_stage2_track')
                if _bk and _stage2 is not None and _tid is not None:
                    _landmark_kwargs['landmark_filter'] = lambda role, points: _stage2.crop_landmarks(
                        _tid, role, points)
                with _gpu_guard(pooled=restorer.self_excluding, owner='expression'):
                    _raw = restorer.infer(_prepared, _ex, _region,
                                          gaze=_gz, blink=_bk, plan=_plan, **_landmark_kwargs)
                _out = restorer.finish(_raw, crop)
                if _plan is not None:
                    _out = _er.composite(_out, crop, kps_crop, _cfg)
                return _out
        except Exception as e:
            if _gpu_recovery.is_fatal_cuda_error(e):
                raise
            bar_write(f"[ProcessMgr] expression restore failed: {e}")
            return crop

    @staticmethod
    def _kps_in_crop(target_face, M, crop, fake_frame):
        """The target's five keypoints in `crop`'s pixels (`M` maps the frame to fake_frame's crop; `crop` may
        be a k-times larger restorer output), or None when there are none."""
        try:
            kps = target_face.get('kps') if isinstance(target_face, dict) else getattr(target_face, 'kps', None)
            if kps is None or M is None or crop is None or fake_frame is None:
                return None
            k = cv2.transform(np.asarray(kps, np.float32).reshape(1, -1, 2), np.asarray(M, np.float32))[0]
            return k * (crop.shape[1] / float(fake_frame.shape[1]))
        except Exception as e:
            _swallowed("roop/ProcessMgr.py:_kps_in_crop", e, "expression kept on the whole crop")
            return None

    def _cur_enh_stab(self):
        return getattr(self._tls, 'enh', None) if self._parallel_stab else self.enh_stabilizer

    def _restore_ultra_recombine(self, restored, swap, target_face, M,
                                 scale_factor):
        """Restore Ultra: low band from the swap, w x high band from the
        restorer (setting `restore_ultra_frequency_blend`, weight
        `restore_ultra_detail_weight`), optionally only over eyes/brows/nose/
        lips (`restore_ultra_inner_only`). See roop.enhance_blend for the
        measurement. Never raises: a failure returns the restorer's output."""
        if not bool(getattr(roop.globals, 'restore_ultra_frequency_blend', True)):
            return restored
        try:
            from roop import enhance_blend
            from roop.restore_ultra_optimizer import get_profile, compute_adaptive_scaling
            prof = get_profile(getattr(roop.globals, 'restore_ultra_profile', 'QUALITY'))
            w = float(getattr(roop.globals, 'restore_ultra_detail_weight', prof.detail_weight))
            if getattr(roop.globals, 'restore_ultra_profile', None) and getattr(roop.globals, 'restore_ultra_detail_weight', 0.75) == 0.75:
                w = prof.detail_weight
            if bool(getattr(roop.globals, 'restore_ultra_adaptive_strength', True)):
                scaling = compute_adaptive_scaling(restored.shape[:2], target_face=target_face)
                w *= scaling.detail_weight_mult
            region = None
            if bool(getattr(roop.globals, 'restore_ultra_inner_only', False)):
                lm = getattr(target_face, 'landmark_2d_106', None)
                if lm is not None and M is not None:
                    lm = cv2.transform(np.asarray(lm, np.float32)[None], M)[0]
                    lm *= float(scale_factor)
                    region = enhance_blend.inner_feature_weight(
                        lm, restored.shape)
            with _prof('enhance_recombine'):
                return enhance_blend.frequency_blend(swap, restored, weight=w,
                                                     region=region)
        except Exception as exc:
            _swallowed("roop/ProcessMgr.py:_restore_ultra_recombine", exc,
                       "restorer output used as-is")
            return restored

    def _cur_mask_stab(self):
        return getattr(self._tls, 'mask', None) if self._parallel_stab else self.mask_stabilizer

    def _cur_matte_smooth(self):
        if self._parallel_stab:
            return getattr(self._tls, 'matte', None)
        return getattr(self, 'matte_smoother', None)

    def _cur_stab_t(self):
        return getattr(self._tls, 't', 0) if self._parallel_stab else self._stab_t

    @staticmethod
    def _temporal_track_id(face):
        try:
            if face is None:
                return None
            if isinstance(face, dict):
                tid = face.get('_track_id')
                if tid is None:
                    tid = face.get('track_id')
            else:
                tid = getattr(face, '_track_id', None)
                if tid is None:
                    tid = getattr(face, 'track_id', None)
                if tid is None and hasattr(face, 'get'):
                    tid = face.get('_track_id', face.get('track_id'))
            return int(tid) if tid is not None else None
        except Exception as _degrade_error:
            _swallowed("roop/ProcessMgr.py:3946", _degrade_error, "fallback continued")
            return None

    @staticmethod
    def _temporal_confidence(face):
        try:
            return float(getattr(face, 'det_score', 0.0) or 0.0)
        except (TypeError, ValueError):
            return 0.0

    def _apply_landmark_stab(self, face):
        """Smooth `landmark_2d_106` in step with the kps just smoothed above.

        The 5 points handed in are the ALREADY-SMOOTHED ones, deliberately:
        beta is derived from their velocity, and taking it from the raw kps
        would read the detector's own jitter as head motion and pin beta at the
        fast end -- no smoothing, exactly where it is needed most.

        Declines (returns silently, having counted it) when the tracker gave no
        track id or the frame index is unknown, and when the previous state is
        not frame_index - 1. Under round-robin dispatch that last case is the
        norm, not an error; `summary_line()` reports the split.
        """
        smoother = self._temporal_engine('landmark_smoother')
        if smoother is None or not smoother.enabled:
            return
        dense = getattr(face, 'landmark_2d_106', None)
        kps_out, dense_out, _beta = smoother.smooth(
            face.kps, dense,
            track_id=self._temporal_track_id(face),
            frame_index=getattr(self._tls, 'frame_idx', None))
        if kps_out is not None:
            face.kps = np.asarray(kps_out, dtype=np.float32)
        if dense is not None and dense_out is not None:
            # insightface's Face is a dict subclass with attribute access; the
            # dict entry is what `face['landmark_2d_106']` and several consumers
            # read, so both have to be written or they disagree.
            face.landmark_2d_106 = np.asarray(dense_out, dtype=np.float32)
            try:
                face['landmark_2d_106'] = face.landmark_2d_106
            except (TypeError, KeyError):
                pass

    def _apply_stab(self, face):
        """Replace a face's 5-point kps with the temporally smoothed version,
        and carry the same smoothing to its DENSE landmarks.

        The dense pass is not decoration. `face.kps` drives the alignment
        matrix; `face.landmark_2d_106` drives `landmark_hull`, which is the
        paste matte's outline. Smoothing only the first left the crop steady
        while its own outline jittered a pixel or two every frame -- the
        boundary crawl at the jaw and hairline. Both now move under ONE beta
        (see AdaptiveLandmarkSmoother, note (c)), so they cannot settle at
        different rates and open a sliver of untouched plate during motion.
        """
        if isinstance(face, dict) and face.get('_stage2_geometry'):
            return
        engine = getattr(self._tls, 'stage2_stabilizer', None)
        if (engine is not None and isinstance(face, dict) and face.get('bbox') is not None
                and getattr(self.options, 'stabilize_method', 'one_euro') == 'one_euro'):
            track_id = self._temporal_track_id(face)
            if track_id is None:
                track_id = engine.associate(face['bbox'])
            face['_stage2_track'] = track_id
            with _prof('stage2_geometry'):
                engine.geometry(track_id, face, getattr(self.options, 'stabilize_landmarks', True))
            return
        ks = self._cur_kps_stab()
        if ks is None:
            return
        try:
            if face is not None and getattr(face, 'kps', None) is not None:
                with _prof('stabilize'):
                    face.kps = ks.apply(face.kps, self._cur_stab_t())
                    self._apply_landmark_stab(face)
                if self._stab_history is not None:
                    track_id = self._temporal_track_id(face)
                    if track_id is None:
                        track_id = tuple(np.rint(face.kps.mean(axis=0) / 32.0).astype(int))
                    self._stab_history.record_landmarks(
                        track_id, face.kps, self._cur_stab_t())
        except Exception as _degrade_error:
            _swallowed("roop/ProcessMgr.py:4015", _degrade_error, "fallback continued")
            pass

    def _route_source(self, portfolio, target_face):
        """source_portfolio.route for this face, with the target scan's frame
        LUT when it describes the clip being rendered. The render counts frames
        from the trim start; the LUT is absolute, hence the offset."""
        from roop.source_portfolio import route
        lut = getattr(roop.globals, 'ANGLE_FRAME_LUT', None)
        if lut is not None:
            cur = getattr(roop.globals, 'target_path', None) or ''
            if not cur or os.path.normcase(os.path.abspath(cur)) != os.path.normcase(os.path.abspath(lut.media_path or '')):
                lut = None
        rel = getattr(self._tls, 'frame_idx', None)
        abs_idx = None if rel is None else int(rel) + int(getattr(self, '_angle_frame_offset', 0) or 0)
        return route(portfolio, target_face.kps, [float(v) for v in target_face.bbox],
                     frame_idx=abs_idx, lut=lut)

    def angle_route_summary(self):
        stats = getattr(self, '_angle_route_stats', None)
        return stats.snapshot() if stats is not None else {}

    def swap_faces(self, frame, temp_frame=None, stabilize=False, frame_idx=None):
        num_faces_found = 0
        # Used only by retry_rotated() as a conservative admission hint. None
        # means the detector did not provide a usable list; that case must keep
        # the recovery path available rather than being treated as upright.
        self._tls.retry_detected_faces = None

        # Stash the current frame index per-thread so the SAM2 mask engine can look
        # up its precomputed full-frame mask for this frame from inside process_mask
        # (set here because every worker thread enters swap_faces once per frame).
        self._tls.frame_idx = frame_idx
        # The denominator for 'frames with no face detected at all'. Ticked here,
        # beside the only place that bucket can be hit, so both counts always
        # describe the same population of frames.
        audit_frame_seen()
        audit_detect_frame_begin()

        # PER WORKER, not per ProcessMgr. This is the previous frame's boxes,
        # used to re-detect inside a region-of-interest when the full-frame pass
        # comes back short. Shared across workers it is the previous frame of
        # WHICHEVER worker wrote it last — a region from another part of the clip
        # entirely — so every face-free frame paid an extra detector pass over an
        # arbitrary rectangle, and the rescue could hand back a face found
        # nowhere near where this frame's face was.
        _last_bboxes = getattr(self._tls, 'last_found_bboxes', None)

        # Tick once per frame if any stabilizer is active. Parallel path uses a
        # per-thread frame index (TLS) instead of this shared counter.
        if (stabilize and self._stab_active and not self._parallel_stab
                and (self.kps_stabilizer is not None or self.enh_stabilizer is not None
                     or self.mask_stabilizer is not None)):
            self._stab_t += 1
            if (self._stab_history is not None and
                    self._stab_history.observe_frame(frame, self._stab_t)):
                # Seed this new shot from its first real frame.  A scene cut is
                # a true discontinuity, not a missing-frame gap, so carrying an
                # old face/mask/affine into it is the temporal artifact.
                for _stab in (self._cur_kps_stab(), self._cur_enh_stab(), self._cur_mask_stab(),
                              self.kps_stabilizer, self.enh_stabilizer,
                              self.mask_stabilizer, self._cur_matte_smooth(),
                              getattr(self._tls, 'expr_smoother', None)):
                    if _stab is not None and hasattr(_stab, 'reset'):
                        # flush_state (history only) where defined, so run tallies survive the cut.
                        getattr(_stab, 'flush_state', _stab.reset)()
                bar_write(f'[Stabilize] scene cut at frame {frame_idx}; rolling history reset')
                gc.collect()
        if getattr(self, '_trajectory', None) is not None and frame_idx is not None:
            assert frame_idx in self._trajectory, (
                f"Processing frame {frame_idx} is out of bounds for Stage 2 Trajectory Cache "
                f"(range={self._trajectory.frame_range}, total={self._trajectory.meta.get('total_frames')})"
            )
            _ = self._trajectory.get_frame(frame_idx)
        cuts = getattr(self, '_shot_boundaries', None)
        cut = bool(cuts and frame_idx is not None and frame_idx in cuts)
        if stabilize and self._stab_active and frame_idx is not None:
            from roop.temporal_stabilizer import TemporalStabilizer, enabled
            if enabled():
                engine = getattr(self._tls, 'stage2_stabilizer', None)
                if engine is None or frame_idx == 0:
                    engine = self._tls.stage2_stabilizer = TemporalStabilizer(
                        getattr(self, '_video_fps', 30),
                        getattr(self.options, 'stabilize_min_cutoff', 0.05),
                        getattr(self.options, 'stabilize_beta', 0.02))
                cut = engine.begin_frame(frame, frame_idx, cut)
                mask = self._cur_mask_stab()
                if getattr(mask, 'confidence_flow', False):
                    mask.expire(self._cur_stab_t())
                hf = self._temporal_engine('hf_stabilizer')
                if hf is not None and hf.enabled:
                    hf.expire(frame_idx)
        if cut:
            from roop.scene_detector import flush_pipeline_temporal_buffers
            flush_pipeline_temporal_buffers(self)
            for _stab in (self._cur_kps_stab(), self._cur_enh_stab(), self._cur_mask_stab(),
                          self.kps_stabilizer, self.enh_stabilizer, self.mask_stabilizer,
                          self._cur_matte_smooth(), self._temporal_engine('hf_stabilizer'),
                          getattr(self._tls, 'expr_smoother', None)):
                if _stab is not None and hasattr(_stab, 'reset'):
                    # A cut drops the carried state; an engine whose tallies are shared with its
                    # per-block clones (HF stabiliser, landmark smoother) keeps them, or the
                    # end-of-render summary counts only the faces after the last cut (Stage 5).
                    getattr(_stab, 'flush_state', _stab.reset)()
        do_kps_stab = stabilize and self._stab_active and self._cur_kps_stab() is not None
        # 2-pass parallel stabilization: replace kps with the value precomputed
        # for this frame in pass 1 instead of running the (stateful) stabilizer.
        precomp = stabilize and self._precomputed_mode and frame_idx is not None

        # Temporal detection: consume the pre-pass faces for this frame instead
        # of re-detecting (already gap-filled + smoothed; keeps workers parallel
        # and detection out of the hot loop). None → normal per-frame detection.
        _tfaces = None
        if self._temporal_mode and frame_idx is not None and self._temporal_faces is not None:
            # Only trust the cache for frames the pre-pass actually scanned. Inside
            # that range a missing entry legitimately means "nobody was there";
            # past it the frame was never looked at, so detect it normally instead
            # of silently leaving it un-swapped (see the coverage guard in
            # _precompute_temporal).
            if frame_idx < self._temporal_covered:
                _tfaces = self._temporal_faces.get(frame_idx)
                if not _tfaces:
                    self._tls.retry_detected_faces = None
                    self._tls.last_found_bboxes = None
                    _audit_hit('frames with no face detected at all')
                    return num_faces_found, frame
                # Adjacent stabilization blocks replay the same cached frame
                # for warm-up. Alignment, rotated detection and the mask
                # path replace Face fields, so each pass needs its own view.
                _tfaces = [_copy_face_fields(face) for face in _tfaces]

        if self.options.swap_mode == "first":
            if not (0 <= self.options.selected_index < len(self.input_face_datas)):
                _audit_hit('refused: no valid selected source')
                return num_faces_found, frame
            if _tfaces:
                face = min(_tfaces, key=lambda f: f.bbox[0])
            else:
                with _prof('detect'), _gpu_guard(pooled=analysis_pooled(), owner='analysis'):  # detect: lock-free when pooled
                    face = get_first_face(frame)
                    if face is None and _last_bboxes is not None:
                        face = _detect_face_in_roi(frame, _last_bboxes[0])
            self._tls.retry_detected_faces = [face] if face is not None else None
            if face is None:
                return num_faces_found, frame
            self._tls.last_found_bboxes = np.array([face.bbox])   # cache for next frame
            if temp_frame is None:
                temp_frame = frame.copy()
            if precomp:
                face.kps = self._lookup_precomputed_kps(frame_idx, face)
            elif do_kps_stab:
                self._apply_stab(face)
            num_faces_found += 1
            temp_frame = self.process_face(self.options.selected_index, face, temp_frame, plate=frame)
            del face

        else:
            # Faces are matched to sources here and composited together at the
            # end (see _composite_faces), rather than pasted as each match is
            # decided. Matching order is load-bearing — the claim ordering below
            # exists so the best claim reaches a source first — but PAINT order
            # must not be, because the last face pasted wins wherever two of them
            # overlap, and match order changes frame to frame.
            pending = []
            if _tfaces:
                faces = list(_tfaces)
            else:
                with _prof('detect'), _gpu_guard(pooled=analysis_pooled(), owner='analysis'):  # detect: lock-free when pooled
                    faces = get_all_faces(frame)
                    if not faces and _last_bboxes is not None:
                        recovered = []
                        for bbox in _last_bboxes:
                            f = _detect_face_in_roi(frame, bbox)
                            if f is not None:
                                recovered.append(f)
                        if recovered:
                            faces = recovered
                    elif (_PARTIAL_MISS_RESCUE and faces and _last_bboxes is not None
                          and len(faces) < len(_last_bboxes)):
                        # Full-frame pass found SOME faces but fewer than last frame
                        # had — one person is small/lateral/partly occluded (by
                        # another tracked face or a moving object), exactly the
                        # case a global "if not faces" gate can never see because
                        # something WAS found. ROI-redetect only the unmatched
                        # last-known box(es) instead of re-detecting everything —
                        # same cost as the single-face rescue above, paid only on
                        # frames that are already a miss.
                        for bbox in _last_bboxes:
                            if max((self._bbox_iou(bbox, f.bbox) for f in faces), default=0.0) >= 0.2:
                                continue
                            f = _detect_face_in_roi(frame, bbox)
                            if f is None:
                                continue
                            # Guard against the redetect re-finding a face already
                            # in `faces` under a slightly different box.
                            if max((self._bbox_iou(f.bbox, other.bbox) for other in faces), default=0.0) >= 0.2:
                                continue
                            faces.append(f)
                            _audit_hit('recovered via ROI redetect (partial miss)')
            self._tls.retry_detected_faces = list(faces) if faces else None
            _tracker, _may_coast = self._dispatch_tracker()
            if (not _tfaces) and _tracker is not None:
                # Detector order commonly follows x-coordinate.  Once two faces
                # cross, that order swaps and ``all_input`` would otherwise paste
                # each source onto the other person.  Hungarian association keeps
                # IDs attached to ArcFace identity and Kalman geometry instead.
                #
                # PERSISTENCE THROUGH OCCLUSION. This block now runs BEFORE the
                # "no face at all" return below rather than after it, and that
                # move is the fix: that return is where the swap blinks off when
                # a hand crosses the face, and one frame of detector silence is
                # weaker evidence than a track that was confidently detected a
                # frame ago. `update` is still fed ONLY the real detections --
                # feeding a coasted face back in would let a prediction re-seed
                # itself and drift indefinitely -- and `coast` then emits nothing
                # unless the track is established, its prediction is still on
                # screen, and it does not land on another face. See roop/tracker.py.
                faces = _tracker.update(faces, frame_idx)
                # `_may_coast` is False under round-robin dispatch: association
                # over that thread's subsample is still coherent, but inventing
                # a face from a prediction across the stride is not.
                _coasted = _tracker.coast(
                    frame_idx, frame_shape=getattr(frame, 'shape', None),
                    occupied=faces) if _may_coast else []
                if _coasted:
                    faces = list(faces) + list(_coasted)
                    _audit_hit('recovered on Kalman prediction (occluded)',
                               len(_coasted))
                faces.sort(key=lambda detected: int(
                    detected.get('_track_id', 2 ** 31 - 1)
                    if isinstance(detected, dict) else 2 ** 31 - 1))
            if not faces:
                # Counted, because a frame where the detector found NOTHING is
                # the other half of the flicker and is invisible from the
                # per-face buckets below — nothing reaches them to be refused.
                # An object crossing a turned face is exactly the case that can
                # take the detection out for a few frames at a time.
                _audit_hit('frames with no face detected at all')
                audit_detect_miss(getattr(roop.globals, 'face_detector_threshold', 0.5))
                return num_faces_found, frame
            self._tls.last_found_bboxes = np.array([f.bbox for f in faces])   # cache for next frame
            self._tls.frame_faces = list(faces)

            if os.environ.get('ROOP_DEBUG_FACELIST') == '1' and frame_idx is not None:
                # One tuple per face: box, track id, and the three flags that
                # decide its fate before identity is even read -- interpolated,
                # coasted, and how much of its recognition crop is somebody
                # else's (None = never stamped, which is itself a finding).
                bar_write(f"[FaceList] f={frame_idx} n={len(faces)} " +
                          str([(round(float(f.bbox[0]),0), round(float(f.bbox[1]),0),
                                round(float(f.bbox[2]),0), round(float(f.bbox[3]),0),
                                f.get('_track_id'),
                                bool(f.get('_interpolated')), bool(f.get('_coasted')),
                                (None if f.get('_emb_contam') is None
                                 else round(float(f.get('_emb_contam')), 3)),
                                [[int(v) for v in p] for p in np.asarray(f.kps).tolist()]
                                if getattr(f, 'kps', None) is not None else None)
                               for f in faces]))
            if self.options.swap_mode == "all":
                # Audited like every other mode. Nothing is ever refused here, so
                # the refusal half of the report is vacuous — but the gap-fill
                # half is not, and it is the half that says whether the swap is
                # registered from landmarks nobody detected. That question does
                # not care which mode selected the face.
                _audit_hit('faces seen', len(faces))
                if 0 <= self.options.selected_index < len(self.input_face_datas):
                    for face in faces:
                        num_faces_found += 1
                        pending.append((self.options.selected_index, face))
                        _audit_hit('swapped (every face)')
                        _audit_swapped_gapfill(face)
                else:
                    _audit_hit('refused: no valid selected source', len(faces))

            elif self.options.swap_mode == "all_input" and _tfaces and self._cast_slots(faces) is not None:
                # Pre-pass faces: the source follows the PERSON (see _cast_slots).
                _audit_hit('faces seen', len(faces))
                for face, slot in zip(faces, self._cast_slots(faces)):
                    num_faces_found += 1
                    if slot < len(self.input_face_datas):
                        pending.append((slot, face))
                        _audit_hit('swapped (nth person -> nth source)')
                        _audit_swapped_gapfill(face)
                    else:
                        _audit_hit('refused: no source faceset for that person')
            elif self.options.swap_mode == "all_input":
                _audit_hit('faces seen', len(faces))
                for i, face in enumerate(faces):
                    num_faces_found += 1
                    if i < len(self.input_face_datas):
                        pending.append((i, face))
                        _audit_hit('swapped (nth face -> nth source)')
                        _audit_swapped_gapfill(face)
                    else:
                        # The loop STOPS here, so every remaining face is refused
                        # too — counted, or `faces seen` would not add up.
                        _audit_hit('refused: no source faceset for that person',
                                   len(faces) - i)
                        break

            elif self.options.swap_mode in ("selected", "selected_multi") and getattr(self, '_track_mode', False) and frame_idx is not None:
                # Identity-lock: use the source assigned to this person's TRACK in
                # the pre-pass (matched by combination of spatial distance and embedding cosine similarity),
                # so the source can't flip frame-to-frame as it can with per-frame embedding matching.
                # Falls through to per-frame matching if untracked.
                #
                # A globally-sorted two-phase rework of this block (score every
                # face's candidate independently, claim in cost order rather
                # than face-processing order) was tried and measured WORSE on
                # d9 (interacting faces) in three variants, even after finding
                # and fixing a real bug along the way (dropped entry-level
                # exclusivity): 9.0% -> 15.8% not-swapped, because phase 1's
                # coarser spatial+cosine cost function started winning MORE
                # contested slots outright (fewer collisions to lose), at the
                # expense of phase 2's more careful multi-angle identity check,
                # which the sequential version routed more faces through.
                # "Resolve contention globally" was the right instinct but the
                # two phases' costs are not on a comparable scale, so a global
                # sort systematically over-trusts phase 1. Reverted; see
                # memory `interacting-faces-recall-fixes-rejected` /
                # RECODE_STATUS.md for the full measurement history before
                # attempting this again — it would need phase 1's cost function
                # to be as identity-discriminating as phase 2's, not just a
                # different claim order.
                #
                # Seventh attempt (2026-08-17): rather than reordering claims,
                # made the `best_j` loop's COST identity-aware exactly where the
                # standing note above says it needs to be — ONLY when a face is
                # genuinely contested (>=2 entries pass the appearance gate),
                # prefer the candidate whose bound source fits better in
                # _dist_to_source() over the one that is merely closer in
                # position, leaving the claim ORDER and the uncontested case
                # (<=1 candidate) completely untouched. See ROOP_TRACK_ENTRY_IDENTITY
                # near the top of this file. Measured bit-identical to baseline
                # on a new, much harder stress clip (d6.mp4, 8431 faces, 72.6%
                # sharing a crop with a neighbour, 50.1% not-swapped) — every
                # SWAP AUDIT bucket unchanged. Root cause: that clip's dominant
                # failure (42.7% "track matched but has no source") is a
                # track-to-source BINDING refusal in _assign_track_sources
                # (procmgr_tracking.py), upstream of this loop entirely — most
                # faces there hit the `exact` track-id fast path (bypassing
                # `best_j`), and the few that do reach `best_j` never happened to
                # have >=2 gate-passing candidates on this content. Kept on by
                # default anyway (harmless, real fix for the case it targets,
                # 939/939 tests pass, verified true no-op when
                # ROOP_TRACK_ENTRY_IDENTITY=0) — it just doesn't move the needle
                # on THIS clip's specific bottleneck. Do not re-measure this on
                # d6 expecting a different result without a further change; the
                # next lead is the assign_max gate in _assign_track_sources, not
                # another variant of this loop.
                entries = self._track_assignments.get(frame_idx)
                if not entries:
                    # Fallback lookup to nearest tracked frame within a 5-frame window
                    for offset in range(1, 6):
                        entries = self._track_assignments.get(frame_idx - offset)
                        if entries:
                            break
                        entries = self._track_assignments.get(frame_idx + offset)
                        if entries:
                            break
                entries = entries or []
                claimed = set()
                claimed_track_ids = set()
                claimed_sources_in_frame = set()
                track_source_map = getattr(self, '_track_source_map', None) or {}

                groups = self.target_face_groups
                uniq = sorted(set(groups)) if groups else []
                rank = {g: r for r, g in enumerate(uniq)}
                threshold = self.options.face_distance_threshold
                # When AdaFace drives identity, distances are on ITS scale —
                # comparing them against max_face_distance would be meaningless.
                id_threshold = _ada.active_threshold(threshold)

                # person group id -> its captured target-face (angle) indices.
                # Hoisted out of the per-face fallback below because the source
                # veto (next block) needs it for every face, not just the ones
                # that fall through.
                persons = {}
                for i, g in enumerate(groups[:len(self.target_face_datas)]):
                    persons.setdefault(g, []).append(i)
                persons = {
                    g: tis for g, tis in persons.items()
                    if g in self.selected_target_groups
                }
                single_person = len(persons) <= 1
                allowed_source_indices = set()
                for g in persons:
                    src_idx = self._resolve_target_person_source(g, rank[g])
                    if src_idx is not None and 0 <= src_idx < len(self.input_face_datas):
                        # NOT `faces`: that name is this frame's detected
                        # faces, iterated below. 4bd577d reused it here, so
                        # every selected-mode render matched the SOURCE photo's
                        # face against the target and swapped nothing.
                        src_faces = getattr(self.input_face_datas[src_idx], 'faces', None)
                        if src_faces is None or len(src_faces) > 0:
                            allowed_source_indices.add(src_idx)

                # source index -> the captured angles of the person that source
                # belongs to, so a track's source can be checked against the face
                # actually in front of us.
                rank_to_tis = {}
                for g, tis in persons.items():
                    r = self._resolve_target_person_source(g, rank[g])
                    if r is not None and r in allowed_source_indices:
                        rank_to_tis.setdefault(r, []).extend(tis)

                # What the zero-swap watchdog should expect on this frame: only the
                # faces Stage 2 bound to a SELECTED person's source. Every other
                # face is a bystander this mode is meant to leave alone; counting
                # them made 96% of one render's 493 warnings (3958 of 4104 frames
                # held only unselected people). See _zero_swap_expected.
                self._tls.zero_swap_expected = self._faces_bound_to_sources(
                    faces, track_source_map, allowed_source_indices)

                # The claim order, the track-source check and the selection loop
                # below each score the same (captured angle, face) pairs, ~365
                # cosine distances a frame between them. Score each pair once per
                # call. Keyed on the objects themselves (not their values): a face
                # whose embedding is replaced, or a different frame, is a new key,
                # so the memo can only return what the call would have computed.
                _id_memo = {}

                def _id_dist(ti, face):
                    emb = face.get('embedding') if isinstance(face, dict) else getattr(face, 'embedding', None)
                    key = (ti, id(face), id(emb), id(frame))
                    try:
                        return _id_memo[key]
                    except KeyError:
                        d = _ada.identity_distance(self.target_face_datas[ti], face, frame)
                        _id_memo[key] = d
                        return d

                def _dist_to_source(face, src):
                    """Cosine distance from *face* to the closest captured angle of
                    the person that source index *src* belongs to (None if unknown)."""
                    if src not in allowed_source_indices:
                        return None
                    tis = rank_to_tis.get(src)
                    if not tis:
                        return None
                    ds = [_id_dist(ti, face) for ti in tis]
                    ds = [d for d in ds if d is not None]
                    return min(ds) if ds else None

                def _dist_to_any_person(face):
                    """Closest captured angle of ANY selected person (inf if none)."""
                    ds = []
                    for g, tis in persons.items():
                        source = self._resolve_target_person_source(g, rank[g])
                        if source not in allowed_source_indices:
                            continue
                        for ti in tis:
                            d = _id_dist(ti, face)
                            if d is not None:
                                ds.append(d)
                    return min(ds) if ds else float('inf')

                # ── Claim order ──────────────────────────────────────────────
                # A source can be applied at most ONCE per frame (below), so
                # whichever face reaches it first wins and every other face in
                # the frame is refused. The faces arrive in x order, which has
                # nothing to do with who they are: a false detection on the
                # background could take the source and leave the real face
                # unswapped for that frame. Nothing downstream could recover
                # from it — the real face hits `src in claimed_sources_in_frame`
                # and is skipped.
                #
                # So let the best claim first. Real detections outrank
                # gap-filled ones (an interpolated face carries the TRACK MEAN
                # as its embedding, so it would otherwise always score better
                # than the real face it is competing with), faces with confirmed
                # locked tracks outrank untracked candidates to prevent source theft,
                # then closest first. Ordering only — no face is added or dropped here.
                def _claim_priority(f):
                    is_interp = bool(f.get('_interpolated')) if isinstance(f, dict) else False
                    tid = f.get('_track_id') if isinstance(f, dict) else None
                    mapped_src = (
                        track_source_index(track_source_map.get(tid))
                        if tid is not None else None
                    )
                    has_locked_track = (
                        tid is not None
                        and mapped_src in allowed_source_indices
                    )
                    known_unbound_track = (
                        tid is not None
                        and tid in track_source_map
                        and mapped_src is None
                    )
                    if known_unbound_track:
                        tier = 4 if is_interp else 3
                    else:
                        tier = (2 if is_interp else 0) + (0 if has_locked_track else 1)
                    return (tier, _dist_to_any_person(f))

                if len(faces) > 1:
                    faces = sorted(faces, key=_claim_priority)

                for detected_index, face in enumerate(faces):
                    audit_face_begin(frame_idx, face)
                    _audit_hit('faces seen')
                    # Same isinstance guard the claim-ordering sort above uses —
                    # a Face is a dict subclass, but the sort does not assume it.
                    if isinstance(face, dict) and face.get('_interpolated'):
                        _audit_hit('  of those, gap-filled')
                    # Most of this face's recognition crop is the face next to
                    # it, so every distance computed from its embedding below
                    # is measuring the pair rather than the person. Position is
                    # still sound, and the track it belongs to was built from
                    # position too, so the entry match is allowed to stand and
                    # only the identity TESTS are stood down. See
                    # roop/face_contact.py for the measurements.
                    dirty = face_contact.unreliable(face)
                    if dirty:
                        _audit_hit('  of those, crop shared with the face beside it')
                    # Detected THROUGH an occlusion and folded back into the track
                    # it interrupts by the pre-pass (procmgr_tracking.
                    # _absorb_occlusion_fragments): its geometry was checked on the
                    # track's path at both ends, but its embedding is the hand, so
                    # -- like a shared crop -- the identity vetoes stand down.
                    carried = bool(isinstance(face, dict) and face.get('_occlusion_carry'))
                    if carried:
                        _audit_hit(AUDIT_OCC_CARRY)

                    if _DEBUG_MATCH:
                        for g, tis in persons.items():
                            best_angle, d = _ada.best_identity_match(
                                [self.target_face_datas[ti] for ti in tis], face, frame)
                            actual_angle = (tis[best_angle]
                                            if best_angle is not None else None)
                            eligible = (not dirty and d is not None and d <= id_threshold)
                            bar_write(_ada.identity_diagnostic(
                                rank[g], detected_index, actual_angle, d,
                                id_threshold, eligible))

                    # ── Exact track match ────────────────────────────────────
                    # A face handed out by temporal detection (see
                    # _build_temporal_faces) is stamped with the id of the
                    # track the whole-clip tracker already bound it to —
                    # velocity-predicted-bbox IoU + Re-ID over every frame it
                    # has ever appeared in, not just this one. Trust that
                    # directly instead of re-deriving the same association
                    # from scratch via nearest-centroid on this frame's static
                    # positions alone, which is what let two people
                    # standing/leaning close together have their entries
                    # crossed — the "whoever's blob happens to sit nearest
                    # wins" ambiguity is exactly what a real tracker with
                    # motion prediction and multi-frame continuity does not
                    # have to guess at. See interacting-faces-recall-fixes-
                    # rejected / RECODE_STATUS.md for the four detection-side
                    # attempts this supersedes, not adds to.
                    tid = face.get('_track_id') if isinstance(face, dict) else None
                    exact = (track_source_index(track_source_map.get(tid))
                             if tid is not None else None)
                    known_unbound = (tid is not None
                                     and tid in track_source_map
                                     and exact is None)
                    if exact not in allowed_source_indices:
                        exact = None
                    if exact is not None and tid in claimed_track_ids:
                        exact = None        # defensive: shouldn't happen (one face per track per frame)

                    best_j, best_cost = -1, float('inf')
                    gate_passed = []
                    # A track the whole-clip pre-pass already evaluated and left
                    # unbound (`NO SOURCE`) must not spatially hijack another
                    # person's entry (especially when contact contamination
                    # waives the appearance gate below). It falls through cleanly
                    # to the per-frame threshold matcher (which skips dirty crops).
                    if exact is None and not known_unbound and entries:
                        bb = face.bbox
                        c = np.array([(bb[0] + bb[2]) * 0.5, (bb[1] + bb[3]) * 0.5], np.float32)
                        for j, entry in enumerate(entries):
                            if j in claimed:
                                continue
                            cent, src_index = entry[0], entry[1]
                            if src_index not in allowed_source_indices:
                                continue
                            d_spatial = float(np.hypot(cent[0] - c[0], cent[1] - c[1]))
                            if len(entry) > 2 and entry[2] is not None:
                                d_cosine = float(compute_cosine_distance(entry[2], face.embedding))
                            else:
                                d_cosine = 0.0

                            # Appearance GATE, matching the one the tracking scan
                            # already applies when it builds these tracks. Without
                            # it the multiplicative cost below can always be won by
                            # a small spatial distance no matter how wrong the face
                            # looks, which is how a track hands its source to
                            # whoever is standing closest. Refusing the association
                            # outright is the standard tracking-by-detection rule.
                            if _TRACK_EMB_MAX > 0 and d_cosine > _TRACK_EMB_MAX and not dirty:
                                continue

                            # Combine spatial distance penalized by cosine
                            # similarity distance — except when the cosine is
                            # the contaminated one, where penalising by it
                            # would let whichever track happens to sit nearest
                            # the JOIN outbid the person's own.
                            if dirty:
                                d_cosine = 0.0
                            cost = d_spatial * (1.0 + 2.5 * d_cosine)
                            gate_passed.append(j)
                            if cost < best_cost:
                                best_cost, best_j = cost, j

                        # ── Contested tiebreak (ROOP_TRACK_ENTRY_IDENTITY) ────
                        # More than one track's predicted position passed the
                        # appearance gate for this face — two people are close
                        # enough that POSITION, the dominant term in `cost`
                        # above, is exactly the least reliable signal available;
                        # that is the definition of "contested". Prefer the
                        # candidate whose bound source is the better identity
                        # match instead, using the same _dist_to_source()
                        # evidence the veto below already trusts, falling back
                        # to the spatial pick if identity distance can't be
                        # computed for any candidate. An uncontested face (<=1
                        # gate-passing candidate) is completely untouched —
                        # same pick as before this change. Not applied on a
                        # dirty/shared crop: its embedding measures the pair,
                        # not the person, so identity distance means nothing
                        # there either (matches the `dirty` handling above and
                        # the veto's own `elif dirty: pass`).
                        if _TRACK_ENTRY_IDENTITY and not dirty and len(gate_passed) >= 2:
                            id_best_j, id_best_d = -1, float('inf')
                            for j in gate_passed:
                                d_id = _dist_to_source(face, entries[j][1])
                                if d_id is not None and d_id < id_best_d:
                                    id_best_d, id_best_j = d_id, j
                            if id_best_j >= 0:
                                best_j = id_best_j

                    src_index = None
                    veto = None
                    vetoed_track_src = None
                    # The GATE the veto used, when it was a distance veto. The
                    # per-frame fallback below re-tests the same distance against
                    # the match threshold, and the two are not independent: see
                    # where this is read for why that combination can be
                    # incapable of ever rescuing the face.
                    vetoed_gate = None
                    if exact is not None or best_j >= 0:
                        # `exact` is the bare source index (track_source_index
                        # unpacked the (source, embedding) binding above, since
                        # 7bb30bb). `exact[0]` on that int raised TypeError for
                        # EVERY tracked face, the frame worker caught it and
                        # wrote the original frame: with "Lock face identities"
                        # on, nothing swapped and the audit showed 638 faces
                        # seen with no refusal bucket at all.
                        cand = exact if exact is not None else entries[best_j][1]
                        if cand is not None and cand < len(self.input_face_datas):
                            src_index = cand
                        # ── Source veto ──────────────────────────────────────
                        # The entry above is chosen by POSITION (cost is spatial,
                        # only nudged by cosine), so on its own it will happily
                        # hand person A's faceset to person B when they cross, or
                        # swap an unselected bystander who happens to stand where
                        # a track was. Identity locking is meant to stabilise WHICH
                        # source a person gets, never to override WHO the person is.
                        # So the track's source is accepted only if this face really
                        # is that person:
                        #   - reject if another selected person explains the face
                        #     distinctly better (relative test — catches crossings
                        #     and look-alikes without needing an absolute cutoff);
                        #   - reject if the face matches the assigned person no
                        #     better than VETO (absolute test — catches bystanders
                        #     and hard ID switches);
                        #   - reject if that source was already used in this frame
                        #     (one source per face, one face per source).
                        # A rejected face falls through to per-frame matching below,
                        # which is threshold-gated and strictly 1:1 — so it either
                        # gets its OWN person's source or stays unswapped.
                        # The gate is deliberately looser than the match threshold:
                        # it is a veto on clear mismatches, not a re-selection, so a
                        # blurred/turned frame of the right person still swaps
                        # (that anti-flicker property is the point of tracking).
                        if src_index is not None and _TRACK_VETO_DIST > 0:
                            d_own = _dist_to_source(face, src_index)
                            d_other = None
                            if not single_person:
                                others = [d for r2 in rank_to_tis if r2 != src_index
                                          for d in [_dist_to_source(face, r2)] if d is not None]
                                d_other = min(others) if others else None
                            # The ABSOLUTE test is only meaningful when there is
                            # someone else's faceset to protect. With a single
                            # selected person it can only ever take swaps away:
                            # d_own is computed from the CURRENT frame's embedding,
                            # and a profile / motion-blurred / steeply pitched frame
                            # of the right person routinely exceeds 0.85 in scipy
                            # cosine distance (0..2). Vetoing there drops the face
                            # to per-frame matching at the TIGHTER match threshold,
                            # which also fails — so the swap blinks off for exactly
                            # the hard frames tracking exists to carry, and blinks
                            # back on when the head comes round. That on/off is the
                            # shaking. There is no bystander risk to trade against
                            # when only one person is selected, so skip it.
                            multi_person = len(rank_to_tis) > 1
                            # veto = the human-readable reason (carries measured
                            # distances, for the debug log); veto_kind = the audit
                            # bucket, named explicitly so the breakdown can never
                            # drift from the message wording. Always set together.
                            veto_kind = None
                            if src_index in claimed_sources_in_frame:
                                veto = 'source already used this frame'
                                veto_kind = VETO_SOURCE_REUSED
                            elif dirty or carried:
                                # Every remaining test below is a comparison of
                                # THIS frame's embedding against the captured
                                # people, and on a shared crop it reliably says
                                # the person is whoever they are leaning into.
                                # Left in, it vetoes both faces of a couple on
                                # the frames they touch and un-vetoes them when
                                # they part — which is the reported flicker.
                                pass
                            elif tid is not None and tid in (getattr(self, '_pinned_tracks', None) or {}):
                                # The user pinned THIS track to THIS source (Stage 11). Their word is
                                # the ground truth the relative and absolute tests below are trying to
                                # estimate, so neither may overrule it. "Source already used this frame"
                                # above still applies: a pin cannot put one source on two faces.
                                pass
                            elif (multi_person and d_own is not None
                                    and d_own > _ada.scale(_TRACK_VETO_DIST, threshold)
                                    and not (d_other is not None and d_own < d_other)):
                                # `and not ...`: the absolute test is here to
                                # catch a bystander or a tracker identity
                                # switch, and both of those look like a face
                                # that is far from its assigned person AND no
                                # better explained by them than by anyone else.
                                # A face that is still NEAREST its own person is
                                # neither; the large number is its pose, not its
                                # identity — a profile sits 0.7-1.0 from a
                                # frontal capture — and the track it came from
                                # was bound on the track MEAN, which is cleaner
                                # evidence than this one frame. Re-litigating a
                                # durable binding on the noisiest measurement
                                # available is the pattern _TRACK_VETO_SINGLE
                                # was turned off for. The relative test below
                                # still fires when somebody else fits better.
                                veto = f'face is {d_own:.2f} from its assigned person (> {_TRACK_VETO_DIST})'
                                veto_kind = VETO_FAR_FROM_OWN
                                vetoed_gate = _ada.scale(_TRACK_VETO_DIST, threshold)
                            elif (not multi_person and _TRACK_VETO_SINGLE > 0
                                    and d_own is not None
                                    and d_own > _ada.scale(_TRACK_VETO_SINGLE, threshold)):
                                # Opt-in catch for a tracker identity switch when
                                # only one person is selected — see the constant.
                                veto = (f'face is {d_own:.2f} from the selected person '
                                        f'(> {_TRACK_VETO_SINGLE}, single-person veto)')
                                veto_kind = VETO_SINGLE_ABS
                                vetoed_gate = _ada.scale(_TRACK_VETO_SINGLE, threshold)
                            elif (d_own is not None and d_other is not None
                                    and d_other + _ada.scale(_TRACK_VETO_MARGIN, threshold) < d_own):
                                veto = f'another person fits better ({d_other:.2f} vs {d_own:.2f})'
                                veto_kind = VETO_OTHER_FITS
                            # Stage 11 identity lock (roop/identity_lock.py): the vetoes above are
                            # memoryless, one noisy embedding per frame, so a three-frame crossing
                            # where the crop is half the neighbour strips the swap off a person who
                            # never changed. The lock feeds EVERY frame of the track through a small
                            # state machine (a clean frame is evidence too) and turns a short, weak
                            # challenge into a hold. Off by default; preview has no frame order.
                            _lock = (self._identity_lock()
                                     if (tid is not None and frame_idx is not None) else None)
                            if _lock is not None:
                                _is_identity_veto = veto_kind in (VETO_OTHER_FITS, VETO_FAR_FROM_OWN,
                                                                  VETO_SINGLE_ABS)
                                _excess = 0.0
                                if _is_identity_veto and d_own is not None:
                                    if veto_kind == VETO_OTHER_FITS and d_other is not None:
                                        _excess = (d_own - d_other) - _ada.scale(_TRACK_VETO_MARGIN, threshold)
                                    elif veto_kind == VETO_FAR_FROM_OWN:
                                        _excess = d_own - _ada.scale(_TRACK_VETO_DIST, threshold)
                                    elif veto_kind == VETO_SINGLE_ABS:
                                        _excess = d_own - _ada.scale(_TRACK_VETO_SINGLE, threshold)
                                _verdict = _lock.update(tid, frame_idx, face.bbox, _is_identity_veto,
                                                        max(0.0, _excess))
                                if _is_identity_veto and _verdict.hold:
                                    _audit_hit('identity lock held a veto')
                                    veto = None
                                    veto_kind = None
                            if veto:
                                # Remember which person the track pointed to
                                # BEFORE clearing src_index, so the per-frame
                                # fallback below can be confined to them — see
                                # vetoed_track_src for why.
                                if veto_kind != VETO_OTHER_FITS:
                                    vetoed_track_src = src_index
                                src_index = None
                                _audit_hit(veto_kind)
                        # Claim the entry/track even when its source is unresolved,
                        # so a second face this frame can't re-match the same
                        # track — but NOT when we vetoed on identity, because then
                        # this entry most likely belongs to one of the other faces.
                        if veto is None:
                            if exact is not None:
                                claimed_track_ids.add(tid)
                            else:
                                claimed.add(best_j)

                    if _DEBUG_MATCH:
                        bar_write(f"[TRACKMATCH] f={frame_idx} faces={len(faces)} "
                                  f"entry_srcs={[e[1] for e in entries]} best_j={best_j} "
                                  f"tid={tid} exact={exact} "
                                  f"src={src_index} claimed={sorted(claimed)}"
                                  + (f" VETO: {veto}" if veto else ""))

                    # Identity-confidence gate on a TRACKED face. This face sits on
                    # a track the whole-clip pre-pass bound to this person, so the
                    # gate is judged on the track's identity as well as on this
                    # frame's: the frame passes if EITHER clears the bar.
                    #
                    # It used to read this frame's embedding alone, and that is
                    # the on/off flicker on a moving or occluded face (2026-12-12).
                    # Measured on s1.mp4 (one person, a hand sweeping across a
                    # moving face, live config at threshold 0.7 = distance 0.30):
                    # the steady stretches sit at 0.20-0.29 from the captured face,
                    # every frame of blur, hand or zoom rises to 0.31-0.84, and ALL
                    # 27 frames over 0.30 were left unswapped while every frame
                    # under it swapped -- runs of 3-9 frames, 12 on/off transitions
                    # in 206 frames, on tracks whose means sat at 0.05-0.30. Same
                    # defect as ROOP_TRACK_VETO_SINGLE (removed 2026-08-03): a
                    # durable binding re-litigated on the noisiest measurement.
                    #
                    # The track mean is the cleaner reading of WHO the track is, so
                    # it can carry a hard frame; it cannot refuse an easy one (the
                    # rule only ever adds swaps), and a bystander's track whose mean
                    # misses the bar is refused exactly as before, which is what the
                    # setting is for. Untracked faces (the per-frame fallback below)
                    # keep the frame-only test: nothing else vouches for them.
                    # The track mean is w600k, the metric the track was built and
                    # bound with, whatever recogniser drives the frame test.
                    # ROOP_ID_CONF_TRACK=0 restores the frame-only gate.
                    conf_by_track = False
                    if src_index is not None:
                        id_conf_thresh = getattr(self, 'identity_confidence_threshold', 0.0)
                        if id_conf_thresh <= 0.0:
                            id_conf_thresh = float(getattr(roop.globals, 'identity_confidence_threshold', 0.0) or 0.0)
                        if id_conf_thresh > 0.0:
                            d_own_check = _dist_to_source(face, src_index)
                            if d_own_check is not None and (1.0 - d_own_check) < id_conf_thresh:
                                d_track = (self._track_identity_distance(
                                               track_source_map.get(tid) if exact is not None
                                               else (entries[best_j] if best_j >= 0 else None),
                                               [self.target_face_datas[ti]
                                                for ti in rank_to_tis.get(src_index, ())])
                                           if _ID_CONF_TRACK else None)
                                if d_track is not None and (1.0 - d_track) >= id_conf_thresh:
                                    conf_by_track = True
                                else:
                                    _audit_hit('skipped (below identity confidence threshold)')
                                    src_index = None

                    # The lock carries a RECOGNISABLE face through blur and pose,
                    # so it waives the distance veto -- which also lets it carry
                    # a detection that is not a face (the out-of-focus back of a
                    # head, the detector at 0.64-0.82 on an ear). See LOCK_MIN_DET.
                    # Under the floor the lock is not trusted: the face goes to
                    # per-frame matching below, which swaps it only if THIS
                    # frame's embedding is inside the match threshold.
                    low_conf_lock = False
                    if src_index is not None and LOCK_MIN_DET > 0:
                        _lock_det = getattr(face, 'det_score', None)
                        # When a face is partially occluded by an object/hand or in contact
                        # with an interacting face, det_score naturally dips below 0.85.
                        # Back-of-head detections are characterized by high off-axis pose
                        # or non-face structures, whereas occluded/interacting faces have
                        # known contact/occlusion flags or valid frontal landmarks.
                        _eff_lock_floor = LOCK_MIN_DET
                        _occ_state = (
                            face.get('occlusion_state')
                            if isinstance(face, dict)
                            else getattr(face, 'occlusion_state', None)
                        )
                        _is_occ_or_contact = (
                            dirty
                            or _occ_state == 'partial'
                            or _face_occluded_frac(face) > 0.05
                        )
                        _facing_away = False
                        try:
                            from roop.face_analyser import face_yaw_pitch
                            _y, _p = face_yaw_pitch(face)
                            if abs(_y) > 75 or abs(_p) > 60:
                                _facing_away = True
                        except Exception as _yp_err:
                            _swallowed("roop/ProcessMgr.py:face_yaw_pitch", _yp_err, "fallback continued")

                        det_global_floor = float(getattr(roop.globals, 'face_detector_threshold', 0.50) or 0.50)
                        if _is_occ_or_contact:
                            _eff_lock_floor = min(LOCK_MIN_DET, 0.55, det_global_floor)
                        elif not _facing_away:
                            _eff_lock_floor = min(LOCK_MIN_DET, 0.60, det_global_floor)
                        # A one-frame bridge has no detector score for its own
                        # frame. Apply the detector floor to both real anchors
                        # once this face is confirmed to belong to that track.
                        if exact is not None and isinstance(face, dict):
                            anchor_score = face.get('_gap_anchor_det_score')
                            if anchor_score is not None:
                                _lock_det = anchor_score
                        if _lock_det is not None and float(_lock_det) < _eff_lock_floor:
                            low_conf_lock = True
                            src_index = None
                            _audit_hit('skipped (low-confidence detection on a locked track)')

                    if src_index is not None:
                        _audit_hit('swapped (identity lock)')
                        _audit_swapped_gapfill(face)
                        if conf_by_track:
                            _audit_hit(AUDIT_CONF_BY_TRACK)
                        claimed_sources_in_frame.add(src_index)
                        pending.append((src_index, face))
                        num_faces_found += 1
                    else:
                        # Distinguish the two no-veto ways of arriving here, or the
                        # report points at the wrong thing. Neither an exact nor a
                        # spatial match means the appearance gate (ROOP_TRACK_EMB_MAX)
                        # refused every track for this face, or the pre-pass recorded
                        # no track on this frame. A match (exact or spatial) that
                        # carries no usable source never passed the assignment gate —
                        # a different problem with a different knob.
                        if veto is None and not low_conf_lock:
                            _audit_hit('no track entry matched' if exact is None and best_j < 0
                                       else 'track matched but has no source')
                        # Fall back to per-frame multi-angle matching — the same
                        # logic live preview uses — so these frames still swap
                        # instead of being silently skipped. Threshold-gated and
                        # 1:1 (a source already used this frame is skipped), so a
                        # face here can only ever get its OWN person's source.
                        # ...but only for a face whose embedding means
                        # something. Matching a shared crop against the
                        # captured people is the single most direct route to
                        # the wrong faceset: the face nearer the join measures
                        # closer to its NEIGHBOUR's captured photo than to its
                        # own (measured at 0.25 against 0.78 on the sample
                        # clip, well inside the 0.75 threshold), so it would be
                        # confidently swapped with the other person's source.
                        # Leaving it un-swapped for these frames is the lesser
                        # failure, and with a source on its track it does not
                        # reach here at all.
                        #
                        # A face arriving here from an ABSOLUTE veto (its track
                        # said person X, but this one frame reads too far from
                        # X to trust) is confined to searching for X ONLY, not
                        # every selected person fresh — searching fresh is what
                        # the comment above already claims doesn't happen, but
                        # on footage where per-frame embeddings are noisy for
                        # everyone (sustained close contact — see the
                        # shared-recognition-crop notes), an unconstrained
                        # search can hand a momentarily-noisy frame of X to
                        # PERSON Y instead, which is worse than leaving it
                        # unswapped: it looks like the wrong face was pasted
                        # on, not just a flicker. Not applied when the veto
                        # itself was "another person fits better" — that IS
                        # positive evidence for someone else, so the free
                        # search stays free there.
                        candidate_persons = persons
                        if dirty:
                            candidate_persons = {}
                        elif vetoed_track_src is not None:
                            candidate_persons = {
                                g: tis for g, tis in persons.items()
                                if (self.options.selected_index if single_person
                                    else rank.get(g, 0)) == vetoed_track_src}
                        best_g, best_d = None, id_threshold
                        if (tid is not None
                                and tid in (getattr(self, '_over_gate_tracks', None) or ())):
                            # Long established bystander tracks whose clean mean exceeded
                            # id_threshold must clear the strict confirmation floor on
                            # per-frame fallback instead of flickering on tail noise.
                            _cap = getattr(self, '_over_gate_fallback_cap', None)
                            if _cap is not None:
                                best_d = min(best_d, float(_cap))
                        # Why each candidate dropped out, because four different
                        # failures used to arrive at the same audit bucket and it
                        # was reported as "over match threshold" for all of them.
                        # Only one of those is a threshold problem; the other
                        # three cannot be fixed by moving the threshold at all,
                        # and they were inflating the very line the report tells
                        # the user to go and loosen.
                        n_scored = 0                # candidates that got a distance
                        n_src_claimed = 0           # their source was already used this frame
                        best_any = None             # nearest candidate REGARDLESS of the gate
                        n_unmapped = 0              # person resolved to no allowed source
                        for g, tis in candidate_persons.items():
                            r_src = self._resolve_target_person_source(g, rank.get(g, 0))
                            if r_src not in allowed_source_indices:
                                n_unmapped += 1
                                continue
                            if r_src in claimed_sources_in_frame:
                                n_src_claimed += 1
                                continue
                            _ds = [_id_dist(ti, face) for ti in tis]
                            _ds = [x for x in _ds if x is not None]
                            if not _ds:
                                continue
                            d = min(_ds)
                            n_scored += 1
                            if best_any is None or d < best_any:
                                best_any = d
                            if d <= best_d:
                                best_d, best_g = d, g

                        if _DEBUG_MATCH:
                            _dd = {}
                            for g, tis in persons.items():
                                try:
                                    _angle, _distance = _ada.best_identity_match(
                                        [self.target_face_datas[ti] for ti in tis],
                                        face, frame)
                                    _dd[g] = (round(_distance, 3)
                                              if _distance is not None else None)
                                except Exception as _degrade_error:
                                    _swallowed("roop/ProcessMgr.py:4685", _degrade_error, "fallback continued")
                                    _dd[g] = None
                            bar_write(f"[TRACKFALL] f={frame_idx} best_g={best_g} best_d={best_d:.3f} "
                                      f"claimed_src={sorted(claimed_sources_in_frame)} thr={threshold} d={_dd}")

                        if best_g is not None:
                            src_index = self._resolve_target_person_source(best_g, rank[best_g])
                            id_conf_thresh = getattr(self, 'identity_confidence_threshold', 0.0)
                            if id_conf_thresh <= 0.0:
                                id_conf_thresh = float(getattr(roop.globals, 'identity_confidence_threshold', 0.0) or 0.0)
                            if src_index is not None and 0 <= src_index < len(self.input_face_datas):
                                if id_conf_thresh > 0.0 and best_d is not None and (1.0 - best_d) < id_conf_thresh:
                                    _audit_hit('skipped (below identity confidence threshold)')
                                else:
                                    claimed_sources_in_frame.add(src_index)
                                    pending.append((src_index, face))
                                    num_faces_found += 1
                                    _audit_hit('swapped (per-frame match)')
                                    _audit_swapped_gapfill(face)
                            else:
                                _audit_hit('fallback missed (no source for person)')
                        elif dirty:
                            _audit_hit('refused: crop shared with the face beside it')
                        elif n_scored and vetoed_gate is not None and vetoed_gate >= id_threshold:
                            # NOT a threshold refusal, however it looks.
                            #
                            # A distance veto fired, which confined this search to
                            # the one person the track had already chosen. That
                            # veto's own gate is DELIBERATELY LOOSER than the match
                            # threshold (0.85 against 0.75 by default — see
                            # _ada.scale's docstring: "the veto is deliberately
                            # looser so a hard frame of the right person still
                            # swaps"). So the face arrives here already measured
                            # ABOVE the looser gate, and is then re-tested against
                            # the tighter one. It cannot pass. Every face that
                            # takes this path is refused before it is measured.
                            #
                            # Reported separately because the line it used to land
                            # in tells the reader to go and loosen the match
                            # threshold, and the match threshold never had a say:
                            # raising it to just under 0.85 changes nothing at all,
                            # and past 0.85 it stops being the operative gate
                            # rather than becoming a looser one. The knob that
                            # governs this population is ROOP_TRACK_VETO.
                            #
                            # Measured on d3.mp4 (2 people, 3607 frames, realswap
                            # + RealityUX + UltraMax): 166 of 166 faces in the old
                            # 'over match threshold' bucket had fired
                            # 'veto: far from assigned person' first — the whole
                            # bucket, not a share of it. Their distances bunch at
                            # 0.85-0.90, i.e. just past the veto line, exactly as
                            # this structure predicts.
                            #
                            # NOT loosened here. The veto only fires when the face
                            # is no nearer its own person than someone else's, so
                            # the refused population is SELECTED for resembling the
                            # neighbour — which makes any "were these correct?"
                            # measurement on it circular. Deciding that needs
                            # footage where the veto's precondition is not doing
                            # the selecting.
                            _audit_hit('refused by the track veto, before any threshold')
                        elif n_scored:
                            # A real threshold refusal: somebody was measured and
                            # everybody was too far. The only one of these four
                            # that a threshold change can address, so it is the
                            # only one whose distance is worth collecting.
                            _audit_hit('fallback missed (over match threshold)')
                            _audit_over_threshold(best_any, id_threshold)
                        elif n_src_claimed:
                            # 1:1 assignment working as designed: this person's
                            # source is already on another face this frame. Never
                            # a threshold problem — it means two detections are
                            # competing for one person, so the question is which
                            # of them is real, not how far apart they are.
                            _audit_hit("fallback missed (this person's source already used this frame)")
                        elif candidate_persons and n_unmapped == len(candidate_persons):
                            # Every candidate person resolved to no allowed source
                            # (mapped to Skip, or a mapping that did not resolve).
                            # Recognition never ran; filing this under "no usable
                            # embedding" hid a render that swapped 0 faces.
                            _audit_hit('fallback missed (person mapped to no source)')
                        elif candidate_persons:
                            # Candidates existed but none could be scored: no
                            # usable embedding on this face or on the captured
                            # angles. Recognition never ran, so there is no
                            # distance to be over.
                            _audit_hit('fallback missed (no usable embedding to compare)')
                        else:
                            # The veto confined the search to one person and that
                            # person was filtered out, so nothing was even a
                            # candidate.
                            _audit_hit('fallback missed (no candidate person left)')

            elif self.options.swap_mode in ("selected", "selected_multi"):
                # Multi-angle 1:1 assignment: each SELECTED person is given the
                # single detected face closest to any of its captured angles,
                # within the identity threshold; a face is swapped by at most one
                # person, a person swaps at most one face. The decision itself is
                # roop.selected_routing.compute_selected_assignment -- lifted out
                # so the "Selected Face" routing can be regression-tested with
                # synthetic embeddings (tests/test_selected_face_regression.py).
                # This branch owns only the audit counters and the pending list;
                # the numbers it reports are unchanged.
                threshold = self.options.face_distance_threshold
                id_threshold = _ada.active_threshold(threshold)

                # The source index the whole-clip pre-pass bound a face's TRACK
                # to, when that source belongs to a person this run selected --
                # otherwise None. `_track_source_map` is built by the temporal
                # pre-pass unconditionally (procmgr_tracking), and every face it
                # hands out carries `_track_id`, so this costs a dict lookup and
                # is available on every run with temporal_detection on. It is
                # empty, and this is None for every face, when the pre-pass did
                # not run -- then nothing below changes.
                _tsm = getattr(self, '_track_source_map', None) or {}
                _groups = self.target_face_groups
                _rank_all = ({g: r for r, g in enumerate(sorted(set(_groups)))}
                             if _groups else {})
                _sel = set(self.selected_target_groups or ())
                _sel_persons = set()
                for _i, _g in enumerate(_groups[:len(self.target_face_datas)]):
                    if _g in _sel:
                        _sel_persons.add(_g)
                _sel_persons_angles = {}
                for _i, _g in enumerate(_groups[:len(self.target_face_datas)]):
                    if _g in _sel:
                        _sel_persons_angles.setdefault(_g, []).append(_i)
                _single_sel = len(_sel_persons) <= 1
                _sel_sources = {
                    (self.options.selected_index if _single_sel else _rank_all[_g])
                    for _g in _sel_persons
                }
                _sel_sources = {int(s) for s in _sel_sources
                                if 0 <= int(s) < len(self.input_face_datas)}

                # On the AdaFace scale a w600k-tuned constant means nothing;
                # _ada.scale keeps its RATIO to the match threshold instead, the
                # same treatment every other gate constant here gets. 0 (or any
                # value not above the match gate) turns the hold off.
                _hold_threshold = _ada.scale(_selected_hold_dist(), threshold)

                def _bound_source(face, _tsm=_tsm, _sel_sources=_sel_sources):
                    # Typed rather than wrapped: a Face IS a dict here, and a
                    # caller that hands this something else has a defect worth
                    # seeing, not a swap to silently stop holding.
                    if not _tsm or not _sel_sources or not isinstance(face, dict):
                        return None
                    tid = face.get('_track_id')
                    if tid is None:
                        return None
                    info = _tsm.get(tid)
                    src = info[0] if info else None
                    if src is None:
                        return None
                    # int(): the map can hold a numpy integer, which does not
                    # compare equal into a set of Python ints on every path.
                    src = int(src)
                    return src if src in _sel_sources else None

                # The captured person's own embeddings, once per frame, for
                # the probe below. Same space as a track's emb_mean.
                _person_embs = [e for e in
                                (getattr(self.target_face_datas[_i], 'embedding', None)
                                 for _g2, _tis in _sel_persons_angles.items()
                                 for _i in _tis)
                                if e is not None]

                def _track_looks_like_this_person(face):
                    """Distance from this face's TRACK MEAN to the nearest
                    captured angle -- None when there is no track or no mean.

                    A refusal count cannot tell "the other person, correctly
                    refused" from "the selected person on a fragment the
                    pre-pass failed to bind", and those call for opposite
                    fixes. The track mean can: it is built over the whole
                    track, so it is not the contaminated single-frame reading
                    the refusal was made on."""
                    if not _tsm or not _person_embs or not isinstance(face, dict):
                        return None
                    tid = face.get('_track_id')
                    if tid is None:
                        return None
                    info = _tsm.get(tid)
                    mean = info[1] if info else None
                    if mean is None:
                        return None
                    return min(compute_cosine_distance(e, mean)
                               for e in _person_embs)

                def _neighbour_in_crop(face):
                    """Was another face inside this one's recognition crop,
                    below the fraction that makes the embedding disbelieved?

                    Above CONTAM_MAX the face is refused as contaminated and
                    never reaches a distance; below it the pollution is silent.
                    0.1 is a tenth of the crop -- enough to be the neighbour,
                    not a rounding artefact of the quad fit."""
                    if not isinstance(face, dict):
                        return False
                    c = face.get('_emb_contam')
                    return c is not None and 0.1 <= float(c) < face_contact.CONTAM_MAX

                _assign = selected_routing.compute_selected_assignment(
                    faces, self.target_face_datas, self.target_face_groups,
                    self.selected_target_groups, self.options.selected_index,
                    len(self.input_face_datas), id_threshold,
                    identity_match=lambda refs, f: _ada.best_identity_match(refs, f, frame),
                    unreliable=face_contact.unreliable,
                    track_binding=_bound_source,
                    hold_threshold=_hold_threshold,
                )

                if _DEBUG_MATCH:
                    rank = ({g: r for r, g in enumerate(sorted(set(self.target_face_groups)))}
                            if self.target_face_groups else {})
                    for cd in _assign.distances:
                        if cd.contaminated:
                            # The decision path skips identity on a contaminated
                            # face; recompute the per-person lines only here, so
                            # the every-frame cost this mode avoids stays avoided.
                            for g, tis in _assign.persons.items():
                                best_angle, d = _ada.best_identity_match(
                                    [self.target_face_datas[ti] for ti in tis],
                                    faces[cd.face_index], frame)
                                actual_angle = tis[best_angle] if best_angle is not None else None
                                bar_write(_ada.identity_diagnostic(
                                    rank[g], cd.face_index, actual_angle, d, id_threshold, False))
                        else:
                            bar_write(_ada.identity_diagnostic(
                                rank[cd.group], cd.face_index, cd.best_reference_angle,
                                cd.distance, id_threshold, cd.eligible))
                    try:
                        dists = {fidx: {g: round(d, 3) if d is not None else None
                                        for g, tis in _assign.persons.items()
                                        for _angle, d in [_ada.best_identity_match(
                                            [self.target_face_datas[ti] for ti in tis],
                                            faces[fidx], frame)]}
                                 for fidx in range(len(faces))}
                        bar_write(f"[MATCH] persons={len(_assign.persons)} single_person={_assign.single_person} "
                                  f"faces={len(faces)} sources={len(self.input_face_datas)} "
                                  f"thr={threshold} dist(face->person)={dists}")
                    except Exception as _e:
                        bar_write(f"[MATCH] diag failed: {_e}")

                if _LOG_SELECTED_ROUTE:
                    bar_write(selected_routing.format_distance_log(_assign, frame_idx))

                _audit_hit('faces seen', len(faces))
                # Same gap-fill sub-count the identity-lock path keeps, so the
                # DEFAULT mode does not grow a permanent 0 line.
                _gapfilled = sum(1 for f in faces
                                 if isinstance(f, dict) and f.get('_interpolated'))
                if _gapfilled:
                    _audit_hit('  of those, gap-filled', _gapfilled)

                _held_faces = {fidx for _d, _g, fidx in _assign.held}
                for src_index, fidx in _assign.pending:
                    pending.append((src_index, faces[fidx]))
                    num_faces_found += 1
                    _audit_hit(selected_routing.SWAPPED_TRACK_HOLD
                               if fidx in _held_faces
                               else selected_routing.SWAPPED)
                    _audit_swapped_gapfill(faces[fidx])

                # The distance behind each refusal, and how many of the
                # refused faces the pre-pass had ALREADY bound to this person
                # by track.
                #
                # Both are new instruments for the DEFAULT path. `_audit_over`
                # was fed only by the identity-lock fallback, so in the mode
                # most runs actually use, the largest refusal bucket printed a
                # count and nothing else -- and the audit's own advice ("the
                # largest refusal line above is the gate to loosen") could not
                # be checked against the population it names.
                #
                # The track sub-count separates the two populations that bucket
                # mixes, which no count can: a bystander the run is RIGHT to
                # refuse, and the SELECTED person on a frame whose own embedding
                # drifted past the gate. The second one is the on/off flicker --
                # the same track swapped on the frames either side of it.
                _best_d = {}
                for cd in _assign.distances:
                    if cd.distance is None:
                        continue
                    prev = _best_d.get(cd.face_index)
                    if prev is None or cd.distance < prev:
                        _best_d[cd.face_index] = float(cd.distance)

                # Every face that was NOT swapped, accounted for by the same
                # reason strings the decision assigned (over threshold / crop
                # shared with the neighbour / a closer face claimed the person /
                # the person has no source faceset -- never redirected).
                for fidx in range(len(faces)):
                    reason = _assign.reasons.get(fidx)
                    # By PREFIX, not by name. Tested against SWAPPED alone, a
                    # face claimed on the second tier fell through to here and
                    # was counted a second time under its own swap bucket --
                    # 178 held faces reported as 356, more swaps than faces
                    # seen, and the "were NOT swapped" line disappeared because
                    # the total came out negative.
                    if reason is None or reason.startswith('swapped'):
                        continue
                    _audit_hit(reason)
                    # Per bucket, not just the threshold one. "The swap blinks
                    # whenever another face is near" is a statement about WHICH
                    # refusal fires while two people interact, and three of
                    # them can: the crop is shared, the neighbour claimed the
                    # person, or the neighbour polluted the embedding and the
                    # distance went past the gate. Only a per-bucket count
                    # against the track binding tells them apart.
                    _child = _BOUND_CHILD.get(reason)
                    if _child:
                        if _bound_source(faces[fidx]) is not None:
                            _audit_hit(_child)
                        else:
                            # Not bound -- but is it this person anyway? The
                            # answer decides where the fix goes: a bystander
                            # means the refusal is correct, and a fragment of
                            # the selected person means the pre-pass failed to
                            # bind a track it should have, which no gate in
                            # this file can repair.
                            _d = _track_looks_like_this_person(faces[fidx])
                            _same, _other = _UNBOUND_CHILD[reason]
                            if _d is not None and _d <= _UNBOUND_SAME_PERSON:
                                _audit_hit(_same)
                            elif _d is not None:
                                _audit_hit(_other)
                    if reason == selected_routing.REFUSED_OVER_THRESHOLD:
                        _audit_over_threshold(_best_d.get(fidx), id_threshold)
                        # Contaminated, but under the gate that disbelieves a
                        # crop outright — so this face's distance was measured
                        # from an embedding with somebody else inside it and
                        # then judged as though it were clean. face_contact's
                        # own table: at 0.2-0.3 coverage the mean distance to
                        # the RIGHT person is already 0.43, against a 0.75 gate.
                        if _neighbour_in_crop(faces[fidx]):
                            _audit_hit('  of those, with the neighbour inside '
                                       'the recognition crop')
                    if _DEBUG_MATCH and reason == selected_routing.REFUSED_NO_SOURCE:
                        bar_write(f"[MATCH] a selected person matched face {fidx} "
                                  f"but has no source faceset — NOT swapped")

            elif self.options.swap_mode == "all_female" or self.options.swap_mode == "all_male":
                gender = 'F' if self.options.swap_mode == "all_female" else 'M'
                _audit_hit('faces seen', len(faces))
                for face in faces:
                    if face.sex == gender and 0 <= self.options.selected_index < len(self.input_face_datas):
                        num_faces_found += 1
                        pending.append((self.options.selected_index, face))
                        _audit_hit('swapped (gender match)')
                        _audit_swapped_gapfill(face)
                    else:
                        # Named for what it is. A gender verdict that flips on a
                        # turned or shadowed head is its own on/off flicker, and
                        # it looked identical to an identity gate refusing.
                        _audit_hit('refused: the other gender')

            # Every OTHER face in the frame is handed over too. They are not
            # swapped and never painted, but they own their own pixels, and until
            # now nothing said so: ownership was decided among the matched faces
            # alone, so a bystander standing next to a swapped face was outside the
            # competition entirely and took the neighbour's dilated matte, feather
            # and invented forehead across their face.
            #
            # It is worse than a static artefact, because whether a face is in
            # `pending` is not stable: a borderline identity match, a gender
            # verdict, a source that ran out — any of them can drop a face out for
            # a frame or two. The face then alternates between defending itself
            # and being smeared, which is a flicker on BOTH faces, and it happens
            # precisely when two people are close enough to interact.
            if not pending:
                for face in faces:
                    del face
                faces.clear()
                return 0, frame

            if len(pending) > 1:
                from roop.face_overlap import _claim_polygon, _same_face
                _claim_tuples = []
                for _, f in pending:
                    pts = _claim_polygon(f)
                    if pts is None or len(pts) < 3:
                        _claim_tuples.append(None)
                    else:
                        x, y, w, h = cv2.boundingRect(pts)
                        r = float(np.sqrt(max(1.0, float(w) * float(h))))
                        pad = int(max(2.0, r * 0.15))
                        _claim_tuples.append((pts, (x - pad, y - pad, x + w + pad, y + h + pad), r))
                _suppressed = set()
                for i in range(len(pending)):
                    if i in _suppressed or _claim_tuples[i] is None:
                        continue
                    for j in range(i + 1, len(pending)):
                        if j in _suppressed or _claim_tuples[j] is None:
                            continue
                        if _same_face(_claim_tuples[i], _claim_tuples[j]):
                            if _claim_tuples[i][2] >= _claim_tuples[j][2]:
                                _suppressed.add(j)
                            else:
                                _suppressed.add(i)
                                break
                if _suppressed:
                    pending = [p for idx, p in enumerate(pending) if idx not in _suppressed]

            # Apply precomputed or stabilized kps ONLY to faces actually being swapped
            if precomp:
                for _, f in pending:
                    f.kps = self._lookup_precomputed_kps(frame_idx, f)
            elif do_kps_stab:
                for _, f in pending:
                    self._apply_stab(f)

            _matched = {id(f) for _, f in pending}
            _min_bystander_det = max(0.65, float(getattr(roop.globals, 'face_detector_threshold', 0.60)))
            def _valid_bystander(f):
                if id(f) in _matched:
                    return False
                score = f.get('det_score') if isinstance(f, dict) else getattr(f, 'det_score', None)
                if score is None:
                    return True
                try:
                    return float(score) >= _min_bystander_det
                except (TypeError, ValueError):
                    return True

            _others = [f for f in faces if _valid_bystander(f)]
            # WHICH source went onto WHICH face, recorded once for the whole
            # frame at the only point where that is finally settled. Off unless
            # asked for. Re-measuring it from the output is what a bench would
            # otherwise do, and on two faces in contact that measurement is
            # exactly the contaminated one this file now refuses to trust —
            # so an inter-swap is only provable from the decision itself.
            if _SWAP_LOG is not None and frame_idx is not None:
                _SWAP_LOG.setdefault(frame_idx, []).extend(
                    ([float(v) for v in f.bbox], int(s)) for s, f in pending)
            if temp_frame is None:
                temp_frame = frame.copy()
            temp_frame = self._composite_faces(pending, frame, temp_frame, _others)

            for face in faces:
                del face
            faces.clear()

        if roop.globals.vr_mode and num_faces_found % 2 > 0:
            num_faces_found = 0
            return num_faces_found, frame
        if num_faces_found == 0:
            return num_faces_found, frame

        # ── Apply manual include / exclude masks ────────────────────────────
        # Canonical masks and ref_kps warp masks are applied inside process_face.
        # This fallback full-frame blend only runs for genuinely legacy masks
        # (no ref_kps, not canonical) saved before face-crop tracking was added.
        # Uses faceset-0 entry as the representative mask for the whole frame.
        _legacy_fm = self.face_masks.get(0)
        if (_legacy_fm is not None
                and _legacy_fm.get('ref_kps') is None
                and not _legacy_fm.get('is_canonical', False)):
            h, w = frame.shape[:2]
            combined = np.zeros((h, w), dtype=np.float32)

            exc = _legacy_fm.get('exclude_mask')
            if exc is not None:
                if exc.shape[:2] != (h, w):
                    exc = cv2.resize(exc, (w, h), interpolation=cv2.INTER_LINEAR)
                combined = np.maximum(combined, exc)

            inc = _legacy_fm.get('include_mask')
            if inc is not None:
                if inc.shape[:2] != (h, w):
                    inc = cv2.resize(inc, (w, h), interpolation=cv2.INTER_LINEAR)
                combined = combined * (1.0 - inc)

            temp_frame = self.simple_blend_with_mask(temp_frame, frame, combined)

        return num_faces_found, temp_frame


    def _composite_faces(self, pending, plate, temp_frame, bystanders=None):
        """Swap and paste every matched face of one frame.

        `pending` is [(source_index, face), ...] in MATCH order. `bystanders` are
        the faces detected in this frame that are NOT being swapped; they are
        never painted, but they compete for pixels, because an unswapped face
        still owns its own. Two things are decided here that the per-face swap
        cannot decide for itself, because both are about the faces as a set:

        Ownership — when faces overlap, each one's matte is trimmed where a
        neighbour owns the pixels, so the join between two swapped faces is a
        line rather than a band of each smeared over the other. Costs two
        bounding-box tests when nobody overlaps.

        Order — faces are pasted far-to-near (smallest on screen first), not in
        match order. Whoever paints last wins the contested pixels, and match
        order is not stable frame to frame: in identity-lock mode the faces are
        re-sorted by identity distance every frame, so a pair standing close
        together would hand the join back and forth between them and flicker.
        On-screen size is a proxy for depth that moves smoothly, so the nearer
        face stays on top for as long as it is nearer.

        Every face reads from `plate` (the untouched frame) and writes into the
        running composite, so the result no longer depends on paste order except
        in the hand-over band itself.
        """
        if not pending:
            return temp_frame

        def _depth(face):
            """Sort key, far to near. Bigger on screen = nearer the camera.

            The size is quantised to ~4 % steps and ties broken on horizontal
            position, because a raw area comparison between two faces that are
            near enough the same size flips on detection noise alone — and an
            order that flips is the thing this ordering exists to stop.
            """
            try:
                x0, y0, x1, y1 = (float(v) for v in face.bbox)
                w, h = max(0.0, x1 - x0), max(0.0, y1 - y0)
                area = w * h
                step = round(np.log2(area) * 8.0) if area > 1.0 else -1e3
                return (step, x0 + w * 0.5)
            except Exception as _degrade_error:
                _swallowed("roop/ProcessMgr.py:5022", _degrade_error, "fallback continued")
                return (-1e3, 0.0)

        order = sorted(range(len(pending)), key=lambda k: _depth(pending[k][1]))
        # Per-thread tally of faces painted, read back by `update_progress` as the
        # delta over one finished frame (the pipeline monitor's faces/frame).
        _tls = getattr(self, '_tls', None)
        if _tls is not None:
            _tls.faces_painted = getattr(_tls, 'faces_painted', 0) + len(order)
        # Painted faces first, so `order` and the region keys stay indices into
        # `pending`; the bystanders sit past the end and are claimants only.
        claimants = [f for _, f in pending] + list(bystanders or ())
        regions = build_face_regions(claimants, plate.shape, order)
        if os.environ.get('ROOP_DEBUG_REGIONS') == '1':
            bar_write(f"[Regions] n_pending={len(pending)} n_bystanders={len(bystanders or ())} "
                      f"order={list(order)} regions={'None' if regions is None else sorted(regions.keys())} "
                      f"bboxes={[[round(float(v),0) for v in f.bbox] for f in claimants]}")
        for k in order:
            src_index, face = pending[k]
            temp_frame = self.process_face(
                src_index, face, temp_frame, plate=plate,
                region=None if regions is None else regions.get(k))
        return temp_frame


    def rotation_action(self, original_face:Face, frame:Frame):
        """Which quarter turn stands this face up.

        Prefers the track-stabilized rotation action stamped by resolve_track_rolls
        (`rotation_action`). Falls back to track roll (`roll_deg`), then per-frame
        detector action.
        """
        track_action = (original_face.get('rotation_action') if isinstance(original_face, dict)
                        else getattr(original_face, 'rotation_action', None))
        if track_action is not None or (isinstance(original_face, dict) and 'rotation_action' in original_face):
            return track_action
        roll = self._resolved_roll(original_face)
        if roll is not None:
            return orientation.action_for_roll(roll)
        return face_rotation_action(original_face, frame.shape[:2])


    @staticmethod
    def _verify_before(frame, target_face):
        """Snapshot what this face's neighbourhood looked like before the swap.

        Only the box is copied, not the frame: a full-frame copy per face is
        real money at 1080p and up, and the undo only ever has to reach as far
        as the paste did. Padded well beyond the bbox because the matte is
        feathered outside it.

        Restoring this exact patch — rather than repainting from the plate —
        keeps any face already composited into the same box, which repainting
        would silently wipe out.
        """
        try:
            kps = getattr(target_face, 'kps', None)
            bbox = getattr(target_face, 'bbox', None)
            if kps is None or bbox is None:
                return None
            h, w = frame.shape[:2]
            x0, y0, x1, y1 = [float(v) for v in bbox]
            pad = 0.6 * max(x1 - x0, y1 - y0)
            rx0, ry0 = max(0, int(x0 - pad)), max(0, int(y0 - pad))
            rx1, ry1 = min(w, int(x1 + pad)), min(h, int(y1 + pad))
            if rx1 - rx0 < 2 or ry1 - ry0 < 2:
                return None
            return (np.asarray(kps).copy(), np.asarray(bbox).copy(),
                    (rx0, ry0, rx1, ry1), frame[ry0:ry1, rx0:rx1].copy())
        except Exception as _degrade_error:
            _swallowed("roop/ProcessMgr.py:5084", _degrade_error, "fallback continued")
            return None

    @staticmethod
    def _track_identity_distance(binding, person_targets):
        """Cosine distance from a track's MEAN identity to the closest captured
        angle of a person, or None when it cannot be measured.

        `binding` is how the face reached its source: a `_track_source_map`
        value `(source, mean)` on the exact track-id path, or a
        `_track_assignments` entry `(centre, source, mean)` on the spatial one.
        The mean is the w600k vector the pre-pass bound the track with, so the
        captured angles are read on w600k too, whichever recogniser is active.
        """
        try:
            if not isinstance(binding, (tuple, list)) or len(binding) < 2:
                return None
            mean = binding[-1]
            if mean is None:
                return None
            ds = [compute_cosine_distance(t.embedding, mean)
                  for t in person_targets
                  if getattr(t, 'embedding', None) is not None]
            ds = [float(d) for d in ds if d is not None and np.isfinite(d)]
            return min(ds) if ds else None
        except Exception as _degrade_error:
            _swallowed("ProcessMgr._track_identity_distance", _degrade_error, "frame-only gate")
            return None

    @staticmethod
    def _verify_worth_it(rotation_action, head_angles, target_face=None, region=None):
        """Is this face turned or rolled far enough for the outcome guard to
        have anything to find?

        The guard re-detects the swapped result, which is a real detection per
        swapped face — measured 11.7 ms on an RTX 4070 under TensorRT, against a
        per-face budget of roughly 210 ms for swap + mask + enhance. Paying it on
        every face of ordinary footage buys nothing, because the failure it
        exists to catch does not happen there: a whole frontal face painted onto
        a head pointing away needs the head to be pointing away, and the earliest
        wrecked frame in the calibration sweep sits at |yaw| 75 (the sharp onset
        is 88).

        VERIFY_MIN_OFFAXIS is therefore a PRE-FILTER, not a decision — it never
        passes a swap the guard would have refused within its own band, it only
        declines to look where the band cannot be reached. It is placed off the
        measured readings rather than the nominal angle: on the yaw +-90 plates
        of tests/angle_video.py, where the guard refuses 119-134 of 131 faces per
        clip, the lowest value read here is 43.6 deg. See VERIFY_MIN_OFFAXIS. A
        gate sitting AT the failure angle would be the same mistake as the pose
        gates 81f5b2d measured and discarded, because solve_pose_5pt is 15-20 deg
        off per person; the margin is what makes this one a filter instead.

        A rolled face (rotation_action set) always gets checked regardless of
        yaw: it went through an extra warp, and its keypoints are the ones the
        detector reads worst.
        """
        try:
            if not VERIFY_SWAP:
                return False
            # Occluded and interacting faces shift detected keypoints due to foreground
            # objects or touching faces. They are not heads pointing away; do not revert.
            if region is not None:
                return False
            if target_face is not None:
                _occ = (target_face.get('occlusion_state') if isinstance(target_face, dict)
                        else getattr(target_face, 'occlusion_state', None))
                if _occ == 'partial' or _face_occluded_frac(target_face) > 0.05:
                    return False
                if getattr(target_face, '_is_interacting', False) or (isinstance(target_face, dict) and target_face.get('_is_interacting', False)):
                    return False
                try:
                    from roop import face_contact
                    if face_contact.unreliable(target_face):
                        return False
                except Exception as _fc_err:
                    _swallowed("ProcessMgr._verify_worth_it:face_contact", _fc_err)
            if rotation_action is not None:
                return True
            yaw, pitch = head_angles()
            return (abs(float(yaw)) >= VERIFY_MIN_OFFAXIS
                    or abs(float(pitch)) >= VERIFY_MIN_OFFAXIS)
        except Exception as _degrade_error:
            _swallowed("roop/ProcessMgr.py:5123", _degrade_error, "fallback continued")
            return True     # unreadable pose — check, as before

    @staticmethod
    def _verify_after(result, snap, tol=None, rotation_action=None, shape_tol=None):
        """Undo this face's swap if it moved the face off where the plate's was.

        `tol` is the loaded swap model's own tolerance when it publishes one
        (see FaceSwapInsightFace.verify_tol_for); None keeps face_util's shared
        default, which is what every model but hififace uses.

        `rotation_action` is forwarded so the re-detection reads the face the
        same way up the plate's keypoints were read. This runs AFTER
        `auto_unrotate_frame`, so without it the check looks at a rolled face
        with the raw detector — the one reading `_upright_remeasure` exists to
        correct — and discards good swaps. See `swap_moved_the_face`.
        """
        try:
            kps, bbox, (rx0, ry0, rx1, ry1), patch = snap
            if not swap_moved_the_face(result, kps, bbox, tol=tol,
                                       rotation_action=rotation_action,
                                       shape_tol=shape_tol):
                return result
            _audit_hit(AUDIT_SWAP_MOVED)
            result[ry0:ry1, rx0:rx1] = patch
            return result
        except Exception as _degrade_error:
            _swallowed("roop/ProcessMgr.py:5148", _degrade_error, "fallback continued")
            return result

    @staticmethod
    def _resolved_roll(face):
        """The roll roop.orientation stamped on this face, or None when the
        tracking pre-pass did not run (stills, tracking off, latch disabled)."""
        try:
            roll = (face.get('roll_deg') if isinstance(face, dict)
                    else getattr(face, 'roll_deg', None))
            return None if roll is None else float(roll)
        except Exception as _degrade_error:
            _swallowed("roop/ProcessMgr.py:5159", _degrade_error, "fallback continued")
            return None


    @staticmethod
    def apply_rotation(frame:Frame, rotation_action):
        """Turn *frame* by whichever rotation the orientation call asked for."""
        if rotation_action == "rotate_anticlockwise":
            return rotate_anticlockwise(frame)
        if rotation_action == "rotate_clockwise":
            return rotate_clockwise(frame)
        if rotation_action == "rotate_180":
            return rotate_image_180(frame)
        return frame


    def auto_unrotate_frame(self, frame:Frame, rotation_action):
        if rotation_action == "rotate_anticlockwise":
            return rotate_clockwise(frame)
        elif rotation_action == "rotate_clockwise":
            return rotate_anticlockwise(frame)
        elif rotation_action == "rotate_180":
            return rotate_image_180(frame)     # its own inverse
        return frame


    @staticmethod
    def _unrotate_points(pts, rotation_action, orig_cut_w, orig_cut_h, startX, startY):
        """Points in the rotated cutout -> the same points in full-frame space."""
        pts_arr = np.asarray(pts, dtype=np.float32)
        res = pts_arr.copy()
        if rotation_action == 'rotate_180':
            res[..., 0] = orig_cut_w - 1 - pts_arr[..., 0]
            res[..., 1] = orig_cut_h - 1 - pts_arr[..., 1]
        elif rotation_action == 'rotate_clockwise':
            res[..., 0] = pts_arr[..., 1]
            res[..., 1] = orig_cut_h - 1 - pts_arr[..., 0]
        elif rotation_action == 'rotate_anticlockwise':
            res[..., 0] = orig_cut_w - 1 - pts_arr[..., 1]
            res[..., 1] = pts_arr[..., 0]
        res[..., 0] += startX
        res[..., 1] += startY
        return res

    @staticmethod
    def _unrotated_bbox(bbox, rotation_action, orig_cut_w, orig_cut_h, startX, startY):
        x0, y0, x1, y1 = [float(v) for v in bbox[:4]]
        corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)
        c = ProcessMgr._unrotate_points(corners, rotation_action, orig_cut_w, orig_cut_h,
                                        startX, startY)
        return np.array([c[:, 0].min(), c[:, 1].min(), c[:, 0].max(), c[:, 1].max()],
                        dtype=np.float32)

    # The re-detected face must overlap the face we were asked to rotate at
    # least this much, mapped back to frame space, or the rotation is declined.
    _ROTATED_MATCH_MIN_IOU = 0.3

    @staticmethod
    def _match_rotated_face(target_face, rotfaces, rotation_action, orig_cut_w, orig_cut_h,
                            startX, startY):
        """The detection in the rotated cut that IS `target_face`, or None.

        The cut is padded 45% of the face size each side, so a face in contact
        with another has BOTH people in it. This used to take the leftmost
        detection (`get_first_face_detector_only`), and `_unrotate_face_to_parent`
        then overwrote the target's kps, bbox, landmarks and embedding with it.
        On d2.mp4 (two women lying head to head, 2026-09-24) that handed one
        woman the other's geometry: a face was aligned, swapped and
        enhancer-stabilized from keypoints 17 px from the OTHER woman's, which
        painted a pale hard-edged patch across the upright woman's cheek. The
        pasted face's wobble against the head (tests/diag_landmark_jitter.py)
        read 5.30% of interocular with enhancer stabilization on vs 3.44% off.

        Pick by IoU with the target's own box in frame space; below
        `_ROTATED_MATCH_MIN_IOU` none of them is this face and the caller
        declines the rotation, the same path as a failed re-detection.
        """
        try:
            tb = np.asarray(target_face.bbox, dtype=np.float32)[:4]
        except Exception as _degrade_error:
            _swallowed("roop/ProcessMgr.py:_match_rotated_face", _degrade_error,
                       "rotation declined")
            return None
        best, best_iou = None, ProcessMgr._ROTATED_MATCH_MIN_IOU
        for f in rotfaces or ():
            if getattr(f, 'bbox', None) is None:
                continue
            ub = ProcessMgr._unrotated_bbox(f.bbox, rotation_action, orig_cut_w, orig_cut_h,
                                            startX, startY)
            ix0, iy0 = max(tb[0], ub[0]), max(tb[1], ub[1])
            ix1, iy1 = min(tb[2], ub[2]), min(tb[3], ub[3])
            inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
            union = ((tb[2] - tb[0]) * (tb[3] - tb[1]) + (ub[2] - ub[0]) * (ub[3] - ub[1])
                     - inter)
            iou = inter / union if union > 0 else 0.0
            if iou >= best_iou:
                best, best_iou = f, iou
        return best

    @staticmethod
    def _unrotate_face_to_parent(target_face, rotface, rotation_action, orig_cut_w, orig_cut_h, startX, startY):
        """Map re-detected face keypoints/landmarks from the rotated cutout back to full-frame space.

        This eliminates the destructive rotcutframe cutout / paste_simple rectangular box replacement,
        allowing canonicalize_face_alignment and paste_upscale to composite directly in full-frame
        coordinates with smooth feathered masks, avoiding hard edge seams and roll-boundary flicker.
        `rotface` must be the target's own detection: see `_match_rotated_face`.
        """
        def unrot_pts(pts):
            return ProcessMgr._unrotate_points(pts, rotation_action, orig_cut_w, orig_cut_h,
                                               startX, startY)

        if hasattr(rotface, 'kps') and rotface.kps is not None:
            new_kps = unrot_pts(rotface.kps)
            target_face.kps = new_kps
            if isinstance(target_face, dict):
                target_face['kps'] = new_kps

        if hasattr(rotface, 'bbox') and rotface.bbox is not None:
            new_bbox = ProcessMgr._unrotated_bbox(rotface.bbox, rotation_action, orig_cut_w,
                                                  orig_cut_h, startX, startY)
            target_face.bbox = new_bbox
            if isinstance(target_face, dict):
                target_face['bbox'] = new_bbox

        if hasattr(rotface, 'landmark_2d_106') and rotface.landmark_2d_106 is not None:
            new_106 = unrot_pts(rotface.landmark_2d_106)
            target_face.landmark_2d_106 = new_106
            if isinstance(target_face, dict):
                target_face['landmark_2d_106'] = new_106

        if hasattr(rotface, 'landmark_3d_68') and rotface.landmark_3d_68 is not None:
            pts3d = np.asarray(rotface.landmark_3d_68, dtype=np.float32).copy()
            pts3d[:, :2] = unrot_pts(pts3d[:, :2])
            target_face.landmark_3d_68 = pts3d
            if isinstance(target_face, dict):
                target_face['landmark_3d_68'] = pts3d

        if hasattr(rotface, 'embedding') and rotface.embedding is not None:
            target_face.embedding = rotface.embedding
            if isinstance(target_face, dict):
                target_face['embedding'] = rotface.embedding

        if hasattr(rotface, 'normed_embedding') and rotface.normed_embedding is not None:
            target_face.normed_embedding = rotface.normed_embedding
            if isinstance(target_face, dict):
                target_face['normed_embedding'] = rotface.normed_embedding


    @staticmethod
    def _explode_mask(masks, model_size, total, out_size):
        """Reassemble per-tile model masks into one (out_size, out_size) float32
        map in [0, 1].

        Mirrors `explode_pixel_boost`, which hardcodes 3 channels — the mask is
        single-channel, and adding a channel just to strip it again would be the
        more confusing of the two options.
        """
        arr = np.stack([np.asarray(m, dtype=np.float32) for m in masks], axis=0)
        if arr.shape[0] != total * total:
            raise ValueError(f'{arr.shape[0]} mask tiles for a {total}x{total} grid')
        if arr.shape[1] != model_size or arr.shape[2] != model_size:
            arr = np.stack([cv2.resize(m, (model_size, model_size),
                                       interpolation=cv2.INTER_LINEAR) for m in arr])
        out = arr.reshape(total, total, model_size, model_size)
        out = out.transpose(2, 0, 3, 1).reshape(out_size, out_size)
        return np.clip(out, 0.0, 1.0)


    def _stabilize_enhanced(self, enhanced_frame, target_face, rotation_action):
        """Blend the enhanced aligned crop with this block's EnhancerStabilizer.
        Returns (crop, applied). Skipped when stabilisation is off, there is no
        crop, or autorotate rebound the face (rotated crop space is not
        consistent frame to frame)."""
        _es = self._cur_enh_stab()
        if not (self._stab_active and _es is not None
                and enhanced_frame is not None and rotation_action is None):
            return enhanced_frame, False
        with _prof('stabilize'):
            return _es.apply(
                enhanced_frame, target_face.kps, self._cur_stab_t(),
                track_id=self._temporal_track_id(target_face)), True

    def _face_matte_for(self, p, plate_crop, swap_crop, target_face, M, head_angles):
        """This face's roop.face_matte.FaceMatte, built at the first mask engine
        that can segment a crop; None when the module is off or no engine can."""
        fm = getattr(self._tls, 'face_matte', None)
        if fm is not None:
            return fm
        from roop import face_matte
        seg = getattr(p, 'segment_face', None)
        if seg is None or not face_matte.enabled():
            return None
        try:
            yaw = float(head_angles()[0])
            lm_crop = None
            lm = getattr(target_face, 'landmark_2d_106', None)
            if lm is not None and M is not None:
                lm_crop = cv2.transform(np.asarray(lm, np.float32)[None, :, :2],
                                        np.asarray(M, np.float32)[:2])[0]
            last = getattr(p, 'last_face_keep', None)
            tk = last(plate_crop) if last is not None else None
            prot = getattr(p, 'last_face_protect', None)
            pr = prot(plate_crop) if prot is not None else None
            local = {}
            fm = face_matte.build_matte(plate_crop, swap_crop, yaw_deg=yaw, segment=seg,
                                        target_keep=tk, landmarks_crop=lm_crop, stats=local,
                                        protect=pr)
            _sm = self._cur_matte_smooth() if self._stab_active else None
            if _sm is not None:
                fm = _sm.apply(fm, self._temporal_track_id(target_face), self._cur_stab_t(),
                               M, plate_crop.shape[0])
            if local:
                st = getattr(self, '_face_matte_stats_obj', None)
                if st is None:
                    st = self._face_matte_stats_obj = face_matte.Stats()
                st.merge(local)
        except Exception as _degrade_error:
            _swallowed("roop/ProcessMgr.py:face_matte", _degrade_error,
                       "silhouette reconciliation skipped for this face")
            fm = face_matte.FaceMatte.none('error')
        self._tls.face_matte = fm
        return fm

    def process_face(self, face_index, target_face:Face, frame:Frame, plate:Frame=None, region=None):
        """Swap one face and composite it into `frame`.

        `frame` is the DESTINATION — the accumulating composite, which already
        holds every face pasted before this one. `plate` is what gets READ: the
        untouched original frame. They are the same buffer for a single-face
        frame and must not be when several faces overlap, because every read
        here (the alignment crop, the colour reference, the mask engine's view
        of the face, the mouth and eye plates) would otherwise be looking at a
        neighbour's already-swapped pixels and swapping a chimera — the smear
        that shows up when two faces touch. Defaults to `frame`, which is the
        old behaviour exactly.

        `region` is this face's ownership field (roop.face_overlap) when it is
        competing with another face for pixels; None when it has the frame to
        itself.
        """
        # Gap-filled (`_interpolated`) and coasted (`_coasted`) faces ARE swap
        # candidates. They exist to hold the swap across the frames the detector
        # misses -- a hand or a microphone crossing the face, motion blur, a
        # brief profile -- and are bounded by their own guards (a 10-frame
        # interpolation between two real observations; MAX_COAST_FRAMES,
        # MIN_HITS_TO_COAST, the on-screen and collision tests, the shot-cut
        # test in `_coast_track_gaps`).
        #
        # NEGATIVE RESULT, 2026-09-18 -> 2026-09-21: 3a4bb18 refused every such
        # face here (`is_synthetic_face` -> return frame). That turned the
        # anti-flicker machinery into a flicker source: on every detector miss
        # the face popped back to the original for the length of the gap and
        # re-appeared when detection resumed, and with `temporal_detection: true`
        # in the live config that is the common case, not the edge case. If a
        # coast is ever seen painting onto background again, tighten the coast
        # guards in roop/tracker.py; do not refuse the class.

        from roop.face_util import align_crop

        destination_is_private = plate is not None and plate is not frame
        if plate is None:
            plate = frame

        # Captured BEFORE autorotate rebinds frame/plate/target_face, so the
        # outcome check at the end compares against the original geometry.
        _vs = None
        if getattr(roop.globals, 'verify_swap', False):
            _vs = self._verify_before(frame, target_face)

        # Count each target face processed (density = total_swaps / frames). A
        # lost increment under thread races is harmless for a coarse average.
        self.total_swaps += 1

        # Stage 11: where this face's nose and chin are, for roto zones pinned to a face. Taken
        # BEFORE autorotate rebinds the frame, so it is in the coordinates the zones were drawn in.
        if getattr(roop.globals, 'roto_polygons', None) and getattr(self._tls, 'roto_faces', None) is not None:
            from roop import roto_polygons as _roto
            _anc = _roto.face_anchors(target_face)
            if _anc is not None:
                self._tls.roto_faces.append((face_index, _anc))

        # Capture full-frame dimensions before any rotation rebind.
        # 'frame' may be reassigned to a smaller rotcutframe below when
        # autorotate_faces is active.  mask_ref_kps are always in the
        # original full-frame coordinate space, so the warp path needs these.
        orig_fh, orig_fw = frame.shape[:2]

        enhanced_frame = None
        # Set once the enhancer stabiliser has blended this face's crop (at the
        # first mask processor, else after the processor loop); never twice.
        _enh_stab_done = False
        # Mask output is 1 = restore target / 0 = generated face.  Keep the
        # observation so the later identity-detail pass cannot write source
        # marks through an occluder or a manually excluded region.
        _img_mask = None
        # inputface is assigned after pose computation below (supports source bank)
        inputface = None
        # Cleared per face: the swap net's mask is stashed per THREAD, so without
        # this a face whose swap produced no mask (a model without the output, or
        # the cross-frame batcher path) would inherit the previous face's mask on
        # the same worker and get trimmed to someone else's geometry.
        self._tls.swap_model_mask = None
        # Same reason: one face's silhouette reconciliation (roop.face_matte) must
        # never reach the next face's paste.
        self._tls.face_matte = None
        self._tls.face_matte_filled = False
        self._tls._last_rux_occ = None

        rotation_action = None
        applied_rotation_action = None
        remeasured_rotation = False
        engine = getattr(self._tls, 'stage2_stabilizer', None)
        if (engine is not None and isinstance(target_face, dict) and target_face.get('bbox') is not None
                and target_face.get('_stage2_track') is None and self._temporal_track_id(target_face) is None):
            tid = engine.associate(target_face['bbox'])
            if engine.observe_face(tid, target_face) is not None:
                target_face['_stage2_track'] = tid
        if isinstance(target_face, dict) and target_face.get('_stage2_reset'):
            tid = self._temporal_track_id(target_face)
            if tid is None:
                tid = target_face.get('_stage2_track')
            engine = getattr(self._tls, 'stage2_stabilizer', None)
            if engine is not None and target_face.get('_stage2_geometry'):
                engine.tracks.pop(tid, None)
            mask = self._cur_mask_stab()
            if tid is not None and getattr(mask, 'confidence_flow', False):
                mask.expire(self._cur_stab_t(), tid)
            hf = self._temporal_engine('hf_stabilizer')
            idx = getattr(self._tls, 'frame_idx', None)
            if tid is not None and idx is not None and hf is not None and hf.enabled:
                hf.expire(idx, tid)
        if roop.globals.autorotate_faces:
            rotation_action = self.rotation_action(target_face, frame)
            if (rotation_action is not None and self._temporal_mode
                    and getattr(self.options, 'stabilize_face', False)
                    and isinstance(target_face, dict)
                    and target_face.get('_track_id') is not None
                    and getattr(target_face, '_upright_rotation', None) == rotation_action):
                # Tracking already detected this face in the same upright
                # orientation. Keep its smoothed geometry for alignment and
                # still pass the turn to the output verification detector.
                applied_rotation_action = rotation_action
                rotation_action = None
            elif rotation_action is not None:
                (startX, startY, endX, endY) = target_face["bbox"].astype("int")
                width = endX - startX
                height = endY - startY
                offs = int(max(width, height) * 0.45)
                rotcutframe, startX, startY, endX, endY = self.cutout(frame, startX - offs, startY - offs, endX + offs, endY + offs)
                rotcutframe = self.apply_rotation(rotcutframe, rotation_action)
                # Cut the plate over the SAME box, so reads keep coming from the
                # original pixels once `frame` is rebound to the rotated cut.
                rotcutplate, _, _, _, _ = self.cutout(plate, startX, startY, endX, endY)
                rotcutplate = self.apply_rotation(rotcutplate, rotation_action)
                # GUARDED. This entered the SHARED FaceAnalysis instance with
                # no guard at all, which `lease_face_analyser` documents as the
                # caller's job ("without a pool it yields the single shared
                # instance -- caller serialises via the global lock"). On any
                # card big enough to pool, the lease hands each thread its own
                # context and the omission is invisible; with pooling OFF --
                # which `_auto_pool_defaults` does deliberately below 7GB -- two
                # worker threads could enter one TensorRT context at once. That
                # is the corruption the lock exists to prevent, and it was
                # reachable ONLY on small cards.
                with _gpu_guard(pooled=analysis_pooled(), owner='analysis'):
                    rotfaces = face_util.get_faces_detector_only(rotcutplate)
                rotface = self._match_rotated_face(
                    target_face, rotfaces, rotation_action,
                    endX - startX, endY - startY, startX, startY)
                # Only commit to the rotation if re-detection confirms it left
                # the face MORE upright. Without this the orientation heuristic
                # gets the last word, and a wrong call feeds the swapper an
                # upside-down crop -- an unrecognisable face, not a rough one.
                # The outcome gate re-measures the tilt after turning, which is
                # right for the single-frame heuristic and wrong for a
                # track-resolved roll: it scores against the very reading the
                # resolver exists to overrule. See roop.orientation.
                _resolved = self._resolved_roll(target_face) is not None
                if rotface is None or (not _resolved
                                       and not rotation_improves_upright(target_face, rotface)):
                    rotation_action = None
                else:
                    # Map rotface's coordinates back to full frame so the entire
                    # pipeline (canonicalize_face_alignment, paste_upscale, lip-sync,
                    # expression restore, occluder) runs seamlessly in full-frame
                    # space without stamping a hard rectangular cut-out box.
                    orig_cut_w = endX - startX
                    orig_cut_h = endY - startY
                    self._unrotate_face_to_parent(target_face, rotface, rotation_action,
                                                  orig_cut_w, orig_cut_h, startX, startY)
                    remeasured_rotation = True
                    applied_rotation_action = rotation_action
                    rotation_action = None
                    if _vs is not None:
                        _vs = self._verify_before(plate, target_face)

        # ── Model output size (inswapper uses 128 × 128) ─────────────────────
        stage4 = getattr(self, 'stage4_settings', None)
        if (stage4 is None or stage4.mode == 'legacy' or not any(
                p.processorname == 'mask_realityux' for p in self.processors)):
            stage4 = None
        stage4_bundle = None
        stage4_keep = None
        stage4_brush = None
        swap_p = next((p for p in self.processors if p.type == 'swap'), None)
        model_output_size = getattr(swap_p, 'model_output_size', 128)

        subsample_size = self.options.subsample_size
        # Ensure subsample_size is an integer multiple of model_output_size
        if subsample_size < model_output_size:
            subsample_size = model_output_size
        subsample_total = subsample_size // model_output_size

        # Align with the swap model's training template (ghost/simswap use
        # arcface_112_v1, hififace uses mtcnn_512; inswapper family = arcface).
        # M is carried through masks/paste/mouth-restore generically, so the
        # rest of the pipeline is template-agnostic.
        swap_template = getattr(swap_p, 'model_template', 'arcface')
        with _prof('alignment'):
            from roop.buffer_pool import get_crop_buffer
            crop_dst = get_crop_buffer(subsample_size)
            stable_matrix = None
            if not remeasured_rotation and isinstance(target_face, dict):
                template = target_face.get('_stabilized_template')
                if isinstance(template, (list, tuple)) and tuple(template) == (swap_template, subsample_size):
                    stable_matrix = target_face.get('_stabilized_affine')
                engine = getattr(self._tls, 'stage2_stabilizer', None)
                track = target_face.get('_stage2_track')
                if (stable_matrix is None and engine is not None and track in engine.tracks
                        and getattr(self.options, 'stabilize_face', False)
                        and getattr(self.options, 'stabilize_method', 'one_euro') == 'one_euro'):
                    from roop.face_util import estimate_norm
                    sar = float(getattr(roop.globals, 'video_sar', 1.0) or 1.0)
                    sar = sar if abs(sar - 1.0) > 0.005 else 1.0
                    raw = estimate_norm(engine.raw_kps(track), subsample_size, swap_template, sar=sar)
                    stable_matrix = engine.affine(track, raw, sar=sar)
            # The composed paste affine includes inverse roll, so alpha blending
            # returns to original target coordinates without a second resample.
            aligned_img, M, _alignment = canonicalize_face_alignment(
                plate, target_face, subsample_size, swap_template, dst=crop_dst,
                **({'matrix': stable_matrix} if stable_matrix is not None else {}))
        fake_frame = aligned_img
        target_face.matrix = M
        _seg_id = getattr(getattr(roop.globals, '_segment_spec', None), 'index', 0) or 0
        if self._stab_history is not None:
            _stab_track = self._temporal_track_id(target_face)
            if _stab_track is not None:
                self._stab_history.record_affine((_seg_id, _stab_track), M, self._cur_stab_t())
        _temporal_mgr = self._temporal_engine('temporal_identity')
        _temporal_tid = self._temporal_track_id(target_face)
        _quality_mgr = self._temporal_engine('temporal_quality')
        _quality_tid = (_seg_id, _temporal_tid) if _temporal_tid is not None else None
        _quality_frame_idx = getattr(self._tls, 'frame_idx',
                                     getattr(self._tls, 't', None))
        _quality_pre_decision = None
        _quality_post_decision = None
        if (_temporal_mgr is not None and _temporal_mgr.enabled
                and _temporal_tid is not None):
            _temporal_mgr.update_alignment(_temporal_tid, M)
        _target_appearance = None
        _appearance_engine = self._temporal_engine('target_appearance')
        if (_appearance_engine is not None and _appearance_engine.enabled):
            try:
                with _prof('lighting'):
                    _raw_appearance = analyze_target_appearance(aligned_img)
                    _target_appearance = _appearance_engine.update(
                        _temporal_tid, _raw_appearance,
                        confidence=getattr(target_face, 'det_score', 1.0),
                        motion=0.0)
            except Exception as e:
                bar_write(f"[ProcessMgr] target appearance analysis failed: {e}")
                _target_appearance = None
        # Stash the crop affine per-thread so the SAM2 mask engine can warp its
        # precomputed full-frame mask into this exact crop space (see process_mask).
        self._tls.cur_M = M

        # ── Shared landmark / pose computation ────────────────────────────────
        # tgt_yaw_deg / tgt_pitch_deg are the head's TRUE angles in degrees, and
        # they gate real behaviour: how far the mouth and eye restores fade out
        # (past ~25 deg the plate's mouth lands on the side of a turned face and
        # the plate's eyes land on the nose bridge — the doubled features people
        # report on profiles), and the pitch term of the mask router's score.
        #
        # They used to come from an EPnP fit to landmark_3d_68 mapped into crop
        # space, which was wrong in both directions and silently so:
        #
        #   * landmark_3d_68 is only loaded when one of four off-by-default
        #     features asks for it (see initialize), so in the DEFAULT
        #     configuration this whole block was skipped and both angles stayed
        #     0.0 — i.e. "perfectly frontal", for every face at every angle. The
        #     fades therefore never engaged and both restores composited at 100%
        #     onto 90-degree profiles.
        #   * when the model IS loaded, that fit reports yaw ~= 180 - true_yaw
        #     (measured -178.5 deg on a dead-frontal face, +100.2 at yaw 85) and
        #     pitch inverted and offset. max(|yaw|, |pitch|) is then always past
        #     the fade's end, so both restores were switched fully OFF instead.
        #
        # solve_pose_5pt answers the same question from the 5 arcface keypoints,
        # which EVERY detector engine here produces, and recovers the synthesised
        # pose to 0.0000 deg over the yaw 0-90 x pitch +/-40 grid. It is already
        # the project's canonical pose solver — the alignment crossfade and
        # nonfrontal_score both key on it — so this also stops the pipeline
        # holding two disagreeing opinions about which way a head is facing.
        import math as _math
        tgt_yaw_deg   = 0.0
        tgt_pitch_deg = 0.0
        _pose5 = (target_face.get('_stabilized_pose')
                  if not remeasured_rotation and isinstance(target_face, dict) else None)
        if _pose5 is None:
            _pose5 = solve_pose_5pt(getattr(target_face, 'kps', None))
        if _pose5 is not None:
            tgt_yaw_deg, tgt_pitch_deg = float(_pose5[0]), float(_pose5[1])
        try:
            target_face['_adaptive_yaw'] = tgt_yaw_deg
            target_face['_adaptive_pitch'] = tgt_pitch_deg
            target_face['_adaptive_roll'] = float(_pose5[2] if _pose5 is not None else _alignment['roll'])
        except Exception as _degrade_error:
            _swallowed("roop/ProcessMgr.py:5415", _degrade_error, "fallback continued")
            pass

        # ...and the same head with the JAW taken out, for the callers that are
        # asking how far it is TURNED rather than where its five points are.
        #
        # Two of those five points are the mouth corners, and a jaw is a moving
        # part, so solve_pose_5pt reads a dropped mouth as head pitch — measured
        # on a dead-frontal synthetic head, 0.0 deg closed rising to -28.0 deg at
        # full opening. That is deliberate for the hot path, but it is not
        # something a consumer can be "tuned around" if what it wants is the
        # head: the phantom pitch appears on ordinary talking frames, varies
        # continuously through a sentence, and (see _head_angles) can push a gate
        # the WRONG WAY on a head that really is turned.
        #
        # Lazy, and shared. The jaw solve is 84us against solve_pose_5pt's 11 —
        # nothing beside a masking stage of ~42ms, but not worth paying on frames
        # where nobody asks. Computed at most once per face.
        _jaw_pose, _jaw_done = None, False

        def _head_angles():
            """(yaw, pitch) of the head itself, jaw excluded.

            Falls back to the jaw-blind pair when the jaw solve declines (bad or
            missing keypoints), which is the previous behaviour exactly.
            """
            nonlocal _jaw_pose, _jaw_done
            if not _jaw_done:
                _jaw_done = True
                _jaw_pose = solve_pose_jaw_5pt(getattr(target_face, 'kps', None))
            if _jaw_pose is None:
                return tgt_yaw_deg, tgt_pitch_deg
            return float(_jaw_pose[0]), float(_jaw_pose[1])

        # The EPnP angles are kept for the source bank ALONE. Its stored source
        # poses are measured with the same estimate_pose/decompose_yaw_pitch
        # pair, so the convention error cancels in the yaw/pitch DIFFERENCE the
        # matcher actually uses. Re-pointing one side of that comparison at the
        # corrected angles — and not the other — would be the one change here
        # that made something worse.
        tgt_lm68_crop = None
        bank_yaw_deg   = 0.0
        bank_pitch_deg = 0.0
        try:
            if (hasattr(target_face, 'landmark_3d_68')
                    and target_face.landmark_3d_68 is not None):
                from roop.face_3d_recon import (
                    landmarks_to_crop_space, estimate_pose, decompose_yaw_pitch,
                )
                tgt_lm68_crop = landmarks_to_crop_space(target_face.landmark_3d_68, M)
                rvec, _ = estimate_pose(tgt_lm68_crop, subsample_size)
                ty, tp  = decompose_yaw_pitch(rvec)
                bank_yaw_deg   = _math.degrees(ty)
                bank_pitch_deg = _math.degrees(tp)
        except Exception as _degrade_error:
            _swallowed("roop/ProcessMgr.py:5469", _degrade_error, "fallback continued")
            pass   # landmarks unavailable — the source bank falls back to faces[0]

        # Publish this face's non-frontal score to the mask router NOW, at the
        # first point the pose is known. The verdict is not needed until
        # process_mask, a whole swap and enhance later; the gap is what lets
        # workers on neighbouring frames see each other's events instead of
        # racing, which is what removes the routing ripple on a moving face.
        #
        # Only when the routing can actually use it. observe() scores the face
        # and then takes a SHARED lock to log the event, per face per frame
        # across every worker — with the unwarped mask path off by default that
        # is contention on the hot path for a verdict nobody will ask for.
        if nonfrontal_routing_enabled():
            try:
                self._nonfrontal_router.observe(
                    getattr(target_face, 'kps', None), tgt_pitch_deg,
                    getattr(self._tls, 'frame_idx', None))
            except Exception as _degrade_error:
                _swallowed("roop/ProcessMgr.py:5487", _degrade_error, "fallback continued")
                pass   # the router re-scores in process_mask regardless

        # ── Option 1: Multi-angle source bank ────────────────────────────────
        # Select the source face whose pose best matches this target frame.
        # Falls back to faces[0] when the feature is off or poses are absent.
        # selected_src_idx is carried into 3D recon below so the two features
        # compose (recon warps the bank-selected face, not always face[0]).
        # Phase 5 uses the already-smoothed per-track record when temporal
        # replay supplied one. Direct image/preview calls compute the same
        # lightweight estimate from detector landmarks. This remains separate
        # from the legacy restore angles: the source bank also needs roll,
        # scale, proportions, expression, and confidence.
        target_pose_v5 = None
        # The V5 estimate is only useful to the opt-in source-bank path.  Keep
        # the default swap path free of even the small classical pose-solver
        # cost, while temporal replay still precomputes it for bank users.
        if getattr(self.options, 'use_source_bank', False):
            try:
                from roop.pose_source_selector import estimate_target_pose
                target_pose_v5 = estimate_target_pose(target_face, frame_shape=plate.shape)
            except Exception as _degrade_error:
                _swallowed("roop/ProcessMgr.py:5508", _degrade_error, "fallback continued")
                target_pose_v5 = None

        selected_src_idx = 0
        source_faceset = None
        pose_selection_v5 = None
        if 0 <= face_index < len(self.input_face_datas):
            fs = self.input_face_datas[face_index]
            source_faceset = fs
            if len(fs.faces) > 0:
                with _prof('faceset_lookup'):
                    canonical_idx = fs.canonical_face_index() if hasattr(fs, 'canonical_face_index') else 0
                    inputface = fs.faces[canonical_idx]   # default canonical face
            if (getattr(self.options, 'use_source_bank', False)
                    and len(fs.faces) > 1
                    and fs.face_poses is not None):
                if getattr(fs, 'format_version', 1) >= 2 and getattr(fs, 'faceset_metadata', None):
                    # V2 keeps the pose-specific embeddings and quality /
                    # lighting vectors in a compact index. The target lighting
                    # measurement is a crop and a few reductions only; no
                    # detector or neural inference is added to the video path.
                    try:
                        with _prof('lighting'):
                            target_lighting = fs.lighting_for_frame(plate, target_face['bbox'])
                    except Exception as _degrade_error:
                        _swallowed("roop/ProcessMgr.py:5531", _degrade_error, "fallback continued")
                        target_lighting = None
                    if (_temporal_mgr is not None and _temporal_mgr.enabled
                            and _temporal_tid is not None):
                        _temporal_mgr.update_lighting(_temporal_tid, target_lighting)
                    if target_pose_v5 is not None:
                        try:
                            previous_idx = target_face.get('_pose_v5_source_index')
                        except Exception as _degrade_error:
                            _swallowed("roop/ProcessMgr.py:5539", _degrade_error, "fallback continued")
                            previous_idx = None
                        with _prof('faceset_lookup'):
                            pose_selection_v5 = fs.select_pose_aware_reference(
                                target_pose_v5, appearance=target_lighting,
                                expression=target_pose_v5.expression,
                                previous_index=previous_idx)
                    if pose_selection_v5 is not None:
                        best_idx = pose_selection_v5.index
                    else:
                        # Defensive fallback for a malformed optional pose
                        # record. Keep the validated Phase 4 V2 selector.
                        with _prof('faceset_lookup'):
                            best_idx = fs.select_reference_index(
                                pose=(bank_yaw_deg, bank_pitch_deg),
                                appearance=target_lighting)
                else:
                    previous_src_idx = None
                    try:
                        previous_src_idx = target_face.get('_pose_v5_source_index')
                    except (AttributeError, KeyError, TypeError):
                        pass
                    with _prof('faceset_lookup'):
                        best_idx = fs.select_reference_index(
                            pose=(bank_yaw_deg, bank_pitch_deg),
                            previous_index=previous_src_idx
                        )
                # Phase 6 has already committed the source-bank transition in
                # the ordered replay. Reuse that decision in the swap worker;
                # never let this second selector call undo temporal hysteresis.
                try:
                    temporal_index = target_face.get('_temporal_source_index')
                except Exception as _degrade_error:
                    _swallowed("roop/ProcessMgr.py:5572", _degrade_error, "fallback continued")
                    temporal_index = None
                if (temporal_index is not None
                        and 0 <= int(temporal_index) < len(fs.faces)):
                    best_idx = int(temporal_index)
                selected_src_idx = best_idx
                inputface = fs.faces[best_idx]

        if inputface is None:
            return frame

        # Phase 13 pre-swap QC. This is intentionally made from state already
        # computed by the normal path. It can select a stable source or transform
        # for an isolated event, but never invokes an additional model on a normal
        # frame.
        if (_quality_mgr is not None and _quality_mgr.enabled
                and _quality_tid is not None):
            try:
                _quality_obs = make_observation(
                    face=target_face, image=aligned_img, matrix=M,
                    appearance=_target_appearance, source_index=selected_src_idx,
                    motion=target_face.get('_temporal_motion', 0.0),
                    confidence=target_face.get('_temporal_confidence',
                                               getattr(target_face, 'det_score', 1.0)))
                _quality_pre_decision = _quality_mgr.inspect(
                    _quality_tid, _quality_frame_idx, _quality_obs)
                if _quality_pre_decision.corrections:
                    target_face['_temporal_quality_pre'] = _quality_pre_decision.as_dict()
                if ('reselect_source' in _quality_pre_decision.corrections
                        and 0 <= face_index < len(self.input_face_datas)):
                    _stable_idx = _quality_pre_decision.previous_source_index
                    _fs = self.input_face_datas[face_index]
                    if (_stable_idx is not None and 0 <= int(_stable_idx) < len(_fs.faces)):
                        selected_src_idx = int(_stable_idx)
                        inputface = _fs.faces[selected_src_idx]
                if 'reuse_prior_transform' in _quality_pre_decision.corrections:
                    _stable_M = _quality_pre_decision.stable_transform
                    if _stable_M is not None:
                        _stable_M = np.asarray(_stable_M, dtype=np.float32).reshape(2, 3)
                        M = _stable_M
                        aligned_img = cv2.warpAffine(
                            plate, M, (subsample_size, subsample_size),
                            flags=cv2.INTER_CUBIC,
                            borderMode=cv2.BORDER_REPLICATE)
                        fake_frame = aligned_img
                        target_face.matrix = M
                        self._tls.cur_M = M
                if 'reuse_stable_color' in _quality_pre_decision.corrections:
                    _stable_appearance = _quality_mgr.stable_appearance(_quality_tid)
                    if _stable_appearance is not None:
                        _target_appearance = _stable_appearance
            except Exception as e:
                bar_write(f"[ProcessMgr] temporal quality pre-check failed: {e}")

        # ── 3D source pose matching ───────────────────────────────────────────
        # Warp the crop of the source-bank-SELECTED face (selected_src_idx) toward
        # the target pose. GATED to IMAGE-source swappers only (BlendSwap/UniFace,
        # embedding_mode == "image"): those consume a source CROP, so a pose-warped
        # crop can genuinely help. Embedding-based swappers (inswapper/ghost/
        # hyperswap/simswap) take a near pose-invariant identity vector — feeding
        # them an embedding re-extracted from a sheared/flipped crop only DEGRADES
        # identity, so recon is a deliberate no-op for them. Falls back to the first
        # cached crop (face_3d) when the selected index has no bank entry.
        _swap_is_image = (getattr(swap_p, 'embedding_mode', 'normed_emap') == 'image')
        _recon_face_data = None
        if _swap_is_image and 0 <= face_index < len(self.input_face_datas):
            _recon_fs = self.input_face_datas[face_index]
            _bank = getattr(_recon_fs, 'face_3d_bank', None)
            if _bank is not None and 0 <= selected_src_idx < len(_bank):
                _recon_face_data = _bank[selected_src_idx]
            if _recon_face_data is None:
                _recon_face_data = _recon_fs.face_3d
        # A good V2 pose match does not need an extra crop warp. Keep 3D recon
        # for insufficient/ambiguous source pose, inversion, steep rotation,
        # perspective risk, and low-confidence geometry. With V1 or no V2
        # selection, retain the established opt-in behaviour unchanged.
        recon_needed = (True if pose_selection_v5 is None
                        else bool(pose_selection_v5.needs_3d))
        if (getattr(self.options, 'use_3d_recon', False)
                and _swap_is_image
                and inputface is not None
                and _recon_face_data is not None
                and recon_needed):
            try:
                from roop.face_3d_recon import Face3DRecon, landmarks_to_crop_space
                from roop.face_util import get_first_face as _gff

                face_data = _recon_face_data
                src_crop_512 = face_data.get('src_crop')
                src_lm68_img = face_data.get('src_lm68')

                if src_crop_512 is not None and tgt_lm68_crop is not None:
                    src_M_512 = face_data.get('src_M')
                    if src_lm68_img is not None and src_M_512 is not None:
                        lm_512 = landmarks_to_crop_space(src_lm68_img, src_M_512)
                        src_lm68_crop = lm_512 * (subsample_size / 512.0)
                    else:
                        src_lm68_crop = np.full((68, 2), subsample_size / 2.0,
                                                dtype=np.float32)

                    recon = Face3DRecon.instance()
                    src_crop_ss = cv2.resize(src_crop_512, (subsample_size, subsample_size))
                    posed_crop = recon.get_posed_source_crop(
                        src_crop_ss, src_lm68_crop, tgt_lm68_crop,
                        img_size=subsample_size,
                    )
                    if _DEBUG_POSE_LOG:
                        try:
                            from roop.face_3d_recon import estimate_pose, decompose_yaw_pitch
                            sv, _ = estimate_pose(src_lm68_crop, subsample_size)
                            sy, sp = decompose_yaw_pitch(sv)
                            # Both sides in the EPnP convention, as above.
                            dy = bank_yaw_deg - _math.degrees(sy)
                            dp = bank_pitch_deg - _math.degrees(sp)
                            if abs(dy) > 15 or abs(dp) > 15:
                                bar_write(f"[3DRecon] pose correction: Δyaw={dy:+.1f}° Δpitch={dp:+.1f}°")
                        except Exception as _degrade_error:
                            _swallowed("roop/ProcessMgr.py:5687", _degrade_error, "fallback continued")
                            pass

                    with _gpu_guard(pooled=analysis_pooled(), owner='analysis'):  # re-detection on posed crop: lock-free when pooled
                        posed_face = _gff(posed_crop)
                    if (posed_face is not None
                            and getattr(posed_face, 'kps', None) is not None):
                        # Image-source swapper: feed it the POSE-MATCHED source
                        # crop. Re-derive the aligned source crops from posed_crop
                        # using the face re-detected ON that crop (so kps and image
                        # are in the same space), then drop the cached source blob
                        # so the swapper rebuilds from the new crop.
                        # NB: copy.copy() crashes on an insightface Face (its
                        # __getattr__ returns None for missing dunders → pickle/copy
                        # calls None); shallow-copy via the dict constructor.
                        from roop.face_util import _attach_source_crops
                        posed_input = type(inputface)(inputface)
                        posed_input['kps'] = posed_face.kps
                        _attach_source_crops(posed_input, posed_crop)
                        _blob_key = f"_srcblob_{getattr(swap_p, 'loaded_model_key', '')}"
                        try:
                            if _blob_key in posed_input:
                                del posed_input[_blob_key]
                        except Exception as _degrade_error:
                            _swallowed("roop/ProcessMgr.py:5710", _degrade_error, "fallback continued")
                            pass
                        inputface = posed_input
            except Exception as e:
                bar_write(f"[ProcessMgr] Pose-aware embedding failed: {e}")

        # Stage 0 (roop/stage0_preflight.py): the source's identity for every head-pose cell was frozen
        # before the first frame was read - pose-selected, blended and dial-offset - so for an armed
        # source this is a three-comparison lookup and the two live blocks below do not run. The table
        # answers only when the live path started from the very Face it was built from; anything that
        # re-selected the source upstream falls through to the live path untouched.
        _s0_face = None
        _s0 = getattr(self, '_stage0', None)
        if (_s0 is not None and not _swap_is_image and source_faceset is not None
                and inputface is not None):
            _s0_face = _s0.lookup(face_index, inputface, target_face)
            if _s0_face is not None:
                inputface = _s0_face

        # V2 holds identity vectors per yaw/pitch cell. Copy the selected source
        # before overriding its vector: source Face objects are shared by workers.
        if _s0_face is None and not _swap_is_image and source_faceset is not None:
            try:
                inputface = _stage0.pose_conditioned_input(inputface, source_faceset, target_face)
            except Exception as e:
                bar_write(f"[ProcessMgr] V2 pose embedding selection failed: {e}")

        # ── Pose-adaptive source routing (roop/source_portfolio.py) ──────────
        # Only when this source carries an angle portfolio (built from ITS OWN
        # faces - never the target's, which would swap the person onto
        # themselves). Pose comes from the target scan's frame LUT when it has
        # this face, else from the keypoints. Embedding-mode swappers only, the
        # same set the Identity Blender below serves.
        _angle_route = None
        _angle_portfolio = (getattr(source_faceset, 'angle_portfolio', None)
                            if source_faceset is not None else None)
        if (_angle_portfolio is not None and not _swap_is_image and inputface is not None
                and getattr(swap_p, 'embedding_mode', '') != 'cscs_dual'):
            _t_route = time.perf_counter_ns()
            try:
                _angle_route = self._route_source(_angle_portfolio, target_face)
                if _angle_route is not None:
                    inputface = _with_unit_embedding(inputface, _angle_route.embedding)
            except Exception as e:
                bar_write(f"[ProcessMgr] pose-adaptive source routing failed: {e}")
                _angle_route = None
            self._angle_route_stats.add(
                'routed' if _angle_route is not None else 'route_failed',
                time.perf_counter_ns() - _t_route)
            if _angle_route is not None:
                self._angle_route_stats.add(_angle_route.kind)
                self._angle_route_stats.add('pose_' + _angle_route.pose_from)

        # Identity Blender: latent blend + attribute offsets on the (already
        # pose-selected) unit ArcFace vector. Same copy-then-override contract
        # as the V2 block above. The raw embedding's norm is kept so the
        # converter-MLP swappers (which read `embedding`, not `normed_`) see
        # the magnitude they were trained on. cscs_dual reads its own
        # recognizers' vectors from a crop, a different space: skipped.
        _blend = getattr(self, '_identity_blend', None)
        if (_s0_face is None and _blend is not None and not _swap_is_image and inputface is not None
                and getattr(swap_p, 'embedding_mode', '') != 'cscs_dual'):
            try:
                # A keyframed recipe reads the frame: the 1-based UI frame (the render's clip-relative index
                # through the clip start, or the frame /api/preview is drawing) as a 0-based absolute index.
                _ui_frame = self._roto_frame_ui(getattr(self._tls, 'frame_idx', None))
                inputface = _stage0.blended_input(
                    inputface, _blend, source_faceset, target_face,
                    frame_index=None if _ui_frame is None else int(_ui_frame) - 1)
            except Exception as e:
                bar_write(f"[ProcessMgr] identity blend failed: {e}")

        # Stage 3 identity strength (roop/identity_strength.py): the vector the
        # swapper reads, slerped part of the way back to the target's own
        # identity (its track's mean when the pre-pass has one). 1.0 skips it.
        _id_strength = getattr(self, 'swap_identity_strength', 1.0)
        if (_id_strength < 0.999 and inputface is not None and not _swap_is_image
                and getattr(swap_p, 'embedding_mode', '') not in ('cscs_dual', 'none')):
            try:
                from roop.identity_strength import mixed_identity
                _mixed = mixed_identity(inputface, target_face, _id_strength,
                                        getattr(self, '_track_source_map', None))
                if _mixed is not None:
                    inputface = _with_unit_embedding(inputface, _mixed)
                    self._identity_strength_applied = getattr(self, '_identity_strength_applied', 0) + 1
            except Exception as e:
                bar_write(f"[ProcessMgr] identity strength failed: {e}")

        # ── Option 2: Target frontalization ──────────────────────────────────
        # Warp the aligned crop toward frontal before the swap, then apply
        # the inverse affine after the swap to restore the original pose.
        M_frontal = None
        aligned_for_swap = aligned_img   # may be replaced by frontalized version

        if (getattr(self.options, 'use_frontalization', False)
                and tgt_lm68_crop is not None
                and inputface is not None):
            try:
                ft_threshold = getattr(self.options, 'frontalization_threshold', 25.0)
                # This threshold only started meaning anything once the angles
                # became real. The old EPnP value reported ~180 - true_yaw, so
                # abs() cleared any sane threshold on EVERY face and a
                # dead-frontal head was frontalized too — a warp and a resample
                # to move a face that was already facing the camera.
                if abs(tgt_yaw_deg) > ft_threshold or abs(tgt_pitch_deg) > ft_threshold:
                    from roop.face_frontalize import frontalize_crop
                    # frontal_lm68=None → auto-computed via solvePnP re-projection
                    frontalized, M_frontal = frontalize_crop(
                        aligned_img, tgt_lm68_crop,
                    )
                    if M_frontal is not None:
                        aligned_for_swap = frontalized
                        # The target's own pose, not a delta — it was labelled
                        # as one, which was harmless while it printed a constant
                        # and misleading now that it tracks the head.
                        bar_write(f"[Frontalize] target yaw={tgt_yaw_deg:+.1f}° "
                                  f"pitch={tgt_pitch_deg:+.1f}° — frontalization applied")
            except Exception as e:
                bar_write(f"[ProcessMgr] Frontalization failed: {e}")

        fake_frame = aligned_for_swap

        # ── Warm-up dedup (roop.stab_dedup, docs/perf/stab_warmup.md) ─────────
        # The swap, the restorer and the mask net below are pure functions of
        # (frame, face, M): none of them reads a stabilizer's state (the kps and
        # landmark smoothing already happened in the tracking pre-pass). Only the
        # mask / enhancer / HF filters AFTER the seam carry state. A frame that
        # two neighbouring blocks both process (one as warm-up, one for real) is
        # therefore computed once: whoever gets there first publishes the raw
        # stage, the other takes it and replays its own filters on top.
        _raw_hit = None
        _raw_slot = None
        _raw_cache = self._stab_raw
        if (_raw_cache is not None and getattr(self._tls, 'temporal_block', False)
                and applied_rotation_action is None and rotation_action is None
                and M_frontal is None and aligned_for_swap is aligned_img
                and not (_quality_mgr is not None and _quality_mgr.enabled)):
            _raw_gi = getattr(self._tls, 'frame_idx', None)
            if _raw_gi is not None and _raw_cache.in_zone(int(_raw_gi)):
                _raw_state, _raw_obj = _raw_cache.acquire((
                    int(_raw_gi), int(face_index), int(selected_src_idx),
                    -1 if _temporal_tid is None else int(_temporal_tid),
                    np.ascontiguousarray(M, dtype=np.float32).tobytes()))
                if _raw_state == 'hit':
                    _raw_hit = _raw_obj
                    fake_frame = _raw_hit['fake_frame']
                    enhanced_frame = _raw_hit['enhanced_frame']
                    scale_factor = _raw_hit['scale_factor']
                    self._tls.swap_model_mask = _raw_hit['swap_model_mask']
                    _bp.count('stab.dedup.served')
                elif _raw_state == 'produce':
                    _raw_slot = _raw_obj
                    _bp.count('stab.dedup.produced')
                else:
                    _bp.count('stab.dedup.bypass')

        # Temporal Smart-Skip (Lossless Static Reuse):
        # When a near-static face is flagged REUSE_FLOW_WARP, bypass Swapper and Restorer
        # neural inference and warp the previous frame's final composited patch forward
        # using dense NVOFA optical flow.
        _smart_skip_reused = False
        _is_reuse_candidate = bool(
            (target_face.get('reuse_flow_warp', False) if isinstance(target_face, dict)
             else getattr(target_face, 'reuse_flow_warp', False))
        )
        if _is_reuse_candidate and _temporal_tid is not None:
            try:
                from roop.temporal_smart_skip import (
                    is_smart_skip_enabled, get_track_patch, get_dense_flow_warper, patch_is_reusable)
                if is_smart_skip_enabled():
                    _cur_fi = getattr(self._tls, 'frame_idx', None)
                    _exp_fi = (_cur_fi - 1) if _cur_fi is not None and _cur_fi > 0 else None
                    _prev_entry = get_track_patch(_temporal_tid, expected_frame_idx=_exp_fi)
                    if _prev_entry is not None and _prev_entry.get('patch') is not None:
                        _prev_patch = _prev_entry['patch']
                        if isinstance(_prev_patch, np.ndarray) and _prev_patch.size > 0:
                            _prev_aligned = _prev_entry.get('aligned_img')
                            if _prev_aligned is None or not (isinstance(_prev_aligned, np.ndarray) and _prev_aligned.size > 0):
                                _prev_aligned = _prev_patch
                            _warper = get_dense_flow_warper()
                            _flow = _warper.compute_dense_flow(aligned_img, _prev_aligned)
                            _warped_patch = _warper.warp(_prev_patch, _flow, target_shape=aligned_img.shape[:2])
                            fake_frame = _warped_patch
                            if _prev_entry.get('has_enhanced'):
                                enhanced_frame = _warped_patch
                        if _prev_entry.get('swap_model_mask') is not None:
                            try:
                                self._tls.swap_model_mask = _warper.warp(
                                    _prev_entry['swap_model_mask'], _flow, target_shape=aligned_img.shape[:2]
                                )
                            except (cv2.error, ValueError, TypeError, AttributeError):
                                pass
                        # Only a patch that was really warped forward counts as a reuse. This was set
                        # unconditionally, so an empty / non-array patch bypassed the swapper with nothing
                        # to put in its place and the Smart-Skip ratio would have counted it as saved work.
                        _smart_skip_reused = patch_is_reusable(_prev_entry)
                        scale_factor = float(_prev_entry.get('scale_factor', 0.0) or 0.0)
            except Exception as _exc:
                _swallowed('roop/ProcessMgr.py:smart_skip_warp', _exc, 'smart-skip warp failed; running full swap')

        # Stage 5B restorer chain. Restorer 2 (`restorer_2`) refines restorer 1's output rather than
        # redoing the swap crop, and the region expression restorer runs before the restorer at
        # `_expr_slot` (roop/expression_restorer.chain_slot); when no restorer follows it, it runs
        # after the temporal stabilisers below, as it always has.
        from roop import expression_restorer as _er
        _enh_chain_len = sum(1 for _q in self.processors if getattr(_q, 'type', None) == 'enhance')
        _expr_cfg = _er.config()
        _expr_slot = (_er.chain_slot(_expr_cfg.position, _enh_chain_len)
                      if _expr_cfg.active else None)
        _expr_done = False
        _enh_k = 0
        _enh_bypassed = False
        # What the restorer post-steps below (dark guard, Restore Ultra's recombine, far-eye damping, region
        # weights) and the HF stabiliser's residual take as "the swap". None = fake_frame, always, except when
        # the expression restorer ran BETWEEN two restorers: its edit lives only in the chain, and recombining
        # with the expression-less fake_frame put the swap's open eyes back (measured: blink hit 0.89 -> 0.06).
        _swap_ref = None
        for p in self.processors:
            if getattr(p, 'type', None) == 'enhance':
                if (_expr_slot == _enh_k and not _smart_skip_reused and _raw_hit is None
                        and fake_frame is not None):
                    if enhanced_frame is not None:
                        enhanced_frame = self._restore_expression(
                            enhanced_frame, aligned_img, target_face,
                            self._kps_in_crop(target_face, M, enhanced_frame, fake_frame))
                        _swap_ref = (enhanced_frame if enhanced_frame.shape[:2] == fake_frame.shape[:2]
                                     else cv2.resize(enhanced_frame, (fake_frame.shape[1], fake_frame.shape[0]),
                                                     interpolation=cv2.INTER_AREA))
                    else:
                        fake_frame = self._restore_expression(
                            fake_frame, aligned_img, target_face,
                            self._kps_in_crop(target_face, M, fake_frame, fake_frame))
                    _expr_done = True
                _enh_k += 1
            if p.type == 'swap':
              if _smart_skip_reused:
                self._count_stage3('smart_skip_faces')
                continue          # Swapper bypassed by Temporal Smart-Skip
              if _raw_hit is not None:
                continue          # served by the neighbouring block (roop.stab_dedup)
              self._count_stage3('neural_inferences')
              with _prof('swap'):
                # A composite swapper (realswap) crops its SECOND net straight
                # from the plate rather than from this crop, which saves the
                # second net a resample on its input. Only safe while this crop
                # is still a plain align_crop of the plate: pixel boost imploded
                # into interleaved tiles has no plate-space equivalent, and a
                # frontalized crop has been warped after alignment. Both default
                # off. `is` and not `==`: frontalization returns a new array.
                _usable_ctx = (subsample_total == 1
                               and subsample_size == model_output_size
                               and aligned_for_swap is aligned_img)
                if hasattr(p, 'set_plate_context'):
                    p.set_plate_context(plate, M, _usable_ctx)
                if target_face is not None:
                    try:
                        target_face.plate_ctx = (plate, M) if _usable_ctx else None
                    except Exception as _degrade_error:
                        _swallowed("roop/ProcessMgr.py:5784", _degrade_error, "fallback continued")
                        pass
                subsample_frames = self.implode_pixel_boost(aligned_for_swap, model_output_size, subsample_total)
                # Only skip the global GPU lock when THIS processor owns a real
                # SessionPool (per-thread TRT contexts). Without one, concurrent
                # threads would share a single non-thread-safe TensorRT context
                # and corrupt/hang the CUDA context.
                _pooled = getattr(p, 'pool', None) is not None
                # Per-tile masks from nets that emit one (hififace, hyperswap).
                # None when the net has no mask output, or on the cross-frame
                # batcher path — that coalesces tiles from several worker threads
                # into one inference, so a mask cannot be attributed back to a
                # request without changing the batcher's contract. Losing the mask
                # there costs the old behaviour, not correctness.
                _swap_masks = None
                if self._swap_batcher is not None and hasattr(p, 'RunBatchMulti'):
                    # Cross-frame batching: submit every tile to the batcher (which
                    # coalesces them with crops from other worker threads), then
                    # collect. The batcher thread holds the GPU guard.
                    tiles = list(subsample_frames)
                    for _ in range(0, self.options.num_swap_steps):
                        handles = [self._swap_batcher.submit(inputface, target_face,
                                   self.prepare_crop_frame(t, p)) for t in tiles]
                        tiles = [self.normalize_swap_frame(self._swap_batcher.wait(h), p)
                                 for h in handles]
                    swap_result_frames = tiles
                elif (_BATCH_SWAP and len(subsample_frames) > 1
                      and hasattr(p, 'RunBatch')
                      and int(getattr(self, '_runtime_swap_tile_batch_size',
                                     len(subsample_frames)) or 1) > 1):
                    # Batch pixel-boost tiles in bounded chunks.  A single
                    # giant batch can be slower or exceed the model's working
                    # set, while a batch of one is the sequential fallback.
                    # Chunking also keeps output order and mask attribution
                    # explicit instead of relying on a model-specific batch
                    # width.
                    tiles = list(subsample_frames)
                    _batch_cap = max(2, min(
                        len(tiles), int(getattr(
                            self, '_runtime_swap_tile_batch_size', len(tiles)))))
                    for _ in range(0, self.options.num_swap_steps):
                        next_tiles = []
                        collected_masks = []
                        all_masks = True
                        for _start in range(0, len(tiles), _batch_cap):
                            chunk = tiles[_start:_start + _batch_cap]
                            prepared = [self.prepare_crop_frame(t, p)
                                        for t in chunk]  # CPU
                            with _gpu_guard(pooled=_pooled, owner='swap'):
                                outs = p.RunBatch(inputface, target_face,
                                                   prepared)
                            _m = (p.take_masks()
                                  if hasattr(p, 'take_masks') else None)
                            if _m is not None and len(_m) == len(outs):
                                collected_masks.extend(_m)
                            else:
                                all_masks = False
                            next_tiles.extend(
                                self.normalize_swap_frame(o, p) for o in outs)
                        tiles = next_tiles
                        if all_masks and len(collected_masks) == len(tiles):
                            _swap_masks = collected_masks
                        else:
                            _swap_masks = None
                    swap_result_frames = tiles
                else:
                    swap_result_frames = []
                    _tile_masks = []
                    for sliced_frame in subsample_frames:
                        _m = None
                        for _ in range(0, self.options.num_swap_steps):
                            sliced_frame = self.prepare_crop_frame(sliced_frame, p)   # CPU
                            with _gpu_guard(pooled=_pooled, owner='swap'):
                                sliced_frame = p.Run(inputface, target_face, sliced_frame)
                            # Collected every step, so the mask that survives is
                            # the LAST pass's — the one that made this pixel data.
                            _got = p.take_masks() if hasattr(p, 'take_masks') else None
                            if _got:
                                _m = _got[0]
                            sliced_frame = self.normalize_swap_frame(sliced_frame, p)  # CPU
                        swap_result_frames.append(sliced_frame)
                        _tile_masks.append(_m)
                    if _tile_masks and all(m is not None for m in _tile_masks):
                        _swap_masks = _tile_masks
                if hasattr(p, 'clear_plate_context'):
                    # Before anything can return early below. Left set, this
                    # thread's NEXT face would be composited against this face's
                    # plate crop.
                    p.clear_plate_context()
                if target_face is not None:
                    try:
                        if hasattr(target_face, 'plate_ctx'):
                            target_face.plate_ctx = None
                    except Exception as _degrade_error:
                        _swallowed("roop/ProcessMgr.py:5877", _degrade_error, "fallback continued")
                        pass
                fake_frame = self.explode_pixel_boost(swap_result_frames, model_output_size, subsample_total, subsample_size)
                fake_frame = fake_frame.astype(np.uint8)
                try:
                    from roop import watchdog
                    _cur_fidx = getattr(self._tls, 'frame_idx', None)
                    _cur_bbox = getattr(target_face, 'bbox', None) if not isinstance(target_face, dict) else target_face.get('bbox')
                    watchdog.update_breadcrumb(
                        model_name=getattr(p, 'processorname', getattr(p, 'name', 'swapper')),
                        input_shape=getattr(fake_frame, 'shape', None),
                        input_dtype=str(getattr(fake_frame, 'dtype', 'uint8')),
                        bbox=_cur_bbox,
                    )
                    watchdog.check_tensor(fake_frame, model_name=getattr(p, 'processorname', getattr(p, 'name', 'swapper')), frame_idx=_cur_fidx, bbox=_cur_bbox)
                    watchdog.check_vram_pressure(threshold_ratio=0.92)
                except Exception:
                    pass

                # Reassemble the model's own face mask over the same tiling, into
                # the crop's coordinates, so paste_upscale can trim to it. Stashed
                # on self because the paste happens well below this loop.
                #
                # The tiles are an INTERLEAVED subsample of the crop, not
                # contiguous blocks, so each tile's mask covers the whole face at
                # 1/n resolution and the same transpose that reassembles the image
                # reassembles the mask. With the default settings there is exactly
                # one tile and this is a reshape of a single 256² mask.
                self._tls.swap_model_mask = None
                if _swap_masks:
                    try:
                        self._tls.swap_model_mask = self._explode_mask(
                            _swap_masks, model_output_size, subsample_total, subsample_size)
                    except Exception as e:
                        bar_write(f"[ProcessMgr] swap mask reassembly failed: {e}")
                
                # Dynamic color tone correction: transfer target crop's skin tone
                # and lighting highlights/shadows to the swapped face.
                if stage4 is None:
                    try:
                        with _prof('lighting'):
                            fake_frame = self.apply_color_transfer(
                                fake_frame, aligned_img, appearance=_target_appearance)
                    except Exception as e:
                        bar_write(f"[ProcessMgr] Face color transfer failed: {e}")
                
                scale_factor = 0.0
                # ── Defrontalize after swap (Option 2) ────────────────────────
                if M_frontal is not None:
                    try:
                        from roop.face_frontalize import defrontalize_crop
                        fake_frame = defrontalize_crop(fake_frame, M_frontal)
                        # The net's own mask was produced from the FRONTALIZED
                        # crop too; left in frontal space it would trim the
                        # paste to a face that is not where this one is.
                        _mm = getattr(self._tls, 'swap_model_mask', None)
                        if _mm is not None:
                            self._tls.swap_model_mask = defrontalize_crop(
                                np.ascontiguousarray(_mm), M_frontal)
                    except Exception as e:
                        bar_write(f"[ProcessMgr] Defrontalization failed: {e}")
                # ── Stage 3 dense piecewise warp (roop/dense_warp.py) ─────────
                # The swap crop's own 68 landmarks moved onto the target's, inside
                # the crop, after the swap (the 5-point input stays). Gated to
                # 40-75 deg turns and open mouths; the net's mask follows the warp.
                if getattr(self, 'dense_piecewise_warp', False) and target_face is not None and fake_frame is not None:
                    try:
                        from roop import dense_warp as _dw
                        from roop.face_analyser import face_yaw_pitch
                        from roop.face_util import lease_face_analyser
                        _dw_yaw, _ = face_yaw_pitch(target_face)
                        with lease_face_analyser() as _dw_fa:
                            _dw_model = (getattr(_dw_fa, 'lm68_model', None)
                                         or getattr(_dw_fa, 'models', {}).get('landmark_3d_68'))
                            _dw_res = (_dw.warp_swap_crop(fake_frame, aligned_img, target_face, M, _dw_model,
                                                          _dw_yaw, getattr(self, 'swap_contour_morph', 1.0))
                                       if _dw_model is not None else None)
                        if _dw_res is not None and _dw_res.applied:
                            fake_frame = _dw_res.image
                            _mm = getattr(self._tls, 'swap_model_mask', None)
                            if _mm is not None and _mm.shape[:2] == fake_frame.shape[:2]:
                                self._tls.swap_model_mask = cv2.remap(
                                    np.ascontiguousarray(_mm), _dw_res.maps[0], _dw_res.maps[1],
                                    cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                    except Exception as e:
                        bar_write(f"[ProcessMgr] dense piecewise warp failed: {e}")
            elif p.type == 'mask':
                if _raw_slot is not None:
                    # THE SEAM, before the first mask processor. Swap and enhance
                    # are state-free and are all that is shared; process_mask
                    # applies this block's MaskStabilizer INSIDE itself (dense
                    # maskers), so what it returns is already filtered and must
                    # never cross blocks. Publish copies before anything below
                    # can touch these arrays.
                    _raw_cache.publish(_raw_slot, {
                        'fake_frame': fake_frame, 'enhanced_frame': enhanced_frame,
                        'scale_factor': scale_factor,
                        'swap_model_mask': getattr(self._tls, 'swap_model_mask', None)})
                    _raw_slot = None
                # Profile ghost F2b: the enhancer stabiliser blends the enhanced
                # crop HERE, after the stateless raw cache took its copy and
                # before any mask composites plate pixels into it. Blended after
                # the composite (as it was), its history carried the plate
                # wherever a mask kept it, and every change in face ownership
                # read to its structure release as moved structure.
                if (not _enh_stab_done and enhanced_frame is not None
                        and os.environ.get('ROOP_ENH_STAB_PREMASK', '1') != '0'):
                    enhanced_frame, _enh_stab_done = self._stabilize_enhanced(
                        enhanced_frame, target_face, rotation_action)
                # Keep the pre-mask crops: if the temporal filter changes the
                # weight field, rebuild the composite from the same raw inputs
                # instead of filtering an already-composited result twice.
                if stage4 is not None and p.processorname == 'mask_realityux':
                    from roop.mask_engine import SIZE, anatomy, build_mask
                    from roop.procmgr_masking import _stamp_occlusion_state
                    matrix = M * (SIZE / aligned_img.shape[1])
                    boundary, taper = anatomy(getattr(target_face, 'landmark_2d_106', None),
                                              target_face.kps, matrix, _head_angles()[0])
                    with _prof('mask'), _gpu_guard(pooled=getattr(p, 'pool', None) is not None, owner='mask'):
                        xseg_keep, labels = p.RunLayers(aligned_img)
                    self._tls._last_rux_occ = (id(target_face), getattr(self._tls, 'frame_idx', None),
                                               xseg_keep)
                    _stamp_occlusion_state(target_face, xseg_keep, matrix)
                    mask_stab = self._cur_mask_stab()
                    track = _temporal_tid
                    if track is None:
                        track = target_face.get('_stage2_track')
                    stabilize = None
                    if (track is not None and self._stab_active and mask_stab is not None
                            and rotation_action is None):
                        # A distinct layer key retains separate histories. The
                        # stabilizer shares photometric flow for this guide.
                        def stabilize(layer, keep):
                            key = ('stage4_' + layer, track)
                            return mask_stab.apply(keep, target_face.kps, self._cur_stab_t(),
                                                   guide=aligned_img, track_id=key)
                    with _prof('stage4_mask'):
                        stage4_bundle = build_mask(
                            1.0 - xseg_keep, labels, boundary, taper=taper,
                            preserve=stage4.preserve, erode_dilate=stage4.erode_dilate,
                            border_fade=stage4.border_fade, gaussian_blur=stage4.gaussian_blur,
                            occluder_size=stage4.occluder_size, stabilize=stabilize)
                    _img_mask = 1.0 - stage4_bundle.final_alpha
                    continue

                _pre_mask_fake = fake_frame
                _pre_mask_enhanced = enhanced_frame
                self._tls.stage2_mask_done = False
                with _prof('mask'), _gpu_guard(pooled=getattr(p, 'pool', None) is not None, owner='mask'):  # mask: lock-free when pooled
                    # Defer both target composites until the mask stabilizer has
                    # finished. Otherwise the raw composites are immediately
                    # discarded and rebuilt below with the filtered mask. This
                    # preserves the exact emitted pixels while removing two
                    # full-crop blend passes on the stabilized path.
                    fake_frame, _img_mask = self.process_mask(
                        p, aligned_img, fake_frame, orig_frame=plate,
                        target_face=target_face, M=M, tgt_pitch_deg=tgt_pitch_deg,
                        rotation_action=rotation_action, region=region,
                        defer_composite=True)
                    if enhanced_frame is not None:
                        # Same mask, different target — every input it is derived
                        # from is identical here, so recomputing it (engine call,
                        # landmark hull, mouth mask, blurs) would be pure waste.
                        enhanced_frame, _ = self.process_mask(p, aligned_img, enhanced_frame, orig_frame=plate, target_face=target_face, M=M, tgt_pitch_deg=tgt_pitch_deg, reuse_mask=_img_mask, region=region, defer_composite=True)
                    # Profile ghost F1: every mask above is cut to the TARGET's
                    # silhouette. Built once per face, at the first engine that can
                    # segment (it reuses that engine's XSeg of the plate), and
                    # applied to every engine's mask below.
                    _fm = None
                    if stage4 is None and _img_mask is not None and rotation_action is None:
                        with _prof('face_matte'):
                            _fm = self._face_matte_for(p, aligned_img, _pre_mask_fake,
                                                       target_face, M, _head_angles)
                _ms = self._cur_mask_stab()
                if (self._stab_active and _ms is not None and _img_mask is not None
                        and rotation_action is None and not self._tls.stage2_mask_done):
                    with _prof('stabilize'):
                        _mask_tid = self._temporal_track_id(target_face)
                        if getattr(_ms, 'confidence_flow', False):
                            if _mask_tid is None and isinstance(target_face, dict):
                                _mask_tid = target_face.get('_stage2_track')
                            _mask_tid = (p.processorname, _mask_tid) if _mask_tid is not None else None
                        _img_mask = _ms.apply(
                            _img_mask, target_face.kps, self._cur_stab_t(),
                            guide=aligned_img,
                            track_id=_mask_tid)
                # Stage 11 inclusion zones: where the user has drawn "swap here", the occluder mask
                # (1 = restore the plate) is cancelled before it is composited. Frame-space geometry
                # warped into this crop by the same affine the swap used; skipped under autorotate,
                # where the frame the zone was drawn on is not the frame this crop came from.
                if (_img_mask is not None and rotation_action is None
                        and getattr(roop.globals, 'roto_polygons', None)):
                    try:
                        from roop import roto_polygons as _roto
                        _inc = _roto.inclusion_for_crop(
                            roop.globals.roto_polygons, (orig_fh, orig_fw), aligned_img.shape[:2], M,
                            self._roto_frame_ui(getattr(self._tls, 'frame_idx', None)),
                            faces=[a for a in (getattr(self._tls, 'roto_faces', None) or [])
                                   if a[0] == face_index] or None)
                        if _inc is not None:
                            _im = np.asarray(_img_mask, dtype=np.float32)
                            if _inc.shape != _im.shape[:2]:
                                _inc = cv2.resize(_inc, (_im.shape[1], _im.shape[0]), interpolation=cv2.INTER_LINEAR)
                            _img_mask = _im * (1.0 - (_inc if _im.ndim == 2 else _inc[:, :, None]))
                    except Exception as _degrade_error:
                        _swallowed("roop/ProcessMgr.py:roto_inclusion", _degrade_error,
                                   "inclusion zone skipped for this face")
                # Hand the swap what its own face covers (region B), and give the
                # target-only strip (region A) background instead of the target's
                # face. The fill lands on the raw crops once; later engines see it
                # through the composite.
                if _fm is not None and _fm.active and _img_mask is not None:
                    _img_mask = _fm.keep(_img_mask)
                    if not self._tls.face_matte_filled:
                        self._tls.face_matte_filled = True
                        _pre_mask_fake = _fm.fill(_pre_mask_fake)
                        if _pre_mask_enhanced is not None:
                            _pre_mask_enhanced = _fm.fill(_pre_mask_enhanced)
                # The mask calls above deliberately returned the raw targets.
                # Composite exactly once per target, after optional temporal
                # filtering, so no quality path observes the pre-filter mask.
                if stage4 is not None and _img_mask is not None:
                    from roop.mask_engine import fit_mask
                    extra_keep = fit_mask(_img_mask)
                    stage4_keep = (extra_keep if stage4_keep is None else
                                   np.maximum(stage4_keep, extra_keep))
                if stage4 is None and _img_mask is not None:
                    fake_frame = self._composite_mask(
                        _img_mask, aligned_img, _pre_mask_fake)
                    if _pre_mask_enhanced is not None:
                        enhanced_frame = self._composite_mask(
                            _img_mask, aligned_img, _pre_mask_enhanced)
                    try:
                        from roop import watchdog
                        _cur_fidx = getattr(self._tls, 'frame_idx', None)
                        _yield_rec = getattr(self._tls, '_occ_yielded_to_rux', None)
                        _is_occ_yield = (
                            getattr(p, 'processorname', None) == 'mask_occluder'
                            and _yield_rec is not None
                            and target_face is not None
                            and _yield_rec[0] == id(target_face)
                            and _yield_rec[1] == _cur_fidx
                        )
                        if _is_occ_yield:
                            self._tls._occ_yielded_to_rux = None
                        else:
                            # One baseline per face AND per mask processor: its track id, else its
                            # coarse bbox cell. The occluder is injected after the face-mask engine,
                            # so every face passes through here twice per frame with masks of
                            # different resolution; sharing a baseline compared one against the other.
                            _wd_key = self._temporal_track_id(target_face)
                            if _wd_key is None:
                                _bb = getattr(target_face, 'bbox', None)
                                _wd_key = (('bbox',) + tuple(int(v) // 64 for v in _bb[:2])
                                           if _bb is not None else ('face', face_index))
                            watchdog.check_mask_geometry(
                                _cur_fidx if _cur_fidx is not None else 0, _img_mask,
                                stream_key=(_wd_key, face_index, getattr(p, 'processorname', None)),
                                engine=getattr(p, 'processorname', None))
                    except Exception:
                        pass
                if self._stab_history is not None and _img_mask is not None:
                    _stab_track = self._temporal_track_id(target_face)
                    if _stab_track is not None:
                        self._stab_history.record_mask(
                            (_seg_id, _stab_track),
                            _img_mask, self._cur_stab_t())
                if any(getattr(_p, 'processorname', None) == 'adaptive_enhancer'
                       for _p in self.processors):
                    try:
                        target_face['_adaptive_metrics'] = evaluate_face_frame(
                            target_face, aligned_img, appearance=_target_appearance,
                            occlusion=(float(np.asarray(_img_mask).mean())
                                       if _img_mask is not None else 0.0),
                            identity_detail_required=(float(getattr(
                                roop.globals, 'identity_detail_strength', 0.0) or 0.0) > 0.0))
                    except Exception as e:
                        bar_write(f"[ProcessMgr] adaptive face metrics failed: {e}")
            elif (p.type == 'enhance'
                  and getattr(self, '_enhance_gate', None) is not None
                  and _temporal_tid is not None
                  and self._enhance_gate.should_skip(
                      target_face,
                      (_seg_id, _temporal_tid))):
                # Face too small for a 512 restoration to survive the paste back
                # down: leave `enhanced_frame` as it is (None unless an earlier
                # restorer produced one) so the swap crop itself is pasted. This
                # is the same state "no enhancer selected" already produces, so
                # every stage below that tests `enhanced_frame is not None` is
                # already correct. Counted and printed at the end of the render.
                pass
            else:
                if _smart_skip_reused:
                    continue      # Restorer bypassed by Temporal Smart-Skip
                if _raw_hit is not None:
                    continue      # served by the neighbouring block (roop.stab_dedup)
                if _enh_bypassed and p.type == 'enhance':
                    continue      # restorer 1 handed this small face the DoG unsharp; do not sharpen it twice
                # Restorer 2 takes restorer 1's output (at its own, possibly larger, size), so the
                # second network refines the first instead of overwriting it with a fresh restore.
                _chain_in = enhanced_frame if (p.type == 'enhance' and enhanced_frame is not None
                                               and fake_frame is not None) else None
                _src_crop = fake_frame if _chain_in is None else _chain_in
                _k_in = 1.0 if _chain_in is None else _chain_in.shape[1] / float(fake_frame.shape[1])
                # Pooled (no global lock) ONLY when this enhancer built its own
                # SessionPool (e.g. RestoreFormer++). Enhancers without a pool
                # (GFPGAN/GPEN/CodeFormer/DMDNet) must take the global lock, or
                # concurrent threads corrupt/hang their single TensorRT context.
                # ── Enhancer alignment ────────────────────────────────────────
                # The restorers learned their priors on FFHQ-aligned 512 faces,
                # but the crop they get is whatever the SWAPPER's template
                # produced, because the enhancer reuses the swap crop. Off by
                # ~17% in scale and 31 px in eye height for the inswapper
                # family; see Enhance_CodeFormer.model_template for the table.
                #
                # A single affine takes the swap crop into the enhancer's own
                # space and another brings the result back, so nothing
                # downstream has to know: `enhanced_frame` stays registered to
                # the swap crop at `scale_factor`, exactly as before.
                #
                # Opt-in, because two extra warps means two extra resampling
                # passes, and whether the better-matched prior is worth that is
                # a judgement to make on real footage rather than on paper.
                _tmpl = getattr(p, 'model_template', None)
                # `force_align` is a per-processor OVERRIDE of the global
                # `enhancer_align` opt-in, for profiles whose finishing stages
                # are keyed to their template's own landmark coordinates and are
                # therefore only correct on a crop genuinely in that space --
                # GPEN Ultimate and Restore Ultra. For every other restorer the
                # attribute is absent and this reads exactly as it did before.
                _force_align = getattr(p, 'force_align', False)
                _realign = bool(_tmpl and _tmpl != swap_template
                                and (roop.globals.enhancer_align or _force_align))
                _A = None
                enh_input = _src_crop
                if _realign:
                    try:
                        _ss = _src_crop.shape[1]
                        _M_e = estimate_norm(target_face.kps, _ss, mode=_tmpl)
                        # M maps the frame onto the swap crop; a chained (larger) crop is the same
                        # similarity scaled by _k_in.
                        _A = _compose_affine(_M_e, _invert_affine(np.asarray(M, np.float64) * _k_in))

                        # The FFHQ framing is WIDER than every swap template, so
                        # a straight warp of the swap crop leaves a ring the
                        # crop simply does not contain — measured 27.8% of the
                        # destination for the inswapper family (a 38 px border
                        # on each side of a 512 box), 44.6% for blendswap's.
                        # Filling that with replicated edge pixels would hand
                        # the restorer a correctly-framed face inside a thick
                        # smear, which is the same out-of-distribution input
                        # this is supposed to remove.
                        #
                        # So the ring comes from the PLATE. The original frame
                        # has real hair, neck and background out there; only the
                        # face itself needs to be the swapped version. Warp both
                        # and composite on the swap crop's own footprint.
                        _ctx = cv2.warpAffine(plate, _M_e, (_ss, _ss),
                                              flags=cv2.INTER_CUBIC,
                                              borderMode=cv2.BORDER_REPLICATE)
                        _sw = cv2.warpAffine(_src_crop, _A, (_ss, _ss),
                                             flags=cv2.INTER_CUBIC,
                                             borderMode=cv2.BORDER_REPLICATE)
                        _cov = cv2.warpAffine(
                            np.full(_src_crop.shape[:2], 255, np.uint8), _A,
                            (_ss, _ss), flags=cv2.INTER_NEAREST,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                        # Feather the join so the restorer does not see a hard
                        # rectangular edge, which is a strong enough feature for
                        # a GAN prior to try to reproduce.
                        _cov = cv2.GaussianBlur(_cov, (0, 0), sigmaX=2)
                        _cov = (_cov.astype(np.float32) / 255.0)[:, :, None]
                        enh_input = (_sw.astype(np.float32) * _cov
                                     + _ctx.astype(np.float32) * (1.0 - _cov)
                                     ).astype(np.uint8)
                    except Exception as e:
                        bar_write(f"[ProcessMgr] enhancer re-align failed: {e}")
                        _A, enh_input = None, _src_crop

                # `self_excluding` means the processor routes every session
                # call through enhance_common.exclusive -- a pool lease when it
                # has a pool, its own lock over its single session when it does
                # not -- so no context of its is ever entered twice at once.
                # That is the ONLY guarantee this stage lock provides, and it
                # was being held across the whole of Run(): for the look-filter
                # restorers the network is a small minority of that (GPEN 256
                # Pro measured 4.3 ms of GPU inside 39.0 ms of call), so the
                # stage was serialising ~89% pure host work and did not scale
                # past one face at a time. See enhance_common.exclusive.
                #
                # Absent the attribute, fall back to the old test so an
                # unconverted processor keeps exactly its previous behaviour.
                _enh_excl = getattr(p, 'self_excluding', None)
                if _enh_excl is None:
                    _enh_excl = getattr(p, 'pool', None) is not None

                from roop.smart_restorer_bypass import should_bypass_restorer, apply_dog_unsharp_mask
                _swap_proc = next((proc for proc in self.processors if getattr(proc, 'type', None) == 'swap'), None)
                _swap_m = getattr(self.options, 'swap_model', None) or getattr(_swap_proc, 'loaded_model_key', None)
                _bypass_toggle = getattr(self.options, 'auto_bypass_restorer_native_swap', False) or (
                    getattr(getattr(roop.globals, "CFG", None), "auto_bypass_restorer_native_swap", False)
                )
                if should_bypass_restorer(target_face, _swap_m, p, enabled=_bypass_toggle, max_height_px=320.0):
                    # Its own row: with the bypass on, most faces of a 720p clip
                    # never reach the restorer network, and without this the
                    # stage table had no enhancer row at all.
                    with _prof('enhance_bypass'):
                        enhanced_frame = apply_dog_unsharp_mask(enh_input)
                    scale_factor = 1.0
                    _enh_bypassed = True
                    self._restorer_bypasses = getattr(self, '_restorer_bypasses', 0) + 1
                else:
                    with _prof('enhance'), _gpu_guard(pooled=_enh_excl, owner='enhance'):
                        _fs = self.input_face_datas[face_index] if (0 <= face_index < len(self.input_face_datas)) else (self.input_face_datas[0] if self.input_face_datas else None)
                        # The crop and the frame->crop similarity travel on a PRIVATE shallow
                        # view of the face. They used to be written onto the shared Face and
                        # reset after Run(): a Face reachable from two workers (cached /
                        # gap-filled tracks) could read the other worker's crop, and an
                        # exception inside Run() skipped the reset and left a stale crop
                        # and matrix on the face for every later reader.
                        _enh_face = target_face
                        if target_face is not None:
                            try:
                                _use_ctx = bool(_realign and '_ctx' in locals() and _ctx is not None)
                                # The frame->aligned_img similarity: landmarks on this face are
                                # FRAME pixels, so any enhancer-side mouth/occlusion work needs it.
                                _enh_face = _face_view_for_enhancer(
                                    target_face, _ctx if _use_ctx else aligned_img,
                                    _M_e if _use_ctx else M)
                            except Exception as _aligned_err:
                                _swallowed("roop/ProcessMgr.py:aligned_img", _aligned_err)
                                _enh_face = target_face
                        try:
                            enhanced_frame, scale_factor = p.Run(_fs, _enh_face, enh_input)
                        finally:
                            if (_enh_face is target_face and target_face is not None
                                    and hasattr(target_face, 'aligned_img')):
                                # Only a non-dict face was written directly; reset it
                                # even when Run() raised.
                                try:
                                    target_face.aligned_img = None
                                    target_face._aligned_M = None
                                except Exception as _reset_err:
                                    _swallowed("roop/ProcessMgr.py:aligned_img_reset", _reset_err)
                            del _enh_face
                        try:
                            from roop import watchdog
                            _cur_fidx = getattr(self._tls, 'frame_idx', None)
                            _cur_bbox = getattr(target_face, 'bbox', None) if not isinstance(target_face, dict) else target_face.get('bbox')
                            watchdog.check_tensor(enhanced_frame, model_name=getattr(p, 'processorname', getattr(p, 'name', 'enhancer')), frame_idx=_cur_fidx, bbox=_cur_bbox)
                        except Exception:
                            pass

                if _A is not None and enhanced_frame is not None:
                    # Back to swap-crop space. The enhancer may have returned a
                    # larger buffer (scale_factor), and an affine expressed for
                    # a k-times larger canvas is the same rotation/scale with a
                    # k-times larger TRANSLATION — so scale only the last column.
                    _B = cv2.invertAffineTransform(_A)
                    _B[:, 2] *= float(scale_factor)
                    enhanced_frame = cv2.warpAffine(
                        enhanced_frame, _B,
                        (enhanced_frame.shape[1], enhanced_frame.shape[0]),
                        flags=cv2.INTER_CUBIC,
                        borderMode=cv2.BORDER_REPLICATE)
                if _chain_in is not None and enhanced_frame is not None:
                    # The restorer reported its scale against ITS input (restorer 1's output); the
                    # paste needs it against the swap crop, as an integer multiple.
                    _tot = max(1, int(round(enhanced_frame.shape[1] / float(fake_frame.shape[1]))))
                    _want = fake_frame.shape[1] * _tot
                    if enhanced_frame.shape[:2] != (_want, _want):
                        enhanced_frame = cv2.resize(enhanced_frame, (_want, _want),
                                                    interpolation=cv2.INTER_CUBIC)
                    scale_factor = _tot
                if (_target_appearance is not None and enhanced_frame is not None):
                    # This guard runs for every restorer, including GPEN and
                    # UltraMax, after any template round-trip has returned to
                    # swap-crop space. Dark targets therefore cannot be lifted
                    # into a bright, unnaturally clean face by a GAN prior.
                    enhanced_frame = protect_restorer_output(
                        enhanced_frame, fake_frame if _swap_ref is None else _swap_ref,
                        _target_appearance.get('tier'))
                if (enhanced_frame is not None
                        and getattr(p, 'processorname', None) == 'restore_ultra'):
                    enhanced_frame = self._restore_ultra_recombine(
                        enhanced_frame, fake_frame if _swap_ref is None else _swap_ref, target_face, M,
                        scale_factor)
                # Pose-routed profile frames: the enhancer's eye prior renders
                # the foreshortened (far) eye as if it faced the camera, which
                # reads as an asymmetric iris; pull it 25% back toward the swap.
                if (enhanced_frame is not None and _angle_route is not None
                        and _angle_route.far_eye is not None):
                    try:
                        from roop.source_portfolio import damp_far_eye
                        _k = cv2.transform(np.asarray(target_face.kps, dtype=np.float32)[None], M)[0]
                        _k = _k * (enhanced_frame.shape[1] / float(fake_frame.shape[1]))
                        enhanced_frame = damp_far_eye(enhanced_frame, fake_frame if _swap_ref is None else _swap_ref,
                                                      _k, _angle_route.far_eye)
                        self._angle_route_stats.add('far_eye_damped')
                    except Exception as e:
                        bar_write(f"[ProcessMgr] far-eye damping failed: {e}")
                # Stage 5 per-region restorer weights: swap + W * (restored - swap), W = eyes / mouth /
                # skin from the crop's own keypoints (roop/restore_regions.py). All three at 1.0 (the
                # default) is a no-op that computes nothing. Before the temporal stabilisers, so they
                # smooth what is actually pasted.
                if enhanced_frame is not None and fake_frame is not None:
                    _rw = restore_regions.weights_from(roop.globals)
                    if not restore_regions.is_neutral(_rw):
                        try:
                            with _prof('restore_regions'):
                                _k = cv2.transform(np.asarray(target_face.kps, dtype=np.float32)[None], M)[0]
                                _k = _k * (enhanced_frame.shape[1] / float(fake_frame.shape[1]))
                                enhanced_frame = restore_regions.apply(
                                    enhanced_frame, fake_frame if _swap_ref is None else _swap_ref, _k, _rw)
                        except Exception as e:
                            bar_write(f"[ProcessMgr] restorer region weights failed: {e}")

        if _raw_slot is not None:
            _raw_cache.publish(_raw_slot, {
                'fake_frame': fake_frame, 'enhanced_frame': enhanced_frame, 'scale_factor': scale_factor,
                'swap_model_mask': getattr(self._tls, 'swap_model_mask', None)})
            _raw_slot = None

        # ── Anti-flicker: temporally smooth the enhanced aligned crop ─────────
        # enhanced_frame is registered to the canonical face template, so a
        # motion-adaptive blend across frames removes enhancer texture shimmer
        # without ghosting on movement. Skipped when autorotate rebound the face
        # (rotated crop space is inconsistent frame-to-frame).
        # Normally already done at the first mask processor (F2b, above); this
        # covers a pipeline with no mask processor, or the enhancer after it,
        # and ROOP_ENH_STAB_PREMASK=0 (the old post-composite blend).
        if not _enh_stab_done:
            enhanced_frame, _enh_stab_done = self._stabilize_enhanced(
                enhanced_frame, target_face, rotation_action)

        # ── Anti-flicker, high-frequency band only ────────────────────────────
        # The enhancer stabiliser (`_stabilize_enhanced`) blends WHOLE crops with a scalar alpha and therefore has
        # to back off on motion or it ghosts -- i.e. it switches itself off
        # exactly when the restorer's texture boils most. This one warps the
        # previous frame's HIGH band along dense optical flow first, so the
        # head-motion term is removed and only the generative pore/lash noise is
        # averaged. Illumination, colour and expression come wholly from the
        # current frame's low band and cannot ghost.
        #
        # Same rotation guard and the same reason: after autorotate the crop
        # space is not consistent frame to frame, so "the previous crop" is not
        # registered to this one and the flow would be solved between two
        # different frames of reference.
        _hf = self._temporal_engine('hf_stabilizer')
        if (_hf is not None and _hf.enabled and rotation_action is None
                and (enhanced_frame is not None
                     or (getattr(self._tls, 'stage2_stabilizer', None) is not None
                         and fake_frame is not None))):
            with _prof('stabilize'):
                _hf_tid = self._temporal_track_id(target_face)
                if _hf_tid is None and isinstance(target_face, dict):
                    _hf_tid = target_face.get('_stage2_track')
                _hf_crop = _hf.stabilize(
                    enhanced_frame if enhanced_frame is not None else fake_frame,
                    track_id=(_hf_tid, enhanced_frame is not None) if _hf_tid is not None else None,
                    frame_index=getattr(self._tls, 'frame_idx', None),
                    # Stage 5: carry the restorer's own residual (restored - swap) rather than
                    # the crop's sigma-1 band, when a restorer ran (roop/temporal_smoother.py).
                    base=((fake_frame if _swap_ref is None else _swap_ref)
                          if (enhanced_frame is not None and _hf_band_residual()) else None))
                if enhanced_frame is None:
                    fake_frame = _hf_crop
                else:
                    enhanced_frame = _hf_crop

        # ── Expression restore ────────────────────────────────────────────────
        # Put the target's own expression back on the swapped face. Runs AFTER
        # the enhancer and its flicker stabiliser deliberately: the stabiliser
        # damps per-frame change to kill enhancer shimmer, and restoring first
        # would let it smooth the expression straight back out. Stage 5B: the
        # region restorer can instead run inside the restorer chain
        # (`expression_pipeline_position`); it then ran already (_expr_done).
        if not _expr_done:
            if enhanced_frame is not None:
                enhanced_frame = self._restore_expression(
                    enhanced_frame, aligned_img, target_face,
                    self._kps_in_crop(target_face, M, enhanced_frame, fake_frame))
            else:
                fake_frame = self._restore_expression(
                    fake_frame, aligned_img, target_face,
                    self._kps_in_crop(target_face, M, fake_frame, fake_frame))

        # ── Skin detail transfer ──────────────────────────────────────────────
        # The generator produces smooth 256px skin and the enhancer hallucinates
        # flickery pores; inject the REAL high-frequency layer (pores, fine
        # texture, grain) from the actual target footage instead. aligned_img and
        # the swapped/enhanced crop share the same face-template space, so the
        # detail lands registered. High-pass is zero-mean → color/lighting are
        # untouched. strength<=0 is a bit-identical no-op.
        _dt = float(getattr(roop.globals, 'detail_transfer_strength', 0.0) or 0.0)
        if _dt > 0.0:
            try:
                with _prof('detail_transfer'):
                    if enhanced_frame is not None:
                        enhanced_frame = self.apply_detail_transfer(enhanced_frame, aligned_img, _dt)
                    else:
                        fake_frame = self.apply_detail_transfer(fake_frame, aligned_img, _dt)
            except Exception as e:
                bar_write(f"[ProcessMgr] Detail transfer failed: {e}")

        # ── Colour match, again, after the restorer ───────────────────────────
        # The colour transfer above runs on the SWAP, before the enhancer. The
        # restorers then regrade what they are given — they were trained to
        # produce a plausible face, not to preserve the plate's exposure — and
        # nothing put the tone back, so the match the first pass established is
        # partly spent by the time the crop is pasted.
        #
        # Opt-in and separate from the first pass rather than replacing it: the
        # first one also feeds the enhancer a better-exposed input, which is
        # worth keeping, and how much the restorer actually moves the grade
        # depends on the footage.
        if (stage4 is None and getattr(roop.globals, 'color_match_after_enhance', False)
                and enhanced_frame is not None):
            try:
                ref = aligned_img
                if ref.shape[:2] != enhanced_frame.shape[:2]:
                    ref = cv2.resize(ref, (enhanced_frame.shape[1], enhanced_frame.shape[0]),
                                     interpolation=cv2.INTER_AREA)
                with _prof('lighting'):
                    enhanced_frame = self.apply_color_transfer(
                        enhanced_frame, ref, appearance=_target_appearance,
                        conditioned_strength=(float(getattr(
                            roop.globals, 'target_conditioned_appearance_strength',
                            0.75) or 0.75) * 0.50))
            except Exception as e:
                bar_write(f"[ProcessMgr] Post-enhance color match failed: {e}")

        # ── Neural Environment Re-lighting and Normal Harmonization ───────────
        if stage4 is None and getattr(roop.globals, 'light_harmonizer', False):
            try:
                from roop.light_harmonizer import apply_light_harmonization
                with _prof('lighting'):
                    if enhanced_frame is not None:
                        enhanced_frame = apply_light_harmonization(
                            enhanced_frame, aligned_img, target_face=target_face,
                            occluder_mask=_img_mask)
                    else:
                        fake_frame = apply_light_harmonization(
                            fake_frame, aligned_img, target_face=target_face,
                            occluder_mask=_img_mask)
            except Exception as e:
                bar_write(f"[ProcessMgr] Light harmonization failed: {e}")

        # ── DFL merger post-ops ───────────────────────────────────────────────
        # Histogram match, sharpen/soften, motion blur, grain match, degrade —
        # the cheap half of DeepFaceLab's merger, applied to the crop that is
        # already in memory. Every knob is a bit-identical no-op at its neutral
        # value and the whole chain short-circuits when they all are, so this
        # costs one attribute read per knob when the features are off.
        # aligned_img is the reference: the measured ops read the PLATE's
        # histogram, blur axis and noise floor rather than asking for them.
        try:
            if enhanced_frame is not None:
                enhanced_frame = self.apply_merger_post(
                    enhanced_frame, aligned_img, appearance=_target_appearance, stage4=stage4 is not None)
            else:
                fake_frame = self.apply_merger_post(
                    fake_frame, aligned_img, appearance=_target_appearance, stage4=stage4 is not None)
        except Exception as e:
            bar_write(f"[ProcessMgr] Merger post-op failed: {e}")

        # ── Apply manual mask in canonical face-crop space ────────────────────
        # combined=1 → keep original pixels (aligned_img)   [exclude / red paint]
        # combined=0 → keep swapped pixels  (fake_frame)
        #
        # Two modes:
        #   canonical=True  — mask painted directly on face crop; resize to subsample_size.
        #   ref_kps         — legacy mask in full-frame coords; warp via M_ref.
        #                     Uses orig_fh/orig_fw so autorotate_faces doesn't corrupt dims.
        #
        # face_index selects the per-faceset mask; falls back to faceset 0 when only
        # one mask was painted (single-face / "first found" scenarios).
        _fm = self.face_masks.get(face_index)
        if _fm is None and self.face_masks:
            _fm = self.face_masks.get(0)
        if _fm is not None:
            _exc_mask  = _fm.get('exclude_mask')
            _inc_mask  = _fm.get('include_mask')
            _ref_kps   = _fm.get('ref_kps')
            _canonical = _fm.get('is_canonical', False)
            if _canonical:
                try:
                    def _resize_to_ss(mask):
                        if mask is None:
                            return None
                        mh, mw = mask.shape[:2]
                        if (mh, mw) == (subsample_size, subsample_size):
                            return mask
                        m8 = cv2.resize((mask * 255.0).clip(0, 255).astype(np.uint8),
                                        (subsample_size, subsample_size),
                                        interpolation=cv2.INTER_LINEAR)
                        return m8.astype(np.float32) / 255.0

                    exc_can = _resize_to_ss(_exc_mask)
                    inc_can = _resize_to_ss(_inc_mask)

                    combined_can = np.zeros((subsample_size, subsample_size), dtype=np.float32)
                    if exc_can is not None:
                        combined_can = np.maximum(combined_can, exc_can)
                    if inc_can is not None:
                        combined_can = combined_can * (1.0 - inc_can)

                    if stage4 is not None:
                        stage4_brush = combined_can
                    elif np.any(combined_can > 0):
                        c3 = combined_can[:, :, np.newaxis]
                        # Linear light, rounded (roop.linear_blend): the brush edge
                        # was an sRGB code-value mix floored to uint8, a dark fringe.
                        fake_frame = _linear_blend.blend(aligned_img, fake_frame, c3)
                        if enhanced_frame is not None:
                            eh, ew = enhanced_frame.shape[:2]
                            if (eh, ew) != (subsample_size, subsample_size):
                                c3e = cv2.resize(combined_can, (ew, eh),
                                                 interpolation=cv2.INTER_LINEAR)[:, :, np.newaxis]
                                orig_enh = cv2.resize(aligned_img, (ew, eh),
                                                      interpolation=cv2.INTER_CUBIC)
                            else:
                                c3e, orig_enh = c3, aligned_img
                            enhanced_frame = _linear_blend.blend(orig_enh, enhanced_frame, c3e)
                except Exception as e:
                    bar_write(f"[ProcessMgr] Canonical mask application failed: {e}")

            elif _ref_kps is not None:
                try:
                    # Use original (pre-rotation-rebind) frame dimensions so that
                    # ref_kps — which are always in full-frame coords — map correctly.
                    fh, fw = orig_fh, orig_fw
                    M_ref = estimate_norm(_ref_kps, subsample_size)

                    def _to_canonical(mask):
                        if mask is None:
                            return None
                        mh, mw = mask.shape[:2]
                        m8 = (
                            cv2.resize((mask * 255.0).clip(0, 255).astype(np.uint8),
                                       (fw, fh), interpolation=cv2.INTER_LINEAR)
                            if (mh, mw) != (fh, fw)
                            else (mask * 255.0).clip(0, 255).astype(np.uint8)
                        )
                        c = cv2.warpAffine(m8, M_ref, (subsample_size, subsample_size),
                                           flags=cv2.INTER_LINEAR,
                                           borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                        return c.astype(np.float32) / 255.0

                    exc_can = _to_canonical(_exc_mask)
                    inc_can = _to_canonical(_inc_mask)

                    combined_can = np.zeros((subsample_size, subsample_size), dtype=np.float32)
                    if exc_can is not None:
                        combined_can = np.maximum(combined_can, exc_can)
                    if inc_can is not None:
                        combined_can = combined_can * (1.0 - inc_can)

                    if stage4 is not None:
                        stage4_brush = combined_can
                    elif np.any(combined_can > 0):
                        c3 = combined_can[:, :, np.newaxis]
                        # Linear light, rounded (roop.linear_blend): the brush edge
                        # was an sRGB code-value mix floored to uint8, a dark fringe.
                        fake_frame = _linear_blend.blend(aligned_img, fake_frame, c3)
                        if enhanced_frame is not None:
                            eh, ew = enhanced_frame.shape[:2]
                            if (eh, ew) != (subsample_size, subsample_size):
                                c3e = cv2.resize(combined_can, (ew, eh),
                                                 interpolation=cv2.INTER_LINEAR)[:, :, np.newaxis]
                                orig_enh = cv2.resize(aligned_img, (ew, eh),
                                                      interpolation=cv2.INTER_CUBIC)
                            else:
                                c3e, orig_enh = c3, aligned_img
                            enhanced_frame = _linear_blend.blend(orig_enh, enhanced_frame, c3e)
                except Exception as e:
                    bar_write(f"[ProcessMgr] Warp-based mask application failed: {e}")

        # Phase 6 temporal identity output stabilization. Blend only the aligned
        # low-frequency identity/illumination field; current high-frequency
        # texture, eyes, mouth, and expression remain from this frame. The
        # ordered replay stores a transition alpha when a bank representation
        # changes, so the source hand-off is gradual without freezing motion.
        if (_temporal_mgr is not None and _temporal_mgr.enabled
                and _temporal_mgr.ordered and _temporal_tid is not None
                and rotation_action is None):
            try:
                try:
                    _confidence = float(target_face.get(
                        '_temporal_confidence', self._temporal_confidence(target_face)))
                    _motion = float(target_face.get('_temporal_motion', 0.0))
                except Exception as _degrade_error:
                    _swallowed("roop/ProcessMgr.py:6313", _degrade_error, "fallback continued")
                    _confidence = self._temporal_confidence(target_face)
                    _motion = 0.0
                _transition_alpha = float(target_face.get(
                    '_temporal_source_transition_alpha', 1.0))
                if enhanced_frame is not None:
                    enhanced_frame = _temporal_mgr.blend_output(
                        _temporal_tid, enhanced_frame, confidence=_confidence,
                        transition_alpha=_transition_alpha, motion=_motion)
                else:
                    fake_frame = _temporal_mgr.blend_output(
                        _temporal_tid, fake_frame, confidence=_confidence,
                        transition_alpha=_transition_alpha, motion=_motion)
                _temporal_mgr.record_output_confidence(
                    _temporal_tid, _confidence)
            except Exception as e:
                bar_write(f"[ProcessMgr] temporal identity blend failed: {e}")

        # Phase 9: source identity-specific detail. This is deliberately the
        # last crop-space operation: GPEN/UltraMax/other restorers, post-enhance
        # colour matching, merger sharpening/blur/grain, and temporal low-band
        # blending have all finished. The detail source is the persistent V2
        # consensus map, never aligned target texture. The final paste mask and
        # ownership region still remain downstream, while the mask observation
        # below prevents the crop-space pass from writing through known
        # occlusion/exclusion pixels.
        _ids = float(getattr(roop.globals, 'identity_detail_strength', 0.0) or 0.0)
        _detail = None
        _detail_metrics = None
        if _ids > 0.0 and rotation_action is None:
            try:
                _detail_fs = (self.input_face_datas[face_index]
                              if 0 <= face_index < len(self.input_face_datas)
                              else None)
                _detail = (_detail_fs.identity_detail_for(selected_src_idx)
                           if _detail_fs is not None
                           and hasattr(_detail_fs, 'identity_detail_for') else None)
                if _detail is None:
                    # Requested and unavailable. Say so once rather than
                    # skipping in silence -- see the reporter's own comment.
                    warn_identity_detail_unavailable(
                        source_index=selected_src_idx, faceset=_detail_fs,
                        strength=_ids)
                if _detail is not None:
                    try:
                        _detail_conf = float(target_face.get(
                            '_temporal_confidence', self._temporal_confidence(target_face)))
                        _detail_motion = float(target_face.get('_temporal_motion', 0.0))
                    except Exception as _degrade_error:
                        _swallowed("roop/ProcessMgr.py:6361", _degrade_error, "fallback continued")
                        _detail_conf = self._temporal_confidence(target_face)
                        _detail_motion = 0.0
                    _visible = None
                    if _img_mask is not None:
                        _visible = 1.0 - np.asarray(_img_mask, dtype=np.float32)
                    _detail_target = enhanced_frame if enhanced_frame is not None else fake_frame
                    with _prof('identity_detail'):
                        _detail_target, _detail_metrics = restore_identity_detail(
                            _detail_target, _detail, target_face=target_face, matrix=M,
                            matrix_shape=(subsample_size, subsample_size), strength=_ids,
                            visibility_mask=_visible, target_template=swap_template,
                            temporal_manager=_temporal_mgr if _temporal_mgr is not None
                            and _temporal_mgr.enabled and _temporal_tid is not None else None,
                            track_id=_temporal_tid, motion=_detail_motion,
                            source_index=selected_src_idx,
                            transition_alpha=float(target_face.get(
                                '_temporal_source_transition_alpha', 1.0)),
                        )
                    if enhanced_frame is not None:
                        enhanced_frame = _detail_target
                    else:
                        fake_frame = _detail_target
                    self._tls.identity_detail_metrics = _detail_metrics
            except Exception as e:
                    bar_write(f"[ProcessMgr] Identity detail restoration failed: {e}")

        # Phase 13 post-stage QC. Expensive corrections are strictly event-driven:
        # ordinary frames only pay for a small crop/mask measurement and a deque
        # lookup. The observation is committed after any correction so the next
        # frame compares against the state that was actually emitted.
        if (_quality_mgr is not None and _quality_mgr.enabled
                and _quality_tid is not None):
            try:
                _quality_obs = make_observation(
                    face=target_face, image=aligned_img,
                    matrix=target_face.matrix, mask=(1.0 - np.asarray(_img_mask,
                    dtype=np.float32)) if _img_mask is not None else None,
                    output=enhanced_frame if enhanced_frame is not None else fake_frame,
                    appearance=_target_appearance, source_index=selected_src_idx,
                    motion=target_face.get('_temporal_motion', 0.0),
                    confidence=target_face.get('_temporal_confidence',
                                               getattr(target_face, 'det_score', 1.0)),
                    detail_metrics=_detail_metrics)
                _quality_post_decision = _quality_mgr.inspect(
                    _quality_tid, _quality_frame_idx, _quality_obs)
                _corrections = set(_quality_post_decision.corrections)

                if 'reduce_enhancer_strength' in _corrections and enhanced_frame is not None:
                    # Keep the current motion and geometry; reduce only the
                    # generated high-frequency prior for this event frame.
                    enhanced_frame = cv2.addWeighted(
                        enhanced_frame, 0.55, fake_frame, 0.45, 0.0)

                if (stage4 is None and 'rerun_occlusion_analysis' in _corrections
                        and _img_mask is not None):
                    _mask_p = next((mp for mp in self.processors
                                    if getattr(mp, 'type', None) == 'mask'), None)
                    if _mask_p is not None:
                        # Keep the established two normal call sites visible to
                        # the mask-reuse regression guard; this third call is an
                        # event-only reanalysis through the same bound method.
                        _process_mask = getattr(self, 'process_mask')
                        _, _rerun_mask = _process_mask(
                            _mask_p, aligned_img, fake_frame, orig_frame=plate,
                            target_face=target_face, M=M,
                            tgt_pitch_deg=tgt_pitch_deg,
                            rotation_action=rotation_action, region=region)
                        if _rerun_mask is not None:
                            _img_mask = _rerun_mask

                if (stage4 is None and 'reblend_previous_mask' in _corrections
                        and _img_mask is not None):
                    _alpha = _quality_mgr.correct_mask(
                        _quality_tid, 1.0 - np.asarray(_img_mask, dtype=np.float32))
                    _img_mask = 1.0 - _alpha
                    fake_frame = self._composite_mask(_img_mask, aligned_img, fake_frame)
                    if enhanced_frame is not None:
                        enhanced_frame = self._composite_mask(
                            _img_mask, aligned_img, enhanced_frame)

                if ('restore_stable_detail' in _corrections and _detail is not None
                        and _ids > 0.0):
                    _detail_target = enhanced_frame if enhanced_frame is not None else fake_frame
                    _visible = (1.0 - np.asarray(_img_mask, dtype=np.float32)
                                if _img_mask is not None else None)
                    _detail_target, _ = restore_identity_detail(
                        _detail_target, _detail, target_face=target_face, matrix=M,
                        matrix_shape=(subsample_size, subsample_size),
                        strength=_ids * 0.50, visibility_mask=_visible,
                        target_template=swap_template,
                        temporal_manager=_temporal_mgr if _temporal_mgr is not None
                        and _temporal_mgr.enabled and _temporal_tid is not None else None,
                        track_id=_temporal_tid,
                        motion=float(target_face.get('_temporal_motion', 0.0)),
                        source_index=selected_src_idx,
                        transition_alpha=float(target_face.get(
                            '_temporal_source_transition_alpha', 1.0)))
                    if enhanced_frame is not None:
                        enhanced_frame = _detail_target
                    else:
                        fake_frame = _detail_target

                _quality_final_obs = make_observation(
                    face=target_face, image=aligned_img,
                    matrix=target_face.matrix, mask=(1.0 - np.asarray(_img_mask,
                    dtype=np.float32)) if _img_mask is not None else None,
                    output=enhanced_frame if enhanced_frame is not None else fake_frame,
                    appearance=_target_appearance, source_index=selected_src_idx,
                    motion=target_face.get('_temporal_motion', 0.0),
                    confidence=target_face.get('_temporal_confidence',
                                               getattr(target_face, 'det_score', 1.0)),
                    detail_metrics=_detail_metrics)
                _quality_decision = merge_decisions(
                    _quality_pre_decision, _quality_post_decision)
                _quality_mgr.record(_quality_tid, _quality_frame_idx,
                                    _quality_final_obs, _quality_decision)
                if _quality_mgr.logging and _quality_decision is not None \
                        and _quality_decision.anomalies:
                    bar_write(f"[TemporalQC] {_quality_decision.as_dict()}")
            except Exception as e:
                bar_write(f"[ProcessMgr] temporal quality correction failed: {e}")

        upscale = 512
        orig_width = fake_frame.shape[1]
        # Stage 3: ONE resample from the swap crop to the frame. This used to
        # resize every swap crop to 512 here (bicubic) and then warp the 512
        # crop into the frame (bicubic again): two interpolation passes, the
        # first adding no information. Without an enhancer that double pass is
        # the face; with one it is the `blend_ratio` layer, which paste_upscale
        # then resized back to the enhancer's size (256 -> 512 -> 256 for
        # GPEN 256). The crop now goes to the frame at its own resolution, and
        # paste_upscale resizes the blend layer once when the sizes differ.
        # ROOP_PASTE_SINGLE_RESAMPLE=0 restores the old path for A/B.
        _single_resample = os.environ.get('ROOP_PASTE_SINGLE_RESAMPLE', '1') != '0'
        if orig_width != upscale and not _single_resample:
            # interpolation must be a keyword — positionally it lands in `dst`
            # and is silently ignored (resize falls back to INTER_LINEAR).
            fake_frame = cv2.resize(fake_frame, (upscale, upscale), interpolation=cv2.INTER_CUBIC)
        mask_offsets = getattr(inputface, 'mask_offsets', None) if inputface is not None else None
        if mask_offsets is None:
            mask_offsets = [0, 0, 0, 0, 20.0, 10.0]

        face_lm = target_face.landmark_2d_106 if hasattr(target_face, 'landmark_2d_106') and target_face.landmark_2d_106 is not None else None
        # kps gives create_landmark_mask the head's up-axis, so the forehead
        # extension follows a tilted head instead of image-up.
        face_kps = getattr(target_face, 'kps', None)

        # Where the face surface still faces the camera, in normalised crop units
        # so paste_upscale can land it on whatever resolution it is working at.
        # Faded in over the same off-axis band as the pose-matched alignment, and
        # skipped entirely when that alignment is off: the polygon is the
        # reference head placed by the alignment template, so it only sits where
        # the real face is while the alignment is putting it there too.
        # The swap net's own face mask, for the nets that emit one (hififace,
        # hyperswap). Not pose-gated, unlike the visibility polygon: the model
        # produced this from THIS image, and its excess over our matte is wrong at
        # every angle — hair above the hairline frontally, hair and background
        # behind the head on a profile.
        model_mask = getattr(self._tls, 'swap_model_mask', None)
        model_mask_weight = 0.0
        if model_mask is not None:
            try:
                model_mask_weight = max(0.0, min(1.0, float(
                    getattr(roop.globals, 'swap_model_mask_strength', 0.0)) / 100.0))
            except (TypeError, ValueError):
                model_mask_weight = 0.0
        if model_mask_weight <= 0.0:
            model_mask = None

        _compositor = self._temporal_engine('temporal_compositing')
        _composite_frame_idx = getattr(self._tls, 'frame_idx',
                                       getattr(self._tls, 't', None))
        try:
            _composite_occlusion = float(np.asarray(_img_mask).mean()) if _img_mask is not None else 0.0
        except (TypeError, ValueError):
            _composite_occlusion = 0.0
        _composite_motion = float(target_face.get('_temporal_motion', 0.0))
        _composite_tid = _temporal_tid

        # Update Temporal Smart-Skip patch cache for this track
        if _temporal_tid is not None:
            try:
                from roop.temporal_smart_skip import set_track_patch
                _cur_patch = enhanced_frame if enhanced_frame is not None else fake_frame
                set_track_patch(
                    _temporal_tid,
                    _cur_patch,
                    aligned_img,
                    _composite_frame_idx or 0,
                    has_enhanced=(enhanced_frame is not None),
                    scale_factor=scale_factor,
                    swap_model_mask=getattr(self._tls, 'swap_model_mask', None),
                )
            except Exception as _exc:
                _swallowed('roop/ProcessMgr.py:smart_skip_cache', _exc, 'patch cache update skipped')

        _matte_extend = getattr(getattr(self._tls, 'face_matte', None), 'extend', None)
        stage4_layer = None
        if stage4_bundle is not None:
            from roop.compositor import Stage4Layer
            from roop.mask_engine import fit_mask
            alpha = stage4_bundle.final_alpha.copy()
            if stage4_keep is not None:
                alpha *= 1.0 - stage4_keep
            if rotation_action is None and getattr(roop.globals, 'roto_polygons', None):
                from roop.roto_polygons import inclusion_for_crop
                included = inclusion_for_crop(
                    roop.globals.roto_polygons, (orig_fh, orig_fw), aligned_img.shape[:2], M,
                    self._roto_frame_ui(getattr(self._tls, 'frame_idx', None)),
                    faces=[anchor for anchor in (getattr(self._tls, 'roto_faces', None) or [])
                           if anchor[0] == face_index] or None)
                if included is not None:
                    alpha = np.maximum(alpha, stage4_bundle.boundary * fit_mask(included))
            if stage4_brush is not None:
                alpha *= 1.0 - fit_mask(stage4_brush)
            stage4_layer = Stage4Layer(stage4, stage4_bundle, alpha, aligned_img, plate)
        with _prof('blend'):
            if enhanced_frame is None:
                # M maps the frame onto the crop at orig_width; a crop that was
                # not resized above pastes at scale 1.
                scale_factor = 1 if _single_resample else int(upscale / orig_width)
                result = self.paste_upscale(fake_frame, fake_frame, target_face.matrix, frame, scale_factor, mask_offsets, face_landmarks=face_lm, face_kps=face_kps, region=region, model_mask=model_mask, model_mask_weight=model_mask_weight, inplace=destination_is_private, target_face=target_face, appearance=_target_appearance, temporal_compositor=_compositor, track_id=_composite_tid, frame_index=_composite_frame_idx, occlusion_score=_composite_occlusion, motion=_composite_motion, extend=_matte_extend, stage4=stage4_layer)
            else:
                result = self.paste_upscale(fake_frame, enhanced_frame, target_face.matrix, frame, scale_factor, mask_offsets, face_landmarks=face_lm, face_kps=face_kps, region=region, model_mask=model_mask, model_mask_weight=model_mask_weight, inplace=destination_is_private, target_face=target_face, appearance=_target_appearance, temporal_compositor=_compositor, track_id=_composite_tid, frame_index=_composite_frame_idx, occlusion_score=_composite_occlusion, motion=_composite_motion, extend=_matte_extend, stage4=stage4_layer)
        # Stage 6 Diagnostic View: None except inside a `/api/preview` asked for
        # diagnostics (roop/preview_diagnostics.py), so a render pays one read.
        _diag_sink = getattr(roop.globals, 'preview_diagnostics', None)
        if _diag_sink is not None:
            from roop import preview_diagnostics as _pdiag
            from roop.mask_engine import SIZE as _S4
            _src_fs = (self.input_face_datas[face_index]
                       if 0 <= int(face_index) < len(self.input_face_datas or []) else None)
            # The identity gate's distance, as the selected-mode gate computes it: the
            # closest captured angle of the selected person bound to this source. None
            # in modes with no identity gate (all faces, all input).
            _gate_d = None
            _gated = self.options.swap_mode in ("selected", "selected_multi")
            if _gated:
                try:
                    _groups = list(self.target_face_groups or [])
                    _rank = {g: r for r, g in enumerate(sorted(set(_groups)))}
                    _sel = self.selected_target_groups or set()
                    _ds = []
                    for _ti, _g in enumerate(_groups[:len(self.target_face_datas or [])]):
                        if _g in _sel and self._resolve_target_person_source(_g, _rank[_g]) == face_index:
                            _d = _ada.identity_distance(self.target_face_datas[_ti], target_face, frame)
                            if _d is not None:
                                _ds.append(float(_d))
                    _gate_d = min(_ds) if _ds else None
                except Exception as _diag_err:
                    _swallowed("roop/ProcessMgr.py:diagnostics gate distance", _diag_err,
                               "HUD shows the distance as unknown")
                    _gate_d = None
            _diag_sink.record(
                source_index=face_index, target_face=target_face,
                source_embedding=_pdiag.source_embedding(_src_fs),
                gate_distance=_gate_d, gated=_gated,
                matrix=(M * (_S4 / aligned_img.shape[1])) if stage4_bundle is not None else None,
                bundle=stage4_bundle,
                alpha=stage4_layer.alpha if stage4_layer is not None else None,
                brush=stage4_brush, rotation_action=rotation_action)
        _dbg_rng = os.environ.get('ROOP_DEBUG_DUMP_RANGE')
        if _dbg_rng:
            try:
                _lo, _hi = (int(x) for x in _dbg_rng.split('-'))
                _fi = getattr(self._tls, 'frame_idx', None)
                if _fi is not None and _lo <= int(_fi) <= _hi and result is not None and result.size:
                    _crop = result[280:600, 350:650]
                    if _crop.size:
                        cv2.imwrite(f'debug_seq_{int(_fi):04d}_x{int(target_face.bbox[0])}.png', _crop)
            except Exception as _e:
                print(f'[debugdump] {_e!r}')

        # Lip-sync and restore_original_mouth write the same bounding box, so at
        # most one of them may run. Decided once, here, ahead of both: the UI
        # hides the mouth-restore toggle while lip-sync is on and its tooltip
        # promises lip-sync wins — but hiding a control does not clear it, so a
        # user who already had mouth restore ON keeps sending it, and gating
        # lip-sync on that (which this did) dropped lip-sync entirely, silently.
        # _lipsync_audio is part of the condition so that lip-sync losing its
        # driving audio (extraction failed, image mode, no clip audio) hands the
        # mouth back to restore_original_mouth instead of disabling both.
        lipsync_wins = (getattr(roop.globals, 'lipsync_enabled', False)
                        and getattr(self, '_lipsync_audio', None) is not None)
        # Stage 17 silent-video fallback: AUDIO_DRIVEN_SYNC with nothing to listen to runs the SOURCE_MOUTH_RESTORE path
        # (mouth_custody.fallback_for), not the swap's own mouth. Explicit rather than forcing restore_original_mouth on
        # for audio mode: Mask_RealityUX / the anatomical engine read that flag directly.
        _mouth_fallback = mouth_custody.fallback_for(
            mouth_custody.AUDIO_DRIVEN_SYNC if getattr(roop.globals, 'lipsync_enabled', False) else mouth_custody.OFF,
            getattr(self, '_lipsync_audio', None) is not None) is not None
        _expression_plan = None
        _expression_engine = self._temporal_engine('temporal_expression')
        _expression_enabled = bool(getattr(_expression_engine, 'enabled', False))
        if _expression_enabled:
            try:
                with _prof('expression_analysis'):
                    _expression_plan = _expression_engine.plan(
                        getattr(target_face, '_track_id', None))
            except Exception as _degrade_error:
                _swallowed("roop/ProcessMgr.py:6567", _degrade_error, "fallback continued")
                _expression_plan = None

        _restore_mouth = bool(getattr(self.options, 'restore_original_mouth', False) or getattr(roop.globals, 'restore_original_mouth', False)
                              or _mouth_fallback)
        if _restore_mouth and not lipsync_wins:
            _thresh = float(getattr(roop.globals, 'mouth_open_threshold', 0.18))
            _lm = getattr(target_face, 'landmark_3d_68', None)
            if _lm is None:
                _lm = getattr(target_face, 'landmark_2d_106', None)
            if _lm is None:
                _lm = getattr(target_face, 'kps', None)
            from roop.enhancers.mouth_dynamics import compute_mar
            _mar = compute_mar(_lm)
            if _mar >= _thresh:
                mouth_cutout, mouth_bb, mouth_polygon = self.create_mouth_mask(target_face, plate, mask_offsets)
                # _head_angles(), not the jaw-blind pair: this fade exists to stop a
                # doubled lip on a head turned far enough that the plate's mouth no
                # longer sits where the swap's does, and it is fed the head's angles
                # for that reason. See _head_angles.
                _hy, _hp = _head_angles()
                result = self.apply_mouth_area(result, mouth_cutout, mouth_bb, mouth_polygon, mask_offsets[5], yaw=_hy, pitch=_hp, region=region)

        # Eye restore. Read off globals rather than threaded through
        # ProcessOptions like restore_original_mouth is: that parameter is
        # positional through core.batch_process_regular and the frozen Gradio
        # tab, so adding six more would mean editing app/ui/. Every setting
        # added since the React UI took over uses this path.
        if getattr(roop.globals, 'restore_original_eyes', False):
            _hy, _hp = _head_angles()
            result = self.apply_eyes_area(
                result, plate, target_face,
                strength=float(getattr(roop.globals, 'eyes_blend_amount', 1.0) or 0.0),
                feather=float(getattr(roop.globals, 'eyes_feather_blend', 25.0) or 0.0),
                size=float(getattr(roop.globals, 'eyes_size_factor', 1.0) or 1.0),
                rx=float(getattr(roop.globals, 'eyes_radius_x', 1.0) or 1.0),
                ry=float(getattr(roop.globals, 'eyes_radius_y', 1.0) or 1.0),
                # The eyes have nothing to do with the jaw, which is exactly why
                # this one mattered: fed the jaw-blind pitch, opening the MOUTH
                # faded the EYE restore.
                yaw=_hy, pitch=_hp, region=region)

        # Phase 8: restore only the target regions during an expression event.
        # This is intentionally separate from whole-face temporal blending:
        # the current target's eyelids/mouth carry motion while the swapped
        # cheeks, skin texture and identity remain owned by the active source.
        # Existing manual restore toggles retain precedence, and lip-sync keeps
        # ownership of the mouth whenever it has usable audio.
        if _expression_plan is not None:
            _eye_strengths = _expression_plan.get('eye_strengths')
            if (not getattr(roop.globals, 'restore_original_eyes', False)
                    and _eye_strengths is not None
                    and max(_eye_strengths) > 0.0):
                _hy, _hp = _head_angles()
                result = self.apply_eyes_area(
                    result, plate, target_face, strength=1.0,
                    feather=float(getattr(roop.globals, 'eyes_feather_blend', 25.0) or 0.0),
                    size=float(getattr(roop.globals, 'eyes_size_factor', 1.0) or 1.0),
                    rx=float(getattr(roop.globals, 'eyes_radius_x', 1.0) or 1.0),
                    ry=float(getattr(roop.globals, 'eyes_radius_y', 1.0) or 1.0),
                    yaw=_hy, pitch=_hp, region=region,
                    eye_strengths=_eye_strengths)
            _mouth_strength = float(_expression_plan.get('mouth_strength', 0.0) or 0.0)
            if (not self.options.restore_original_mouth and not lipsync_wins and not _mouth_fallback
                    and _mouth_strength > 0.0):
                mouth_cutout, mouth_bb, mouth_polygon = self.create_mouth_mask(
                    target_face, plate, mask_offsets)
                _hy, _hp = _head_angles()
                result = self.apply_mouth_area(
                    result, mouth_cutout, mouth_bb, mouth_polygon,
                    mask_offsets[5], yaw=_hy, pitch=_hp, region=region,
                    strength=_mouth_strength)

        # Stage 11 Expression & Gaze Fidelity (roop/expression_fidelity.py). Same slot and the same
        # (result, plate, target_face) as the eye restore above, so `result`/`plate` are in the
        # coordinates the keypoints are in even under autorotate. Both are bit-exact no-ops at 0.
        _pgr = float(getattr(roop.globals, 'pupil_gaze_retention', 0.0) or 0.0)
        _mer = float(getattr(roop.globals, 'micro_expression_restore', 0.0) or 0.0)
        if _pgr > 0.0 or _mer > 0.0:
            try:
                from roop import expression_fidelity as _ef
                _hy, _hp = _head_angles()
                _kps = getattr(target_face, 'kps', None)
                if _pgr > 0.0:
                    result = _ef.retain_iris_pupil(result, plate, _kps, _pgr, yaw=_hy, pitch=_hp, region=region)
                if _mer > 0.0:
                    result = _ef.restore_micro_expression(result, plate, _kps, _mer, yaw=_hy, pitch=_hp, region=region)
            except Exception as e:
                bar_write(f"[ProcessMgr] expression fidelity failed: {e}")

        # ── Lip-sync (post-composite) ──────────────────────────────────────────
        # Same slot as restore_original_mouth/apply_eyes_area: full-frame space,
        # after paste-back, so the generated mouth has the final composited
        # pixels (expression restore included) as its plate. Mutually exclusive
        # with restore_original_mouth — see the lipsync_wins comment above the
        # mouth-restore block, which is where that contest is settled.
        if lipsync_wins:
            try:
                with _prof('lipsync'):
                    frame_idx = getattr(self._tls, 'frame_idx', None)
                    audio_cache = getattr(self, '_lipsync_audio', None)
                    if frame_idx is not None and audio_cache is not None:
                        # Stage 17: t_s is the slipped time (mouth_custody.audio_time_s), chunk start included.
                        t_s = mouth_custody.audio_time_s(
                            frame_time(self._lipsync_frame_start, frame_idx, self._lipsync_fps),
                            getattr(roop.globals, 'audio_offset_ms', 0.0))
                        audio_feat = audio_cache.features_for_time(t_s)
                        # Wav2Lip's viseme fallback needs the clip-normalised openness AT t_s, not just the mel chunk.
                        _acoustic = audio_cache.acoustic_for_time(t_s) if getattr(audio_feat, 'ndim', 0) == 2 else None
                        if _acoustic is not None:
                            audio_feat = {'mel_chunk': audio_feat, 'phoneme_energy': _acoustic[0], 'viseme_openness': _acoustic[1]}
                        mouth_cutout, mouth_bb, mouth_polygon = self.create_mouth_mask(target_face, plate, mask_offsets)
                        if audio_feat is not None and mouth_cutout is not None:
                            coart_mode = str(getattr(roop.globals, 'lipsync_coarticulation_mode', 'keep_target_lips') or 'keep_target_lips').lower()
                            if coart_mode == 'keep_target_lips':
                                lipsync_cutout = mouth_cutout
                            else:
                                restorer = self._lipsync_restorer()
                                prepared = restorer.prepare(result, target_face, audio_feat)
                                with _gpu_guard(pooled=getattr(restorer, 'pool', None) is not None, owner='expression'):
                                    raw = restorer.infer(prepared)
                                # Slice mouth-region sub-crop so apply_mouth_area fits the mouth box.
                                crop_box = prepared.get('crop_box') if prepared else None
                                lipsync_cutout = restorer.finish(raw, crop_box, mouth_bb)
                            _hy, _hp = _head_angles()
                            result = self.apply_mouth_area(result, lipsync_cutout, mouth_bb, mouth_polygon,
                                                           mask_offsets[5], yaw=_hy, pitch=_hp,
                                                           region=region)
                            result = self._finish_lipsync_coart(result, plate, target_face, audio_cache, t_s, coart_mode, region)

            except Exception as e:
                bar_write(f"[ProcessMgr] lip-sync failed: {e}")




        # Restore only clearly visible target teeth after all mouth generators.
        # Unlike restore_original_mouth this does not paste the target's lips or
        # surrounding skin, so the swapped identity remains intact.  It prevents
        # Restore Ultra / merger stages from collapsing an open smile into a
        # toothless dark line, while explicit mouth and lip-sync controls retain
        # ownership of the region.
        _expression_mouth_active = bool(
            _expression_plan is not None
            and float(_expression_plan.get('mouth_strength', 0.0) or 0.0) > 0.0)
        if (not self.options.restore_original_mouth and not lipsync_wins and not _mouth_fallback
                and not _expression_mouth_active):
            _oral = bool(getattr(roop.globals, 'oral_cavity_restore', True))
            _force_mouth = bool(getattr(roop.globals, 'inner_mouth_preserve', False))
            if _oral or _force_mouth:
                from roop.oral_cavity import reconstruct_inner_mouth_geometry
                # `repair=_oral`: with the automatic repair OFF, the opt-in wide-mouth mode must not
                # smuggle it back in on ordinary frames.
                result = reconstruct_inner_mouth_geometry(result, plate, target_face,
                                                         region=region, force_wide=_force_mouth,
                                                         repair=_oral)
            else:
                result = self.preserve_visible_teeth(result, plate, target_face,
                                                      region=region)


        # ── Face-shape reshape (post-composite) ───────────────────────────────
        # Warp the target's jaw/chin/cheek silhouette + lower face toward the
        # source person's shape. Applies to ANY swapper: the identity swappers
        # (inswapper/reswapper/simswap/…) all keep the TARGET's jaw & chin bone
        # structure, so this geometric liquify is the only thing that moves the
        # lower silhouette toward the source — which is exactly what the UI
        # toggle promises. It is a pure numpy/cv2 warp of the composited result
        # (no re-swap), strength-controlled and opt-in, so leaving it available
        # for every model just gives the user the lever. Skipped under autorotate
        # (result lives in rotated-crop space, so frame-space landmarks would be
        # inconsistent).
        if (getattr(roop.globals, 'jaw_reshape', False)
                and rotation_action is None
                and inputface is not None):
            result = reshape_jaw_frame(
                result,
                getattr(target_face, 'landmark_2d_106', None),
                getattr(inputface, 'landmark_2d_106', None),
                getattr(target_face, 'kps', None),
                getattr(inputface, 'kps', None),
                getattr(roop.globals, 'jaw_reshape_strength', 0.5),
            )


        # A foreign object in front of the face is handled by the MASK, not by
        # refusing the swap. `inject_occlusion_engine` appends the occluder to
        # every chain, and its mask composites the plate back over the object
        # (`keep_face * (1 - m_occlusion)`, see roop/occlusion_mask.py), so the
        # object survives and the visible skin is swapped -- the same contract
        # every mask engine has always had.
        #
        # NEGATIVE RESULT, 2026-09-19 -> 2026-09-21: `occlusion_state == 'partial'`
        # used to discard the whole generated face here (restore the landmark
        # hull from the plate). It was gated at 8% of the interior 2d106
        # landmarks reading HIGH in the occluder mask, i.e. six landmarks, and
        # the occluder's "not visible face" is also hair, eyebrows at the
        # hairline and any soft mask edge, so on the user's clip it fired on 14
        # of 24 single-face previews (start_react.js log, 2026-09-21) with the
        # identity matcher already satisfied. The verdict also flips frame to
        # frame at the mask boundary, so the face appeared and disappeared --
        # the reported "flicker" -- and any real hand or microphone turned the
        # swap off entirely instead of being masked. Moving the stamp after the
        # mask stabilizer (778a40e) did not change that. The stamp itself is
        # kept for diagnostics; nothing in the render path refuses on it.
        _occlusion_state = (target_face.get('occlusion_state')
                            if isinstance(target_face, dict)
                            else getattr(target_face, 'occlusion_state', None))
        _is_partly_occluded = (
            _occlusion_state == 'partial'
            or _face_occluded_frac(target_face) > 0.05
        )
        _is_interacting = (
            region is not None
            or getattr(target_face, '_is_interacting', False)
            or (isinstance(target_face, dict) and target_face.get('_is_interacting', False))
            or face_contact.unreliable(target_face)
        )
        if _is_partly_occluded:
            _audit_hit('  of those, partly behind an object (masked, still swapped)')

        verify_rotation = applied_rotation_action or rotation_action
        if _vs is not None and self._verify_worth_it(verify_rotation, _head_angles, target_face=target_face, region=region):
            # Profiled, because it is a detection and it used to be invisible:
            # every other model stage in this function reports into STAGE TIMING,
            # and an unprofiled one that runs once per swapped face is exactly
            # the kind of cost that shows up as "the GPU is at 80% now" with
            # nothing in the table to blame.
            # Guarded like every other detect site (see the two in
            # process_frame). It is a detection running from a swap worker
            # thread, so on a card small enough for the analyser pool to be
            # disabled it would otherwise put N threads through one shared ORT
            # session with no lock — the freeze d63982d fixed everywhere else.
            _verify_tol = _swap_verify_tol_for(swap_p)
            _verify_shape_tol = None
            # A head turned past profile has no face to swap onto, and the
            # shipped tolerances pass what the swapper paints there -- see
            # VERIFY_AWAY_YAW. Judge it at the stricter pair. The jaw-free yaw
            # (`_head_angles`) is used so an open mouth cannot move the reading.
            if VERIFY_AWAY_YAW > 0:
                try:
                    if abs(float(_head_angles()[0])) >= VERIFY_AWAY_YAW:
                        _verify_tol = min(float(_verify_tol if _verify_tol is not None
                                                else SWAP_MOVED_TOL),
                                          VERIFY_AWAY_MOVED_TOL)
                        _verify_shape_tol = VERIFY_AWAY_SHAPE_TOL
                except Exception as _degrade_error:
                    _swallowed("roop/ProcessMgr.py:verify-away", _degrade_error, "fallback continued")
            with _prof('verify'), _gpu_guard(pooled=analysis_pooled(), owner='analysis'):
                result = self._verify_after(
                    result, _vs, tol=_verify_tol,
                    rotation_action=verify_rotation, shape_tol=_verify_shape_tol)

        return result





























    def unload_models():
        pass


    def release_resources(self):
        for p in self.processors:
            p.Release()
        self.processors.clear()
        # FIX: Null out writer references after closing so GC can collect them
        if self.videowriter is not None:
            self.videowriter.close()
            self.videowriter = None
        if self.streamwriter is not None:
            self.streamwriter.Close()
            self.streamwriter = None
        # FIX: Clear face data and cached frame references so nothing holds VRAM-backed data
        self.input_face_datas = []
        self.target_face_datas = []
        self.target_face_groups = []
        self.last_swapped_frame = None
        self.face_masks = {}
        self._temporal_faces = None
        self._cast_order_cache = None     # holds the old dict otherwise (see _cast_slots)
        self.stage2_frame_plan = {}
        self._stage0 = None
        self._reset_dispatch_tracker()
        if getattr(self, '_temporal_identity', None) is not None:
            self._temporal_identity.reset()
        if getattr(self, '_temporal_occlusion', None) is not None:
            self._temporal_occlusion.reset()
        if getattr(self, '_temporal_expression', None) is not None:
            self._temporal_expression.reset()
        if getattr(self, '_target_appearance', None) is not None:
            self._target_appearance.reset()
        if getattr(self, '_temporal_compositing', None) is not None:
            self._temporal_compositing.reset()
        if getattr(self, '_temporal_quality', None) is not None:
            self._temporal_quality.reset()
        # Teardown: the enhancer stabiliser's per-track history (and its
        # frequency-split low-band state) must not outlive the render.
        if getattr(self, 'enh_stabilizer', None) is not None:
            self.enh_stabilizer.reset()
        self._track_assignments = None
        self._track_source_map = None
        self._over_gate_tracks = None
        self._over_gate_fallback_cap = None
        self._precomputed_kps = None
        self._lipsync_audio = None
        self._memory_stage_log = []
        self._psutil_proc = None
        gc.collect()
