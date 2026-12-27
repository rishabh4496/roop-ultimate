"""Pre-pass computation for ProcessMgr: identity tracks, temporal detection,
keypoint stabilisation and SAM2 mask precomputation.

Everything here runs BEFORE the swap loop and produces per-frame lookups the
loop consumes, which is why it forms a coherent slice: the swap pass then does
no detection of its own for tracked runs.

A mixin, so the method bodies move verbatim and `self` is unchanged.
"""
from roop.degrade import swallowed as _swallowed
from typing import Optional, Any, Dict, List, Set, Tuple

import collections
import os
import time
from concurrent.futures import ThreadPoolExecutor
from queue import Queue, Empty as _QueueEmpty, Full as _QueueFull
from threading import Thread
from collections import deque as _deque

import cv2
import numpy as np


def is_synthetic_face(face):
    """Return whether ``face`` has guessed rather than detected geometry.

    Interpolated and coasted observations carry a track embedding by design, so
    downstream identity gates cannot tell that their landmarks were invented.
    They are safe for continuity bookkeeping, but not safe as alignment input
    for a neural face paste when an object or fast motion hid the face.
    """
    try:
        if isinstance(face, dict):
            return bool(face.get('_interpolated') or face.get('_coasted'))
        getter = getattr(face, 'get', None)
        if getter is not None:
            return bool(getter('_interpolated', False) or getter('_coasted', False))
        return bool(getattr(face, '_interpolated', False) or
                    getattr(face, '_coasted', False))
    except (AttributeError, TypeError, ValueError):
        return False


def _record_gap_anchor_score(face, left, right):
    """Keep the weaker of the two real detections around an accepted one-frame gap."""
    if left is None or right is None or is_synthetic_face(left) or is_synthetic_face(right):
        return
    scores = (getattr(left, 'det_score', None), getattr(right, 'det_score', None))
    if all(score is not None and np.isfinite(score) for score in scores):
        face['_gap_anchor_det_score'] = float(min(scores))


def track_source_index(binding):
    """Return the source index carried by a track-source binding.

    ``_track_source_map`` deliberately keeps the source index alongside the
    track's mean embedding: ``(source_index, embedding)``. The embedding is
    useful to diagnostics and legacy spatial fallback, but it is not another
    source identifier. Keeping this unpacking in one helper prevents the exact
    track-ID path from comparing the tuple itself with the allowed integer
    source indices.
    """
    if isinstance(binding, (tuple, list)):
        return binding[0] if binding else None
    return binding

from roop.procmgr_runtime import (_TRACK_OCC_ABSORB, _TRACK_OCC_ABSORB_MAX, _TRACK_POSE_WEIGHT,
                                  _POSE_W_FULL_DEG, _POSE_W_ZERO_DEG, _POSE_W_FLOOR)
from roop.procmgr_runtime import (_DEBUG_MATCH, _TRACK_EMB_MAX, _TRACK_ASSIGN_MAX,
                                  _TRACK_ASSIGN_FLOOR,
                                  _TRACK_ASSIGN_FLOOR_ADAFACE,
                                  _TRACK_ASSIGN_MIN_OBS, _TRACK_REID_MAX,
                                  _TRACK_STITCH, _TRACK_STITCH_GAP,
                                  _TRACK_STITCH_DIST, _TRACK_STITCH_SIZE,
                                  _TRACK_STITCH_EMB, _TRACK_STITCH_AMBIG,
                                  _TRACK_INHERIT_MAX, _TRACK_INHERIT_GAIN,
                                  _TRACK_INHERIT_MARGIN, _TRACK_ELIM_FRAC,
                                  _INTERP_MAX_TRAVEL, _INTERP_MAX_SCALE,
                                  _INTERP_COLLIDE_FRAC,
                                  _COAST_FRAMES, _COAST_LOST_FRAMES,
                                  _COAST_MIN_HITS,
                                  _FLOW_COAST, _FLOW_ALIGN,
                                  _BYSTANDER_VETO, _BYSTANDER_MIN_OBS)
from roop.association_cost import (mahalanobis_bbox, multicue_cost,
                                   prototype_update_allowed, uncross_shared_crops)
from roop.flow_coast import (FlowCoaster, bridge_gap, spread_residual, chain_policy,
                             SUBSTITUTE, REFRESH, CONTINUE, REANCHOR)
from roop.bystander_bank import TargetBank, bystanders_from_tracks

import roop.globals
from roop.procmgr_runtime import _configured_flow_gap
from roop import session_pool
from roop.face_util import get_all_faces, analysis_pooled, solve_pose_5pt
from roop.identity_lock import verification_frozen
from roop.sam2_runs import _uncovered
from roop import face_contact, hard_spans, track_lock, tracking_config
from roop import recognizer_adaface as _ada
from roop.recognition_registry import get_model_spec
from roop.utilities import compute_cosine_distance
from roop.procmgr_runtime import _prof, _gpu_guard, pause_scope, wait_while_paused, PROGRESS_BAR_FORMAT, _TRACK_OVERLAP_FRAC, ChunkedProgress, bar_write, publish_eta, audit_detect_frame_begin, audit_detect_miss_here
from roop.temporal_tracker import TemporalFaceTracker
from roop.range_seek import seeker_for
from roop import stage_telemetry as _stage_telemetry
from roop.temporal_color import face_tone
from roop.stage2_plan import (build_stage2_plan, check as stage2_check,
                              summary as stage2_summary)


def _embedding_update_allowed(reference, candidate, max_distance):
    try:
        distance = float(compute_cosine_distance(reference, candidate))
        threshold = float(max_distance)
    except (TypeError, ValueError, OverflowError):
        return False
    return bool(np.isfinite(distance) and np.isfinite(threshold) and distance <= threshold)


def _linear_assignment_with_unmatched(cost_matrix, unmatched_cost=1e4):
    """Solve gated pairs with explicit per-face and per-track unmatched choices."""
    from scipy.optimize import linear_sum_assignment

    costs = np.asarray(cost_matrix, dtype=np.float64)
    if costs.ndim != 2 or not np.isfinite(unmatched_cost) or unmatched_cost <= 0:
        return []
    n_faces, n_tracks = costs.shape
    if not n_faces or not n_tracks:
        return []
    invalid_cost = max(1e5, 2.0 * float(unmatched_cost) + 1.0)
    size = n_faces + n_tracks
    augmented = np.full((size, size), invalid_cost, dtype=np.float64)
    usable = np.isfinite(costs) & (costs >= 0.0)
    augmented[:n_faces, :n_tracks] = np.where(usable, costs, invalid_cost)
    augmented[np.arange(n_faces), n_tracks + np.arange(n_faces)] = unmatched_cost
    augmented[n_faces + np.arange(n_tracks), np.arange(n_tracks)] = unmatched_cost
    augmented[n_faces:, n_tracks:] = 0.0
    rows, cols = linear_sum_assignment(augmented)
    return sorted((int(r), int(c)) for r, c in zip(rows, cols)
                  if r < n_faces and c < n_tracks and usable[r, c]
                  and costs[r, c] < unmatched_cost)


class _DetectionResult(list):
    """List-compatible detector result carrying the actual path used."""

    def __init__(self, faces=(), mode='full'):
        super().__init__(faces or [])
        self.mode = mode
        # (rescue_allowed, (attempted, gained)) when a full-frame detect ran
        # under the small-card backoff; None otherwise (ROI hit, coast, stop).
        self.rescue = None


def no_source_reason(dd, near, assign_max):
    """Why a track bound to no source, named accurately.

    `dd` maps a captured person to that person's distance from this track. It
    is EMPTY when no captured target person carries an embedding -- nothing was
    ever compared, so the caller's `near` is NaN.

    That case has to be tested FIRST, because NaN fails every comparison:
    `nan > assign_max` is False, so an over-the-gate test does not catch it and
    the decision falls through to the margin/concurrency line. The audit then
    names a refusal that never happened -- the track was not refused on margin,
    it was never a candidate. Real logs read
    `3 tracks ... 0 matched to a source` beside three margin refusals that no
    margin produced, which sends the reader to the gate constants instead of to
    the missing capture.
    """
    if not dd:
        return 'no captured target person to compare against'
    if near > assign_max:
        return 'over the gate'
    return 'refused by margin/concurrency'


def identity_weight(face):
    """How much one observation counts toward its track's IDENTITY mean (0..1].

    1.0 up to _POSE_W_FULL_DEG of yaw, then linearly down to _POSE_W_FLOOR at
    _POSE_W_ZERO_DEG and flat beyond, read off the 5 keypoints (solve_pose_5pt
    convention, see roop/head_pose.py). A face with no usable keypoints, or
    with weighting disabled, counts 1.0 -- exactly the old unweighted mean.
    See _TRACK_POSE_WEIGHT in roop/procmgr_runtime.py for why.
    """
    if not _TRACK_POSE_WEIGHT:
        return 1.0
    kps = getattr(face, 'kps', None)
    if kps is None:
        return 1.0
    try:
        from roop.head_pose import head_pose_from_kps
        hp = head_pose_from_kps(kps)
    except Exception as _exc:                       # a malformed test double, not a real face
        _swallowed("roop/procmgr_tracking.py:identity_weight", _exc, "unweighted")
        return 1.0
    if hp is None or not np.isfinite(hp.yaw):
        return 1.0
    a = abs(float(hp.yaw))
    if a <= _POSE_W_FULL_DEG:
        return 1.0
    if a >= _POSE_W_ZERO_DEG:
        return _POSE_W_FLOOR
    t = (a - _POSE_W_FULL_DEG) / (_POSE_W_ZERO_DEG - _POSE_W_FULL_DEG)
    return float(1.0 - t * (1.0 - _POSE_W_FLOOR))


def _readahead_depth(cap, budget_mb=256.0, lo=4, hi=16):
    """How many decoded frames of lead fit inside a memory budget.

    The read-ahead queue holds FULL-RESOLUTION frames, so a fixed depth means a
    completely different memory bill per format: 16 frames is ~0.1GB at 1080p
    but ~0.4GB at 4K, and the deep end buys nothing once the detector is the
    slower half. Sizing by bytes keeps the measured 1080p lead intact (the
    budget is far above what 16 frames cost there, so it clamps to `hi`) while
    stopping large formats from ballooning.

    Falls back to `hi` if the dimensions can't be read — the previous behaviour,
    and this is a performance hint, not a correctness input.
    """
    try:
        budget_mb = float(os.environ.get('ROOP_TRACK_READAHEAD_MB', budget_mb))
    except (TypeError, ValueError):
        pass
    try:
        per_frame = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                     * int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) * 3)
    except Exception as _degrade_error:
        _swallowed("roop/procmgr_tracking.py:93", _degrade_error, "fallback continued")
        per_frame = 0
    if per_frame <= 0:
        return hi
    return max(lo, min(hi, int((budget_mb * 1024 * 1024) // per_frame)))


def _begin_pass(manager, name, total):
    """Another pass of Stage 2 starts: the terminal and the web UI count it, or both stand still at 100% for as long as
    it takes (21 minutes on a 34 minute clip). Returns the function that takes (done, total)."""
    _stage_telemetry.phase(_stage_telemetry.STAGE_2_ACTIVE_PREPASS, name, total)
    show, shown = getattr(manager, 'progress_gradio', None), [0.0]

    def note(done, of):
        _stage_telemetry.progress(_stage_telemetry.STAGE_2_ACTIVE_PREPASS, done, of)
        now = time.monotonic()                   # rarely: with little video memory free the web UI's hook empties the cache
        if show is not None and (done >= of or now - shown[0] >= 2.0):
            shown[0] = now
            show((done, of), desc=name, total=of, unit='frames')
    return note


# Longest hole filled by a straight line without optical flow having followed it.
_LINEAR_GAP_MAX = 10


class TrackingMixin:
    def _solve_tracks(self, source_video, frame_start, frame_end, frame_count, sam2_p=None):
        """Between the finder's tracks and the swap, one model on the GPU at a time: follow people with SAM 2, place the
        hard frames by tracked points, then solve positions, on/off and cut-outs. All of it ends on the face records."""
        self._tracking_report = report = dict(tracking_config.values(), lock='off')
        people = sam2_p or self._follow_people(source_video, frame_start, frame_end, frame_count)
        report.update(people='mask engine' if sam2_p else self._sam2_ran or 'off',
                      people_frames=len(getattr(people, 'precomputed', None) or ()))
        self._find_again(int(frame_count or 0), people)
        self._run_point_stage(source_video, frame_start, frame_count, people, seal=False)
        self._run_lock_stage(frame_start, frame_count, people, seal=False)
        # Seal the smoothed trajectory once after Points and Lock are final
        # (instead of rebuilding ~6s x 3 across intermediate states).
        self._seal_trajectory(frame_start, frame_count)
        # nothing of this may still hold video memory when the swap models load
        from roop.model_lifecycle import end_stage
        end_stage('stage2')
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _follow_people(self, source_video, frame_start, frame_end, frame_count):
        """SAM 2 as evidence, when it is not the mask engine. `_sam2_ran` says afterwards what the records rest on:
        the size, 'unused' (nothing was in doubt), 'failed' or None."""
        import types
        self._sam2_ran = None
        tracking = tracking_config.current()
        if tracking.sam2 is None or tracking.speed == 'off' or not getattr(self, '_temporal_faces', None):
            return None
        from roop import samurai_sentry
        size, why = samurai_sentry.usable_size(tracking.sam2)
        if why:
            print(f'[SAM2] {tracking.sam2} not used{f", {size} instead" if size else ""}: {why}', flush=True)
        if size is None:
            return None
        people = types.SimpleNamespace(size=size, precomputed=None, _orig_hw=None)
        self._sam2_ran = size
        self._run_sam2_prepass(people, source_video, frame_start, frame_end, frame_count,
                               everywhere=tracking.speed == 'full_shot')
        return people

    def _run_sam2_prepass(self, sam2_p, source_video, frame_start, frame_end, frame_count, everywhere=None):
        """Follow the people of every shot with SAM 2 (roop/samurai_sentry.py) over only the frames the earlier
        stages kept (roop/sam2_runs.py). Never raises: a SAM 2 failure leaves the swap unmasked, as it always did.
        `everywhere` is None for the mask engine, which needs every frame, and says where to look without it."""
        from roop import sam2_runs, vram_governor
        from roop.samurai_sentry import SamuraiSentryTracker
        from roop.shot_feed import VideoFeed
        sam2_p.precomputed = {}
        frame_count = int(frame_count or 0)

        def going():
            wait_while_paused()
            return bool(roop.globals.processing)

        tracker = feed = None
        try:
            shots = sam2_runs.shots_from_tracks(
                getattr(self, '_temporal_faces', None) or {}, getattr(self, '_track_source_map', None) or {},
                getattr(self, '_shot_boundaries', None), frame_count, everywhere is not False)
            if not shots and everywhere is not None:
                self._sam2_ran = 'unused'
                print('[SAM2] nobody comes near a swapped face and none was lost; not needed', flush=True)
                return
            if not shots:
                shots = self._detect_sam2_shots(source_video, frame_start, frame_count)
            if not shots or not going():
                return
            n, pct = sam2_runs.coverage(shots, frame_count)
            if not vram_governor.admit_transient('sam2_tracker', 1800):
                raise RuntimeError('not enough free video memory')
            tracker = SamuraiSentryTracker(sam2_p.size)
            feed = VideoFeed(source_video, frame_start or 0, frame_count, size=tracker.size,
                             device=tracker.device.type, keep_going=going)
            print(f'[SAM2] following {max(len(s[2]) for s in shots)} person(s) at most in {len(shots)} shot(s), '
                  f'{n} of {frame_count} frame(s) ({pct:.1f}%)', flush=True)
            sam2_p._orig_hw = feed.shape
            note = _begin_pass(self, 'Follow people', n)
            for frame_idx, people in tracker.track_shots(feed, shots):
                sam2_p.precomputed[frame_idx] = people
                if len(sam2_p.precomputed) % 10 == 0 or len(sam2_p.precomputed) == n:
                    note(len(sam2_p.precomputed), n)
            s = tracker.stats
            print(f'[SAM2] {s["frames"]} frames at {s["frames"] / max(s["seconds"], 1e-6):.0f} fps; learned from '
                  f'{s["admitted"]}, refused {sum(s["refused"].values())} {s["refused"]}, '
                  f'{s["rejected_jumps"]} jump(s) onto another person rejected', flush=True)
        except Exception as e:
            print(f'[SAM2] pre-pass failed ({e}); '
                  + ('falling back to unmasked swap' if everywhere is None else 'the faces stay as tracked'))
            sam2_p.precomputed = {}
            if everywhere is not None:
                self._sam2_ran = 'failed'
        finally:
            for part in (feed, tracker):
                if part is not None:
                    part.close()
            vram_governor.release_transient('sam2_tracker')

    def _find_again(self, frame_count, people):
        """Records for a target the finder lost in a hug while SAM 2 saw them all along. The points then place them."""
        from roop import sam2_runs
        faces, sources = getattr(self, '_temporal_faces', None), getattr(self, '_track_source_map', None) or {}
        masks = getattr(people, 'precomputed', None)
        if not masks or not faces or not track_lock.enabled():
            return
        try:
            made = [(x.frame, self._face_between(x, sources)) for x in sam2_runs.lost_in_contact(
                faces, sources, getattr(self, '_shot_boundaries', None), frame_count, masks)]
        except Exception as e:
            print(f'[SAM2] could not fill the gaps of the finder ({e}); they stay open', flush=True)
            return
        for f, face in made:
            faces[f] = sorted([*faces.get(f, ()), face], key=lambda x: float(x['bbox'][0]))
        self._note_tracking(found_again=len(made))
        if made:
            print(f'[SAM2] {len(made)} face(s) that the finder lost in close contact were found again', flush=True)

    def _face_between(self, lost, sources):
        """The record of a `sam2_runs.Lost`: between its two sightings, moved to where SAM 2 saw the person."""
        a = lost.before
        _, mean = sources.get(a['_track_id']) or (None, a.get('embedding'))      # "swap all" binds nobody
        face = self._interp_face(a, lost.after, lost.share, mean)
        # measured on the first sighting's picture, or a position the smoother worked out for it
        face = type(a)({k: v for k, v in face.items() if k not in (
            '_sharp', '_look', '_stage2_geometry', '_stage2_reset', '_stabilized_affine', '_stabilized_template',
            '_stabilized_pose', 'landmark_3d_68', track_lock.TONE)})
        shift = lost.shift.astype(np.float32)
        face['kps'], face['bbox'] = face['kps'] + shift, face['bbox'] + np.tile(shift, 2)
        if face.get('landmark_2d_106') is not None:
            face['landmark_2d_106'] = face['landmark_2d_106'] + shift
        if a.get(track_lock.RAW) is not None:
            face[track_lock.RAW] = (face['kps'].copy(), face.get('landmark_2d_106'), face['bbox'].copy())
        return face

    def _run_point_stage(self, source_video, frame_start, frame_count, sam2_p=None, seal=True):
        """Place the covered, blurred or fast-turning faces by tracked points (roop/point_stage.py), between tracking
        and the swap. `_points_mode` says afterwards what the face records hold. Only a dead GPU gets through."""
        import time as _time
        from roop import gpu_recovery, point_stage, point_tracker, shot_feed, vram_governor
        self._points_mode, self._point_evidence = 'off', {}
        mode, faces = hard_spans.mode(), getattr(self, '_temporal_faces', None)
        if mode == 'off' or not faces:
            return

        def going():
            wait_while_paused()
            return bool(roop.globals.processing)

        tracker = feed = None
        source_map = getattr(self, '_track_source_map', None) or {}
        frame_count = int(frame_count or 0)
        try:
            stride = max(int(getattr(getattr(self, '_temporal_tracker', None), 'detect_interval', 1) or 1),
                         int(os.environ.get('ROOP_TEMPORAL_STEP', '1') or '1'))
            jobs = point_stage.find(faces, source_map, getattr(self, '_shot_boundaries', None), frame_count, mode,
                                    getattr(sam2_p, 'precomputed', None), stride=stride)
            if not jobs:
                self._points_mode = mode if mode == 'full_shot' else 'easy'      # the faces are right for every mode
                print('[Points] no covered, blurred or fast-turning stretch; every face stays as tracked', flush=True)
                return
            reason = point_tracker.unavailable_reason()
            if reason:
                print(f'[Points] not used: {reason}', flush=True)
                return
            self._points_mode = 'failed'
            size, need_mb = (512, 2700) if mode == 'ultra' else (320, 1500)
            if not vram_governor.admit_transient('point_tracker', need_mb):
                raise RuntimeError('not enough free video memory')
            tracker = point_tracker.TapNextFaceTubeTracker(size)
            feed = shot_feed.VideoFeed(source_video, frame_start or 0, frame_count, keep_going=going)
            t0 = _time.perf_counter()
            r = point_stage.run(jobs, feed, tracker, going,
                                _begin_pass(self, 'Fix hard faces', point_stage.length(jobs)))
            self._point_evidence = r.seen
            self._note_tracking(hard_spans=r.stretches, hard_faces=r.frames, placed_by_points=r.corrected)
            if going():
                self._points_mode = mode
            why = ', '.join(f'{n} {name}' for name, n in r.reasons.items())
            cue_counts = getattr(r, 'cue_counts', None)
            cues = ''
            if cue_counts:
                cue_items = cue_counts.most_common() if hasattr(cue_counts, 'most_common') else cue_counts.items()
                cue_parts = [f'{name}={n}' for name, n in cue_items if n]
                if cue_parts:
                    cues = f' | cues: {", ".join(cue_parts)}'
            print(f'[Points] mode={mode} crop={size}px | {r.stretches} hard stretch(es), {r.frames} face(s) on them: {r.corrected} placed by tracked '
                  f'points, {r.kept} kept as they were{f" ({why})" if why else ""}{cues}; '
                  f'{_time.perf_counter() - t0:.0f} s', flush=True)
        except Exception as e:
            if gpu_recovery.is_fatal_cuda_error(e):
                raise
            print(f'[Points] failed ({e}); the remaining faces stay as tracked', flush=True)
        finally:
            for part in (feed, tracker):
                if part is not None:
                    part.close()
            vram_governor.release_transient('point_tracker')
        if tracker is not None:                      # both are made from the faces, and a resume compares them
            self.stage2_frame_plan = build_stage2_plan(faces, source_map)[0]
            if seal:
                self._seal_trajectory(frame_start, frame_count)

    def _run_lock_stage(self, frame_start, frame_count, sam2_p=None, seal=True):
        """Final positions, swap on or off and identity freeze per face (roop/track_lock.py). A failure leaves the faces
        as tracked, with the causal filter's positions."""
        faces, source_map = getattr(self, '_temporal_faces', None), getattr(self, '_track_source_map', None) or {}
        if not track_lock.enabled() or not faces:
            return
        try:
            r = track_lock.apply(
                faces, source_map, getattr(self, '_shot_boundaries', None), int(frame_count or 0),
                masks=getattr(sam2_p, 'precomputed', None), points=getattr(self, '_point_evidence', None),
                mask_engine=any(getattr(p, 'type', None) == 'mask' for p in getattr(self, 'processors', None) or ()),
                sar=float(getattr(roop.globals, 'video_sar', 1.0) or 1.0),
                stalls=getattr(self, '_time_breaks', None) or ())
        except Exception as e:
            print(f'[Lock] failed ({e}); the faces stay as tracked', flush=True)
            self._note_tracking(lock='failed')
            return
        print(f'[Lock] {r.faces} swapped face(s): {r.smoothed} placed by the two-way smoother, {r.faded} faded in or '
              f'out, {r.frozen} covered, blurred or in profile, where the embedding may not veto. '
              f'tracking_engine: classic disables.', flush=True)
        self._note_tracking(lock='on', points=getattr(self, '_points_mode', 'off'), swapped_faces=r.faces,
                            smoothed=r.smoothed, fading=r.faded, frozen=r.frozen)
        self._mark_people_in_front(int(frame_count or 0), sam2_p)
        self.stage2_frame_plan = build_stage2_plan(faces, source_map)[0]
        if seal:
            self._seal_trajectory(frame_start, frame_count)

    def _note_tracking(self, **facts):
        """For the readouts (GET /api/trajectory/tracking): what the tracking stages did on this job."""
        self._tracking_report = {**(getattr(self, '_tracking_report', None) or {}), **facts}

    def _mark_people_in_front(self, frame_count, people):
        """Note on each swapped face where somebody who is not swapped stands in front of it."""
        from roop import foreground_cutout
        masks, shape = getattr(people, 'precomputed', None), getattr(people, '_orig_hw', None)
        now = tracking_config.current()
        if not masks or shape is None or not (now.cutout or now.zorder):
            return
        try:
            n = foreground_cutout.mark(self._temporal_faces, getattr(self, '_track_source_map', None) or {},
                                       getattr(self, '_shot_boundaries', None), frame_count, masks, shape,
                                       zorder=now.zorder, cutout=now.cutout)
        except Exception as e:
            print(f'[Cutout] failed ({e}); nobody is cut out of the swap', flush=True)
            return
        self._note_tracking(cutouts=n)
        print(f'[Cutout] {n} swapped face(s) with somebody in front, who keep(s) their own pixels', flush=True)

    def _detect_sam2_shots(self, source_video, frame_start, frame_count):
        """Without tracks: whom a detector finds on a few frames of each Stage 1 range, else of the clip."""
        from roop import hdr_pipeline, sam2_runs
        from roop.face_util import get_all_faces
        spans = sam2_runs.spans_without_tracks(getattr(self, '_active_ranges', None), frame_count)
        cap = hdr_pipeline.video_capture(source_video)
        shots = []
        try:
            seeker = seeker_for(cap, source_video, n_ranges=5 * len(spans), first_start=(frame_start or 0) + spans[0][0])
            for first, last in spans:
                seen = {}
                for f in sam2_runs.frames_to_look_at(first, last):
                    if not seeker.goto((frame_start or 0) + f):
                        break
                    ok, frame = seeker.read()
                    if not ok or frame is None:
                        break
                    with pause_scope(lambda: bool(roop.globals.processing)) as allowed:
                        if not allowed:
                            return []
                        with _gpu_guard(pooled=analysis_pooled(), owner='analysis'):
                            seen[f] = [x for x in get_all_faces(frame) or [] if getattr(x, 'bbox', None) is not None]
                shot = sam2_runs.shot_from_detections(first, last, seen)
                if shot is not None:
                    shots.append(shot)
        finally:
            cap.release()
        return shots

    @staticmethod
    def _bbox_iou(a, b):
        ax0, ay0, ax1, ay1 = a; bx0, by0, bx1, by1 = b
        ix0, iy0 = max(ax0, bx0), max(ay0, by0)
        ix1, iy1 = min(ax1, bx1), min(ay1, by1)
        iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
        inter = iw * ih
        if inter <= 0:
            return 0.0
        ua = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter
        return inter / ua if ua > 0 else 0.0

    def _precompute_tracks(self, source_video, frame_start, frame_end, frame_count,
                           awebp_frames=None, step=3, collect_obs=False,
                           desc='Tracking identities'):
        """Identity-lock pass 1: build tracklets (IoU + embedding association)
        across the clip, assign each tracklet to ONE source via its mean embedding,
        and store {frame_idx: [(bbox_centroid, src_index, emb_mean), ...]} for pass 2 to look
        up by nearest centroid and embedding similarity — so a person keeps the same source
        for the whole clip instead of being re-matched (and possibly flipped) every frame.

        Also serves as the shared scan for the temporal-detection pre-pass:
        step=1 detects every frame, collect_obs=True stores each track's Face
        observations ({frame_idx: Face} under track['obs']), and awebp_frames
        feeds pre-decoded animated-WebP frames instead of a VideoCapture.
        Returns the full track list (active + retired)."""
        import os
        from roop.face_util import get_all_faces, get_all_faces_in_roi, get_all_faces_hires

        # Skip-frames step (N=3 runs detection on 33% of frames; N=1 scans all)
        TRACK_STEP = max(1, int(step))

        # Opt-in: when exactly one track is active, detect within a padded crop
        # around its predicted bbox instead of the full frame. Same detector
        # canvas size -> same compute, but the tracked face fills much more of
        # it, improving recall on rotated/angled faces. Falls back to a
        # full-frame detect on a miss (occlusion, fast motion, re-entry), so it
        # never loses a face the old full-frame path would have found. Skipped
        # entirely with 0 or >1 active tracks to avoid extra detector calls in
        # multi-face scenes (kept identical to today's full-frame behaviour there).
        #
        # A >1-track version (ROI-redetect only the track(s) the full-frame
        # pass came back short of) was tried and MEASURED to regress: on d9's
        # touching-faces stress test it turned 9.0% not-swapped into 13.0% and
        # stripped a 90%-of-clip track of its source entirely. Root cause:
        # get_all_faces_in_roi's crop around the MISSING track's predicted box
        # is wide enough that for two people standing close/touching it can
        # also re-see the ALREADY-found person, at a slightly different
        # scale/offset than the full-frame pass gave it — the IoU dedup check
        # doesn't recognise it as the same face, so a phantom duplicate gets
        # appended and corrupts track association. Reverted; see the swap-time
        # partial-miss rescue in ProcessMgr.py for the version of this fix that
        # held up (it recovers a missing face for THIS frame's swap without
        # feeding a duplicate observation back into track-building).
        ROI_CROP = os.environ.get('ROOP_TRACK_ROI_CROP', '0') == '1'

        # Second and third attempts at the >1-track miss case, after the
        # crop-based one above regressed (d9: 9.0% -> 13.0% not-swapped).
        # BOTH ALSO MEASURED WORSE. Kept OFF by default (opt-in only, for
        # anyone who wants to pick this investigation back up) — do not
        # default this on without a new mechanism, not just a new variant of
        # "detect the missing face again and feed it back into track-building":
        #
        #   v2 (REPLACE): when the base pass at the configured resolution
        #   comes back short of the active-track count, redo the WHOLE frame
        #   at a higher resolution and use that result outright. d9: 11.0%
        #   not-swapped. Better than the crop version (a full-frame pass lets
        #   the detector's own NMS separate two close faces properly, instead
        #   of guessing from a truncated crop window), but still worse than
        #   baseline: "no track entry matched" genuinely improved (8.7% ->
        #   5.1%, more real recoveries), but "veto: source used twice in
        #   frame" got worse (6.3% -> 9.3%) because EVERY face in the frame —
        #   including the one already found correctly — got re-embedded at
        #   the different canvas size, shifting its similarity to its own
        #   track's established (configured-resolution) mean for no reason
        #   tied to the actual miss.
        #
        #   v3 (MERGE): fixed v2's re-embedding bug — keep the base pass's
        #   faces untouched, only APPEND the genuinely new face the hi-res
        #   pass found beyond what the base pass already had. Measured WORSE
        #   STILL: d9 15.1% not-swapped, and track stitching itself degraded
        #   (fragments refused chaining: 1 -> 5). So the re-embedding theory
        #   was real but not the dominant effect — introducing ANY observation
        #   from a different detector resolution, however carefully merged,
        #   destabilises the tracker's embedding-consistency assumptions
        #   enough to cost more than the miss it recovers.
        #
        # Read together, three attempts got progressively WORSE, not closer:
        # this is evidence against "add another detection pass" as a family
        # of fixes for this problem, not just against any one implementation
        # of it. A future attempt should look at whether the EXISTING
        # gap-fill/interpolation mechanism (see the "INTERPOLATED landmarks"
        # line in the SWAP AUDIT report — faces filled in from neighbours
        # rather than detected) can be leaned on harder for a track that is
        # still active and briefly missing, instead of trying to detect the
        # miss away with a second pass.
        HIRES_MISS = os.environ.get('ROOP_TRACK_HIRES_MISS', '0') == '1'
        HIRES_DET_SIZE = int(os.environ.get('ROOP_TRACK_HIRES_DETSIZE', '960'))

        # active = tracks seen within STALE frames (candidates for matching);
        # retired = older tracks, kept only for the final source assignment. This
        # keeps the per-frame match loop small on long clips. emb_mean is updated
        # via EMA with outlier filtering.
        active, retired = [], []
        next_id = 0
        per_frame = {}       # frame_idx -> [(centroid(2,), track_id)]
        # The existing whole-clip track builder remains the source-assignment
        # authority. In temporal mode, this companion state machine decides
        # whether the next detector call can use an ROI and records explicit
        # confidence/lifecycle state without replacing that established logic.
        temporal_tracker = TemporalFaceTracker.from_env() if collect_obs else None
        self._temporal_tracker = temporal_tracker
        self._temporal_frame_shape = None
        # `prepass_detect_interval` K (roop/prepass_policy.py): the detector runs on every K-th frame and the
        # frames between are carried by optical flow. 1 = every frame, the behaviour before the setting.
        detect_k = int(getattr(temporal_tracker, 'detect_interval', 1) or 1) if temporal_tracker is not None else 1
        # Stage 1's bitstream scene cuts (frames relative to frame_start). A HINT, not a verdict: it forces a
        # full-frame detection on that frame so no key frame is spent on a stale ROI, but it is NOT recorded as a
        # shot boundary - a heuristic's false positive must not forbid gap-filling across a real continuous shot.
        cut_hints = set(getattr(self, '_stage1_cut_hints', None) or ()) if temporal_tracker is not None else set()
        self._stage1_cut_hints_used = 0
        # A track's flow chain starts once it has this many clean observations. 3 at K = 1: the detector sees
        # every frame, so a track that cannot even collect three is not worth a chain. With a detection every K
        # frames three observations is 2K frames, and the first 2K frames of every track (a whole shot of a short
        # one) would be bridged by geometry alone; the chain's own checks (forward-backward, rigid fit, arrival
        # at the closing detection) are what keep a bad one out, not the count.
        flow_min_obs = 3 if detect_k == 1 else 1
        # Optical-flow landmark propagation (roop/flow_coast.py). Only where a
        # gap-fill consumer exists (collect_obs) and every frame is scanned: a
        # flow chain needs consecutive frames, and with a stride the frames in
        # between would have no flow entry to bridge across.
        flow_on = bool(_FLOW_COAST and collect_obs and TRACK_STEP == 1)
        gray_ring = {}
        sharp_on = flow_on and hard_spans.mode() != 'off'
        tone_on = bool(collect_obs and track_lock.enabled() and tracking_config.current().color_lock)
        flow_stats = {'anchored': 0, 'steps': 0, 'refused': 0, 'closed': 0,
                      'aligned': 0, 'occ_steps': 0, 'occ_failed': 0}
        align_on = bool(flow_on and _FLOW_ALIGN)
        self._flow_stats = flow_stats
        # Which tracker moves the flow chain's points between crops (roop/flow_backend.py: NeuFlow v2 when it may run,
        # else CPU Lucas-Kanade). One per scan, used from this thread only, and made at the first lost face: it can be
        # a loaded model, which most clips never need. `_precompute_temporal` frees it.
        self._flow_backend_name = None
        flow_trackers = []

        def flow_tracker():
            if not flow_trackers:
                from roop import flow_backend as _flow_backend
                flow_trackers.append(_flow_backend.select(log=lambda m: print(m, flush=True)))
                self._flow_backend_name = flow_trackers[0].name
            return flow_trackers[0]
        # Opt-in (ROOP_PREPASS_LANDMARK_REFRESH): re-measure the landmarks of every face a flow step places, with the
        # landmark net on the box flow produced (roop/landmark_refresh.py). Needs the COLOUR frame of the step, so the
        # scan keeps references (not copies) to the last few decoded frames beside the grey ones.
        from roop import landmark_refresh as _landmark_refresh
        _landmark_refresh.reset()
        refresh_on = bool(flow_on and _landmark_refresh.enabled())
        frame_ring = {}
        # Detections the appearance-only fallback was not allowed to claim.
        reid_refused = 0
        # Observations whose embedding was disbelieved because the recognition
        # crop was mostly the neighbouring face (see roop/face_contact.py), and
        # how many of those were also denied the appearance-only Re-ID path.
        contam_seen = contam_reid = 0
        # EMB_MAX is shared with the swap-time re-association in ProcessMgr so the
        # two halves of the tracker cannot drift apart (see _TRACK_EMB_MAX).
        # REID_MAX is the tighter bar for association WITHOUT spatial evidence.
        IOU_MIN, EMB_MAX, STALE = 0.2, (_TRACK_EMB_MAX or 0.7), 15
        REID_MAX = _TRACK_REID_MAX if _TRACK_REID_MAX > 0 else EMB_MAX
        # Frame indices at which the picture cuts. Filled by the scan loop as it
        # decodes (the cut is known BEFORE the frame's detection is consumed —
        # see where observe_frame is called) and read by _consume, which runs in
        # strict frame order behind the detection pool. `_shot_boundaries` is
        # also published on self for the temporal pre-pass, which must not
        # interpolate or coast across these.
        shot_boundaries = set()
        self._shot_boundaries = shot_boundaries
        print(f'[Track] {desc}: scanning frames (step={TRACK_STEP})...')

        def _predict_bbox(t, f_idx):
            """Project a track's last bbox forward by its linear velocity to
            estimate where it should be at f_idx. Shared by _consume's
            detection-to-track association and (opt-in) ROI-crop detection."""
            base_box, base_f = t['bbox'], t['last_seen']
            # With a detection only every K frames the last DETECTED box is K-1 frames stale. The box the
            # flow chain measured on a later frame is a better prior than extrapolating the old one, and the
            # horizon stretches with K (6 frames is the K = 1 value and stays exactly that there).
            fb = t.get('flow_bbox') if detect_k > 1 else None
            if fb is not None and fb[0] > base_f:
                base_box, base_f = fb[1], fb[0]
            predicted_bbox = base_box
            dt = f_idx - base_f
            if 0 < dt <= max(6, detect_k) and t['vel'] is not None and np.any(t['vel']):
                proj = base_box + t['vel'] * dt
                if proj[2] > proj[0] and proj[3] > proj[1]:
                    predicted_bbox = proj
            return predicted_bbox

        active_ranges = getattr(self, '_active_ranges', None)
        if active_ranges is not None:
            # Chunked scans need enough context on both sides to continue a
            # track through contiguous chunk seams. Disjoint Stage 1 ranges are
            # deliberate shot boundaries and must remain isolated.
            ranges = sorted((int(start), int(end)) for start, end in active_ranges)
            halo = 30
            expanded = []
            for index, (start, end) in enumerate(ranges):
                chunk_seam = ((index > 0 and start <= ranges[index - 1][1] + 1)
                              or (index + 1 < len(ranges)
                                  and ranges[index + 1][0] <= end + 1))
                pad = halo if chunk_seam else 0
                expanded.append((max(0, start - pad),
                                 min(int(frame_count or end + 1) - 1, end + pad)))
            merged_ranges = []
            for start, end in expanded:
                if merged_ranges and start <= merged_ranges[-1][1] + 1:
                    merged_ranges[-1] = (merged_ranges[-1][0], max(merged_ranges[-1][1], end))
                else:
                    merged_ranges.append((start, end))
            active_ranges = merged_ranges
        total_scan_frames = (
            sum(end - start + 1 for start, end in active_ranges)
            if active_ranges is not None
            else (frame_count or 0)
        )

        # Terminal progress bar (same style as the swap phase) so the pre-pass is
        # visible in the console too, not just the web UI.
        _bar_fmt = PROGRESS_BAR_FORMAT
        pbar = ChunkedProgress(total=total_scan_frames, desc=desc, unit='frames',
                               dynamic_ncols=True, bar_format=_bar_fmt)

        # Parallelize detection across the FaceAnalysis pool (see analysis_pooled()/
        # lease_face_analyser() in face_util.py — "detection is ~43% of video time";
        # each pool worker leases its own independent instance). This pre-pass used
        # to always call get_all_faces() from this single thread, so ROOP_DETMASK_POOL
        # never sped it up even when enabled — only the swap phase benefited from it.
        # Frame decode stays sequential (one VideoCapture can't be read from multiple
        # threads), but up to pool_workers detections now run concurrently, off the
        # critical path. _consume() still runs in strict frame order (via the FIFO
        # in_flight queue below), so the tracking result is bit-identical to the
        # serial path — only the wall-clock schedule of the GPU calls changes. Falls
        # back to the exact original single-threaded call when pooling is off.
        pool_workers = session_pool.detmask_pool_size() if session_pool.detmask_pooling_enabled() else 1
        from roop import face_util as _fu
        from roop.face_util import (small_card_prepass_active, RescueBackoff,
                                    last_rescue_outcome)
        small_card_scan = small_card_prepass_active()
        prepass_widened = False
        if small_card_scan and pool_workers <= 1:
            # Sub-7GB tier: pools are 0/0 for the swap phase, which leaves this
            # scan serial with the GPU ~70% idle (py-spy, 2026-09-29). Overlap
            # two frames for the length of the scan if the card has room.
            try:
                _want = int(os.environ.get('ROOP_SMALL_CARD_PREPASS_WORKERS', '2'))
            except ValueError:
                _want = 2
            _hybrid_serial = (
                bool(_fu._hybrid_engine_active())
                and session_pool.detector_pool_size() <= 1
            )
            if _hybrid_serial and _want > 1:
                # Hybrid detectors (retinaface, retinaface_r50, yoloface, yunet) are
                # clamped to pool size 1 on sub-7GB cards; widening FACE_ANALYSER_POOL
                # would waste VRAM on a 2nd FaceAnalysis whose detect calls still
                # serialize on the single detector instance.
                print(f'[Track] small-card scan: keeping 1 FaceAnalysis instance for '
                      f'{_fu._current_engine()} (detector pool is 1 on sub-7GB VRAM; '
                      f'a 2nd analyser would serialize on one detector while wasting VRAM).')
            elif _want > 1 and _fu.prepass_pool_headroom_ok():
                _fu.set_prepass_pool(_want)
                _fu._ensure_face_analyser()
                pool_workers = _want
                prepass_widened = True
                print(f'[Track] small-card scan: {_want} overlapped detector instances '
                      f'for the pre-pass (dropped again before the swap). '
                      f'ROOP_SMALL_CARD_PREPASS_WORKERS=1 keeps one.')
        det_executor = (ThreadPoolExecutor(max_workers=pool_workers, thread_name_prefix='track_det')
                        if pool_workers > 1 else None)

        # Sub-7GB cards: every rescue pass is wall clock. See
        # face_util.small_card_prepass_active for the measurement. The backoff is
        # order-dependent, so it is DECIDED at submit and RECORDED at consume:
        # frames are consumed strictly in order, so what the backoff has seen
        # when frame N is submitted is a fixed function of N, whatever the worker
        # timing. A card of 7GB+ never reaches this.
        try:
            _every = int(os.environ.get('ROOP_PREPASS_RESCUE_EVERY', '8'))
        except ValueError:
            _every = 8
        rescue_backoff = RescueBackoff(every=_every)
        self._needs_review = {}      # reason -> frames left with fewer faces than people selected
        if small_card_scan:
            print(f'[Track] small-card scan: ROI crops skip the rescue ladder '
                  f'(a ROI that finds fewer faces than people selected, or none, falls back to a '
                  f'full-frame detect); a futile full-frame rescue '
                  f'backs off to every {rescue_backoff.every} frames, and the fallback with it. '
                  f'ROOP_SMALL_CARD_PREPASS=full restores the exhaustive scan.')

        def _people_expected():
            """How many distinct selected people the run is looking for (None: unknown)."""
            groups = getattr(roop.globals, 'TARGET_FACE_GROUP', None)
            if groups:
                return len(set(groups))
            facesets = getattr(roop.globals, 'INPUT_FACESETS', None)
            return len(facesets) if facesets else None

        def _roi_came_up_short(faces):
            expected = _people_expected()
            return bool(expected) and len(faces) < expected

        from roop.trt_health import frame_scope

        @frame_scope()
        def _run_detect(fr, crop_bbox, expected_count=None, rescue_ok=True,
                        rotation_action=None):
            def _cache_identity_embeddings(faces):
                # Target-assignment identity uses one metric for the whole run.
                # Temporal association below intentionally remains the existing
                # w600k continuity signal; this cache is only for the captured
                # target <-> runtime identity boundary.
                if _ada.ready():
                    for detected in faces or ():
                        _ada.face_embedding(detected, fr)
                if fr is not None and isinstance(fr, np.ndarray):
                    try:
                        from roop.temporal_smart_skip import compute_roi_luma
                        for detected in faces or ():
                            if tone_on:
                                detected[track_lock.TONE] = face_tone(fr, detected.get('kps'))
                            try:
                                detected['roi_luma'] = compute_roi_luma(fr, getattr(detected, 'bbox', None))
                            except (TypeError, KeyError, AttributeError):
                                try:
                                    setattr(detected, 'roi_luma', compute_roi_luma(fr, getattr(detected, 'bbox', None)))
                                except (TypeError, KeyError, AttributeError):
                                    pass
                    except (ImportError, AttributeError, ValueError):
                        pass
                return faces

            # Fresh slate per frame: the score recorded is the best ANY attempt on
            # this frame rejected, not a leftover from the previous one.
            audit_detect_frame_begin()
            roi_faces = None
            if crop_bbox is not None:
                # Only a track last seen rolled carries a hint; for everyone else the
                # call is exactly what it always was. ROI crops skip the rescue ladder
                # across all tiers; the full-frame path below covers a miss (no face, or
                # fewer faces than the people selected).
                roi_options = ({"rotation_action": rotation_action}
                               if rotation_action is not None else {})
                faces = get_all_faces_in_roi(fr, crop_bbox, rescue=False,
                                             **roi_options)
                # A ROI is drawn around the tracks that are LIVE. It cannot see a
                # person nobody is tracking any more - and a person whose head is
                # turned away from the camera, or whose face is lying sideways in
                # a kiss, is exactly the one whose track is lost. With one live
                # track and two people selected, the ROI "succeeds" on that one
                # face every frame, the full-frame partial-miss rescue (the only
                # thing that finds the sideways face) runs only on the periodic
                # recovery pass, and the person goes unswapped in between. Short
                # of the people selected, the ROI answer is incomplete: fall
                # through to the full-frame path, which REPLACES it rather than
                # merging (a merge is what grew phantom duplicates, see ROI_CROP).
                #
                # Bounded by the same RescueBackoff as the ladder (`rescue_ok`): a
                # person who is simply not in shot makes the full-frame rescue
                # futile, two futile frames in a row stand the fallback down, and
                # it is retried once per `every` frames. A person the rescue DOES
                # find (the kiss) keeps the backoff open, so they are detected on
                # every frame.
                if faces and not (rescue_ok and _roi_came_up_short(faces)):
                    return _DetectionResult(_cache_identity_embeddings(faces), mode='roi')
                roi_faces = faces or None
            _stamp = None
            if rescue_backoff is not None:
                faces = get_all_faces(fr, expected_count=expected_count,
                                      **({} if rescue_ok else {'rescue': False})) or []
                _stamp = (rescue_ok, last_rescue_outcome())
            else:
                faces = get_all_faces(fr, expected_count=expected_count) or []
            if HIRES_MISS and expected_count and len(faces) < expected_count:
                hi_faces = get_all_faces_hires(fr, HIRES_DET_SIZE)
                # MERGE, do not replace: the already-found face(s) keep the
                # embedding the base (configured-resolution) pass gave them,
                # consistent with whatever built up their track's running
                # mean. Swapping the whole frame's faces for the hi-res set
                # (the first version of this fix) re-embedded people who were
                # ALREADY correctly found at a different detector canvas size
                # too — a measured cause of the "source used twice in frame"
                # collisions: their similarity to their own track mean
                # shifted for no reason tied to the actual miss. Only the
                # genuinely NEW face(s) the hi-res pass adds get appended.
                for hf in hi_faces:
                    if any(self._bbox_iou(hf.bbox, f.bbox) >= 0.3 for f in faces):
                        continue
                    faces.append(hf)
            if roi_faces:
                # The ROI carried the face's roll hint and the full-frame call may have
                # no rescue ladder (backed off), so it can miss a face the ROI found, or
                # find a DIFFERENT one in its place. Never trade a found face for a miss:
                # add back every ROI face the full frame did not also report. Same IoU
                # gate as the hi-res merge above, so the same face is never appended
                # twice (the ROI_CROP phantom-duplicate failure).
                full_faces = list(faces)
                faces = full_faces + [rf for rf in roi_faces
                                      if not any(self._bbox_iou(rf.bbox, f.bbox) >= 0.3 for f in full_faces)]
            _cache_identity_embeddings(faces)
            if not faces:
                # Every attempt on this frame came back empty. How close the best
                # rejected anchor came is the only thing that says whether
                # face_detector_threshold is the lever here — see the audit.
                audit_detect_miss_here(
                    getattr(roop.globals, 'face_detector_threshold', 0.5))
            _res = _DetectionResult(faces, mode=('roi_fallback_full'
                                                 if crop_bbox is not None else 'full'))
            _res.rescue = _stamp
            return _res

        def _note_rescue(f_idx, res):
            """Feed a consumed full-frame result to the backoff, in frame order."""
            st = getattr(res, 'rescue', None)
            if rescue_backoff is not None and st is not None:
                rescue_backoff.record(f_idx, st[0], st[1])
            mode = getattr(res, 'mode', 'full')
            if mode in ('coast', 'stop') or not _roi_came_up_short(res):
                return
            # A short ROI answer is only returned when the backoff stood the full-frame pass down.
            skipped = mode == 'roi' or (st is not None and not st[0])
            reason = 'rescue_skipped' if skipped else ('partial_miss' if len(res) else 'no_detection')
            self._needs_review.setdefault(reason, []).append(f_idx)

        def _detect_one(fr, crop_bbox=None, expected_count=None, skip_detection=False,
                        rescue_ok=True, rotation_action=None):
            # Runs inside a pool worker, one at a time per worker (ThreadPoolExecutor
            # caps concurrency at pool_workers == the analyser pool size), so this is
            # real GPU/model time, not queue-wait — lease_face_analyser() should never
            # actually block here. Tagged 'track_detect' (not 'detect') so it shows up
            # as its own STAGE TIMING line, separate from the swap phase's detect stage.
            # The pre-pass submits work ahead of the consumer. Without an admission
            # scope here, a pause request can be acknowledged while a queued detector
            # is still free to start, which makes the API report PAUSED while the
            # temporal-analysis progress continues. Keep the detector itself inside
            # the same cooperative boundary as the normal frame path.
            with pause_scope(lambda: bool(roop.globals.processing)) as allowed:
                if not allowed:
                    return _DetectionResult([], mode='stop')
                if skip_detection:
                    return _DetectionResult([], mode='coast')
                with _prof('track_detect'), _gpu_guard(pooled=True):
                    with _prof('detection'):
                        return _run_detect(fr, crop_bbox, expected_count, rescue_ok,
                                           rotation_action)


        def _gray_of(frame):
            """Grayscale for flow, or None when the frame is not a real picture."""
            if (not isinstance(frame, np.ndarray) or frame.ndim != 3
                    or frame.shape[2] != 3 or frame.dtype != np.uint8):
                return None
            return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        def _occ_observe(t, face, f_idx):
            """Stage 17: a DETECTED face. Step the occlusion chain onto it; if the
            chain says the face is partly covered, the detector's keypoints are not
            to be trusted (an occluder drags them several pixels) and the chain's
            replace them. Otherwise the chain is kept, refreshed or restarted per
            `flow_coast.chain_policy`. Runs BEFORE `_flow_observe`, so the hole
            chain anchors on the corrected geometry."""
            g = gray_ring.get(f_idx)
            if g is None or int(t.get('emb_n') or 0) < 3:
                t['oc'] = None
                return
            oc = t.get('oc')
            r = None
            if oc is not None and oc.anchored:
                r = oc.step(g)
                t['oc_age'] = int(t.get('oc_age', 0)) + 1
                flow_stats['occ_steps'] += 1
            action = (REANCHOR if r is None else
                      chain_policy(r.consistent, r.survival, t['oc_age'],
                                   int(t.get('oc_sub', 0))))
            if r is not None and not r.consistent:
                flow_stats['occ_failed'] += 1
            if (action == SUBSTITUTE and r.landmarks is not None and r.kps is not None
                    and r.bbox is not None):
                lm0 = getattr(face, 'landmark_2d_106', None)
                if lm0 is not None and np.asarray(lm0).shape[0] == r.landmarks.shape[0]:
                    face['_kps_detector'] = np.asarray(face.kps, np.float32).copy()
                    face['kps'] = r.kps.astype(np.float32)
                    face['landmark_2d_106'] = r.landmarks.astype(np.float32)
                    face['bbox'] = r.bbox.astype(np.float32)
                    face['_flow_aligned'] = True
                    face['_flow_survival'] = float(r.survival)
                    t['oc_sub'] = int(t.get('oc_sub', 0)) + 1
                    flow_stats['aligned'] += 1
                    return
                action = CONTINUE
            t['oc_sub'] = 0
            if action in (REFRESH, REANCHOR):
                if oc is None:
                    oc = t['oc'] = FlowCoaster(tracker_factory=flow_tracker)
                if oc.anchor(g, face.bbox, getattr(face, 'landmark_2d_106', None),
                             getattr(face, 'kps', None)):
                    t['oc_age'] = 0
                else:
                    t['oc'] = None

        def _occ_miss(t, f_idx):
            """No detection this frame: keep the occlusion chain in step."""
            oc = t.get('oc')
            if oc is None or not oc.anchored:
                return
            g = gray_ring.get(f_idx)
            r = oc.step(g) if g is not None else None
            if r is None or not r.consistent:
                t['oc'] = None
                return
            t['oc_age'] = int(t.get('oc_age', 0)) + 1

        def _flow_observe(t, face, f_idx):
            """A real detection: close any open flow chain, then re-anchor."""
            g = gray_ring.get(f_idx)
            if g is None or int(t.get('emb_n') or 0) < flow_min_obs:
                t['fc'] = None
                return
            fc = t.get('fc')
            if fc is not None and fc.anchored and t.get('flow_gap', 0) > 0:
                r = fc.step(g)                      # flow onto the CLOSING frame
                if r is not None and r.consistent:
                    t.setdefault('flow', {})[f_idx] = r
                    flow_stats['closed'] += 1
            lm = getattr(face, 'landmark_2d_106', None)
            kp = getattr(face, 'kps', None)
            if fc is None:
                fc = t['fc'] = FlowCoaster(tracker_factory=flow_tracker)
            if fc.anchor(g, face.bbox, lm, kp):
                flow_stats['anchored'] += 1
            t['flow_gap'] = 0

        flow_reach = _configured_flow_gap()

        def _flow_miss(t, f_idx):
            """An established track the detector missed: follow it by flow."""
            fc = t.get('fc')
            if fc is None or not fc.anchored:
                return
            gap = int(t.get('flow_gap', 0)) + 1
            g = gray_ring.get(f_idx)
            if g is None or gap > flow_reach:
                t['fc'] = None
                return
            t['flow_gap'] = gap
            r = fc.step(g)
            flow_stats['steps'] += 1
            if r is None or not r.consistent:
                flow_stats['refused'] += 1
                t['fc'] = None                       # a failed chain is over
                return
            if refresh_on:
                # the same boundary the detector runs inside; this is the in-order consumer thread
                with _prof('track_detect'), _gpu_guard(pooled=analysis_pooled(), owner='analysis'):
                    _lm = _landmark_refresh.refresh_with_leased_analyser(frame_ring.get(f_idx), r)
                if _lm is not None:
                    r.landmarks = _lm
                    r.refreshed = True
            t.setdefault('flow', {})[f_idx] = r
            if detect_k > 1 and r.bbox is not None:
                t['flow_bbox'] = (f_idx, np.asarray(r.bbox, np.float32).copy())

        gated = tracking_config.current().gated

        def _held(t, face, iou, f_idx, faces):
            """This frame's embedding fits nobody because the face is covered, blurred or in profile, and it sits where
            the established track is: position decides (roop/identity_lock.py)."""
            if not gated or iou < 0.5 or f_idx - t['last_seen'] > 3 or int(t.get('emb_n') or 0) < 3:
                return False
            sharp, usual = None, t.get('sharp')
            if usual:
                sharp = hard_spans.face_sharpness(gray_ring.get(f_idx), face.bbox)
            kps = getattr(face, 'kps', None)
            pose = None if kps is None else solve_pose_5pt(kps)
            return bool(verification_frozen(
                overlap=1.0 - _uncovered(face.bbox, [x.bbox for x in faces if x is not face]),
                blur=np.nan if sharp is None else sharp / usual, yaw=np.nan if pose is None else pose[0]))

        no_embedding = [0]      # detections left out of tracking for want of an embedding

        def _consume(f_idx, faces):
            nonlocal active, retired, next_id, reid_refused, contam_seen, contam_reid
            # A face the recogniser gave no usable embedding (or face_sanity nulled a NaN one)
            # cannot be associated by anything below, which all start from `face.embedding`;
            # None raised TypeError out of the whole pre-pass. Leave it out of tracking -
            # the track it belongs to is bridged by gap-fill - and say how many.
            if faces and any(getattr(f, 'embedding', None) is None for f in faces):
                kept = [f for f in faces if getattr(f, 'embedding', None) is not None]
                no_embedding[0] += len(faces) - len(kept)
                faces = (_DetectionResult(kept, mode=getattr(faces, 'mode', 'full'))
                         if isinstance(faces, _DetectionResult) else kept)
            # ── Shot boundary ────────────────────────────────────────────────
            # Everything below associates a detection to a track using
            # POSITION: IoU against the track's velocity-projected box, which
            # is the dominant term, with appearance only gating/ranking it.
            # That model assumes the picture is continuous. Across a hard cut
            # it is not — the next frame is a different shot, and whoever
            # happens to stand where the previous shot's face was inherits the
            # track, and with it that person's bound source. This is the
            # "swapped face appears on the wrong person" failure directly.
            #
            # At a cut, every live track is retired. They are not deleted: the
            # Re-ID path below searches retired tracks too, so the same person
            # returning in the new shot is re-acquired on APPEARANCE (the
            # tighter REID_MAX bar), which is the only evidence that still
            # means anything across a boundary. What is refused is inheriting a
            # track on position alone.
            if f_idx in shot_boundaries:
                flush_pipeline_temporal_buffers(self)
                if active:
                    retired.extend(active)
                    active = []
                # Velocity across a cut is meaningless; a track re-acquired by
                # Re-ID must not project the previous shot's motion into the
                # new one.
                for t in retired:
                    t['vel'] = None
                    t['prev_bbox'] = None
                    t['fc'] = None              # flow never crosses a cut
                    t['oc'] = None
            # Retire tracks not seen for STALE frames so matching stays O(active).
            if active:
                fresh = []
                for t in active:
                    (fresh if t['last_seen'] >= f_idx - STALE else retired).append(t)
                active = fresh
            entries, used = [], set()
            # Global Hungarian matching (Linear Sum Assignment) for detected faces to active tracks
            best_assignments = {}
            if active and faces:
                cost_matrix = np.full((len(faces), len(active)), 1e5, dtype=np.float32)
                dist_matrix = np.zeros_like(cost_matrix)
                for fi, face in enumerate(faces):
                    bb = np.asarray(face.bbox, dtype=np.float32)
                    e = np.asarray(face.embedding, dtype=np.float32)
                    is_dirty = face_contact.unreliable(face)
                    for ti, t in enumerate(active):
                        pred_bb = _predict_bbox(t, f_idx)
                        iou = self._bbox_iou(bb, pred_bb)
                        if iou < IOU_MIN:
                            continue
                        cos_dist = dist_matrix[fi, ti] = compute_cosine_distance(t['emb_mean'], e)
                        # Overlap alone freezes only the track's EMA (below): appearance still
                        # decides who is who when two faces cross.
                        frozen = (cos_dist > EMB_MAX and not is_dirty and
                                  _held(t, face, iou, f_idx, faces))
                        if cos_dist > EMB_MAX and not is_dirty and not frozen:
                            continue
                        motion = mahalanobis_bbox(bb, pred_bb)
                        appearance = None if is_dirty or frozen else cos_dist
                        cost = multicue_cost(bb, pred_bb, appearance, motion,
                                             weights=(0.4, 0.3, 0.3))
                        if cost is not None and np.isfinite(cost):
                            cost_matrix[fi, ti] = float(cost)
                pairs = uncross_shared_crops(dict(_linear_assignment_with_unmatched(cost_matrix)), cost_matrix,
                                             dist_matrix, [face_contact.unreliable(f) for f in faces], EMB_MAX)
                best_assignments = {r: active[c] for r, c in pairs.items()}

            for face_idx, face in enumerate(faces):
                bbox = np.asarray(face.bbox, dtype=np.float32)
                emb = np.asarray(face.embedding, dtype=np.float32)
                ada_emb = (_ada.face_embedding(face) if _ada.ready() else None)
                dirty = face_contact.unreliable(face)
                if dirty:
                    contam_seen += 1
                prototype_frozen = not prototype_update_allowed(face, faces)
                best = best_assignments.get(face_idx)
                if best is not None:
                    used.add(best['id'])
                    if not dirty and compute_cosine_distance(best['emb_mean'], emb) > EMB_MAX:
                        face[track_lock.FROZEN] = True       # held by position: the track learns nothing from it

                is_reid = False
                # Re-ID matches on appearance ALONE. A contaminated face is
                # closer to the OTHER person than to itself often enough
                # (measured: one in seven past 0.4 crop coverage) that letting
                # it claim a track this way is the wrong-face bug directly. It
                # starts its own track instead, which stitching and the source
                # inheritance can still recover on geometry.
                if best is None and dirty:
                    contam_reid += 1
                elif best is None:
                    # Re-ID lookup: search active (not yet matched this frame) and
                    # retired tracklets for returning/moved faces. Runs once
                    # spatial continuity is lost, so it cannot use IoU — but the
                    # two things that get here are not equally well evidenced,
                    # and the bar follows the evidence:
                    #
                    #  * an ACTIVE track was seen within STALE frames. Something
                    #    is briefly wrong with the geometry — an object or another
                    #    face crossing the subject, motion blur, a fast turn, a
                    #    partial detection whose box shrank off the predicted one.
                    #    Recency stands in for the missing IoU, and the appearance
                    #    is degraded by the very event we are trying to survive,
                    #    so this keeps the primary path's EMB_MAX. Tightening it
                    #    here is what breaks occluded frames out into tracks of
                    #    their own and blinks the swap off exactly when something
                    #    passes in front of the face.
                    #
                    #  * a RETIRED track has not been seen for STALE frames. No
                    #    spatial evidence, no temporal evidence, and a face that
                    #    has been gone that long is generally re-acquired
                    #    UNoccluded, so there is no hard-frame allowance to make.
                    #    This is the claim that let a newcomer inherit a track —
                    #    see _TRACK_REID_MAX — and it takes the tighter bar.
                    best_reid, best_reid_dist = None, float('inf')
                    is_retired = False
                    near_miss = False

                    for t in active:
                        if t['id'] in used:
                            continue
                        dist = compute_cosine_distance(t['emb_mean'], emb)
                        if dist <= EMB_MAX and dist < best_reid_dist:
                            best_reid, best_reid_dist = t, dist
                            is_retired = False

                    if retired:
                        # Vectorized batch cosine distance over retired tracks to maintain constant speed
                        ret_candidates = retired[-500:] if len(retired) > 500 else retired
                        ret_embs = np.asarray([t['emb_mean'] for t in ret_candidates], dtype=np.float32)
                        u_norm = float(np.linalg.norm(emb))
                        v_norms = np.linalg.norm(ret_embs, axis=1)
                        denom = np.maximum(v_norms * u_norm, 1e-7)
                        ret_dists = 1.0 - (np.dot(ret_embs, emb) / denom)
                        finite_mask = np.isfinite(ret_dists)
                        if np.any(finite_mask):
                            safe_dists = np.where(finite_mask, ret_dists, np.inf)
                            min_k = int(np.argmin(safe_dists))
                            min_d = float(safe_dists[min_k])
                            if min_d <= REID_MAX and min_d < best_reid_dist:
                                best_reid, best_reid_dist = ret_candidates[min_k], min_d
                                is_retired = True
                            elif min_d <= EMB_MAX:
                                near_miss = True

                    if best_reid is None and near_miss:
                        # Not lost: the face starts a track of its own below,
                        # which the source assignment then judges on its own mean.
                        reid_refused += 1

                    if best_reid is not None:
                        best = best_reid
                        if is_retired:
                            try:
                                retired.remove(best)
                            except ValueError:
                                pass
                            active.append(best)
                        is_reid = True

                if best is None:
                    _lm = getattr(face, 'landmark_2d_106', None)
                    if _lm is None:
                        _lm = getattr(face, 'kps', None)
                    _pose = getattr(face, 'pose', None)
                    _mask = getattr(face, 'mask', None)
                    _w0 = identity_weight(face)
                    best = {
                        'id': next_id,
                        'bbox': bbox,
                        # Where this track STARTED, which `bbox` stops being the
                        # moment it is updated. _stitch_tracks needs it: a link
                        # is judged between one track's last position and the
                        # next one's first, and using the latter's current bbox
                        # would compare against wherever it ended up.
                        'first_bbox': bbox.copy(),
                        'prev_bbox': None,
                        'vel': np.zeros(4, dtype=np.float32),
                        'emb_sum': emb.astype(np.float64).copy(),
                        'emb_n': 1,
                        'emb_mean': emb.copy(),
                        # The pose-weighted twin of emb_sum/emb_n, read only by
                        # the identity finalisation after the scan.
                        'id_wsum': emb.astype(np.float64) * _w0,
                        'id_w': _w0,
                        'ada_sum': (None if dirty or prototype_frozen or ada_emb is None
                                    else np.asarray(ada_emb, dtype=np.float64).copy()),
                        'ada_n': (0 if dirty or prototype_frozen or ada_emb is None else 1),
                        'ada_mean': (None if dirty or prototype_frozen or ada_emb is None
                                     else np.asarray(ada_emb, dtype=np.float32).copy()),
                        # Explicit temporal state fields. The companion
                        # TemporalFaceTracker owns scheduling/lifecycle state;
                        # these copies keep the established whole-clip track
                        # artefact self-describing for diagnostics and callers.
                        'identity_embedding': emb.copy(),
                        'landmarks': (None if _lm is None else np.asarray(_lm).copy()),
                        'pose': (None if _pose is None else np.asarray(_pose).copy()),
                        'confidence': float(getattr(face, 'det_score', 0.0) or 0.0),
                        'previous_mask': None,
                        'mask': (None if _mask is None else np.asarray(_mask).copy()),
                        'previous_frame_index': -1,
                        'kps': (None if getattr(face, 'kps', None) is None
                                else np.asarray(face.kps, dtype=np.float32).copy()),
                        'kps_box': bbox.copy(),
                        # True while every observation this track has ever had
                        # was contaminated. The seed still has to be SOMETHING
                        # (association needs a mean to compare against), so it
                        # is taken from the dirty frame and thrown away on the
                        # first clean one — otherwise a track born during a
                        # contact is stuck with a chimera as its identity for
                        # the rest of the clip, which is what left a person
                        # over the assignment gate and un-swapped.
                        'emb_dirty': dirty or prototype_frozen,
                        'first_seen': f_idx,
                        'last_seen': f_idx
                    }
                    next_id += 1
                    active.append(best)
                else:
                    best['previous_frame_index'] = best.get('last_seen', -1)
                    best['previous_mask'] = best.get('mask')
                    dt = f_idx - best['last_seen']
                    if dt > 0 and not is_reid:
                        best['vel'] = (bbox - best['bbox']) / dt
                        best['prev_bbox'] = best['bbox']
                    elif is_reid:
                        best['vel'] = np.zeros(4, dtype=np.float32)
                        best['prev_bbox'] = None
                    # ── Full-frame detection bbox/kps damping ─────────────────
                    # Every full_interval (default 8) frames TemporalFaceTracker
                    # schedules a full-frame detection that downsamples the
                    # 1280×720 frame to a 512×512 detector canvas. The face
                    # occupies only ~30×40px there, so its bbox centroid shifts
                    # ~4.3px compared to the ROI detection used on every other
                    # frame. On an established stable track this sudden jump
                    # shocks the AdaptiveLandmarkSmoother EMA, producing a
                    # subpixel phase change in the affine matrix M. HyperSwap
                    # sees a slightly different crop, outputs softer texture,
                    # and GPEN's skin_gate then suppresses sharpening further.
                    #
                    # Fix: on a full-frame detection result, blend the new bbox
                    # and landmarks 50/50 with the previous values rather than
                    # hard-replacing them. The correction still accumulates
                    # across consecutive full-frame detections (once every 8
                    # frames) without shocking the smoother. Skip blending for
                    # new tracks (no prev bbox), re-ID frames (geometry is
                    # already lost), and coast/roi modes (no jump to dampen).
                    _is_full_det = getattr(faces, 'mode', '') == 'full'
                    _is_established = (not is_reid
                                       and best.get('first_seen', f_idx) < f_idx
                                       and best.get('prev_bbox') is not None)
                    if _is_full_det and _is_established:
                        # 50% blend absorbs the jump while still pulling the
                        # track toward the true position over multiple cycles.
                        best['bbox'] = 0.5 * best['bbox'] + 0.5 * bbox
                    else:
                        best['bbox'] = bbox
                    best['last_seen'] = f_idx
                    if getattr(face, 'kps', None) is not None:
                        best['kps'] = np.asarray(face.kps, dtype=np.float32).copy()
                        best['kps_box'] = bbox.copy()
                    _lm = getattr(face, 'landmark_2d_106', None)
                    if _lm is None:
                        _lm = getattr(face, 'kps', None)
                    if _lm is not None:
                        _lm_arr = np.asarray(_lm, dtype=np.float32)
                        if _is_full_det and _is_established and 'landmarks' in best and best['landmarks'] is not None:
                            # Blend kps at the same ratio as bbox to keep M consistent.
                            best['landmarks'] = (0.5 * np.asarray(best['landmarks'], dtype=np.float32)
                                                 + 0.5 * _lm_arr)
                        else:
                            best['landmarks'] = _lm_arr.copy()
                    _pose = getattr(face, 'pose', None)
                    if _pose is not None:
                        best['pose'] = np.asarray(_pose).copy()
                    _mask = getattr(face, 'mask', None)
                    if _mask is not None:
                        best['mask'] = np.asarray(_mask).copy()
                    best['confidence'] = float(getattr(face, 'det_score',
                                                       best.get('confidence', 0.0)) or 0.0)

                    # A contaminated observation contributes position and
                    # nothing else. The existing 0.5 outlier filter does not
                    # cover this: contamination pulls the embedding toward the
                    # OTHER person, so for the track LOSING its identity the
                    # reading is far away and correctly rejected — but for the
                    # track GAINING it the reading is close, passes the filter,
                    # and is averaged straight in.
                    if not dirty and not prototype_frozen:
                        if best.get('emb_dirty'):
                            # First clean look at a track seeded from a contact:
                            # throw the chimera away rather than average with it.
                            best['emb_sum'] = emb.astype(np.float64).copy()
                            best['emb_n'] = 1
                            best['emb_mean'] = emb.copy()
                            _w = identity_weight(face)
                            best['id_wsum'] = emb.astype(np.float64) * _w
                            best['id_w'] = _w
                            best['emb_dirty'] = False
                        else:
                            # Outlier filter: only update mean embedding if clean enough (distance <= 0.5)
                            dist = compute_cosine_distance(best['emb_mean'], emb)
                            if dist <= 0.5:
                                alpha = 0.25
                                best['emb_mean'] = ((1.0 - alpha) * best['emb_mean'] + alpha * emb).astype(np.float32)
                                best['emb_sum'] += emb
                                best['emb_n'] += 1
                                if best.get('id_wsum') is not None:
                                    _w = identity_weight(face)
                                    best['id_wsum'] = best['id_wsum'] + emb.astype(np.float64) * _w
                                    best['id_w'] = float(best.get('id_w') or 0.0) + _w
                        if ada_emb is not None:
                            if (best.get('emb_dirty') or not best.get('ada_n')
                                    or best.get('ada_mean') is None):
                                best['ada_sum'] = np.asarray(ada_emb, dtype=np.float64).copy()
                                best['ada_n'] = 1
                                best['ada_mean'] = np.asarray(ada_emb, dtype=np.float32).copy()
                            elif _embedding_update_allowed(best['ada_mean'], ada_emb,
                                                           _ada.DIST_THRESHOLD):
                                best['ada_sum'] = (np.asarray(best['ada_sum'], np.float64)
                                                   + np.asarray(ada_emb, np.float64))
                                best['ada_n'] = int(best.get('ada_n') or 0) + 1
                                best['ada_mean'] = (
                                    np.asarray(best['ada_sum'], np.float64)
                                    / float(best['ada_n'])).astype(np.float32)
                    best['identity_embedding'] = np.asarray(
                        best.get('emb_mean', emb), dtype=np.float32).copy()

                used.add(best['id'])
                if align_on:
                    _occ_observe(best, face, f_idx)
                if flow_on:
                    _flow_observe(best, face, f_idx)
                if sharp_on and isinstance(face, dict):
                    # Only here is the picture at hand; reading it again later would decode every clip twice.
                    face['_sharp'] = hard_spans.face_sharpness(gray_ring.get(f_idx), face.bbox)
                    if face['_sharp'] is not None and not face.get(track_lock.FROZEN):
                        best['sharp'] = 0.9 * best.get('sharp', face['_sharp']) + 0.1 * face['_sharp']
                    face['_look'] = hard_spans.face_look(gray_ring.get(f_idx), getattr(face, 'kps', None))
                if collect_obs:
                    # Keep the full Face for this frame — the temporal
                    # pre-pass gap-fills/smooths these and the swap pass
                    # consumes them directly.
                    best.setdefault('obs', {})[f_idx] = face
                centroid = np.array([(bbox[0] + bbox[2]) * 0.5,
                                     (bbox[1] + bbox[3]) * 0.5], np.float32)
                entries.append((centroid, best['id']))
            if flow_on:
                for t in active:
                    if t['id'] not in used:
                        _flow_miss(t, f_idx)
                        if align_on:
                            _occ_miss(t, f_idx)
            per_frame[f_idx] = entries

        cap = None
        frame_iter = None
        if awebp_frames is not None:
            if active_ranges is not None:
                def _awebp_active_gen():
                    for r_start, r_end in active_ranges:
                        for f_idx in range(r_start, r_end + 1):
                            actual_idx = frame_start + f_idx
                            if actual_idx < len(awebp_frames):
                                yield f_idx, awebp_frames[actual_idx]
                frame_iter = _awebp_active_gen()
            else:
                subset = awebp_frames[frame_start:frame_end] if frame_end > frame_start else awebp_frames[frame_start:]
                frame_iter = enumerate(subset)
        else:
            cap = cv2.VideoCapture(source_video)
            from roop.nvdec_reader import wrap_capture
            cap = wrap_capture(cap, source_video,
                               int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                               int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                               cap.get(cv2.CAP_PROP_FPS), tag='track decode')
        # Positions the capture at each active range and counts what it delivered.
        # A time seek is frame-exact on constant-frame-rate sources and one frame late
        # on 30-35% of ranges on variable-frame-rate ones; see roop/range_seek.py.
        seeker = None
        if cap is not None and active_ranges:
            seeker = seeker_for(cap, source_video, n_ranges=len(active_ranges),
                                first_start=frame_start + active_ranges[0][0])
        # (frame_idx, Future) pairs, oldest-submitted first — bounded to pool_workers
        # and always drained in this order, so consumption stays in frame order.
        in_flight = _deque()
        # ── Read-ahead decode ────────────────────────────────────────────────
        # Decoding used to run on this thread, in series with the wait for the
        # oldest detection future, so the loop cost was decode + wait per frame
        # even though the two use completely different hardware. Profiled on a
        # 35,770-frame clip: track_decode 4.93ms + track_wait 5.88ms = 10.8ms a
        # frame, against a detection pool that completed one every ~9.2ms — i.e.
        # roughly 15% of the pre-pass was the detector idling while this thread
        # pulled the next frame off the decoder. A one-thread read-ahead with a
        # small bounded queue overlaps them; frames still arrive in order
        # (single reader), so the scan is bit-identical. track_decode now times
        # the wait FOR a decoded frame, so it still reads as the ceiling if the
        # decoder is genuinely the slower half. ROOP_TRACK_READAHEAD=0 reverts.
        readahead = cap is not None and os.environ.get('ROOP_TRACK_READAHEAD', '1') != '0'
        frame_q = None
        reader = None
        reader_stop = False

        def _read_loop():
            try:
                if active_ranges is not None:
                    for r_start, r_end in active_ranges:
                        if reader_stop or not roop.globals.processing:
                            break
                        if not seeker.goto(frame_start + r_start):
                            break
                        for cur_f in range(r_start, r_end + 1):
                            if reader_stop or not roop.globals.processing:
                                break
                            ret_, fr_ = seeker.read()
                            if not ret_ or fr_ is None:
                                return      # not the next range: the hole would count as scanned (`_track_scanned`)
                            while not reader_stop and roop.globals.processing:
                                try:
                                    frame_q.put((cur_f, fr_), timeout=0.25)
                                    break
                                except _QueueFull:
                                    continue
                else:
                    cur_f = 0
                    while not reader_stop and roop.globals.processing:
                        ret_, fr_ = cap.read()
                        if not ret_ or fr_ is None:
                            break
                        while not reader_stop and roop.globals.processing:
                            try:
                                frame_q.put((cur_f, fr_), timeout=0.25)
                                break
                            except _QueueFull:
                                continue
                        cur_f += 1
                        if frame_count and cur_f >= frame_count:
                            break
            except Exception as _degrade_error:
                _swallowed("roop/procmgr_tracking.py:628", _degrade_error, "fallback continued")
                pass
            finally:
                # EOF sentinel. Dropping it leaves the consumer waiting forever, so it waits for room like a frame does.
                while not reader_stop and roop.globals.processing:
                    try:
                        frame_q.put((None, None), timeout=0.25)
                        break
                    except _QueueFull:
                        continue

        sync_gen = None
        if cap is not None and not readahead:
            def _sync_read_gen():
                if active_ranges is not None:
                    for r_start, r_end in active_ranges:
                        if not roop.globals.processing:
                            break
                        if not seeker.goto(frame_start + r_start):
                            break
                        for cur_f in range(r_start, r_end + 1):
                            if not roop.globals.processing:
                                break
                            with _prof('track_decode'):
                                ret, fr_ = seeker.read()
                            if not ret or fr_ is None:
                                return      # as in _read_loop
                            yield cur_f, fr_
                else:
                    cur_f = 0
                    while roop.globals.processing:
                        if frame_count and cur_f >= frame_count:
                            break
                        with _prof('track_decode'):
                            ret, fr_ = cap.read()
                        if not ret or fr_ is None:
                            break
                        yield cur_f, fr_
                        cur_f += 1
            sync_gen = _sync_read_gen()

        try:
            if cap is not None and frame_start and frame_start > 0 and active_ranges is None:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_start)
            if readahead:
                # Only a handful of frames of lead is needed to cover the jitter
                # between decode and detect, and these are full-resolution: a
                # deep queue would cost hundreds of MB on 4K material for no
                # extra throughput. So the depth is a memory budget rather than
                # a constant — see _readahead_depth.
                frame_q = Queue(maxsize=_readahead_depth(cap))
                _t = Thread(target=_read_loop, daemon=True)
                _t.start()
                # Only publish the handle once the thread is actually running:
                # join() on a thread that failed to start raises, which would
                # come out of the finally block and mask the real failure.
                reader = _t
            from roop.scene_detector import ContentAwareSceneDetector, flush_pipeline_temporal_buffers
            _scene_tracker = ContentAwareSceneDetector()
            idx = 0
            prev_idx = None
            scanned_count = 0
            while roop.globals.processing:
                wait_while_paused()
                if not roop.globals.processing:
                    break
                if frame_iter is not None:
                    item = next(frame_iter, None)
                    if item is None:
                        break
                    idx, frame = item
                elif readahead:
                    with _prof('track_decode'):
                        item = None
                        while roop.globals.processing:
                            try:
                                item = frame_q.get(timeout=0.25)
                                break
                            except _QueueEmpty:
                                continue
                    if item is None or item[0] is None or item[1] is None:
                        break
                    idx, frame = item
                else:
                    item = next(sync_gen, None)
                    if item is None:
                        break
                    idx, frame = item

                if (temporal_tracker is not None
                        and isinstance(frame, np.ndarray)
                        and self._temporal_frame_shape is None):
                    self._temporal_frame_shape = tuple(frame.shape)

                # Feed the UI's live view during the pre-pass too. This stage is a
                # third of a long run's wall clock and it used to leave the
                # processing box frozen on whatever the swap phase last published
                # — or empty, on the first job of a batch — which reads as a hang
                # rather than as work. These are the SOURCE frames: there is no
                # swapped output yet, and showing the footage being scanned is
                # what makes the progress legible.
                #
                # Published before the skip check so the view keeps moving at any
                # ROOP_TEMPORAL_STEP. Costs nothing per frame: live_preview
                # throttles to one publish every ROOP_LIVE_PREVIEW_MS and only
                # while the UI is actually fetching, so a skipped publish is a
                # clock read (~0.27us).
                self._publish_live(frame)

                # Discontinuity / gap between active ranges: treat as a shot cut
                if prev_idx is not None and idx > prev_idx + 1:
                    shot_boundaries.add(idx)
                    flush_pipeline_temporal_buffers(self)
                    if _scene_tracker is not None:
                        _scene_tracker.reset()
                prev_idx = idx

                # ── Hard-cut detection, BEFORE this frame is dispatched ──────
                # Order matters and it did not before: this used to sit at the
                # bottom of the loop, after _consume had already associated the
                # frame's detections. A track could therefore claim a face
                # across the boundary on position, and the cut was noticed only
                # afterwards — where the sole action taken was gc.collect().
                # Recording the boundary here means _consume sees it on the
                # very frame it applies to, whether consumption happens inline
                # or later out of the in-flight queue (it is keyed by frame
                # index, not by when it runs).
                if _scene_tracker is not None and isinstance(frame, np.ndarray):
                    cut = _scene_tracker.observe_frame(frame, idx)
                    if cut:
                        shot_boundaries.add(idx)
                        flush_pipeline_temporal_buffers(self)

                # Skip frames to speed up detection and save memory
                if TRACK_STEP > 1 and idx > 0 and idx % TRACK_STEP != 0:
                    scanned_count += 1
                    pbar.update(1)
                    continue

                if flow_on:
                    _g = _gray_of(frame)
                    if _g is not None:
                        gray_ring[idx] = _g
                        gray_ring.pop(idx - (pool_workers + 8), None)
                        if refresh_on:
                            frame_ring[idx] = frame
                            frame_ring.pop(idx - (pool_workers + 8), None)

                detect_plan = None
                if temporal_tracker is not None and isinstance(frame, np.ndarray):
                    # The temporal tracker is deliberately used only for real
                    # decoded frames. Several existing unit tests feed symbolic
                    # frame tokens to this pre-pass and must retain their exact
                    # full-frame detector contract.
                    # The frame BEFORE a cut as well as the cut itself: with a detection every K frames the last
                    # frames of a shot have no later anchor in their own shot (gap-fill may not cross the cut), so up
                    # to K-1 of them held no face (2 of 3 frames before each cut on the e2e clip: 5 of 155 unswapped).
                    hinted = (idx in cut_hints or (idx + 1) in cut_hints) and idx not in shot_boundaries
                    self._stage1_cut_hints_used += int(hinted)
                    detect_plan = temporal_tracker.plan(
                        idx, frame.shape, force_full=(idx in shot_boundaries or hinted))
                    crop_bbox = (detect_plan.roi if detect_plan.mode == 'roi'
                                 else None)
                    rotation_action = (detect_plan.rotation_action
                                       if detect_plan.mode == 'roi' else None)
                    skip_detection = detect_plan.mode == 'coast'
                else:
                    detect_plan = None
                    crop_bbox = (_predict_bbox(active[0], idx)
                                 if ROI_CROP and len(active) == 1 else None)
                    rotation_action = None
                    skip_detection = False
                target_expected = _people_expected()
                expected_count = len(active) if (len(active) > 1) else target_expected

                if det_executor is not None:
                    # A request can arrive after the frame was decoded/planned but
                    # before submission. Re-check at this boundary so the queue does
                    # not grow new detector work while the run is paused.
                    wait_while_paused()
                    _rok = (rescue_backoff.allow(idx, cut=(idx in shot_boundaries))
                            if rescue_backoff is not None else True)
                    in_flight.append((idx, det_executor.submit(
                        _detect_one, frame, crop_bbox, expected_count, skip_detection,
                        _rok, rotation_action)))
                    max_in_flight = pool_workers + 2
                    if len(in_flight) >= max_in_flight:
                        done_idx, done_fut = in_flight.popleft()
                        # If this blocks waiting on done_fut, all pool_workers are busy
                        # and the reader/consumer has caught up to the dispatch cap --
                        # i.e. detection itself (track_detect above), not this wait, is
                        # the real ceiling. Timed separately so STAGE TIMING shows which.
                        with pause_scope(lambda: bool(roop.globals.processing)) as allowed:
                            if not allowed:
                                break
                            with _prof('track_wait'):
                                result = done_fut.result()
                            with _prof('track_consume'):
                                _consume(done_idx, result)
                            _note_rescue(done_idx, result)
                            if temporal_tracker is not None and isinstance(frame, np.ndarray):
                                temporal_tracker.update(
                                    result, done_idx, frame.shape,
                                    detection_mode=getattr(result, 'mode', 'full'))
                        del result, done_fut
                else:
                    with pause_scope(lambda: bool(roop.globals.processing)) as allowed:
                        if not allowed:
                            break
                        if skip_detection:
                            faces = _DetectionResult([], mode='coast')
                        else:
                            _rok = (rescue_backoff.allow(idx, cut=(idx in shot_boundaries))
                                    if rescue_backoff is not None else True)
                            with _prof('track_detect'), _gpu_guard(pooled=analysis_pooled(), owner='analysis'):
                                with _prof('detection'):
                                    faces = _run_detect(frame, crop_bbox, expected_count,
                                                        _rok, rotation_action)
                        with _prof('track_consume'):
                            _consume(idx, faces)
                        _note_rescue(idx, faces)
                        if temporal_tracker is not None and isinstance(frame, np.ndarray):
                            temporal_tracker.update(
                                faces, idx, frame.shape,
                                detection_mode=getattr(faces, 'mode', 'full'))
                    del faces

                # Progress is also a processing boundary. The old code could finish
                # a detector future and publish another frame after the controller
                # had acknowledged PAUSED. Keep the bookkeeping and UI update behind
                # the same gate, so the observed progress cannot run ahead of the
                # engine's pause state.
                with pause_scope(lambda: bool(roop.globals.processing)) as allowed:
                    if not allowed:
                        break
                    del frame
                    scanned_count += 1
                    pbar.update(1)   # terminal bar
                    if scanned_count % 10 == 0 or scanned_count in (1, total_scan_frames):
                        _stage_telemetry.progress(_stage_telemetry.STAGE_2_ACTIVE_PREPASS,
                                                  scanned_count, total_scan_frames or scanned_count)
                    # Drive the UI progress bar so the pre-pass isn't a silent black box.
                    if self.progress_gradio is not None and (scanned_count % 10 == 0 or scanned_count == 1):
                        tot = total_scan_frames or scanned_count
                        # The pre-pass is minutes long and has its own rate, so it
                        # publishes its own ETA too — otherwise the UI would show a
                        # stale swap-stage figure through the whole of it.
                        publish_eta(pbar)
                        self.progress_gradio((scanned_count, tot), desc=desc,
                                             total=tot, unit='frames')
                if active_ranges is None and frame_count and idx >= frame_count:
                    break
            # Drain any detections still in flight, in submission (frame) order.
            while in_flight:
                done_idx, done_fut = in_flight.popleft()
                with pause_scope(lambda: bool(roop.globals.processing)) as allowed:
                    if not allowed:
                        break
                    res = done_fut.result()
                    _consume(done_idx, res)
                    _note_rescue(done_idx, res)
                    # The frame array is no longer available here, but this drain
                    # only occurs after the loop's final submitted frame. The
                    # detector result still carries the actual path, and tracker
                    # state update does not need pixels for lifecycle accounting.
                    if temporal_tracker is not None:
                        temporal_tracker.update(
                            res, done_idx, None,
                            detection_mode=getattr(res, 'mode', 'full'))
                del res, done_fut
        finally:
            pbar.close()
            if det_executor is not None:
                det_executor.shutdown(wait=False, cancel_futures=True)
            if prepass_widened:
                # The swap phase runs on ONE analyser: keep the first, give the VRAM of the other back.
                _fu.set_prepass_pool(0)
                try:
                    _fu.shrink_analysis_pools(1)
                except Exception as _degrade_error:
                    _swallowed("roop/procmgr_tracking.py:prepass_shrink", _degrade_error,
                               "wide analyser pool left for the next lease to shrink")
            # Stop the reader and let it leave cap.read() BEFORE releasing the
            # capture — releasing under an in-flight read is a native-level crash,
            # and the loop exits early on Stop far more often than it hits EOF.
            reader_stop = True
            if reader is not None:
                if frame_q is not None:
                    try:
                        while True:
                            frame_q.get_nowait()     # unblock a producer parked on put()
                    except _QueueEmpty:
                        pass
                reader.join(timeout=5.0)
            if cap is not None:
                cap.release()

        # How many frames the reader actually got through. The loop above exits on
        # the FIRST unreadable frame (`not ret`), which on a truncated/odd stream or
        # a decoder that behaves differently on another machine can happen long
        # before frame_count — leaving the caller with tracks that only cover a
        # prefix of the clip. The temporal pre-pass needs to know that, because
        # "no entry for this frame" is otherwise indistinguishable from "scanned it,
        # nobody was there".
        if active_ranges is not None and scanned_count >= total_scan_frames:
            self._track_scanned = frame_count or total_scan_frames
        else:
            self._track_scanned = idx if prev_idx is None else (idx + 1)
        if temporal_tracker is not None:
            self._temporal_tracker_state = temporal_tracker.export()
            _ts = self._temporal_tracker_state.get('stats', {})
            print('[TemporalTracker] full=%d roi=%d roi-fallback-full=%d; '
                  'new=%d lost=%d recovered=%d' % (
                      _ts.get('full_detections', 0),
                      _ts.get('roi_detections', 0),
                      _ts.get('roi_fallback_full', 0),
                      _ts.get('new_tracks', 0),
                      _ts.get('lost_tracks', 0),
                      _ts.get('recovered_tracks', 0)), flush=True)

        if seeker is not None:
            print(f'[Track] positioned {len(active_ranges)} active range(s): {seeker.stats["seeks"]} '
                  f'seek(s), {seeker.stats["walks"]} walk(s) over {seeker.stats["walked"]} frame(s)'
                  f'{" (variable frame rate: positioned by decoding)" if seeker.sequential else ""}.',
                  flush=True)
        if no_embedding[0]:
            print(f'[Track] {no_embedding[0]} detection(s) had no usable embedding and were left '
                  f'out of tracking; a track that continues past them is bridged by gap-fill.',
                  flush=True)
        tracks = active + retired
        for _t in tracks:
            _t.pop('fc', None)                 # coasters are scan state, not an artefact
            _t.pop('oc', None)
        # Chain fragments that are one person interrupted, BEFORE any identity
        # gate sees them — including the true-mean finalisation just below, so a
        # chain's identity is averaged over all its segments rather than over the
        # frames that broke it. See _stitch_tracks.
        _pre_stitch = len(tracks)
        tracks, stitch_alias = self._stitch_tracks(tracks, cuts=shot_boundaries)
        if stitch_alias:
            per_frame = {f: [(c, stitch_alias.get(tid, tid)) for (c, tid) in lst]
                         for f, lst in per_frame.items()}
        # Then a fragment lying INSIDE a track's hole (a hand over a face that
        # stayed put) is folded back into it -- after stitching, so a hole is
        # judged on the chained track, and before the identity finalisation,
        # which it deliberately does not feed. See _absorb_occlusion_fragments.
        tracks, occ_alias = self._absorb_occlusion_fragments(tracks, per_frame, cuts=shot_boundaries)
        self._occ_absorbed = (len(occ_alias), sum(len(lst) for lst in per_frame.values()
                                                  for (_c, tid) in lst if tid in occ_alias))
        if occ_alias:
            per_frame = {f: [(c, occ_alias.get(tid, tid)) for (c, tid) in lst]
                         for f, lst in per_frame.items()}
            print(f'[Track] {self._occ_absorbed[0]} occlusion fragment(s) ({self._occ_absorbed[1]} frame(s)) '
                  f'folded into the track they interrupt: detected through an occlusion, too changed '
                  f'to associate, on the track\'s path at both ends. ROOP_TRACK_OCC_ABSORB=0 disables.',
                  flush=True)
        # Finalize each track's identity vector: replace the ONLINE EMA (alpha
        # 0.25, i.e. effectively the last ~10 observations) with the TRUE mean
        # over every accepted observation. The EMA is right for association
        # DURING the scan — a track should match what the face looks like now —
        # but as a whole-track identity it is recency-biased: a track that ends
        # on a turned head / bad pose drifts far from the captured target face
        # and fails the distance gate below, so that person is never assigned a
        # source and never gets swapped (measured on a 2-person clip: person 2's
        # track sat at 0.659 by EMA vs 0.361 by true mean, against a 0.6 gate —
        # the whole person silently stayed unswapped). emb_sum/emb_n were
        # already being accumulated for exactly this and were simply unused.
        # ROOP_TRACK_TRUEMEAN=0 restores the old recency-biased behavior.
        if os.environ.get('ROOP_TRACK_TRUEMEAN', '1') != '0':
            for t in tracks:
                n = int(t.get('emb_n') or 0)
                if n > 1 and t.get('emb_sum') is not None:
                    # Pose-weighted when every observation was weighted (see
                    # identity_weight); bit-identical to the plain mean when all
                    # weights are 1.0.
                    _wt = float(t.get('id_w') or 0.0)
                    if t.get('id_wsum') is not None and _wt > 0.0:
                        t['emb_mean'] = (np.asarray(t['id_wsum'], np.float64) / _wt).astype(np.float32)
                    else:
                        t['emb_mean'] = (np.asarray(t['emb_sum'], np.float64) / float(n)).astype(np.float32)

        # Captured-target identity assignment must use the same recogniser on
        # both sides. Temporal continuity still uses the established w600k
        # signal above, but these means are the AdaFace-side track identities
        # when AdaFace is active for this run.
        if _ada.ready():
            for t in tracks:
                n = int(t.get('ada_n') or 0)
                if n > 0 and t.get('ada_sum') is not None:
                    t['ada_mean'] = (np.asarray(t['ada_sum'], np.float64)
                                     / float(n)).astype(np.float32)

        # Assign each track to a source (person rank), once, by mean embedding.
        track_map = {t['id']: t for t in tracks}
        track_src, assign_max, refused_margin, inherited = (
            self._assign_track_sources(tracks, per_frame))

        self._track_assignments = {
            f: [(c, track_src.get(tid), track_map[tid]['emb_mean']) for (c, tid) in lst] for f, lst in per_frame.items()
        }
        # Direct track_id -> (source, emb_mean) lookup, for swap_faces to use
        # on a face it already knows the owning track of (temporal-detection
        # mode tags every face it hands out with '_track_id' — see
        # _build_temporal_faces) instead of re-deriving the association by
        # nearest-centroid every frame. See the exact-match fast path in
        # ProcessMgr.py's identity-lock branch for why this exists.
        self._track_source_map = {tid: (track_src.get(tid), track_map[tid]['emb_mean'])
                                   for tid in track_map}
        # V2 source-pose hysteresis is track-local and must survive the
        # ordered per-track replay below. Reinitialize for each pre-pass so a
        # new video cannot inherit a source index from an earlier one.
        self._track_pose_source_map = {}
        persons = self._person_angle_indices()

        # One line per track, ALWAYS — not behind ROOP_DEBUG_MATCH.
        #
        # "N tracks, 1 matched to a source" is the summary everyone reads, and on
        # its own it is unreadable: a clip with two people in it and one of them
        # captured SHOULD leave most tracks unmatched, and a clip where the target
        # fragmented and lost its source looks identical. The difference is
        # entirely in the distances, and they were only visible under a verbose
        # debug flag that also prints a line per face per frame — i.e. you had to
        # already suspect this to see it.
        #
        # A track sitting at 0.4-0.6 from a captured person is that person on a
        # bad stretch, and it not having a source is the bug. One at 1.0+ is
        # somebody else, and it not having a source is correct. Both are one
        # column of one line, and there are only ever a handful of tracks.
        # The frame RANGE the scan covered, not the number of scanned entries:
        # with a stride they differ by the stride, and a track's length is in
        # frames — which printed coverage as "299.2% of clip".
        span = max(1, (max(per_frame) - min(per_frame) + 1) if per_frame else 1)

        # WHERE each unmatched track is, relative to the one that matched.
        #
        # The distances alone stop being enough as soon as a track is refused for
        # CONCURRENCY rather than for appearance, because then the question is no
        # longer "is this the same person" but "is this even a different face".
        # A third simultaneous detection on a two-person clip is either a real
        # third face or the SAME face detected twice, and those are opposite
        # problems: one is nothing to do, the other is a detector producing
        # duplicate boxes and is a bug upstream of everything here.
        #
        # Separation of the two centroids over the frames they share, in units of
        # face width, tells them apart at a glance. Near 0 means the two boxes sit
        # on top of each other — the same face, detected twice. Above ~1 means
        # genuinely separate faces.
        seen_at = {}
        for f, entries in per_frame.items():
            for c, tid in entries:
                seen_at.setdefault(tid, {})[f] = np.asarray(c, np.float64)
        owners = [tid for tid, s in track_src.items() if s is not None]

        def _overlap_note(tid):
            mine = seen_at.get(tid) or {}
            if not mine:
                return ''
            best = None
            for otid in owners:
                if otid == tid:
                    continue
                theirs = seen_at.get(otid) or {}
                shared = set(mine).intersection(theirs)
                if not shared:
                    continue
                w = max(1.0, float(np.asarray(track_map[otid]['bbox'], np.float64)[2]
                                   - np.asarray(track_map[otid]['bbox'], np.float64)[0]))
                sep = float(np.mean([np.linalg.norm(mine[f] - theirs[f]) for f in shared])) / w
                if best is None or len(shared) > best[1]:
                    best = (otid, len(shared), sep)
            if best is None:
                return ''
            otid, n, sep = best
            what = 'THE SAME FACE, detected twice' if sep < 0.35 else 'a separate face'
            return f'  [shares {n} frames with track {otid}, {sep:.2f} widths apart = {what}]'

        rows = []
        summary_identity_active = _ada.ready()
        for t in sorted(tracks, key=lambda x: int(x.get('first_seen', 0))):
            dd = {}
            for g, tis in persons.items():
                embs = [(_ada.face_embedding(self.target_face_datas[ti])
                         if summary_identity_active
                         else getattr(self.target_face_datas[ti], 'embedding', None))
                        for ti in tis]
                embs = [e for e in embs if e is not None]
                t_identity = (t.get('ada_mean') if summary_identity_active
                              else t.get('emb_mean'))
                if embs and t_identity is not None:
                    dd[g] = min(compute_cosine_distance(e, t_identity) for e in embs)
            near = min(dd.values()) if dd else float('nan')
            n_frames = len(t.get('obs', {})) or max(
                1, int(t.get('last_seen', 0)) - int(t.get('first_seen', 0)) + 1)
            src = track_src.get(t['id'])
            rows.append((n_frames, t, near, dd, src))
        if rows:
            print(f"[Track] per-track assignment (absolute gate {assign_max:.2f}; "
                  f"relative/global cost margins disabled pending calibration; "
                  f"below it is the same person, 1.0+ is somebody else):", flush=True)
            for n_frames, t, near, dd, src in sorted(rows, key=lambda r: -r[0]):
                ds = ' '.join(f'p{g}={d:.2f}' for g, d in sorted(dd.items()))
                if src is not None and t['id'] in inherited:
                    via, vd = inherited[t['id']]
                    verdict = (f'-> source {src} (elimination: co-occurs with person {via})' if vd < 0
                               else f'-> source {src} (via track {via}, d={vd:.2f})')
                elif src is not None:
                    verdict = f'-> source {src}'
                else:
                    if t['id'] in getattr(self, '_identity_assignment_ambiguous_tracks', ()):
                        refusal = 'global assignment ambiguous'
                    elif t['id'] in getattr(self, '_identity_assignment_no_source_tracks', ()):
                        refusal = 'matched identity has no source faceset'
                    else:
                        refusal = no_source_reason(dd, near, assign_max)
                    verdict = f'-> NO SOURCE ({refusal})'
                note = '' if src is not None else _overlap_note(t['id'])
                span_note = f"  [{int(t.get('first_seen', 0))}..{int(t.get('last_seen', 0))}]"
                print(f"    track {t['id']:>3}  frames {n_frames:>5} ({100.0 * n_frames / span:4.1f}% of clip)"
                      f"  {ds:<24} {verdict}{span_note}{note}", flush=True)
        if _DEBUG_MATCH:
            for t in tracks:
                bar_write(f"[TRACKASSIGN] track {t['id']}: frames={len(t.get('obs', {}))} "
                          f"obs={t.get('emb_n')} assign_max={assign_max} "
                          f"-> src={track_src.get(t['id'])}")
        matched = sum(1 for v in track_src.values() if v is not None)
        assignment_evidence = (getattr(self, '_track_assignment_diagnostics', {})
                               .get('global_assignment_evidence', []))
        assignment_diag = getattr(self, '_track_assignment_diagnostics', {})
        print(f"[TrackAssignment] identity_metric={assignment_diag.get('identity_metric')} "
              f"identity_space_id={assignment_diag.get('identity_embedding_space_id')} "
              f"embedding_key={assignment_diag.get('identity_embedding_key')} "
              f"target_bank_space={assignment_diag.get('target_bank_embedding_space_id')} "
              f"bystander_bank_space={assignment_diag.get('bystander_embedding_space_id')} "
              f"same_space={assignment_diag.get('bystander_same_space')}", flush=True)
        for evidence in assignment_evidence:
            gap = evidence.get('mean_cost_gap')
            gap_text = 'none' if gap is None else f'{gap:.6f}'
            next_text = ('none' if evidence.get('next_cost') is None
                         else f"{evidence['next_cost']:.6f}")
            print(f"[TrackAssignment] round={evidence.get('round')} "
                  f"cardinality={evidence.get('cardinality')} "
                  f"best_cost={evidence.get('best_cost'):.6f} "
                  f"next_cost={next_text} "
                  f"mean_gap={gap_text} margin={evidence.get('margin'):.6f} "
                  f"margin_calibrated={str(evidence.get('margin_calibrated')).lower()} "
                  f"ambiguous_tracks={len(getattr(self, '_identity_assignment_ambiguous_tracks', ()))}",
                  flush=True)
        print(f'[Track] {len(tracks)} tracks over {len(per_frame)} frames'
              + (f' (stitched down from {_pre_stitch})' if stitch_alias else '')
              + f', {matched} matched to a source (gate {assign_max:.2f})'
              + (f', {refused_margin} refused by uncalibrated ambiguity or pin policy'
                 if refused_margin else '')
              + (f', {self._bystander_refused} (track, person) pair(s) refused as '
                 f'closer to a registered bystander'
                 if getattr(self, '_bystander_refused', 0) else '')
              + (f'; {reid_refused} detections refused by the appearance-only '
                 f'fallback (Re-ID gate {REID_MAX})' if reid_refused else '')
              + (f'; {contam_seen} detections had a contaminated recognition crop '
                 f'(over {face_contact.CONTAM_MAX:.2f} of it was the neighbouring '
                 f'face) and were tracked on position alone, {contam_reid} of them '
                 f'denied Re-ID' if contam_seen else ''))
        return tracks

    def _person_angle_indices(self):
        """person group id -> the indices of its captured target angles."""
        groups = self.target_face_groups
        persons = {}
        for i, g in enumerate(groups[:len(self.target_face_datas)]):
            persons.setdefault(g, []).append(i)
        return persons

    @staticmethod
    def _stitch_tracks(tracks, cuts=None):
        """Chain tracklets that are one person interrupted. Returns
        ``(tracks, alias)`` — the surviving tracks, and ``{old_id: new_id}`` for
        every fragment absorbed into one.

        Linked on GEOMETRY, because that is the evidence that survives what
        breaks the tracks in the first place: a turned or occluded face is 0.7-1.0
        from its own frontal capture in cosine distance, so appearance is exactly
        the signal that has failed by the time a fragment exists. Appearance is
        kept only as a veto for the impossible (see _TRACK_STITCH_EMB).

        One-to-one and ambiguity-refusing by construction: each fragment takes at
        most one predecessor and gives at most one successor, and a fragment with
        two comparable candidates is left alone. A wrong link hands one person's
        swap to another for a stretch; a missed link is what happens today.

        Must run BEFORE the true-mean finalisation, so a chain's identity is
        averaged over all of its segments — which is most of the point, since a
        fragment's own mean is built entirely from the frames that broke it.

        `cuts` is the set of frame indices where the picture cuts. A link whose
        gap contains one is not a face that was briefly occluded — it is two
        different shots — and the GEOMETRY this function links on is exactly
        the evidence a cut destroys: "the face is near where the last one was,
        at a similar size" describes any two people framed alike. Such a link
        is therefore held to the appearance bar instead, which is the only
        evidence that still carries across a boundary. Omitted (or empty) the
        behaviour is identical to before.
        """
        if not _TRACK_STITCH or len(tracks) < 2:
            return tracks, {}
        cuts = cuts or set()

        def _cut_in(lo, hi):
            return bool(cuts) and any(lo < c <= hi for c in cuts)

        def _centre(bb):
            bb = np.asarray(bb, np.float32)
            return np.array([(bb[0] + bb[2]) * 0.5, (bb[1] + bb[3]) * 0.5], np.float32)

        def _width(bb):
            bb = np.asarray(bb, np.float32)
            return max(1.0, float(bb[2] - bb[0]))

        def _claimed_by_another(a, b):
            """Recognisably somebody else? The rule `_absorb_occlusion_fragments` applies: another established track
            explains the fragment better, and within association range."""
            if a.get('emb_mean') is None or b.get('emb_mean') is None:
                return False
            limit = min(compute_cosine_distance(a['emb_mean'], b['emb_mean']), _TRACK_EMB_MAX or 0.7)
            return any(o is not a and o is not b and int(o.get('emb_n') or 0) >= 3 and o.get('emb_mean') is not None
                       and compute_cosine_distance(o['emb_mean'], b['emb_mean']) < limit for o in tracks)

        # Earliest first, so a fragment only ever looks BACKWARD for a
        # predecessor and every candidate it could take has already been placed.
        order = sorted(tracks, key=lambda t: (int(t.get('first_seen', 0)),
                                              int(t.get('id', 0))))
        by_last_seen = {}
        for tr in order:
            by_last_seen.setdefault(int(tr.get('last_seen', 0)), []).append(tr)

        taken_prev, taken_next = set(), set()
        link = {}                       # successor id -> predecessor id

        for b in order:
            b_first = int(b.get('first_seen', 0))
            b_box = b.get('first_bbox')
            if b_box is None:
                continue                # pre-stitch tracks always record this
            b_c, b_w = _centre(b_box), _width(b_box)

            scored = []
            # Only inspect predecessor tracks whose last_seen falls within the stitch gap window
            candidates = []
            for frame_num in range(b_first - _TRACK_STITCH_GAP, b_first):
                if frame_num in by_last_seen:
                    candidates.extend(by_last_seen[frame_num])

            for a in candidates:
                if a is b or int(a.get('id')) in taken_next:
                    continue
                a_last = int(a.get('last_seen', 0))
                gap = b_first - a_last
                if gap <= 0 or gap > _TRACK_STITCH_GAP:
                    continue
                a_box = np.asarray(a.get('bbox'), np.float32)
                a_w = _width(a_box)
                ratio = max(a_w, b_w) / max(1e-6, min(a_w, b_w))
                if ratio > _TRACK_STITCH_SIZE:
                    continue
                # Where the fragment was heading. Velocity is per frame and was
                # measured over the last step, so it is only trusted for a short
                # projection — beyond that a stationary prediction is the safer
                # guess than an extrapolated one.
                vel = a.get('vel')
                pred = a_box.copy()
                if vel is not None and np.any(vel) and gap <= 6:
                    proj = a_box + np.asarray(vel, np.float32) * gap
                    if proj[2] > proj[0] and proj[3] > proj[1]:
                        pred = proj
                moved = float(np.linalg.norm(_centre(pred) - b_c))
                norm = moved / (0.5 * (a_w + b_w))
                if norm > _TRACK_STITCH_DIST:
                    continue
                if (a.get('emb_mean') is not None and b.get('emb_mean') is not None
                        and compute_cosine_distance(a['emb_mean'], b['emb_mean'])
                        > _TRACK_STITCH_EMB):
                    continue
                # Across a shot change, geometry means nothing. _TRACK_STITCH_EMB
                # is deliberately a loose veto (1.05, above the same-person
                # profile band) because it exists to let a link through when
                # appearance has collapsed — which is the wrong instinct here,
                # where appearance is all there is. Require a real appearance
                # match, on the same scale the tracker's own Re-ID uses.
                if _claimed_by_another(a, b):
                    continue
                if _cut_in(a_last, b_first):
                    if a.get('emb_mean') is None or b.get('emb_mean') is None:
                        continue
                    if (compute_cosine_distance(a['emb_mean'], b['emb_mean'])
                            > (_TRACK_REID_MAX if _TRACK_REID_MAX > 0 else 0.5)):
                        continue
                scored.append((norm, int(a.get('id'))))

            if not scored:
                continue
            scored.sort()
            if len(scored) > 1 and scored[0][0] > _TRACK_STITCH_AMBIG * scored[1][0]:
                continue                # two plausible predecessors — do not guess
            prev_id = scored[0][1]
            link[int(b.get('id'))] = prev_id
            taken_next.add(prev_id)
            taken_prev.add(int(b.get('id')))

        if not link:
            return tracks, {}

        # Follow each chain to its head, then fold every follower into it. Chains
        # are walked from the head so a three-fragment chain merges once rather
        # than merging a pair and then re-merging the result.
        by_id = {int(t.get('id')): t for t in tracks}
        alias = {}
        for tid in sorted(by_id):
            head = tid
            seen = {head}
            while head in link and link[head] not in seen:
                head = link[head]
                seen.add(head)
                if len(seen) > len(by_id):
                    break               # cycle guard; cannot happen, cheap anyway
            if head != tid:
                alias[tid] = head

        for tid in sorted(alias, key=lambda i: int(by_id[i].get('first_seen', 0))):
            src, dst = by_id[tid], by_id[alias[tid]]
            if src.get('emb_sum') is not None and dst.get('emb_sum') is not None:
                dst['emb_sum'] = np.asarray(dst['emb_sum'], np.float64) + np.asarray(src['emb_sum'], np.float64)
                dst['emb_n'] = int(dst.get('emb_n') or 0) + int(src.get('emb_n') or 0)
                if dst.get('id_wsum') is not None and src.get('id_wsum') is not None:
                    dst['id_wsum'] = (np.asarray(dst['id_wsum'], np.float64)
                                      + np.asarray(src['id_wsum'], np.float64))
                    dst['id_w'] = float(dst.get('id_w') or 0.0) + float(src.get('id_w') or 0.0)
                else:
                    dst.pop('id_wsum', None)        # one side unweighted: fall back to emb_sum
                    dst.pop('id_w', None)
            src_ada_n = int(src.get('ada_n') or 0)
            if src_ada_n and src.get('ada_sum') is not None:
                if int(dst.get('ada_n') or 0) and dst.get('ada_sum') is not None:
                    dst['ada_sum'] = (np.asarray(dst['ada_sum'], np.float64)
                                      + np.asarray(src['ada_sum'], np.float64))
                    dst['ada_n'] = int(dst.get('ada_n') or 0) + src_ada_n
                else:
                    dst['ada_sum'] = np.asarray(src['ada_sum'], np.float64).copy()
                    dst['ada_n'] = src_ada_n
                dst['ada_mean'] = (np.asarray(dst['ada_sum'], np.float64)
                                   / float(dst['ada_n'])).astype(np.float32)
            if src.get('obs'):
                dst.setdefault('obs', {}).update(src['obs'])
            if src.get('flow'):
                dst.setdefault('flow', {}).update(src['flow'])
            dst['first_seen'] = min(int(dst.get('first_seen', 0)), int(src.get('first_seen', 0)))
            if int(src.get('last_seen', 0)) >= int(dst.get('last_seen', 0)):
                dst['last_seen'] = int(src.get('last_seen', 0))
                dst['bbox'] = src.get('bbox')       # the chain's latest position
                dst['vel'] = src.get('vel')

        return [t for t in tracks if int(t.get('id')) not in alias], alias

    @staticmethod
    def _absorb_occlusion_fragments(tracks, per_frame, cuts=None):
        """Fold a fragment that sits INSIDE another track's hole back into it.

        Returns ``(tracks, alias)`` like `_stitch_tracks`. See _TRACK_OCC_ABSORB in
        roop/procmgr_runtime.py for the failure this closes (a hand over a face that
        stays put: the detection survives, its embedding does not).

        A fragment F is absorbed into host H only when ALL hold:
          * H has detections on both sides of F and none during it (F fills a
            hole of H), and that hole is at most _TRACK_OCC_ABSORB_MAX frames;
          * no cut falls inside the hole;
          * F starts where H left off and ends where H resumes -- the stitch
            distance and size bars, checked at BOTH ends;
          * F's mean is not past the stitch appearance veto from H's;
          * F is not recognisably somebody else the scan tracked: no other
            established track explains it better and within association range;
          * exactly one host qualifies.
        The absorbed observations are marked ``_occlusion_carry`` and contribute
        position only: H's identity sums are not touched, so the frames that broke
        the track cannot drag the identity it is bound by.
        """
        if not _TRACK_OCC_ABSORB or len(tracks) < 2 or not per_frame:
            return tracks, {}
        from roop.procmgr_runtime import track_occ_absorb_max
        _occ_max = track_occ_absorb_max()
        import bisect
        cuts = cuts or set()
        by_id = {int(t.get('id')): t for t in tracks}
        frames_of, centre_at = {}, {}
        for f, lst in per_frame.items():
            for (c, tid) in lst:
                tid = int(tid)
                if tid not in by_id:
                    continue
                frames_of.setdefault(tid, []).append(int(f))
                centre_at[(tid, int(f))] = np.asarray(c, np.float32).reshape(-1)[:2]
        for v in frames_of.values():
            v.sort()

        def _width_of(t):
            bb = t.get('first_bbox')
            if bb is None:
                bb = t.get('bbox')
            if bb is None:
                return None
            bb = np.asarray(bb, np.float32)
            return max(1.0, float(bb[2] - bb[0]))

        def _geom(t, f):
            """(centre, width) of track `t` at frame `f`: its observed box when the
            scan kept observations, else the per-frame centroid and its first width."""
            fc = (t.get('obs') or {}).get(f)
            bb = getattr(fc, 'bbox', None) if fc is not None else None
            if bb is not None:
                bb = np.asarray(bb, np.float32)
                return (np.array([(bb[0] + bb[2]) * 0.5, (bb[1] + bb[3]) * 0.5], np.float32),
                        max(1.0, float(bb[2] - bb[0])))
            c = centre_at.get((int(t.get('id')), f))
            w = _width_of(t)
            if c is None or w is None:
                return None
            return c, w

        def _joins(ga, gb):
            if ga is None or gb is None:
                return False
            (ca, wa), (cb, wb) = ga, gb
            if max(wa, wb) / max(1e-6, min(wa, wb)) > _TRACK_STITCH_SIZE:
                return False
            return float(np.linalg.norm(ca - cb)) / (0.5 * (wa + wb)) <= _TRACK_STITCH_DIST

        def _cos(a, b):
            if a is None or b is None:
                return None
            return float(compute_cosine_distance(a, b))

        alias = {}
        order = sorted(tracks, key=lambda t: (int(t.get('first_seen', 0)), int(t.get('id', 0))))
        for frag in order:
            fid = int(frag.get('id'))
            ff = frames_of.get(fid)
            if not ff or len(ff) > _occ_max:
                continue
            f_first, f_last = ff[0], ff[-1]
            hosts = []
            for hid, hf in frames_of.items():
                if hid == fid or hid in alias or len(hf) < 4:
                    continue
                k = bisect.bisect_left(hf, f_first)
                if k == 0 or k >= len(hf):
                    continue
                a, b = hf[k - 1], hf[k]
                if b <= f_last:
                    continue                    # H is seen DURING F: not a hole
                if b - a - 1 > _occ_max:
                    continue
                if cuts and any(a < c <= b for c in cuts):
                    continue
                host = by_id[hid]
                if not (_joins(_geom(host, a), _geom(frag, f_first))
                        and _joins(_geom(frag, f_last), _geom(host, b))):
                    continue
                d_host = _cos(frag.get('emb_mean'), host.get('emb_mean'))
                if d_host is not None and d_host > _TRACK_STITCH_EMB:
                    continue
                hosts.append((hid, d_host))
            if len(hosts) != 1:
                continue                        # none, or ambiguous: leave it alone
            hid, d_host = hosts[0]
            # Recognisably somebody else? Another established track that explains
            # the fragment better AND within association range says so.
            if d_host is not None:
                someone_else = False
                for oid, other in by_id.items():
                    if oid in (fid, hid) or oid in alias or int(other.get('emb_n') or 0) < 3:
                        continue
                    d_o = _cos(frag.get('emb_mean'), other.get('emb_mean'))
                    if d_o is not None and d_o < d_host and d_o <= (_TRACK_EMB_MAX or 0.7):
                        someone_else = True
                        break
                if someone_else:
                    continue
            host = by_id[hid]
            for f_idx, fc in (frag.get('obs') or {}).items():
                try:
                    fc['_occlusion_carry'] = True
                except TypeError:
                    setattr(fc, '_occlusion_carry', True)
                host.setdefault('obs', {})[f_idx] = fc
            alias[fid] = hid
            frames_of[hid] = sorted(frames_of[hid] + ff)
        if not alias:
            return tracks, {}
        return [t for t in tracks if int(t.get('id')) not in alias], alias

    def _resolve_target_person_source(self, group_id: int, rank_idx: int) -> Optional[int]:
        """Resolve which source face index is mapped to target character/person group.

        Returns:
            - integer >= 0: valid mapped source face index
            - -1: explicitly mapped to Ignore/Skip
            - None: unmapped
        """
        req = getattr(self, 'processing_request', None) or {}
        if not isinstance(req, dict):
            req = {}

        src_mapping = req.get('source_index_mapping')
        if getattr(getattr(self, 'options', None), 'sources_in_person_order', False):
            # Each API slot is at its person's rank. The mapping is in gallery
            # coordinates; its negative entries still mean Skip.
            if isinstance(src_mapping, list) and 0 <= rank_idx < len(src_mapping):
                return rank_idx if src_mapping[rank_idx] >= 0 else -1
            return None

        # 1. Check target_person_source_mapping by stable target_person_id
        stable_ids = getattr(self, 'target_person_ids', None) or req.get('target_person_ids') or []
        person_id = None
        if 0 <= rank_idx < len(stable_ids):
            person_id = str(stable_ids[rank_idx])
        elif hasattr(roop.globals, 'TARGET_FACE_PERSON_IDS') and 0 <= rank_idx < len(roop.globals.TARGET_FACE_PERSON_IDS):
            person_id = str(roop.globals.TARGET_FACE_PERSON_IDS[rank_idx])

        person_mapping = req.get('target_person_source_mapping') or {}
        if person_id and person_id in person_mapping:
            val = person_mapping[person_id]
            if val in (-1, '-1', 'skip', 'ignore', 'none', None):
                return -1
            try:
                if isinstance(val, str) and val.startswith('source-'):
                    return int(val.split('-')[-1])
                return int(val)
            except (ValueError, TypeError):
                pass
            # The API stores this mapping as {target_person_id:
            # source_identity_id}, and a source identity id is a faceset PATH
            # or an image id -- never an int. int() on it raised, and this
            # branch used to return -1 ("skip this person") for it: every
            # track was refused on "margin/concurrency" and the per-frame
            # fallback skipped the person too, so a render swapped 0 of 99252
            # faces while the preview (which never binds tracks) swapped fine.
            # build_processing_request already resolved these ids to source
            # indices in `source_index_mapping`, ordered like the request's own
            # `target_person_ids` -- look the person up there.
            req_ids = [str(p) for p in (req.get('target_person_ids') or [])]
            if isinstance(src_mapping, list) and person_id in req_ids:
                pos = req_ids.index(person_id)
                if pos < len(src_mapping):
                    try:
                        resolved = int(src_mapping[pos])
                    except (ValueError, TypeError):
                        resolved = None
                    if resolved is not None:
                        return -1 if resolved < 0 else resolved
            # Unresolvable here: fall through to the rank mapping / default
            # rather than silently skipping a person the user mapped.

        # 2. Check source_index_mapping by rank index
        if src_mapping is not None and isinstance(src_mapping, list):
            if 0 <= rank_idx < len(src_mapping):
                val = src_mapping[rank_idx]
                if val == -1 or val in ('-1', 'skip', 'ignore'):
                    return -1
                try:
                    return int(val)
                except (ValueError, TypeError):
                    return -1

        # 3. Default fallback
        groups = getattr(self, 'target_face_groups', None) or list(getattr(roop.globals, 'TARGET_FACE_GROUP', []))
        uniq = sorted(set(groups)) if groups else []
        single_person = len(uniq) <= 1
        opt = getattr(self, 'options', None)
        selected_index = getattr(opt, 'selected_index', 0) if opt else 0
        return selected_index if single_person else rank_idx

    def _assign_track_sources(self, tracks, per_frame=None):
        """Bind each tracklet to at most one source (person rank) by mean embedding.

        Returns (track_src, assign_max, refused_by_margin, inherited), where
        `inherited` is ``{track_id: (via_track_id, distance)}`` for the tracks
        bound by the second pass rather than against the captured stills.

        `per_frame` is the scan's ``{frame: [(centroid, track_id)]}``. When it is
        given, "were these two on screen at the same time?" is answered exactly,
        from the frames each track was actually observed on. Without it the
        concurrency gate falls back to comparing [first_seen, last_seen] SPANS,
        which is much coarser and wrong in the case that matters: a person whose
        track keeps breaking produces fragments that interleave with the main
        track, so their spans overlap heavily while they never share a frame.

        Automatic bindings use these checks, in order:

        1. ABSOLUTE (_TRACK_ASSIGN_MAX): the track's mean must be close enough to
           one of the person's captured angles at all. Tighter than per-frame
           matching because this decision is durable — see the constant.
        2. CONCURRENCY (_TRACK_OVERLAP_FRAC): a track that runs at the same time
           as one this person already owns is a second body, not a handoff.
        3. AMBIGUITY: without a calibrated margin, same-shot alternatives must
           be globally unique. Any feasible alternative abstains for the whole
           competing component; no guessed cost-gap threshold is used.

        A track refused by any gate keeps its frames; they fall through to
        per-frame matching in the swap loop, so a genuine face still swaps — it
        just doesn't get identity locking.
        """
        groups = self.target_face_groups
        uniq = sorted(set(groups)) if groups else []
        rank = {g: r for r, g in enumerate(uniq)}
        single_person = len(uniq) <= 1
        threshold = self.options.face_distance_threshold
        identity_threshold = _ada.active_threshold(threshold)
        identity_active = _ada.ready()
        identity_metric = _ada.metric_name()
        expected_metric = 'adaface' if identity_active else 'w600k'
        if identity_metric != expected_metric:
            raise RuntimeError(
                f"identity metric {identity_metric!r} does not match the active "
                f"embedding path {expected_metric!r}")
        identity_embedding_key = 'ada_mean' if identity_active else 'emb_mean'
        identity_space_id = get_model_spec(
            'adaface' if identity_active else 'default').embedding_space_id

        def _track_identity_embedding(track):
            """Vector used for captured-target identity, never mixed metrics."""
            return (track.get('ada_mean') if identity_active
                    else track.get('emb_mean'))

        def _face_identity_embedding(face):
            """Runtime vector used for captured-target identity."""
            return (_ada.face_embedding(face) if identity_active
                    else getattr(face, 'embedding', None))

        def _target_identity_embedding(face):
            """Captured-angle vector used for captured-target identity."""
            return (_ada.face_embedding(face) if identity_active
                    else getattr(face, 'embedding', None))

        # Assignment constants are calibrated in w600k cosine-distance units.
        # AdaFace is still cosine distance (0 identical, larger less similar),
        # but its calibrated scale is separate, so every identity gate is
        # rescaled together for an AdaFace run. Defaults are unchanged.
        gate_max = (_ada.scale(_TRACK_ASSIGN_MAX, threshold)
                    if identity_active else _TRACK_ASSIGN_MAX)
        # Not rescaled: calibrated on AdaFace itself (see the constant).
        gate_floor = (_TRACK_ASSIGN_FLOOR_ADAFACE
                      if identity_active else _TRACK_ASSIGN_FLOOR)
        same_person = _TRACK_REID_MAX if _TRACK_REID_MAX > 0 else 0.5
        if identity_active:
            same_person = _ada.scale(same_person, threshold)
        inherit_max = (_ada.scale(_TRACK_INHERIT_MAX, threshold)
                       if identity_active else _TRACK_INHERIT_MAX)
        inherit_gain = (_ada.scale(_TRACK_INHERIT_GAIN, threshold)
                        if identity_active else _TRACK_INHERIT_GAIN)
        inherit_margin = (_ada.scale(_TRACK_INHERIT_MARGIN, threshold)
                          if identity_active else _TRACK_INHERIT_MARGIN)

        persons = self._person_angle_indices()
        association_matrix = {
            (t['id'], g): None for t in tracks for g in persons}
        candidate_eligible_matrix = {
            (t['id'], g): False for t in tracks for g in persons}
        eligible_swap_matrix = {
            (t['id'], g): False for t in tracks for g in persons}
        assignment_decisions = {
            (t['id'], g): 'missing-evidence' for t in tracks for g in persons}

        def _close_out_other_person_candidates(tid, selected_group, reason):
            for other_group in persons:
                if other_group == selected_group:
                    continue
                key = (tid, other_group)
                if assignment_decisions.get(key) in (
                        'eligible', 'eligible-minobs-rescue',
                        'eligible-for-global-assignment'):
                    assignment_decisions[key] = reason

        # Binding a track to a source is durable and is decided from the track's
        # MEAN embedding, so it is gated tighter than one-frame matching — the
        # loose per-frame threshold exists to carry a single bad frame, not to
        # hand a stretch of frames to a track that merely resembles the target.
        if single_person:
            assign_max = identity_threshold
        else:
            assign_max = min(identity_threshold, gate_max) if gate_max > 0 else identity_threshold

        # Registered bystanders: the scene's other long, CLEAN tracks that no
        # captured person explains. A track clearly outside every person's gate
        # (assign_max + 0.10 in distance) is somebody else; folding those into a
        # bank lets the loop below refuse to hand a person's source to a track
        # that sits closer to one of them than to that person.
        bystanders = None
        target_bank_space_id = None
        bystander_space_id = None
        self._bystander_refused = 0
        if _BYSTANDER_VETO and persons and len(tracks) > 1:
            _gallery = [_target_identity_embedding(self.target_face_datas[ti])
                        for tis in persons.values() for ti in tis]
            _tbank = TargetBank(
                [e for e in _gallery if e is not None],
                embedding_space_id=identity_space_id)
            target_bank_space_id = _tbank.embedding_space_id
            if len(_tbank):
                bystanders = bystanders_from_tracks(
                    tracks, _tbank,
                    exclude_below=max(0.0, 1.0 - (assign_max + 0.10)),
                    min_obs=_BYSTANDER_MIN_OBS,
                    embedding_key=identity_embedding_key,
                    embedding_space_id=identity_space_id)
                if not len(bystanders):
                    bystanders = None
                else:
                    bystander_space_id = bystanders.embedding_space_id

        bystander_same_space = (
            bystanders is None
            or (target_bank_space_id == identity_space_id
                and bystander_space_id == identity_space_id))
        if not bystander_same_space:
            raise RuntimeError(
                "target and bystander banks do not share the active registered "
                f"identity space {identity_space_id!r}")

        candidates = []
        track_map = {t['id']: t for t in tracks}
        # Every track's distance to every person's captured angles, kept whether
        # or not it passed the gate — the second pass needs the ones that failed,
        # to ask whether a track explains them better than the photo does.
        photo_d = {}
        for t in tracks:
            t_emb = _track_identity_embedding(t)
            if t_emb is None:
                continue
            for g, tis in persons.items():
                embs = [_target_identity_embedding(self.target_face_datas[ti]) for ti in tis]
                embs = [e for e in embs if e is not None]
                if not embs:
                    continue
                d = min(compute_cosine_distance(e, t_emb) for e in embs)
                photo_d[(t['id'], g)] = d
                association_matrix[(t['id'], g)] = float(d)
                strong = d <= assign_max
                minobs_rescued = False
                if not strong and _TRACK_ASSIGN_MIN_OBS > 0:
                    # The mean failed, but check whether enough of this
                    # track's OWN individual frames are unambiguous direct
                    # matches (<= minobs_gate, capped at gate_floor) — not
                    # borderline <= assign_max noise that can rescue a
                    # bystander track over hundreds of frames.
                    minobs_gate = min(assign_max, gate_floor) if gate_floor > 0 else assign_max
                    hits = 0
                    hit_frames = []
                    for f_idx, face in (t.get('obs') or {}).items():
                        oe = _face_identity_embedding(face)
                        if oe is None:
                            continue
                        # A contaminated observation's embedding is measuring
                        # the pair, not the person (see emb_sum/emb_n above,
                        # which already excludes these from the track mean for
                        # the same reason) — counting it as evidence here lets
                        # a handful of dirty frames rescue a track whose own
                        # clean mean decisively says it is somebody else.
                        if face_contact.unreliable(face):
                            continue
                        if min(compute_cosine_distance(e, oe) for e in embs) <= minobs_gate:
                            hits += 1
                            hit_frames.append(f_idx)
                            if hits >= _TRACK_ASSIGN_MIN_OBS:
                                strong = True
                                minobs_rescued = True
                                if not _DEBUG_MATCH:
                                    break
                    if strong and _DEBUG_MATCH:
                        print(f"[MINOBS] track {t['id']} rescued for group {g} "
                              f"(mean d={d:.2f} > gate {assign_max:.2f}, minobs<={minobs_gate:.2f}) by "
                              f"{hits} clean frame(s): {hit_frames}", flush=True)
                bystander_refused = False
                if strong and bystanders is not None:
                    # Closer to a registered bystander than to this person: not
                    # this person, whatever the absolute gate says. Judged only
                    # on tracks that WOULD have bound, so the count is the number
                    # of bindings the veto actually prevented.
                    s_b, _bi = bystanders.max_similarity(
                        t_emb, embedding_space_id=identity_space_id)
                    if s_b > 1.0 - d:
                        self._bystander_refused += 1
                        strong = False
                        bystander_refused = True
                candidate_eligible_matrix[(t['id'], g)] = bool(strong)
                assignment_decisions[(t['id'], g)] = (
                    'eligible-minobs-rescue' if strong and minobs_rescued else
                    'eligible' if strong else
                    'bystander-veto' if bystander_refused else
                    'absolute-gate-refused')
                if strong:
                    candidates.append((d, g, t['id']))

        # Which frames each track was actually SEEN on. `per_frame` is the scan's
        # own record and is always populated, so this is exact — including in the
        # standalone identity pass, where `obs` is empty because the caller did
        # not ask for the Face objects to be kept.
        #
        # That matters more than it looks. The old fallback for that mode
        # compared [first_seen, last_seen] SPANS, and spans are the wrong
        # question for the case this gate decides: a person whose track keeps
        # breaking produces fragments that INTERLEAVE with the main track — they
        # never share a frame, but their spans overlap almost completely. Judged
        # on spans, every one of those fragments is "a second body" and is
        # refused the source, which is the person flickering in and out.
        frames_of = {}
        if per_frame:
            for f, entries in per_frame.items():
                for _c, tid in entries:
                    frames_of.setdefault(tid, set()).add(f)

        person_assigned_frames = {g: set() for g in persons}
        person_assigned_spans = {g: [] for g in persons}
        # Distance of the closest track this person accepted, PER SHOT:
        # {(group, shot index): distance}. candidates is sorted ascending, so
        # the first acceptance in a shot is that person's best evidence there.
        #
        # Per shot, not per clip. The margin below exists for a bystander's
        # fragment in a stretch where the target is off screen, measured on
        # single-shot footage, where every one of the target's tracks is filmed
        # the same way as its anchor. Across a CUT that stops being true: the
        # anchor is whichever shot matches the captured still best -- a clean
        # frontal close-up -- and no crowd, profile or small-face shot of the
        # same person can come within 0.10 (AdaFace) of it. Measured on Monica
        # Bellucci .mp4 (single person, AdaFace, 135 cuts): 13 tracks refused
        # by the margin, every one of them the target at 0.27-0.44 against a
        # 0.50 gate, while the nearest bystander tracks sat at 0.53-0.60 and
        # the rest at 0.79-1.03. An unbound track loses identity locking, so
        # every frame where a neighbour touched her face was refused as
        # "crop shared" (no binding to fall back on) and every hard pose fell
        # to the tighter per-frame gate -- the reported "no swap when two
        # faces are close" and the on/off flicker, on the same frames.
        # A user pin reserves its track's shots for that explicit binding; it
        # never becomes a soft embedding anchor for automatic decisions.
        _cut_list = sorted(int(c) for c in (getattr(self, '_shot_boundaries', None) or ()))

        def _shots_of(t, t_frames):
            import bisect
            if not _cut_list:
                return {0}
            if t_frames:
                return {bisect.bisect_right(_cut_list, int(f)) for f in t_frames}
            lo = int(t.get('first_seen', t.get('last_seen', 0)))
            hi = int(t.get('last_seen', lo))
            return set(range(bisect.bisect_right(_cut_list, lo),
                             bisect.bisect_right(_cut_list, hi) + 1))
        person_owner = {}
        track_src = {t['id']: None for t in tracks}
        pinned_person_shots = set()
        refused_margin = 0

        # ── User pins (Stage 11) ────────────────────────────────────────────
        # A pin names a box on a frame and the source that person must get. The pre-pass track
        # passing through that box is bound to that source BEFORE any automatic gate runs - the
        # absolute and bystander gates exist to estimate exactly what the user has just
        # said - and registered with the person so the concurrency gate still refuses a second
        # track for the same person on the same frames.
        self._pinned_tracks = {}
        self._pin_report = {'pins': 0, 'bound': 0, 'unresolved': 0}
        _pins = list(getattr(roop.globals, 'identity_pins', None) or [])
        if _pins:
            from roop import identity_lock as _il
            _base = int(getattr(roop.globals, 'roto_frame_base', 1) or 1)
            _bound, _unresolved = _il.resolve_pin_tracks(
                _pins, per_frame or {}, to_key=lambda ui: ui - _base)
            _src_group = {}
            for _g in persons:
                _m = self._resolve_target_person_source(_g, rank[_g])
                if _m is not None and _m != -1:
                    _src_group.setdefault(_m, _g)
            for _tid, _pin in _bound.items():
                _g = _src_group.get(_pin['source_index'])
                if _g is None or _tid not in track_map:
                    _unresolved.append(_pin)
                    continue
                _t = track_map[_tid]
                track_src[_tid] = _pin['source_index']
                self._pinned_tracks[_tid] = _pin
                assignment_decisions[(_tid, _g)] = 'hard-pin'
                eligible_swap_matrix[(_tid, _g)] = True
                _close_out_other_person_candidates(
                    _tid, _g, 'hard-pin-reserved-track-for-person')
                person_owner.setdefault(_g, _tid)
                _tf = self._track_frames(_t, frames_of)
                pinned_person_shots.update((_g, sh) for sh in _shots_of(_t, _tf))
                if _tf is not None:
                    person_assigned_frames[_g].update(_tf)
                person_assigned_spans[_g].append(
                    (int(_t.get('first_seen', 0)), int(_t.get('last_seen', 0))))
            self._pin_report = {'pins': len(_pins), 'bound': len(self._pinned_tracks),
                                'unresolved': len(_unresolved)}
            print(f"[Pins] {len(_pins)} identity pin(s): {len(self._pinned_tracks)} track(s) bound, "
                  f"{len(_unresolved)} unresolved (no track at the pinned box, a conflicting pin, "
                  f"or a source no selected person maps to).", flush=True)

        def _seen_apart(a, b):
            fa, fb = (self._track_frames(t, frames_of) or
                      range(int(t.get('first_seen', t.get('last_seen', 0))), int(t.get('last_seen', 0)) + 1)
                      for t in (track_map[a], track_map[b]))
            return len(set(fa).intersection(fb)) <= _TRACK_OVERLAP_FRAC * max(1, min(len(fa), len(fb)))

        from roop.selected_routing import global_assignment_with_margin
        ambiguous_tracks = set()
        ambiguous_persons = set()
        no_source_tracks = set()
        blocked_pairs = set()
        global_assignment_evidence = []
        # Cost-gap thresholds are not calibrated, so only globally unique
        # assignments may bind. Candidates that compete for a track or for the
        # same person in an overlapping shot are evaluated as one component.
        while True:
            feasible = []
            feasible_shots = []
            newly_ambiguous = set()
            for d, g, tid in candidates:
                if g in ambiguous_persons:
                    assignment_decisions[(tid, g)] = 'global-assignment-ambiguous'
                    continue
                if (track_src[tid] is not None or tid in ambiguous_tracks
                        or tid in no_source_tracks or (tid, g) in blocked_pairs):
                    continue
                # Gate 3 is checked before concurrency because it compares two
                # distances. It cannot be stricter than the calibrated floor.
                t = track_map[tid]
                t_frames = self._track_frames(t, frames_of)
                t_shots = _shots_of(t, t_frames)
                if any((g, sh) in pinned_person_shots for sh in t_shots):
                    refused_margin += 1
                    newly_ambiguous.add(tid)
                    ambiguous_tracks.add(tid)
                    assignment_decisions[(tid, g)] = 'hard-pin-reserved-shot'
                    blocked_pairs.add((tid, g))
                    continue
                # A track cannot substantially overlap another track already
                # assigned to this person. New candidates are one-to-one within
                # this round, then rechecked against the recorded frames/spans.
                if t_frames is not None:
                    t_len = max(1, len(t_frames))
                    overlap = len(person_assigned_frames[g].intersection(t_frames))
                else:
                    lo = int(t.get('first_seen', t.get('last_seen', 0)))
                    hi = int(t.get('last_seen', lo))
                    t_len = max(1, hi - lo + 1)
                    overlap = sum(max(0, min(hi, b) - max(lo, a) + 1)
                                  for a, b in person_assigned_spans[g])
                if overlap and overlap > _TRACK_OVERLAP_FRAC * t_len:
                    assignment_decisions[(tid, g)] = 'concurrency-refused'
                    blocked_pairs.add((tid, g))
                    continue
                feasible.append((d, tid, g))
                feasible_shots.append(t_shots)
                assignment_decisions[(tid, g)] = 'eligible-for-global-assignment'
            if not feasible:
                break

            # A component links same-track choices and same-person choices in
            # overlapping shots. Separate shots can still bind independently.
            # Two tracks that are never seen together do not compete for a person when one of them certainly is
            # that person (within the Re-ID gate, no other candidate): turned away and back, or out and in again.
            # Both certain: both are. Only one: the other could be a stranger, who gets nothing.
            choices = collections.Counter(tid for _d, tid, _g in feasible)
            certain = [d <= same_person and choices[tid] == 1 for d, tid, _g in feasible]
            apart = {(a, b) for a in range(len(feasible)) for b in range(len(feasible))
                     if certain[a] and a != b and feasible[a][2] == feasible[b][2]
                     and choices[feasible[b][1]] == 1 and feasible_shots[a].intersection(feasible_shots[b])
                     and _seen_apart(feasible[a][1], feasible[b][1])}
            doubtful = {b for _a, b in apart if not certain[b]}
            for index in doubtful:
                _d, tid, g = feasible[index]
                newly_ambiguous.add(tid)
                refused_margin += 1
                ambiguous_tracks.add(tid)
                assignment_decisions[(tid, g)] = 'global-assignment-ambiguous'

            roots = list(range(len(feasible)))

            def _root(index):
                while roots[index] != index:
                    roots[index] = roots[roots[index]]
                    index = roots[index]
                return index

            for left in range(len(feasible)):
                _ld, left_tid, left_group = feasible[left]
                for right in () if left in doubtful else range(left + 1, len(feasible)):
                    if right in doubtful:
                        continue
                    _rd, right_tid, right_group = feasible[right]
                    same_track = left_tid == right_tid
                    same_person_same_shot = (
                        left_group == right_group
                        and (left, right) not in apart and (right, left) not in apart
                        and bool(feasible_shots[left].intersection(feasible_shots[right])))
                    if same_track or same_person_same_shot:
                        left_root, right_root = _root(left), _root(right)
                        if left_root != right_root:
                            roots[right_root] = left_root

            components = {}
            for index in range(len(feasible)):
                if index not in doubtful:
                    components.setdefault(_root(index), []).append(index)

            pairs = []
            for indices in components.values():
                component = [feasible[index] for index in indices]
                component_pairs, _ambiguous_rows, _ambiguous_cols, margin_evidence = (
                    global_assignment_with_margin(component, margin=0.0))
                margin_evidence['round'] = len(global_assignment_evidence) + 1
                margin_evidence['margin_calibrated'] = False
                margin_evidence['margin_status'] = (
                    'non-unique-alternative-abstained; no margin threshold applied'
                    if margin_evidence.get('next_cost') is not None
                    else 'unique-assignment; no margin threshold applied')
                margin_evidence['motion_gate_available'] = False
                margin_evidence['motion_gate_status'] = (
                    'unverified_prepass_track_has_bbox_velocity_without_predictive_covariance')
                global_assignment_evidence.append(margin_evidence)
                if margin_evidence.get('next_cost') is not None:
                    component_tracks = {tid for _d, tid, _g in component}
                    new_tracks = component_tracks - ambiguous_tracks
                    newly_ambiguous.update(new_tracks)
                    refused_margin += len(new_tracks)
                    ambiguous_tracks.update(component_tracks)
                    for _d, _tid, _g in component:
                        assignment_decisions[(_tid, _g)] = 'global-assignment-ambiguous'
                    continue
                pairs.extend(component_pairs)
                chosen = set(component_pairs)
                for _d, _tid, _g in component:
                    if (_tid, _g) not in chosen:
                        assignment_decisions[(_tid, _g)] = 'not-chosen-by-global-assignment'

            if not pairs:
                if newly_ambiguous:
                    continue
                break

            distance_by_pair = {(tid, g): d for d, tid, g in feasible}
            progress = False
            for tid, g in pairs:
                d = distance_by_pair[(tid, g)]
                mapped_src = self._resolve_target_person_source(g, rank[g])
                if mapped_src is None or mapped_src == -1:
                    # Do not let a globally selected identity with no source be
                    # rerouted to another person by a later pass.
                    no_source_tracks.add(tid)
                    assignment_decisions[(tid, g)] = 'no-source-for-global-identity'
                    _close_out_other_person_candidates(
                        tid, g, 'blocked-by-no-source-identity')
                    continue
                t = track_map[tid]
                t_frames = self._track_frames(t, frames_of)
                t_shots = _shots_of(t, t_frames)
                track_src[tid] = mapped_src
                assignment_decisions[(tid, g)] = 'assigned'
                eligible_swap_matrix[(tid, g)] = True
                _close_out_other_person_candidates(
                    tid, g, 'track-assigned-to-another-person')
                person_owner.setdefault(g, tid)
                if t_frames is not None:
                    person_assigned_frames[g].update(t_frames)
                person_assigned_spans[g].append(
                    (int(t.get('first_seen', 0)), int(t.get('last_seen', 0))))
                progress = True
            if not progress and not newly_ambiguous:
                break

        self._identity_assignment_ambiguous_tracks = frozenset(ambiguous_tracks)
        # Tracks left unbound here are matched frame by frame while rendering, where whichever of two look-alikes
        # reads closer on that one frame took the source. The whole clip already says which of two people seen side
        # by side fits better, so the other one may never take it: {(track, person): how much worse it fits}.
        self._outmatched_tracks = {}
        for tid in ambiguous_tracks:
            mine = self._track_frames(track_map[tid], frames_of)
            if not mine:
                continue
            for g in persons:
                gaps = [photo_d[(tid, g)] - photo_d[(rival, g)] for rival in ambiguous_tracks
                        if (tid, g) in photo_d and (rival, g) in photo_d
                        and photo_d[(rival, g)] < photo_d[(tid, g)]
                        and len(mine.intersection(self._track_frames(track_map[rival], frames_of) or ()))
                        > _TRACK_OVERLAP_FRAC * len(mine)]
                if gaps:
                    self._outmatched_tracks[(tid, g)] = max(gaps)
        self._identity_assignment_no_source_tracks = frozenset(no_source_tracks)

        # ── Second pass: judge the leftovers against the TRACK, not the photo ──
        #
        # Everything above compares a track's mean to the captured stills, and
        # that comparison has a floor nothing here can lower: the same person's
        # turned or badly-lit stretch sits 0.7-1.0 from a frontal capture, which
        # is past this gate. Measured on the reported clip — one target, one
        # bystander, 717 frames:
        #
        #   track  0   715 frames   0.27  -> source 0
        #   track  2   133 frames   0.72  -> refused (over the 0.60 gate)
        #   track  1   715 frames   1.05  -> refused  (the other person)
        #   tracks 3,6,8,9,10       0.93-1.07 -> refused
        #
        # Track 2 is 133 frames — 19% of the clip — sitting in the band where a
        # person's own bad stretch lives, and it was being thrown away while the
        # bystander sat 0.33 further out. That is not a threshold that can be
        # tuned: 0.72 is genuinely ambiguous against a photograph.
        #
        # It is not ambiguous against the TRACK. Comparing a fragment to a track
        # that ran through the same clip — same camera, same lighting, same
        # grade, and a mean averaged over many poses rather than a few captured
        # angles — is a far better posed question than comparing it to a still,
        # and it is the comparison nobody was making.
        #
        # Still gated, still one-to-one, and still refused on concurrency: a
        # fragment that shares frames with the track it would inherit from is a
        # second body, and that check is exact now (see frames_of).
        # Every track a person holds, not just the first — the anchor set the
        # pass below measures against. `person_owner` (the FIRST acceptance) is
        # still what the gain test compares to, because the gain is defined
        # against that person's best evidence; the margin test wants the nearest
        # of ALL of them, which is what makes it work across a shot change where
        # the person's other tracks are the ones filmed the same way.
        person_tracks = {g: [] for g in persons}
        for tid, src in track_src.items():
            if src is None:
                continue
            for g in persons:
                r = (self.options.selected_index if single_person
                     else self._resolve_target_person_source(g, rank[g]))
                if r == src and tid not in person_tracks[g]:
                    person_tracks[g].append(tid)
                    break

        def _nearest_track(t_emb, g):
            """(distance, track_id) of the nearest track this person holds."""
            best = (float('inf'), None)
            for oid in person_tracks.get(g, ()):
                ot = track_map.get(oid)
                ot_emb = _track_identity_embedding(ot) if ot is not None else None
                if ot_emb is None:
                    continue
                d = compute_cosine_distance(ot_emb, t_emb)
                if d < best[0]:
                    best = (d, oid)
            return best

        inherited = {}
        if inherit_max > 0:
            # Repeated to a fixed point. Identity is transitive along the clip:
            # the wide-shot track vouches for the close-up one, which is then
            # itself the only thing near the tracks of the shot AFTER it. On the
            # reported clip the first round reaches 4 of the 8 refused tracks and
            # the second reaches the rest, and stopping at one round leaves a
            # person un-swapped for whole shots. Bounded by the track count, and
            # each round only ever adds — no assignment is revisited.
            for _round in range(min(10, len(tracks) + 1)):
                progress = False
                for t in tracks:
                    tid = t['id']
                    t_identity = _track_identity_embedding(t)
                    if (track_src.get(tid) is not None or t_identity is None
                            or tid in ambiguous_tracks or tid in no_source_tracks):
                        continue
                    t_frames = self._track_frames(t, frames_of)
                    best = None
                    for g in persons:
                        owner = person_owner.get(g)
                        d, near = _nearest_track(t_identity, g)
                        if near is None or d > inherit_max:
                            continue
                        own_t = track_map.get(owner)
                        own_identity = (_track_identity_embedding(own_t)
                                        if own_t is not None else None)
                        if own_identity is None:
                            continue
                        # ONE of two justifications, because there are two shapes
                        # of leftover and no single test covers both.
                        #
                        # (a) A FRAGMENT of the owner's track: the target's own
                        #     broken-off stretch interleaves with its main track —
                        #     same stretch of clip, alternating frames — while a
                        #     bystander's fragment sits in a run where the target is
                        #     OFF SCREEN, disjoint, never inside. Judged by
                        #     containment plus the gain over the photo: proximity
                        #     alone cannot separate a stranger at 0.55 from the
                        #     target on a bad stretch, but the target's turned
                        #     stretch is far from a frontal capture and near its own
                        #     frontal track, and a stranger is equally far from both
                        #     because the assigned track IS the person in the photo.
                        #
                        # (b) A DIFFERENT SHOT of the same person: disjoint by
                        #     construction, so (a) cannot apply, and the gain is
                        #     small because a close-up profile is unlike the frontal
                        #     still AND somewhat unlike the wide-shot track. What is
                        #     decisive there is the comparison between the selected
                        #     PEOPLE — see _TRACK_INHERIT_MARGIN for the measured
                        #     0.11-0.68 against 0.85-1.08 gap. Only available with
                        #     two or more people selected; with one there is nobody
                        #     to be further from and this reduces to the bare
                        #     absolute bar the containment rule exists to refuse.
                        ref = photo_d.get((tid, g))
                        contained = (int(own_t.get('first_seen', 0)) <= int(t.get('first_seen', 0))
                                     and int(t.get('last_seen', 0)) <= int(own_t.get('last_seen', 0)))
                        d_own_owner = compute_cosine_distance(own_identity, t_identity)
                        fragment_ok = (contained and ref is not None
                                       and d_own_owner <= ref - inherit_gain)
                        margin_ok = False
                        if inherit_margin > 0 and len(persons) > 1:
                            others = [_nearest_track(t_identity, g2)[0]
                                      for g2 in persons if g2 != g]
                            others = [x for x in others if x < float('inf')]
                            margin_ok = bool(others) and min(others) - d >= inherit_margin
                        if not (fragment_ok or margin_ok):
                            continue
                        if t_frames is not None:
                            t_len = max(1, len(t_frames))
                            overlap = len(person_assigned_frames[g].intersection(t_frames))
                        else:
                            # No per-frame record: fall back to spans, exactly as the
                            # first pass does. Coarse, and coarse in the safe
                            # direction — two tracks covering the same stretch are
                            # refused rather than guessed at.
                            lo = int(t.get('first_seen', 0))
                            hi = int(t.get('last_seen', lo))
                            t_len = max(1, hi - lo + 1)
                            overlap = sum(max(0, min(hi, b) - max(lo, a) + 1)
                                          for a, b in person_assigned_spans[g])
                        if overlap > _TRACK_OVERLAP_FRAC * t_len:
                            continue
                        if best is None or d < best[0]:
                            best = (d, g, near)
                    if best is None:
                        continue
                    d, g, via = best
                    mapped_src = self._resolve_target_person_source(g, rank[g])
                    if mapped_src is None or mapped_src == -1:
                        continue
                    track_src[tid] = mapped_src
                    inherited[tid] = (via, d)
                    assignment_decisions[(tid, g)] = 'assigned-by-track-inheritance'
                    eligible_swap_matrix[(tid, g)] = True
                    _close_out_other_person_candidates(
                        tid, g, 'track-inherited-by-another-person')
                    person_tracks.setdefault(g, []).append(tid)
                    progress = True
                    if t_frames is not None:
                        person_assigned_frames[g].update(t_frames)
                    person_assigned_spans[g].append(
                        (int(t.get('first_seen', 0)), int(t.get('last_seen', 0))))
                if not progress:
                    break

        # ── Third pass: assign by elimination (exactly two people only) ─────
        # See _TRACK_ELIM_FRAC. A track still without a source that runs
        # concurrently with an already-bound track for a real share of its
        # own length cannot be that track's person; with only one other
        # selected person to be, it must be them.
        #
        # "Concurrent" by FRAME NUMBER alone is not enough to conclude that —
        # the two tracks could be the SAME physical face, detected as two
        # separate fragments in the same frames (a detector glitch, or a
        # split during fast motion), the exact case _overlap_note's debug
        # print already calls out as "THE SAME FACE, detected twice". Reusing
        # temporal overlap without also checking they are SPATIALLY apart
        # would confidently bind a duplicate fragment to the OTHER person's
        # source — pasting the wrong face onto someone's own head. Require
        # the same spatial-separation evidence that print uses (centroid
        # distance over their shared frames, normalised by face width) before
        # trusting the elimination.
        if len(persons) == 2 and _TRACK_ELIM_FRAC > 0:
            uniq_groups = sorted(persons.keys())
            seen_at = {}
            for f, entries in (per_frame or {}).items():
                for c, tid2 in entries:
                    seen_at.setdefault(tid2, {})[f] = np.asarray(c, np.float64)

            def _min_separation(tid, other_tids):
                """Smallest centroid separation (in face widths) between track
                `tid` and any track in `other_tids`, over frames they share.
                None when there is nothing to compare (no positional record,
                or no shared frame with any of them)."""
                mine = seen_at.get(tid) or {}
                if not mine:
                    return None
                best = None
                for otid in other_tids:
                    theirs = seen_at.get(otid) or {}
                    shared = set(mine).intersection(theirs)
                    if not shared:
                        continue
                    ob = track_map.get(otid)
                    if ob is None:
                        continue
                    w = max(1.0, float(np.asarray(ob['bbox'], np.float64)[2]
                                       - np.asarray(ob['bbox'], np.float64)[0]))
                    sep = float(np.mean([np.linalg.norm(mine[f] - theirs[f])
                                         for f in shared])) / w
                    if best is None or sep < best:
                        best = sep
                return best

            for t in tracks:
                tid = t['id']
                if (track_src.get(tid) is not None or tid in ambiguous_tracks
                        or tid in no_source_tracks):
                    continue
                t_frames = self._track_frames(t, frames_of)
                if not t_frames:
                    continue
                t_len = max(1, len(t_frames))
                overlap = {g: len(person_assigned_frames[g].intersection(t_frames))
                           for g in uniq_groups}
                claimant = max(overlap, key=overlap.get)
                if overlap[claimant] < _TRACK_ELIM_FRAC * t_len:
                    if _DEBUG_MATCH:
                        print(f"[ELIM] track {tid} (len={t_len}) refused: claimant {claimant} "
                              f"overlap={overlap[claimant]} < {_TRACK_ELIM_FRAC * t_len:.1f} "
                              f"needed  overlaps={overlap}", flush=True)
                    continue
                target_g = next((g for g in uniq_groups if g != claimant), None)
                if target_g is None:
                    continue
                # Refuse if this track ALSO overlaps substantially with a
                # track already assigned to target_g — that means a body is
                # already on screen there too, so this track cannot BE that
                # person either (two bodies, not one).
                if overlap.get(target_g, 0) >= _TRACK_ELIM_FRAC * t_len:
                    if _DEBUG_MATCH:
                        print(f"[ELIM] track {tid} (len={t_len}) refused: target {target_g} "
                              f"ALSO overlaps {overlap.get(target_g, 0)} >= "
                              f"{_TRACK_ELIM_FRAC * t_len:.1f} (two bodies present)  "
                              f"claimant={claimant} overlaps={overlap}", flush=True)
                    continue
                # Spatial confirmation: must sit clearly apart from the
                # claimant's bound track(s) on the frames they share — the
                # same 0.35-widths bar the debug print uses to call something
                # "the same face, detected twice" rather than a real second
                # body. Below it (or nothing to measure), refuse rather than
                # risk swapping the wrong faceset onto one person's own face.
                sep = _min_separation(tid, person_tracks.get(claimant, []))
                if sep is None or sep < 0.35:
                    if _DEBUG_MATCH:
                        print(f"[ELIM] track {tid} (len={t_len}) refused: separation from "
                              f"claimant {claimant}'s track(s) = {sep} < 0.35 widths  "
                              f"target={target_g} overlaps={overlap}", flush=True)
                    continue
                # TRIED AND REJECTED, 2026-08-18 — do not re-add without new
                # evidence. The table this pass prints shows bindings that
                # contradict the track's own embedding (track 8: p0=0.43 p1=0.74
                # -> person 1; track 31: p0=0.70 p1=0.57 -> person 0), and
                # refusing those looked like the obvious fix for d2's
                # one-directional wrong-faceset stretches. Implemented as
                # "refuse when d(claimant) is inside the gate and >= 0.10 nearer
                # than d(target)", and measured on the full d2:
                #
                #     not swapped        24.8% -> 30.4%
                #     person 1 swapped   67.2% -> 53.8%
                #     WRONG FACESET     101/893 -> 102/907   (unchanged)
                #
                # It cost 13 points of coverage and corrected nothing, which
                # says the wrong-faceset stretches are NOT produced by these
                # eliminations — they were connected by inference off this
                # table, never by measurement. Tracing a wrong swap back to the
                # decision that bound it needs the track id carried into the
                # audit rows; that does not exist yet, and is the honest next
                # step rather than a second guess at this pass.
                if _DEBUG_MATCH:
                    print(f"[ELIM] track {tid} (len={t_len}) -> assigned to {target_g} by "
                          f"elimination (claimant={claimant}, sep={sep:.2f})  overlaps={overlap}",
                          flush=True)
                mapped_src = self._resolve_target_person_source(target_g, rank[target_g])
                if mapped_src is not None and mapped_src != -1:
                    track_src[tid] = mapped_src
                    assignment_decisions[(tid, target_g)] = 'assigned-by-elimination'
                    eligible_swap_matrix[(tid, target_g)] = True
                    _close_out_other_person_candidates(
                        tid, target_g, 'track-assigned-by-elimination')
                inherited[tid] = (claimant, -1.0)  # negative distance = elimination, not a distance
                person_tracks.setdefault(target_g, []).append(tid)
                person_assigned_frames[target_g].update(t_frames)

        over_gate = set()
        for t in tracks:
            tid = t['id']
            if track_src.get(tid) is not None:
                continue
            n_clean = int((t.get('ada_n') if identity_active else t.get('emb_n')) or 0)
            if n_clean < _BYSTANDER_MIN_OBS:
                continue
            dists = [photo_d[(tid, g)] for g in persons if (tid, g) in photo_d]
            if dists and min(dists) > identity_threshold:
                over_gate.add(tid)
        self._over_gate_tracks = frozenset(over_gate)
        self._over_gate_fallback_cap = (
            min(identity_threshold, gate_floor) if gate_floor > 0 else identity_threshold
        )

        self._track_assignment_diagnostics = {
            'association_matrix': dict(association_matrix),
            'candidate_eligible_matrix': dict(candidate_eligible_matrix),
            'eligible_swap_matrix': dict(eligible_swap_matrix),
            'assignment_decisions': dict(assignment_decisions),
            'track_source': dict(track_src),
            'ambiguous_tracks': frozenset(ambiguous_tracks),
            'ambiguous_persons': frozenset(ambiguous_persons),
            'no_source_tracks': frozenset(no_source_tracks),
            'global_assignment_evidence': list(global_assignment_evidence),
            'identity_metric': identity_metric,
            'identity_embedding_key': identity_embedding_key,
            'identity_embedding_space_id': identity_space_id,
            'target_bank_embedding_space_id': target_bank_space_id,
            'bystander_embedding_space_id': bystander_space_id,
            'bystander_same_space': bystander_same_space,
        }

        return track_src, assign_max, refused_margin, inherited

    @staticmethod
    def _track_frames(t, frames_of):
        """The frames a track was observed on, or None when nothing recorded them.

        `frames_of` comes from the scan and is always populated; `obs` only when
        the caller asked for the Face objects. Preferring the scan's record is
        what makes the concurrency gate exact in the standalone identity pass,
        where obs is empty and the fallback was a span comparison.
        """
        seen = frames_of.get(t['id']) if frames_of else None
        if seen:
            return seen
        obs = t.get('obs') or {}
        return set(obs.keys()) if obs else None

    def _prepass_scanned(self, frame_idx):
        """True when the temporal pre-pass looked at this frame, i.e. `swap_faces` read its
        faces from the cache instead of detecting. The same test `swap_faces` applies before
        trusting the cache: temporal mode on, a cache, and the frame inside what was scanned
        (past that the frame was never looked at and is detected normally)."""
        return bool(getattr(self, '_temporal_mode', False)
                    and frame_idx is not None
                    and getattr(self, '_temporal_faces', None) is not None
                    and frame_idx < int(getattr(self, '_temporal_covered', 0) or 0))

    def _precompute_temporal(self, source_video, awebp_frames, frame_start, frame_end, frame_count, seal=True):
        """Temporal detection pre-pass (anti-flicker).

        Runs the tracked scan at step=1 collecting every frame's Face objects,
        then per track:
          - gap-fill: interpolate bbox/kps/landmarks across detection
            misses of up to ROOP_TEMPORAL_GAP frames (default 45), so a face
            that blinks out of detection for a few frames keeps being swapped;
          - smoothing: when "Stabilize face" is on, run kps/lm106/bbox through
            the configured One Euro/EMA filter sequentially over the track
            (subsumes the kps-only 2-pass, and additionally covers the mask
            hull + mouth-restore landmarks, so mask/mouth edges stop shimmering).

        swap_faces then reads self._temporal_faces[frame_idx] instead of
        re-detecting — the swap pass stays fully multi-threaded and per-frame
        detection cost leaves the hot loop entirely. The scan also fills
        self._track_assignments, so identity locking rides along for free."""
        try:
            _gap_default = max(0, int(getattr(roop.globals, 'occlusion_gap_bridge_max', 45)))
        except (TypeError, ValueError, OverflowError):
            _gap_default = 45
        try:
            gap_max = max(0, int(os.environ['ROOP_TEMPORAL_GAP'])) if 'ROOP_TEMPORAL_GAP' in os.environ else _gap_default
        except (TypeError, ValueError, OverflowError):
            gap_max = _gap_default
        # Scan stride. The pre-pass is detection-bound — profiled at ~37ms per
        # detect across a 4-instance pool, which on a long clip is the single
        # biggest block of wall-clock outside the swap itself — and stepping the
        # scan divides that cost directly. It stays at 1 by default because the
        # gap-fill that covers the skipped frames is a LINEAR interpolation:
        # fine while a head moves steadily, visibly behind on a fast turn. Raise
        # it only for footage without quick motion. Stepping past the gap limit
        # would leave the skipped frames with no faces at all, so it is capped.
        try:
            scan_step = max(1, int(os.environ.get('ROOP_TEMPORAL_STEP', '1') or '1'))
        except ValueError:
            scan_step = 1
        if gap_max > 0 and scan_step > min(gap_max, _LINEAR_GAP_MAX):
            print(f'[Temporal] scan step {scan_step} exceeds the straight-line gap limit — '
                  f'clamping to {min(gap_max, _LINEAR_GAP_MAX)}, or the skipped frames would not be filled.')
            scan_step = min(gap_max, _LINEAR_GAP_MAX)
        if scan_step > 1:
            print(f'[Temporal] scanning every {scan_step} frames; the rest are interpolated.')
        self._track_scanned = 0
        # Stage 1's bitstream scene cuts, as frames relative to this scan's first frame (see the hint in
        # `_precompute_tracks`). Only a Stage 1 that ran in THIS job leaves any.
        _s1 = getattr(self, '_active_ranges_stats', None) or {}
        _origin = int(frame_start or 0)
        if _s1.get('scene_cuts_canonical') is not None:
            self._stage1_cut_hints = sorted({int(c) for c in _s1.get('scene_cuts_canonical')
                                             if isinstance(c, (int, np.integer)) and int(c) > 0})
        else:
            self._stage1_cut_hints = sorted({int(c) - _origin for c in (_s1.get('scene_cuts') or ())
                                             if isinstance(c, (int, np.integer)) and int(c) - _origin > 0})
        _kf_set = set()
        from roop.temporal_smart_skip import is_smart_skip_enabled
        if is_smart_skip_enabled() and source_video and os.path.isfile(source_video):    # its only reader
            try:
                from roop.video_io_hw import keyframe_display_indices
                _kf_set = {k - _origin for k in keyframe_display_indices(source_video) if k >= _origin}
            except Exception as _exc:
                _swallowed("procmgr_tracking.py:keyframes", _exc, "keyframe prescan unavailable")
                _kf_set = set()
        self._keyframe_indices = _kf_set
        try:
            tracks = self._precompute_tracks(source_video, frame_start, frame_end, frame_count,
                                             awebp_frames=awebp_frames, step=scan_step, collect_obs=True,
                                             desc='Analyzing faces')
        finally:
            from roop.model_lifecycle import end_stage
            end_stage('stage2')                 # the flow network must not share the card with the swap models
        self._temporal_faces = self._build_temporal_faces(tracks or [], gap_max)
        n_frames = len(self._temporal_faces)
        n_faces = sum(len(v) for v in self._temporal_faces.values())
        n_interp = sum(1 for v in self._temporal_faces.values()
                       for f in v if f.get('_interpolated'))
        # Coasted faces also carry _interpolated (deliberately — see
        # roop/tracker.py), so they are a SUBSET of n_interp and are reported
        # separately rather than added to it.
        n_coasted = sum(1 for v in self._temporal_faces.values()
                        for f in v if f.get('_coasted'))
        n_refused = int(getattr(self, '_interp_refused', 0) or 0)
        n_coast_refused = int(getattr(self, '_coast_refused', 0) or 0)
        _fs = getattr(self, '_flow_stats', None) or {}
        n_flow = int(getattr(self, '_flow_bridged', 0) or 0)
        n_flow_refused = int(getattr(self, '_flow_refused', 0) or 0)
        _smart_skips_tot = sum(1 for v in self._temporal_faces.values() for f in v if f.get('reuse_flow_warp'))
        if _smart_skips_tot > 0:
            print(f"[TemporalSmartSkip] {_smart_skips_tot} near-static face(s) marked REUSE_FLOW_WARP "
                  f"(neural swap+enhance bypassed, forward flow warped).", flush=True)
        # The timeline's cache lane: frames whose EVERY face is marked for reuse. This is the plan the
        # pre-pass made (frame keys are clip-relative, like Stage 1's ranges); whether each marked face
        # is really reused is decided per face at swap time, so the UI labels the lane "planned".
        try:
            from roop import timeline_tracks as _timeline_tracks
            _timeline_tracks.publish_reuse_frames(_timeline_tracks.reuse_frames(self._temporal_faces))
        except Exception as _exc:
            _swallowed("roop/procmgr_tracking.py:timeline_reuse", _exc, "smart-skip frames not shown on the timeline")
        if _FLOW_ALIGN and _fs.get('aligned'):
            print(f'[FlowAlign] {_fs["aligned"]} detected face(s) of {_fs.get("occ_steps", 0)} chain step(s) '
                  f'had their keypoints replaced by optical-flow-carried ones (face partly covered, '
                  f'survival < 0.70); {_fs.get("occ_failed", 0)} chain step(s) refused. '
                  f'ROOP_FLOW_ALIGN=0 disables.', flush=True)
        n_tail = int(getattr(self, '_flow_tail', 0) or 0)
        if n_tail:
            print(f'[Flow] {n_tail} face(s) carried past the last detection of their track by optical flow '
                  f'(at most {max(0, int(getattr(getattr(self, "_temporal_tracker", None), "detect_interval", 1) or 1) - 1)}'
                  f' frame(s), never past a cut).', flush=True)
        if _FLOW_COAST and (_fs.get('steps') or n_flow or n_flow_refused):
            print(f'[Flow] {_fs.get("steps", 0)} dropout frame(s) followed by optical flow '
                  f'({getattr(self, "_flow_backend_name", None) or "cv"} flow; '
                  f'{_fs.get("refused", 0)} chain(s) ended inconsistent); '
                  f'{n_flow} gap-filled face(s) placed by flow'
                  + (f', {n_flow_refused} refused because flow missed the closing detection'
                     if n_flow_refused else '')
                  + '. ROOP_FLOW_COAST=0 disables.', flush=True)
        from roop import landmark_refresh as _landmark_refresh_report
        for _line in _landmark_refresh_report.summary_lines():
            print(_line, flush=True)
        n_refused_cut = int(getattr(self, '_interp_refused_cut', 0) or 0)
        n_cuts = len(getattr(self, '_shot_boundaries', None) or ())
        tracker_state = getattr(self, '_temporal_tracker', None)
        schedule = dict(getattr(tracker_state, 'stats', {}) or {})
        print(f'[Temporal] detector schedule: {schedule.get("full_detections", 0)} full, '
              f'{schedule.get("roi_detections", 0)} ROI, '
              f'{schedule.get("roi_fallback_full", 0)} ROI-fallback-full, '
              f'{schedule.get("coast_frames", 0)} coast '
              f'(ROI cadence {getattr(tracker_state, "roi_interval", 1)}).',
              flush=True)
        _k = int(getattr(tracker_state, 'detect_interval', 1) or 1)
        _frames_sched = int(schedule.get('frames', 0) or 0)
        _calls = int(schedule.get('full_detections', 0) or 0) + int(schedule.get('roi_detections', 0) or 0)
        self._prepass_schedule = dict(interval=_k, frames=_frames_sched, detector_calls=_calls,
                                      coast=int(schedule.get('coast_frames', 0) or 0),
                                      stage1_cut_hints=int(getattr(self, '_stage1_cut_hints_used', 0) or 0))
        if _k > 1 or self._prepass_schedule['stage1_cut_hints']:
            print(f'[Temporal] prepass_detect_interval {_k}: {_calls} detector call(s) over {_frames_sched} frame(s) '
                  f'({(_calls / _frames_sched) if _frames_sched else 0.0:.2f} per frame); '
                  f'{self._prepass_schedule["stage1_cut_hints"]} full detection(s) forced by a Stage 1 cut hint.',
                  flush=True)
        print(f'[Temporal] {len(tracks or [])} track(s); faces on {n_frames} frames '
              f'({n_faces} total, {n_interp} gap-filled, gap limit {gap_max}'
              + (f', {n_refused} refused as unbridgeable' if n_refused else '') + ').')
        # Index of the frames that hold a face matched to a source (see roop/stage2_plan.py:
        # a view over the two structures above, not a second copy of the faces).
        try:
            _plan, _plan_stats = build_stage2_plan(
                self._temporal_faces, getattr(self, '_track_source_map', None) or {})
            _mask = getattr(self, '_active_ranges_mask', None)
            _problems = stage2_check(_plan, _mask, int(getattr(self, '_track_scanned', 0) or 0))
            self.stage2_frame_plan = _plan
            print(stage2_summary(_plan_stats, _problems,
                                 None if _mask is None else int(np.count_nonzero(_mask))),
                  flush=True)
        except Exception as _degrade_error:       # an audit index must not disable the pre-pass
            self.stage2_frame_plan = {}
            _swallowed("roop/procmgr_tracking.py:stage2_plan", _degrade_error,
                       "the [Stage2] index was skipped; the pre-pass result is unaffected")
        # The shot structure the pre-pass found, and what it cost the gap-filler.
        # Printed whenever any cut was detected: a gap-filled face is invented
        # and then swapped unconditionally, so "how many of those did the shot
        # structure stop" is the number that says this guard is doing anything.
        if n_cuts:
            print(f'[Shots] {n_cuts} hard cut(s) detected; tracks, gap-fill, '
                  f'coasting and stitching are confined to their own shot'
                  + (f' ({n_refused_cut} gap-filled face(s) refused for '
                     f'crossing a cut)' if n_refused_cut else '')
                  + '.')
        # Coupled kps+lm106 smoothing, per track. Printed unconditionally when
        # the feature is on, because "the alignment and the paste hull now move
        # together" is invisible in the output until it is wrong, and a filter
        # that silently declined would look identical to one that worked.
        for _line in (getattr(self, '_landmark_smooth_lines', None) or []):
            print('[Temporal] ' + _line, flush=True)
        # Printed unconditionally when coasting produced anything, because a
        # prediction carrying a swap is the one thing here a reviewer must be
        # able to see happened. Silence means it did not fire.
        if n_coasted or n_coast_refused:
            print(f'[Coast] {n_coasted} face(s) carried on Kalman prediction past '
                  f'the {gap_max}-frame gap limit'
                  + (f'; {n_coast_refused} refused by safety guards' if n_coast_refused else '')
                  + f' (limit {_COAST_FRAMES} frames, ROOP_COAST_FRAMES=0 to disable).')

        # ── Coverage guard ───────────────────────────────────────────────────
        # The swap pass trusts this cache INSTEAD of detecting, so a scan that
        # covered less than the clip would silently render every uncovered frame
        # un-swapped (empty face list -> early return), with nothing in the log.
        # The try/except around this method only catches exceptions; a short scan
        # raises nothing. So: remember how far the scan actually reached and let
        # swap_faces detect normally past that point. A deliberate Stop also ends
        # the scan early, but then the swap pass never runs those frames either —
        # so don't cry wolf about it.
        self._temporal_covered = int(getattr(self, '_track_scanned', 0) or 0)
        if frame_count and self._temporal_covered < frame_count and roop.globals.processing:
            print(f'[Temporal] WARNING: the scan reached frame {self._temporal_covered} '
                  f'of {frame_count} (the decoder stopped early). Frames past that point '
                  f'fall back to per-frame detection so they still get swapped — but they '
                  f'lose the anti-flicker smoothing.')
        if n_faces == 0:
            # Nothing to consume: a cache of "no faces anywhere" would suppress the
            # whole swap. Per-frame detection also has the ROI/rescue paths this
            # scan doesn't, so it's strictly the better fallback.
            print('[Temporal] pre-pass found no faces at all — falling back to '
                  'per-frame detection for this clip.')
            self._temporal_mode = False
            self._temporal_faces = None
            self.stage2_frame_plan = {}
        if seal:
            self._seal_trajectory(frame_start, frame_count)

    def _seal_trajectory(self, frame_start, frame_count=None, restored=False):
        """The smoothed trajectory of this job's faces: build it (or map the project's checkpointed one when
        Stage 2 was restored and it matches exactly), make it the active cache the HUD reads
        (`GET /api/trajectory/pose`) and keep it on the manager for the checkpoint writer. Never raises: it
        is a view of the pre-pass, and a failure here must not cost the render (the reason is printed)."""
        import time as _time
        from roop import trajectory_cache as _tc
        self._trajectory = None
        try:
            faces = getattr(self, '_temporal_faces', None)
            if not faces:
                _tc.clear_active()
                return None
            t0 = _time.perf_counter()
            origin = int(frame_start or 0)
            stage_cache = getattr(roop.globals, '_stage_cache', None)
            cache, source = None, 'built'
            if restored and stage_cache is not None:
                cache = stage_cache.restore_trajectory(faces, frame_start=origin)
                source = 'mapped from the project checkpoint' if cache is not None else 'built'
            if cache is None:
                cache = _tc.TrajectoryCache.build(
                    faces, frame_start=origin, sar=float(getattr(roop.globals, 'video_sar', 1.0) or 1.0),
                    fps=getattr(self, '_video_fps', None), total_frames=frame_count)
            cache.note(faces, origin, getattr(self, '_trajectory_source', None))
            # Stage 5: Stage 1's active ranges ride in the same versioned record, in the rows' frame base
            # (ABSOLUTE decoder frames), so the trajectory file states which frames all three stages
            # worked on. None = Stage 1 did not run (the whole window was active).
            _ranges = getattr(self, '_active_ranges', None)
            cache.meta['active_ranges'] = (None if _ranges is None else
                                           [[origin + int(a), origin + int(b)] for a, b in _ranges])
            if source == 'built':
                cache.meta['tracking'] = getattr(self, '_tracking_report', None)
            self._trajectory = cache
            _tc.set_active(cache, getattr(stage_cache, 'project_id', None))
            if cache is not None:
                assert 0 in cache, f'Canonical frame 0 must be in trajectory cache {cache.frame_range}'
                if frame_count is not None and frame_count > 0:
                    assert (frame_count - 1) in cache, (
                        f'Canonical frame {frame_count - 1} must be in trajectory cache {cache.frame_range}'
                    )
            meta = cache.meta
            print(f'[Trajectory] {len(cache)} face(s) on {meta.get("frames", 0)} frame(s), '
                  f'{meta.get("tracks", 0)} track(s): smoothed alignment M / M_inv and head pose yaw/pitch/roll '
                  f'{source} in {(_time.perf_counter() - t0) * 1000.0:.0f} ms ({cache.nbytes / 1048576.0:.1f} MB).',
                  flush=True)
            return cache
        except Exception as _degrade_error:
            self._trajectory = None
            _tc.clear_active()
            _swallowed("roop/procmgr_tracking.py:trajectory", _degrade_error,
                       "the trajectory cache was skipped; the pre-pass result is unaffected")
            return None

    @staticmethod
    def _bridgeable(a, b, span):
        """Could a face plausibly have travelled from observation *a* to *b* over
        *span* frames? Gap-fill invents a face for every frame in between, and an
        invented face passes every identity check by construction (its embedding
        IS the track mean), so an implausible bridge paints the swap onto the
        background — see _INTERP_MAX_TRAVEL. Position/size only; identity was
        already checked when the two observations joined the track."""
        try:
            raw_a = a.get('bbox') if isinstance(a, dict) else a.bbox
            raw_b = b.get('bbox') if isinstance(b, dict) else b.bbox
            ba = np.asarray(raw_a, np.float64)
            bb = np.asarray(raw_b, np.float64)
            if (ba.shape != (4,) or bb.shape != (4,)
                    or not np.isfinite(ba).all() or not np.isfinite(bb).all()
                    or ba[2] <= ba[0] or ba[3] <= ba[1]
                    or bb[2] <= bb[0] or bb[3] <= bb[1]):
                return False
            span = float(span)
            if not np.isfinite(span) or span <= 0:
                return False
        except Exception as _degrade_error:
            _swallowed("roop/procmgr_tracking.py:_bridgeable", _degrade_error,
                       "gap interpolation refused")
            return False
        if _INTERP_MAX_TRAVEL <= 0:
            return True
        wa = float(ba[2] - ba[0])
        wb = float(bb[2] - bb[0])
        if not np.isfinite(wa) or not np.isfinite(wb):
            return False
        if _INTERP_MAX_SCALE > 0 and max(wa, wb) / min(wa, wb) > _INTERP_MAX_SCALE:
            return False
        centre_a = ba[:2] + (ba[2:] - ba[:2]) * 0.5
        centre_b = bb[:2] + (bb[2:] - bb[:2]) * 0.5
        travel = float(np.hypot(*(centre_a - centre_b)))
        budget = _INTERP_MAX_TRAVEL * span * (wa + wb) * 0.5
        return bool(np.isfinite(travel) and np.isfinite(budget) and travel <= budget)

    @staticmethod
    def _interp_collides(face, tid, frame_idx, other_real):
        """True if an interpolated face's bbox lands on top of another track's
        REAL (actually detected) face at the same frame.

        _bridgeable only judges the straight line between two anchors against
        a travel budget — it has no idea what else is on screen. A close or
        kissing pair's real face can curve toward contact and back rather than
        travel in a line, so a bridge that passes _bridgeable can still place
        the invented face on the neighbour's actual position for one frame.
        That invented face is swapped unconditionally (see _interp_face), so
        this is the only guard against it. If _INTERP_COLLIDE_FRAC disables
        this, the pre-fix behaviour is unchanged."""
        if _INTERP_COLLIDE_FRAC <= 0:
            return False
        others = other_real.get(frame_idx)
        if not others:
            return False
        try:
            fb = np.asarray(face.get('bbox') if isinstance(face, dict) else getattr(face, 'bbox', face), np.float64)
        except Exception as _degrade_error:
            _swallowed("roop/procmgr_tracking.py:_interp_collides", _degrade_error,
                       "collision status unknown; face refused")
            return True
        if (fb.shape != (4,) or not np.isfinite(fb).all()
                or fb[2] <= fb[0] or fb[3] <= fb[1]):
            return True
        area = max(1.0, (fb[2] - fb[0]) * (fb[3] - fb[1]))
        if not np.isfinite(area):
            return True
        for otid, oface in others:
            if otid == tid:
                continue
            try:
                ob = np.asarray(oface.get('bbox') if isinstance(oface, dict) else getattr(oface, 'bbox', oface), np.float64)
            except Exception as _degrade_error:
                _swallowed("roop/procmgr_tracking.py:_interp_collides", _degrade_error,
                           "collision status unknown; face refused")
                return True
            if (ob.shape != (4,) or not np.isfinite(ob).all()
                    or ob[2] <= ob[0] or ob[3] <= ob[1]):
                return True
            iw = max(0.0, min(fb[2], ob[2]) - max(fb[0], ob[0]))
            ih = max(0.0, min(fb[3], ob[3]) - max(fb[1], ob[1]))
            overlap_area = iw * ih
            if not np.isfinite(overlap_area):
                return True
            if overlap_area / area >= _INTERP_COLLIDE_FRAC:
                return True
        return False

    @staticmethod
    def _interp_face(a, b, w, emb_mean):
        """Confidence-aware Cubic Hermite blend of two Face observations at fraction w in (0,1)."""
        try:
            from roop.temporal_state_machine import ConfidenceAwareInterpolator
            cand = ConfidenceAwareInterpolator.interpolate_face(a, b, w, emb_mean)
            f = type(a)(cand)
            if f.get('bbox') is not None:
                bb = np.asarray(f['bbox'], np.float32).reshape(-1)
                if bb.size >= 4 and np.isfinite(bb[:4]).all():
                    x0, x1 = float(min(bb[0], bb[2])), float(max(bb[0], bb[2]))
                    y0, y1 = float(min(bb[1], bb[3])), float(max(bb[1], bb[3]))
                    if x1 - x0 < 2.0:
                        cx = 0.5 * (x0 + x1); x0, x1 = cx - 1.0, cx + 1.0
                    if y1 - y0 < 2.0:
                        cy = 0.5 * (y0 + y1); y0, y1 = cy - 1.0, cy + 1.0
                    f['bbox'] = np.array([x0, y0, x1, y1], np.float32)
            f['embedding'] = emb_mean
            f['_interpolated'] = True
            return f
        except Exception as _e_herm:
            from roop.degrade import swallowed as _swallowed
            _swallowed("roop/procmgr_tracking.py:_interp_face", _e_herm, "fallback lerp")
            f = type(a)(a)

            def _lerp(x, y):
                return (1.0 - w) * np.asarray(x, np.float64) + w * np.asarray(y, np.float64)

            f['bbox'] = _lerp(a.bbox, b.bbox).astype(np.float32)
            if getattr(a, 'kps', None) is not None and getattr(b, 'kps', None) is not None:
                f['kps'] = _lerp(a.kps, b.kps).astype(np.float32)
            for key in ('landmark_2d_106', 'landmark_3d_68'):
                va, vb = getattr(a, key, None), getattr(b, key, None)
                if va is not None and vb is not None and np.shape(va) == np.shape(vb):
                    f[key] = _lerp(va, vb).astype(np.float32)
            # Identity for embedding matching: the track's mean. Set the RAW
            # embedding — normed_embedding is a read-only property derived from it.
            f['embedding'] = emb_mean
            f['det_score'] = np.float32(min(float(getattr(a, 'det_score', 0.6) or 0.6),
                                            float(getattr(b, 'det_score', 0.6) or 0.6)))
            f['_interpolated'] = True
            return f

    def _flow_bridge_geometry(self, t, a, b, prev, i):
        """Flow-measured geometry for the dropped frames ``prev+1 .. i-1``.

        Returns ``{frame: (landmark_2d_106, kps, bbox)}`` or ``None`` (the
        caller keeps the Hermite blend). Flow is believed ONLY if every dropped
        frame has a self-consistent LK step and the chain, flowed onto the
        closing frame, lands within `flow_coast.BRIDGE_TOLERANCE_IOD` of the
        closing detection: that detection is the one piece of evidence flow
        cannot fake, and it is what stops a path that followed an occluder.
        """
        flow = t.get('flow')
        if not flow or not _FLOW_COAST:
            return None
        end = flow.get(i)
        frames = list(range(prev + 1, i))
        steps = [flow.get(g) for g in frames]
        if end is None or not end.consistent or any(
                r is None or not r.consistent for r in steps):
            return None
        lm_b = getattr(b, 'landmark_2d_106', None)
        kp_b = getattr(b, 'kps', None)
        if (lm_b is None or kp_b is None or end.landmarks is None
                or end.kps is None or any(r.landmarks is None or r.kps is None for r in steps)):
            return None
        lm_b = np.asarray(lm_b, np.float32)[:, :2]
        kp_b = np.asarray(kp_b, np.float32)[:, :2]
        if lm_b.shape != end.landmarks.shape:
            return None
        iod = float(np.linalg.norm(kp_b[0] - kp_b[1]))
        lms = bridge_gap([r.landmarks for r in steps], end.landmarks, lm_b, iod)
        if lms is None:
            self._flow_refused = getattr(self, '_flow_refused', 0) + len(frames)
            return None
        # A step the landmark net re-measured (roop/landmark_refresh.py) is an independent measurement of that frame:
        # it carries no accumulated drift, so the linear correction toward the closing detection that `bridge_gap`
        # spread over the path would over-correct it. The tolerance check above (flow arrived at the closing
        # detection) has already vouched for the chain; the frame itself keeps what the net measured.
        lms = [r.landmarks if getattr(r, 'refreshed', False) else lm for r, lm in zip(steps, lms)]
        kps = spread_residual([r.kps for r in steps], end.kps, kp_b)
        bb_b = np.asarray(b.bbox, np.float32).reshape(2, 2)
        bbs = spread_residual([r.bbox.reshape(2, 2) for r in steps],
                              end.bbox.reshape(2, 2), bb_b)
        lm_a = getattr(a, 'landmark_2d_106', None)
        kp_a = getattr(a, 'kps', None)
        if len(frames) >= 10 and lm_a is not None and kp_a is not None:
            lm_a = np.asarray(lm_a, np.float32)[:, :2]
            kp_a = np.asarray(kp_a, np.float32)[:, :2]
            backward = {}
            cur_lm, cur_kp = lm_b.copy(), kp_b.copy()
            cur_box = bb_b.copy()
            for g in reversed(frames):
                result = flow.get(g + 1)
                matrix = None if result is None else getattr(result, 'transform', None)
                try:
                    matrix = np.asarray(matrix, np.float64).reshape(2, 3)
                    inverse = np.linalg.inv(matrix[:, :2])
                    if not np.isfinite(inverse).all():
                        return None
                    def undo(points):
                        return ((np.asarray(points, np.float64) - matrix[:, 2]) @ inverse.T).astype(np.float32)
                    cur_lm, cur_kp = undo(cur_lm), undo(cur_kp)
                    corners = np.array([[cur_box[0, 0], cur_box[0, 1]],
                                        [cur_box[1, 0], cur_box[0, 1]],
                                        [cur_box[1, 0], cur_box[1, 1]],
                                        [cur_box[0, 0], cur_box[1, 1]]], np.float32)
                    corners = undo(corners)
                    cur_box = np.array([[corners[:, 0].min(), corners[:, 1].min()],
                                        [corners[:, 0].max(), corners[:, 1].max()]], np.float32)
                except (TypeError, ValueError, np.linalg.LinAlgError, FloatingPointError):
                    return None
                backward[g] = (cur_lm.copy(), cur_kp.copy(), cur_box.copy())

            for j, g in enumerate(frames):
                if g not in backward:
                    continue
                # The forward chain starts at t_a - 1 and the inverse chain at
                # t_b + 1; the time weight moves smoothly from the former to the latter.
                lam = (g - prev + 1.0) / (i - prev + 2.0)
                back_lm, back_kp, back_box = backward[g]
                lms[j] = ((1.0 - lam) * np.asarray(lms[j], np.float32)
                          + lam * back_lm).astype(np.float32)
                kps[j] = ((1.0 - lam) * np.asarray(kps[j], np.float32)
                          + lam * back_kp).astype(np.float32)
                bbs[j] = ((1.0 - lam) * np.asarray(bbs[j], np.float32)
                          + lam * back_box).astype(np.float32)
                bx0, bx1 = float(min(bbs[j][0, 0], bbs[j][1, 0])), float(max(bbs[j][0, 0], bbs[j][1, 0]))
                by0, by1 = float(min(bbs[j][0, 1], bbs[j][1, 1])), float(max(bbs[j][0, 1], bbs[j][1, 1]))
                if bx1 - bx0 < 2.0:
                    cx = 0.5 * (bx0 + bx1); bx0, bx1 = cx - 1.0, cx + 1.0
                if by1 - by0 < 2.0:
                    cy = 0.5 * (by0 + by1); by0, by1 = cy - 1.0, cy + 1.0
                bbs[j] = np.array([[bx0, by0], [bx1, by1]], np.float32)

            try:
                from roop.temporal_smoother import BidirectionalRTSSmoother
                box_corners = lambda box: np.array([[box[0, 0], box[0, 1]],
                                                    [box[1, 0], box[0, 1]],
                                                    [box[1, 0], box[1, 1]],
                                                    [box[0, 0], box[1, 1]]], np.float32)
                full_kps = np.concatenate((kp_a[None], np.stack(kps), kp_b[None]))
                full_dense = np.stack([np.concatenate((landmarks, box_corners(box)))
                                       for landmarks, box in zip([lm_a] + lms + [lm_b],
                                                                 [np.asarray(a.bbox, np.float32).reshape(2, 2)]
                                                                 + bbs + [bb_b])])
                quality = np.ones(len(full_kps), dtype=np.float64)
                quality[1:-1] = 0.25
                smoothed = BidirectionalRTSSmoother().smooth(
                    np.arange(prev, i + 1), full_kps, quality=quality,
                    dense=full_dense)
                if (np.isfinite(smoothed.kps).all() and np.isfinite(smoothed.dense).all()):
                    for j, g in enumerate(frames):
                        lms[j] = smoothed.dense[j + 1, :len(lm_a)].astype(np.float32)
                        corners = smoothed.dense[j + 1, len(lm_a):]
                        bbs[j] = np.array([[corners[:, 0].min(), corners[:, 1].min()],
                                           [corners[:, 0].max(), corners[:, 1].max()]], np.float32)
                        kps[j] = smoothed.kps[j + 1].astype(np.float32)
            except Exception as _degrade_error:
                _swallowed("roop/procmgr_tracking.py:flow_rts", _degrade_error,
                           "kept bidirectional flow geometry")
        return {g: (lms[j], kps[j], bbs[j].reshape(4))
                for j, g in enumerate(frames)}

    def _coast_track_gaps(self, merged, idxs, tid, other_real, cuts=None):
        """Fill frames interpolation left empty with guarded Kalman predictions.

        Returns ``(filled, refused)``. `merged` is mutated in place.

        WHY TWO PASSES.  A hole between two observations is approached from both
        ends, and the two predictions are not equally good: a coast is only as
        trustworthy as it is YOUNG, because a constant-velocity extrapolation
        diverges with the square of the time since its last measurement. So the
        timeline is run forward and then backward, and each empty frame takes
        whichever pass reaches it with the smaller `_coast_age`. On a 20-frame
        occlusion that covers both ends and correctly leaves the middle empty
        rather than pushing one prediction the whole way across.

        The backward pass is the same tracker over a reversed frame index — a
        Kalman with a symmetric constant-velocity model has no preferred time
        direction, so nothing has to be re-derived for it.

        WHY THIS IS BOUNDED THE WAY IT IS.  A coasted face carries the track's
        mean embedding by construction and therefore passes every downstream
        identity gate automatically (see `phantom-gapfill-swap`). The only thing
        standing between a prediction and a swap painted on the background is
        this guard set: MAX_COAST_FRAMES, the established-track requirement, the
        on-screen test, `_interp_collides` against every other track's REAL
        detections, and the SHOT BOUNDARY test below.
        `ROOP_COAST_FRAMES=0` disables it entirely and restores the pre-change
        output exactly.

        `cuts` is the set of frame indices at which the picture cuts. A
        constant-velocity prediction is a statement about where a face went
        while nobody was looking, and that statement is void the moment the
        shot changes: the new shot is not a continuation of the old one's
        motion. Coasting past a cut is the longest-range way this pipeline can
        invent a face in the wrong place — up to MAX_COAST_FRAMES of them —
        so a hole is only ever coasted within the shot it belongs to.
        """
        from bisect import bisect_right
        from roop.tracker import FaceTracker

        try:
            max_coast = int(os.environ.get('ROOP_COAST_FRAMES', '') or
                            _COAST_FRAMES)
        except ValueError:
            max_coast = _COAST_FRAMES
        if max_coast <= 0 or len(idxs) < 2:
            return 0, 0

        shape = getattr(self, '_temporal_frame_shape', None)
        lo, hi = int(idxs[0]), int(idxs[-1])
        holes = [i for i in range(lo + 1, hi) if i not in merged]
        if not holes:
            return 0, 0
        hole_set = set(holes)
        cuts = cuts or set()

        def _cut_between(a, b):
            """A cut strictly inside (min, max] of the two frame indices."""
            if not cuts:
                return False
            lo_, hi_ = (a, b) if a <= b else (b, a)
            return any(lo_ < c <= hi_ for c in cuts)

        def _gap_spans_cut(frame_idx):
            """Return whether this hole's REAL observation interval has a cut.

            The coaster's private `_coast_age` is directional and can be smaller
            than the distance to the nearest real observation after a tracker
            update. Using it as the only boundary test therefore lets a
            prediction leak through a cut when the hole is approached from the
            far side. The sorted real anchors define the actual gap
            unambiguously.
            """
            pos = bisect_right(idxs, frame_idx) - 1
            left = idxs[pos] if pos >= 0 else lo
            right = idxs[pos + 1] if pos + 1 < len(idxs) else hi
            return _cut_between(left, right)

        # Build merged windows around actual holes so long observation stretches
        # between gaps do not run full-timeline Kalman updates forward & backward.
        # `pad` gives the constant-velocity filter full warm-up convergence on both sides.
        pad = max(45, _COAST_MIN_HITS + max_coast)
        windows = []
        for h in holes:
            w_lo = max(lo, h - pad)
            w_hi = min(hi, h + pad)
            if windows and w_lo <= windows[-1][1] + 1:
                windows[-1] = (windows[-1][0], max(windows[-1][1], w_hi))
            else:
                windows.append((w_lo, w_hi))

        def _run(reverse=False):
            """One directional pass across merged hole windows; returns {frame_index: coasted Face}."""
            found = {}
            win_iter = reversed(windows) if reverse else windows
            for w_lo, w_hi in win_iter:
                tracker = FaceTracker(max_age=max(max_coast, _COAST_LOST_FRAMES),
                                      max_coast=max_coast,
                                      min_hits_to_coast=_COAST_MIN_HITS)
                order = range(w_hi, w_lo - 1, -1) if reverse else range(w_lo, w_hi + 1)
                for step, i in enumerate(order):
                    real = merged.get(i)
                    if real is None and not tracker.tracks:
                        # With no live tracks, update([]) only sets _last_frame_index, which
                        # the next real observation overwrites anyway.
                        continue
                    # `update` is given the real observation when there is one and an
                    # empty list when there is not, which is precisely the condition
                    # `coast` keys off. Frames the interpolator already filled count
                    # as observations: they are the best geometry available there,
                    # and treating them as misses would coast over a filled frame.
                    tracker.update([real] if real is not None else [], step)
                    if i not in hole_set:
                        continue
                    produced = tracker.coast(step, frame_shape=shape, occupied=[])
                    if produced:
                        # `coast` walks tracks in id order, so the first is the
                        # oldest -- the established one. A second track here means
                        # association broke mid-gap, and its prediction is the one
                        # with no history behind it.
                        found[i] = produced[0]
            return found

        forward = _run(reverse=False)
        backward = _run(reverse=True)

        filled = refused = 0
        for i in holes:
            a, b = forward.get(i), backward.get(i)
            if a is None and b is None:
                continue
            # A whole gap is refused when its REAL anchors straddle a cut. Do
            # this once for both directional predictions. Judging each result
            # only by its private coast age is unsafe because that age can hide
            # the farther anchor after a tracker update.
            if _gap_spans_cut(i):
                refused += 1
                continue
            if a is None and b is None:
                continue
            if a is None:
                best = b
            elif b is None:
                best = a
            else:
                best = a if int(a.get('_coast_age', 1)) <= int(b.get('_coast_age', 1)) else b
            if self._interp_collides(best, tid, i, other_real):
                refused += 1
                continue
            # Both predictions must be one frame old and point to almost the
            # same location before a coast can use the real detector scores.
            if (a is not None and b is not None
                    and a.get('_coast_age') == b.get('_coast_age') == 1
                    and self._bbox_iou(a.bbox, b.bbox) >= 0.80):
                _record_gap_anchor_score(best, merged.get(i - 1), merged.get(i + 1))
            merged[i] = best
            filled += 1
        return filled, refused

    def _gap_fraction(self, lo, frame, hi):
        """How far `frame` is from `lo` to `hi`: in time when the clip's frame times are known, else in frames."""
        times = getattr(self, '_frame_times', None)
        if times is not None and hi < len(times) and times[lo] < times[hi]:
            return (times[frame] - times[lo]) / (times[hi] - times[lo])
        return (frame - lo) / float(hi - lo)

    def _build_temporal_faces(self, tracks, gap_max):
        """Build {frame_idx: [Face, ...]} from tracked observations: gap-fill
        detection misses <= gap_max frames, then (when stabilize_face is on)
        smooth kps/lm106/bbox per track with the configured filter. Faces per
        frame are sorted by x so ordering matches get_all_faces."""
        from roop.one_euro import OneEuroFilter
        from roop import temporal_stabilizer
        stab_on = bool(getattr(self.options, 'stabilize_face', False))
        method = getattr(self.options, 'stabilize_method', 'one_euro')
        mc = float(getattr(self.options, 'stabilize_min_cutoff', 0.05))
        bt = float(getattr(self.options, 'stabilize_beta', 0.02))
        tracking = tracking_config.current()
        # the two-way smoother needs the measurements that the filter below puts aside, also when none is named
        stage2 = (stab_on and method == 'one_euro' and temporal_stabilizer.enabled() and not tracking.two_way
                  and not os.environ.get('ROOP_PREPASS_FILTER'))
        swapper = next((p for p in getattr(self, 'processors', ()) if p.type == 'swap'), None)
        crop_size = max(getattr(self.options, 'subsample_size', 128),
                        getattr(swapper, 'model_output_size', 128))
        out = {}
        self._landmark_smooth_lines = []
        self._interp_refused = 0
        self._coast_refused = 0
        self._flow_bridged = 0
        self._flow_refused = 0
        self._flow_tail = 0
        _tracker_state = getattr(self, '_temporal_tracker', None)
        tail_max = max(0, int(getattr(_tracker_state, 'detect_interval', 1) or 1) - 1)
        self._interp_refused_cut = 0
        total_coasted = 0
        temporal_identity = getattr(self, '_temporal_identity', None)
        identity_enabled = bool(
            temporal_identity is not None and temporal_identity.enabled)
        temporal_occlusion = getattr(self, '_temporal_occlusion', None)
        occlusion_enabled = bool(
            temporal_occlusion is not None and temporal_occlusion.enabled)
        temporal_expression = getattr(self, '_temporal_expression', None)
        expression_enabled = bool(
            temporal_expression is not None and temporal_expression.enabled)
        temporal_enabled = (identity_enabled or occlusion_enabled
                            or expression_enabled)
        # A straight line between two detections is only trusted over a short hole; a longer one
        # (up to gap_max) needs optical flow that followed it and arrived.
        linear_max = min(gap_max, _LINEAR_GAP_MAX)
        flow_reach = _configured_flow_gap()
        input_face_datas = getattr(self, 'input_face_datas', None) or []
        cuts = getattr(self, '_shot_boundaries', None) or set()

        def _spans_cut(lo, hi):
            """True if a hard cut falls in the open interval (lo, hi].

            A gap that contains a shot change must not be filled. Interpolation
            invents a face on the straight line between two observations and
            stamps it with the TRACK MEAN embedding, so it passes every
            downstream identity gate by construction (see _interp_face) and is
            swapped unconditionally. Across a cut the frames in between belong
            to a different shot, where that person is very often not present at
            all — so the invented face is painted onto whatever the new shot
            contains. That is the "swapped face appears somewhere random"
            report, and no geometric test can catch it: _bridgeable only asks
            whether the straight line is plausible, and across a cut it usually
            is.
            """
            if not cuts:
                return False
            return any(lo < c <= hi for c in cuts)

        # Every track's REAL (actually detected, non-interpolated) observation,
        # indexed by frame — used below so gap-fill never invents a face on top
        # of someone who was genuinely seen there that frame. See
        # _interp_collides for why _bridgeable's travel check alone misses this.
        other_real = {}
        for t in tracks:
            for f_idx, face in (t.get('obs') or {}).items():
                bbox = getattr(face, 'bbox', None)
                if bbox is None and isinstance(face, dict):
                    bbox = face.get('bbox')
                if bbox is not None:
                    other_real.setdefault(f_idx, []).append((t['id'], bbox))
        for t in tracks:
            obs = t.pop('obs', None) or {}
            if not obs:
                continue
            emb_mean = np.asarray(t['emb_mean'], dtype=np.float32)
            idxs = sorted(obs)
            merged = dict(obs)
            prev = None
            for i in idxs:
                # A hole longer than `gap_max` is normally left to the Kalman coast,
                # which on a fast-moving head wanders 20-100% of the inter-ocular
                # distance off by the middle of it. If optical flow followed the
                # whole hole AND arrives at the closing detection, that is a
                # measured path with a verified end, so it may fill a hole up to
                # the flow chain's reach. `flow_only` holes are filled ONLY when
                # the flow bridge holds; otherwise they stay with the coast.
                flow_only = bool(prev is not None and _FLOW_COAST and t.get('flow')
                                 and linear_max < (i - prev) <= flow_reach + 1)
                if prev is not None and (1 < (i - prev) <= linear_max or flow_only):
                    a, b = obs[prev], obs[i]
                    span = float(i - prev)
                    # A gap containing a shot change is never bridged, however
                    # plausible the geometry looks.
                    if _spans_cut(prev, i):
                        self._interp_refused += (i - prev - 1)
                        self._interp_refused_cut += (i - prev - 1)
                        prev = i
                        continue

                    # Only bridge a gap the face could actually have crossed. A
                    # Re-ID reconnection carries no spatial constraint, so the two
                    # anchors can be on opposite sides of the frame — filling that
                    # in paints a swap across the background (see _bridgeable).
                    if not self._bridgeable(a, b, span):
                        self._interp_refused += (i - prev - 1)
                        prev = i
                        continue
                    # Also refuse to interpolate across an endpoint embedding
                    # jump (e.g. a hand occluding the recognition crop), leaving
                    # the gap to the guarded two-pass Kalman coast.
                    try:
                        from roop.temporal_state_machine import ConfidenceAwareInterpolator
                        _is_disc, _ = ConfidenceAwareInterpolator.check_discontinuity(
                            a, b, span_frames=int(i - prev), cuts=cuts,
                            frame_lo=prev, frame_hi=i)
                    except Exception as _degrade_error:
                        _swallowed("roop/procmgr_tracking.py:interp_disc", _degrade_error,
                                   "gap interpolation refused")
                        _is_disc = True
                    if _is_disc:
                        self._interp_refused += (i - prev - 1)
                        prev = i
                        continue
                    bridged = self._flow_bridge_geometry(t, a, b, prev, i)
                    if flow_only and bridged is None:
                        prev = i                    # not verified: the coast keeps it
                        continue
                    for g in range(prev + 1, i):
                        cand = self._interp_face(a, b, self._gap_fraction(prev, g, i), emb_mean)
                        if bridged is not None and g in bridged:
                            # Flow supplies the SHAPE of the path through the
                            # dropout; the closing detection pins its end.
                            cand['landmark_2d_106'] = bridged[g][0].astype(np.float32)
                            cand['kps'] = bridged[g][1].astype(np.float32)
                            cand['bbox'] = bridged[g][2].astype(np.float32)
                            cand['_flow_bridged'] = True
                        if self._interp_collides(cand, t['id'], g, other_real):
                            self._interp_refused += 1
                            continue
                        if i - prev == 2:
                            _record_gap_anchor_score(cand, a, b)
                        merged[g] = cand
                        if cand.get('_flow_bridged'):
                            self._flow_bridged = getattr(self, '_flow_bridged', 0) + 1
                prev = i

            # ── Tail: optical flow past the last detection (detect interval K > 1 only) ──
            if tail_max and _FLOW_COAST and t.get('flow') and idxs:
                from roop.flow_coast import face_from_flow
                last, base = idxs[-1], obs[idxs[-1]]
                for g in range(last + 1, last + 1 + tail_max):
                    r = t['flow'].get(g)
                    if r is None or not r.consistent or g in merged or _spans_cut(last, g):
                        break                  # the chain ended, or the shot did: nothing vouches for what follows
                    cand = face_from_flow(base, r, coast_age=g - last)
                    if cand is None or self._interp_collides(cand, t['id'], g, other_real):
                        break
                    lm68 = getattr(cand, 'landmark_3d_68', None)
                    if lm68 is not None and r.kps is not None and getattr(base, 'kps', None) is not None:
                        # the 68 3-D landmarks ride the keypoint centroid's displacement
                        shift = np.asarray(r.kps, np.float32).mean(0) - np.asarray(base.kps, np.float32).mean(0)
                        moved = np.array(lm68, np.float32, copy=True)
                        moved[:, :2] += shift
                        cand['landmark_3d_68'] = moved
                    cand['_flow_tail'] = True
                    merged[g] = cand
                    self._flow_tail += 1

            # ── Kalman coasting over what interpolation could not reach ──────
            # Interpolation is strictly BETTER than prediction here — it has the
            # closing anchor, so it knows where the face actually went — which is
            # why it runs first and this only ever sees frames it left empty:
            # gaps longer than gap_max, and gaps _bridgeable / _interp_collides
            # refused. Those are exactly the long occlusions the swap blinks off
            # through today. See roop/tracker.py for the guards.
            n_coasted, n_coast_refused = self._coast_track_gaps(
                merged, idxs, t['id'], other_real, cuts=cuts)
            total_coasted += n_coasted
            self._coast_refused += n_coast_refused

            if os.environ.get('ROOP_DEBUG_GAPS') == '1':
                # One-off diagnostic (2026-08-16, interacting-faces investigation):
                # gaps BEYOND gap_max are never even attempted (no _bridgeable call,
                # no _interp_refused count) — this is the only way to see them.
                too_big = [idxs[k + 1] - idxs[k] - 1 for k in range(len(idxs) - 1)
                           if idxs[k + 1] - idxs[k] - 1 > linear_max]
                span = idxs[-1] - idxs[0] + 1 if idxs else 0
                bar_write(f"[GapDebug] track {t['id']}: {len(idxs)} obs / {span} frame span "
                          f"({100.0*len(idxs)/span:.1f}% observed), "
                          f"{len(too_big)} gap(s) over the {linear_max}-frame straight-line limit "
                          f"(missed frames: {sum(too_big)}, worst: {sorted(too_big, reverse=True)[:5]})")

            if stage2:
                self._prepass_filter = 'one_euro'
                with _prof('stage2_geometry'):
                    temporal_stabilizer.smooth_track(
                        merged, cuts, getattr(self, '_video_fps', None) or 24.0,
                        template=getattr(swapper, 'model_template', 'arcface'), size=crop_size,
                        sar=float(getattr(roop.globals, 'video_sar', 1.0) or 1.0),
                        landmarks=getattr(self.options, 'stabilize_landmarks', True),
                        min_cutoff=mc, beta=bt, times=getattr(self, '_frame_times', None))
            elif stab_on:
                _seg_id = getattr(getattr(roop.globals, '_segment_spec', None), 'index', 0) or 0
                _filters = {}
                _state = {}
                if method == 'ema':
                    def _smooth(key, val, _t):
                        full_key = (_seg_id, t['id'], key)
                        prev_v = _state.get(full_key)
                        cur = val if prev_v is None else 0.3 * val + 0.7 * prev_v
                        _state[full_key] = cur
                        return cur
                else:
                    def _smooth(key, val, _t):
                        full_key = (_seg_id, t['id'], key)
                        flt = _filters.get(full_key)
                        if flt is None:
                            flt = _filters[full_key] = OneEuroFilter(min_cutoff=mc, beta=bt)
                        return flt(val, _t)
                coupled = None
                zero_phase = None
                kalman = None
                if method == 'kalman':
                    from roop.one_euro import KalmanKpsStabilizer
                    kalman = KalmanKpsStabilizer()
                elif bool(getattr(self.options, 'stabilize_landmarks', True)):
                    from roop.temporal_smoother import (AdaptiveLandmarkSmoother, ZeroPhaseTrackSmoother,
                                                        zero_phase_default)
                    from roop import prepass_policy
                    _kind = prepass_policy.filter_kind()
                    if _kind == 'adaptive' and zero_phase_default():
                        _kind = 'zero_phase'
                    self._prepass_filter = _kind
                    if _kind == 'one_euro':
                        from roop.one_euro_vec import OneEuroTrackSmoother
                        zero_phase = OneEuroTrackSmoother.from_env(
                            fps=getattr(self, '_video_fps', None))
                    elif _kind == 'zero_phase':
                        zero_phase = ZeroPhaseTrackSmoother.from_env()
                    else:
                        coupled = AdaptiveLandmarkSmoother.from_env()
                keep_raw = coupled is not None and method == 'one_euro' and tracking.two_way
                zp_out, zp_pos = None, None
                if zero_phase is not None:
                    _ordered = sorted(merged)
                    zp_pos = {fr: n for n, fr in enumerate(_ordered)}
                    zp_out, zp_stats = zero_phase.smooth_track(
                        _ordered,
                        [getattr(merged[fr], 'kps', None) for fr in _ordered],
                        {'landmark_2d_106': [getattr(merged[fr], 'landmark_2d_106', None) for fr in _ordered],
                         'landmark_3d_68': [getattr(merged[fr], 'landmark_3d_68', None) for fr in _ordered]},
                        cuts=cuts)
                    _zp_line = zero_phase.summary_line(zp_stats)
                    if _zp_line:
                        self._landmark_smooth_lines.append('track %s %s' % (t['id'], _zp_line))
                for i in sorted(merged):
                    if i in cuts:
                        if coupled is not None and hasattr(coupled, 'reset'):
                            coupled.reset()
                        if kalman is not None:
                            kalman.reset()
                        _filters.clear()
                        _state.clear()
                    f = merged[i]
                    kps = getattr(f, 'kps', None)
                    lm = getattr(f, 'landmark_2d_106', None)
                    if kalman is not None and kps is not None:
                        raw_kps = np.asarray(kps, np.float64)
                        kps_s = kalman.apply(raw_kps, i)
                        f['kps'] = np.asarray(kps_s, np.float32)
                        if lm is not None:
                            shift = np.asarray(kps_s, np.float64).mean(axis=0) - raw_kps.mean(axis=0)
                            f['landmark_2d_106'] = (np.asarray(lm, np.float64) + shift).astype(np.float32)
                    elif zp_out is not None and kps is not None:
                        n_ = zp_pos[i]
                        f['kps'] = zp_out['kps'][n_]
                        if lm is not None and zp_out['landmark_2d_106'][n_] is not None:
                            f['landmark_2d_106'] = zp_out['landmark_2d_106'][n_]
                        if getattr(f, 'landmark_3d_68', None) is not None and zp_out['landmark_3d_68'][n_] is not None:
                            f['landmark_3d_68'] = zp_out['landmark_3d_68'][n_]
                    elif coupled is not None and kps is not None:
                        if keep_raw:
                            f[track_lock.RAW] = (np.asarray(kps, np.float32), lm, np.asarray(f['bbox'], np.float32))
                        kps_s, lm_s, _ = coupled.smooth(
                            kps, lm, track_id=t['id'], frame_index=i)
                        f['kps'] = np.asarray(kps_s, np.float32)
                        if lm is not None and lm_s is not None:
                            f['landmark_2d_106'] = np.asarray(lm_s, np.float32)
                    else:
                        if kps is not None:
                            f['kps'] = _smooth('kps', np.asarray(kps, np.float64), i).astype(np.float32)
                        if lm is not None:
                            f['landmark_2d_106'] = _smooth('lm106', np.asarray(lm, np.float64), i).astype(np.float32)
                    bb = getattr(f, 'bbox', None)
                    if bb is not None:
                        f['bbox'] = _smooth('bbox', np.asarray(bb, np.float64), i).astype(np.float32)
                if coupled is not None:
                    line = coupled.summary_line()
                    if line:
                        self._landmark_smooth_lines.append(
                            'track %s %s' % (t['id'], line))

            # Motion-Compensated Temporal Smart-Skip (ROI Delta-Skipper)
            try:
                from roop.temporal_smart_skip import is_smart_skip_enabled, mark_smart_skips_in_track
                if is_smart_skip_enabled():
                    _sk_count = mark_smart_skips_in_track(
                        merged,
                        cuts=getattr(self, '_shot_boundaries', None),
                        keyframes=getattr(self, '_keyframe_indices', None),
                        max_consecutive=2,
                        disp_threshold=0.15,
                        illum_threshold=0.005,
                    )
                    self._total_smart_skips = getattr(self, '_total_smart_skips', 0) + _sk_count
            except Exception as _exc:
                _swallowed("procmgr_tracking.py:smart_skip", _exc, "smart-skip evaluation skipped")

            temporal_identity = getattr(self, '_temporal_identity', None)
            identity_enabled = bool(
                temporal_identity is not None and temporal_identity.enabled)
            temporal_occlusion = getattr(self, '_temporal_occlusion', None)
            occlusion_enabled = bool(
                temporal_occlusion is not None and temporal_occlusion.enabled)
            temporal_expression = getattr(self, '_temporal_expression', None)
            expression_enabled = bool(
                temporal_expression is not None and temporal_expression.enabled)
            temporal_enabled = (identity_enabled or occlusion_enabled
                                or expression_enabled)
            input_face_datas = getattr(self, 'input_face_datas', None) or []
            pose_annotation_enabled = bool(
                getattr(self.options, 'use_source_bank', False) or temporal_enabled
                or any(len(getattr(fs, 'faces', [])) > 1 for fs in input_face_datas))
            pose_source_fs = None
            candidate_multi_fs = None
            if pose_annotation_enabled:
                try:
                    source_info = (getattr(self, '_track_source_map', {})
                                   .get(t['id']))
                    source_index = source_info[0] if source_info else None
                    if (source_index is not None
                            and 0 <= int(source_index) < len(input_face_datas)):
                        candidate = input_face_datas[int(source_index)]
                        if (getattr(candidate, 'format_version', 1) >= 2
                                and getattr(candidate, 'faceset_metadata', None)):
                            pose_source_fs = candidate
                        elif hasattr(candidate, 'faces') and len(candidate.faces) > 1:
                            candidate_multi_fs = candidate
                            if hasattr(candidate_multi_fs, 'ensure_face_poses'):
                                candidate_multi_fs.ensure_face_poses()
                except Exception as _degrade_error:
                    _swallowed("roop/procmgr_tracking.py:2054", _degrade_error, "fallback continued")
                    pose_source_fs = None
                    candidate_multi_fs = None
            previous_source_index = getattr(
                self, '_track_pose_source_map', {}).get(t['id'])
            v1_candidate_source_index = None
            v1_source_hold_count = 0
            if pose_annotation_enabled:
                from roop.pose_source_selector import annotate_face_pose
                from roop.head_pose import normalize_pose_tuple

            for i, f in merged.items():
                temporal_state = None
                if identity_enabled:
                    try:
                        lm = (getattr(f, 'landmark_2d_106', None)
                              if getattr(f, 'landmark_2d_106', None) is not None
                              else getattr(f, 'kps', None))
                        source_info = (getattr(self, '_track_source_map', {})
                                       .get(t['id']))
                        source_identity = source_info[0] if source_info else None
                        identity_embedding = None
                        if source_identity is not None and 0 <= int(source_identity) < len(input_face_datas):
                            source_fs = input_face_datas[int(source_identity)]
                            identity_embedding = getattr(source_fs, 'identity_embedding', None)
                            if identity_embedding is None:
                                identity_embedding = getattr(source_fs, 'embedding_average', None)
                            if identity_embedding is None:
                                identity_embedding = getattr(source_fs, 'embedding', None)
                        _pose5 = None if getattr(f, 'kps', None) is None else solve_pose_5pt(f.kps)
                        _sharp, _usual = f.get('_sharp'), t.get('sharp')
                        frozen = tracking.gated and bool(f.get(track_lock.FROZEN) or verification_frozen(
                            blur=_sharp / _usual if _sharp is not None and _usual else np.nan,
                            yaw=np.nan if _pose5 is None else _pose5[0]))
                        if source_identity is not None:
                            source_identity = temporal_identity.propose_identity(
                                t['id'], source_identity, frozen=frozen)
                        temporal_state = temporal_identity.update_geometry(
                            t['id'], i, landmarks=lm,
                            target_embedding=getattr(f, 'embedding', None),
                            confidence=getattr(f, 'det_score', 0.0),
                            source_identity=source_identity,
                            identity_embedding=identity_embedding, frozen=frozen)
                        if (temporal_state is not None
                                and temporal_state.landmarks is not None):
                            shape = np.shape(temporal_state.landmarks)
                            if shape == np.shape(getattr(f, 'landmark_2d_106', None)):
                                f['landmark_2d_106'] = temporal_state.landmarks.copy()
                            elif shape == np.shape(getattr(f, 'kps', None)):
                                f['kps'] = temporal_state.landmarks.copy()
                    except Exception as _degrade_error:
                        _swallowed("roop/procmgr_tracking.py:2095", _degrade_error, "fallback continued")
                        temporal_state = None
                if expression_enabled:
                    try:
                        expression_state = temporal_expression.update(
                            t['id'], i,
                            getattr(f, 'landmark_2d_106', None),
                            kps=getattr(f, 'kps', None),
                            bbox=getattr(f, 'bbox', None),
                            confidence=getattr(f, 'det_score', 0.0),
                            landmarks68=getattr(f, 'landmark_2d_68', None))
                        if expression_state is not None:
                            f['_expression_left_eye_openness'] = float(
                                expression_state.left_eye_openness)
                            f['_expression_right_eye_openness'] = float(
                                expression_state.right_eye_openness)
                            f['_expression_blink_state'] = str(
                                expression_state.blink_state)
                            f['_expression_left_blink_state'] = str(
                                expression_state.left_blink_state)
                            f['_expression_right_blink_state'] = str(
                                expression_state.right_blink_state)
                            f['_expression_mouth_openness'] = float(
                                expression_state.mouth_openness)
                            f['_expression_mouth_aspect_ratio'] = float(
                                expression_state.mouth_aspect_ratio)
                            f['_expression_eyebrow_movement'] = float(
                                expression_state.eyebrow_movement)
                            f['_expression_jaw_movement'] = float(
                                expression_state.jaw_movement)
                            f['_expression_confidence'] = float(
                                expression_state.expression_confidence)
                            plan = temporal_expression.plan(t['id'])
                            if plan is not None:
                                f['_expression_eye_strengths'] = tuple(
                                    float(value) for value in plan['eye_strengths'])
                                f['_expression_mouth_strength'] = float(
                                    plan['mouth_strength'])
                    except Exception as _degrade_error:
                        # Expression continuity is optional and must never make
                        # a detector or legacy Face object unusable.
                        _swallowed("roop/procmgr_tracking.py:2135", _degrade_error, "fallback continued")
                        pass
                if pose_annotation_enabled:
                    try:
                        pose = annotate_face_pose(
                            f, frame_shape=getattr(self, '_temporal_frame_shape', None))
                        if identity_enabled:
                            temporal_state = temporal_identity.update_pose(t['id'], pose)
                            if (temporal_state is not None
                                    and temporal_state.pose is not None):
                                f['_pose_v5'] = temporal_state.pose
                            if temporal_state is not None:
                                f['_temporal_motion'] = float(temporal_state.motion)
                                f['_temporal_confidence'] = float(
                                    temporal_state.output_face_confidence)
                        if pose_source_fs is not None:
                            previous_for_selector = previous_source_index
                            if (temporal_state is not None
                                    and temporal_state.selected_source_index is not None):
                                previous_for_selector = temporal_state.selected_source_index
                            selection = pose_source_fs.select_pose_aware_reference(
                                (temporal_state.pose if temporal_state is not None
                                 and temporal_state.pose is not None else pose),
                                expression=pose.expression,
                                previous_index=previous_for_selector)
                            if selection is not None:
                                selected_index = int(selection.index)
                                transition_alpha = 1.0
                                if identity_enabled:
                                    selected_index, transition_alpha = (
                                        temporal_identity.propose_source(
                                            t['id'], selected_index,
                                            major_pose=(temporal_state.major_pose_transition
                                                        if temporal_state is not None else None)))
                                f['_pose_v5_source_index'] = int(selected_index)
                                f['_temporal_source_index'] = int(selected_index)
                                f['_temporal_source_transition_alpha'] = float(
                                    transition_alpha)
                                f['_pose_v5_source_reason'] = str(selection.reason)
                                f['_pose_v5_needs_3d'] = bool(selection.needs_3d)
                                previous_source_index = int(selected_index)
                        elif candidate_multi_fs is not None:
                            target_p = (temporal_state.pose if temporal_state is not None
                                        and temporal_state.pose is not None else pose)
                            hp = normalize_pose_tuple(target_p)
                            t_yaw = hp.yaw if hp is not None else 0.0
                            t_pitch = hp.pitch if hp is not None else 0.0
                            proposed_index = candidate_multi_fs.select_reference_index_canonical(
                                (t_yaw, t_pitch),
                                previous_index=previous_source_index
                            )
                            if previous_source_index is None:
                                selected_index = proposed_index
                                previous_source_index = proposed_index
                                v1_candidate_source_index = None
                                v1_source_hold_count = 0
                            elif proposed_index != previous_source_index:
                                if proposed_index == v1_candidate_source_index:
                                    v1_source_hold_count += 1
                                    if v1_source_hold_count >= 5:
                                        selected_index = proposed_index
                                        previous_source_index = proposed_index
                                        v1_candidate_source_index = None
                                        v1_source_hold_count = 0
                                    else:
                                        selected_index = previous_source_index
                                else:
                                    v1_candidate_source_index = proposed_index
                                    v1_source_hold_count = 1
                                    selected_index = previous_source_index
                            else:
                                selected_index = previous_source_index
                                v1_candidate_source_index = None
                                v1_source_hold_count = 0

                            f['_pose_v5_source_index'] = int(selected_index)
                            f['_temporal_source_index'] = int(selected_index)
                            f['_temporal_source_transition_alpha'] = 1.0
                            f['_pose_v5_source_reason'] = 'v1_hysteresis'
                    except Exception as _degrade_error:
                        _swallowed("roop/procmgr_tracking.py:2178", _degrade_error, "fallback continued")
                        pass
                # Stamp the owning track's id on every face this track hands
                # out (real observation or gap-filled) so swap_faces can bind
                # it to its source by exact lookup (self._track_source_map)
                # instead of re-deriving the association from this frame's
                # positions alone. This tracker already resolved it with
                # velocity-predicted-bbox IoU + Re-ID over the whole clip —
                # strictly more evidence than a single frame's nearest-centroid
                # search has, which is what let two people standing/leaning
                # close together get their entries crossed at swap time.
                #
                # Unconditional, as it was before the Phase 5-8 work. The
                # binding is not a pose or temporal feature; gating it on those
                # opt-in flags left the swap phase re-deriving the association
                # from a single frame's centroids whenever they were off.
                try:
                    f['_track_id'] = t['id']
                    f['_segment_id'] = getattr(getattr(roop.globals, '_segment_spec', None), 'index', 0) or 0
                except Exception as _degrade_error:
                    _swallowed("roop/procmgr_tracking.py:2199", _degrade_error, "fallback continued")
                    pass
                # Inside the per-frame loop, and outside the V2 source-bank
                # branch: temporal replay must also work with the source bank
                # disabled and with legacy V1 source sets.
                #
                # This append was dedented out of the loop, so it ran once per
                # TRACK on whichever frame index the loop variable last held.
                # A two-track clip handed the swap phase two faces on ONE frame
                # (`[Temporal] faces on 1 frames`) while the whole-clip builder
                # above had 147 observations per track. Nothing failed: the
                # render returned 0, the suite stayed green, and the reported
                # fps went UP because almost no face was being swapped.
                out.setdefault(i, []).append(f)

            if (pose_source_fs is not None and previous_source_index is not None
                    and hasattr(self, '_track_pose_source_map')):
                self._track_pose_source_map[t['id']] = int(previous_source_index)

        for i in out:
            out[i].sort(key=lambda f: f.bbox[0])
        has_gap = any(f.get('_interpolated') or f.get('_coasted')
                      for faces in out.values() for f in faces)
        has_overlap = False
        for faces in out.values():
            for left in range(len(faces)):
                for right in range(left + 1, len(faces)):
                    if self._bbox_iou(faces[left].bbox, faces[right].bbox) > 0.01:
                        has_overlap = True
                        break
                if has_overlap:
                    break
            if has_overlap:
                break
        if has_gap or has_overlap:
            from roop.face_util import annotate_landmark_visibility
            history = {}
            for frame in sorted(out):
                faces = out[frame]
                predicted = {}
                for index, face in enumerate(faces):
                    tid = face.get('_track_id')
                    prior = history.get(tid, ())
                    if prior:
                        last_frame, last_kps = prior[-1]
                        prediction = np.asarray(last_kps, np.float32).copy()
                        if len(prior) > 1:
                            prev_frame, prev_kps = prior[-2]
                            dt = max(1, last_frame - prev_frame)
                            prediction += (prediction - np.asarray(prev_kps, np.float32)) * (
                                (frame - last_frame) / float(dt))
                        predicted[index] = prediction
                    kps = getattr(face, 'kps', None)
                    if tid is not None and kps is not None:
                        history.setdefault(tid, []).append((frame, np.asarray(kps, np.float32).copy()))
                        history[tid] = history[tid][-2:]
                annotate_landmark_visibility(faces, predicted_kps=predicted)
        # Free track observations and temporary index to release RAM on long videos
        for t in tracks:
            t.pop('obs', None)
        del other_real
        return out
