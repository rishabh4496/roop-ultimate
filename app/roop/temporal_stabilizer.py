"""Ordered per-track stabilization in frame and aligned-crop coordinates."""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import math
import os

import cv2
import numpy as np

from roop.one_euro_vec import _scan


LANDMARKS = ('kps', 'landmark_2d_68', 'landmark_3d_68', 'landmark_2d_106',
             'landmark_3d_106', 'landmark_2d_203', 'landmark_3d_203', 'landmark_203')
GEOMETRY = (*LANDMARKS, 'bbox', 'swap_weight')


def enabled():
    return os.environ.get('ROOP_TEMPORAL_STABILIZER', '1') != '0'


def similarity_parameters(matrix):
    """Project onto the nearest proper similarity and return log scale, angle and xy."""
    matrix = np.asarray(matrix)
    a = (matrix[..., 0, 0] + matrix[..., 1, 1]) * 0.5
    b = (matrix[..., 1, 0] - matrix[..., 0, 1]) * 0.5
    return np.stack((np.log(np.hypot(a, b)), np.arctan2(b, a),
                     matrix[..., 0, 2], matrix[..., 1, 2]), axis=-1)


def similarity_matrix(parameters):
    log_scale, angle, tx, ty = np.moveaxis(parameters, -1, 0)
    scale = np.exp(log_scale)
    a, b = scale * np.cos(angle), scale * np.sin(angle)
    return np.stack((np.stack((a, -b, tx), axis=-1),
                     np.stack((b, a, ty), axis=-1)), axis=-2)


def _angle_delta(delta, period):
    return (delta + period / 2) % period - period / 2


def _bbox_jump(previous, current):
    size = np.maximum(previous[..., 2:] - previous[..., :2], 1.0)
    shift = (current[..., :2] + current[..., 2:] - previous[..., :2] - previous[..., 2:]) / 2
    ratio = (current[..., 2:] - current[..., :2]) / size
    return ((np.max(np.abs(shift) / size, axis=-1) > 0.9)
            | np.any((ratio < 0.45) | (ratio > 2.2), axis=-1))


def _speed(delta):
    # RMS uses every anchor so a turn about a fixed centroid still opens the
    # cutoff. The first 3 px/frame are treated as the detector noise floor.
    return np.sqrt(np.mean(np.sum(delta * delta, axis=-1), axis=-1))


def _alpha(speed, fps, min_cutoff, beta):
    # Map the existing frame-unit controls to the calibrated cutoff in Hz.
    cutoff = max(0.01, 13 * min_cutoff) + 75 * beta * np.maximum(speed - 3.0, 0.0) ** 2
    return cutoff / (cutoff + fps / (2 * math.pi))


# shortcut: one fixed limit (0.25 s, or 3 average steps on a slow clip); calibrate it if real clips with short stalls flicker.
MAX_STEP_S = 0.25


def frame_rates(times, fps):
    """(rate of the step into each frame, frames whose predecessor is no usable reference) from real frame times.

    A repeated, backward or non-finite time, or a long stall, breaks the history. A very short step counts as a quarter
    of an average one, or the filter would hold the face still for that frame."""
    fps = float(fps or 30.0)
    steps = np.diff(np.asarray(times, np.float64), prepend=np.nan)
    valid = np.isfinite(steps) & (steps > 0) & (steps <= max(MAX_STEP_S, 3.0 / fps))
    rates = np.full(len(steps), fps)
    rates[valid] = np.minimum(1.0 / steps[valid], 4.0 * fps)
    return rates, frozenset(np.flatnonzero(~valid).tolist()) - {0}


def _scan_ema(values, alpha):
    alpha = np.asarray(alpha, dtype=values.dtype).reshape(
        (-1,) + (1,) * (values.ndim - 1))
    return _scan(1 - alpha, alpha * values)


_END_PAD = 48           # frames; at the default cutoff the filter has forgotten its start by then


def _zero_phase(values, edges):
    """Matched edge weights in both directions, including at either endpoint.

    The run is first extended by mirroring it through its end values. Started cold at an end, the filter lagged there:
    a face moving 1-2 px a frame was drawn 3-4 px off its true position beside every cut."""
    pad = min(len(values) - 1, _END_PAD)
    if pad < 1:
        return values
    low, high = values.min(axis=0), values.max(axis=0)
    values = np.concatenate((2 * values[:1] - values[pad:0:-1], values, 2 * values[-1:] - values[-2:-pad - 2:-1]))
    edges = np.concatenate((edges[:pad][::-1], edges, edges[-pad:][::-1]))
    forward = np.r_[1.0, edges]
    reverse = np.r_[1.0, edges[::-1]]
    out = 0.5 * (_scan_ema(_scan_ema(values, forward)[::-1], reverse)[::-1]
                 + _scan_ema(_scan_ema(values[::-1], reverse)[::-1], forward))
    return np.clip(out[pad:len(out) - pad], low, high)


def _shape_runs(values):
    """Missing measurements and topology changes are independent runs."""
    valid = [(np.shape(v) if v is not None and np.isfinite(v).all() else None)
             for v in values]
    start = 0
    while start < len(valid):
        end = start + 1
        while end < len(valid) and valid[end] == valid[start]:
            end += 1
        if valid[start] is not None:
            yield slice(start, end)
        start = end


def smooth_track(faces, cuts, fps, template=None, size=None, sar=1.0, landmarks=True,
                 min_cutoff=0.05, beta=0.02, times=None):
    """Smooth one pre-pass track in place, breaking at gaps, cuts, teleports and (with `times`) stalls."""
    from roop.trajectory_cache import similarity_matrices, template_points

    indices = np.asarray(sorted(faces))
    if len(indices) == 0:
        return
    if times is not None:
        rates, stalls = frame_rates(times, fps)
        fps, cuts = rates[indices[1:]], set(cuts) | stalls
    ordered = [faces[i] for i in indices]
    # Use NaNs to break runs with unavailable anchors while preserving every face.
    points = np.asarray([f['kps'] if f.get('kps') is not None
                         else np.full((5, 2), np.nan) for f in ordered], np.float32)
    boxes = np.asarray([f['bbox'] for f in ordered])
    valid = np.isfinite(points).all(axis=(1, 2))
    breaks = ((np.diff(indices) != 1) | np.isin(indices[1:], tuple(cuts))
              | ~valid[:-1] | ~valid[1:] | _bbox_jump(boxes[:-1], boxes[1:]))
    edges = _alpha(_speed(np.diff(points, axis=0)), fps, min_cutoff, beta)
    boundaries = np.r_[0, np.flatnonzero(breaks) + 1, len(indices)]
    destination = template_points(size, template) if template is not None else None
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        if not valid[start]:
            continue
        group = ordered[start:end]
        group[0]['_stage2_reset'] = True
        weights = edges[start:end - 1]
        for key in (GEOMETRY if landmarks else GEOMETRY[len(LANDMARKS):]):
            values = [f.get(key) for f in group]
            for run in _shape_runs(values):
                batch = np.asarray(values[run], np.float32)
                out = _zero_phase(batch, weights[run.start:run.stop - 1])
                for face, value in zip(group[run], out):
                    face[key] = value
        if destination is not None:
            corrected = points[start:end].copy()
            use_sar = abs(sar - 1.0) > 0.005
            if use_sar:
                corrected[..., 0] *= sar
            matrices = similarity_matrices(corrected, destination)
            params = similarity_parameters(matrices)
            # Degenerate measurements fall back to the render's ordinary alignment.
            for run in _shape_runs(params):
                batch = params[run].copy()
                batch[:, 1] = np.unwrap(batch[:, 1])
                out = similarity_matrix(_zero_phase(batch, weights[run.start:run.stop - 1]))
                if use_sar:
                    out[:, :, 0] *= sar
                for face, matrix in zip(group[run], out):
                    face['_stabilized_affine'] = matrix
                    face['_stabilized_template'] = (template, size)
        for face in group:
            face['_stage2_geometry'] = True


@dataclass
class _Track:
    frame: int = -1
    raw_kps: np.ndarray | None = None
    raw_bbox: np.ndarray | None = None
    speed: float = 0.0
    alpha: float = 1.0
    values: dict = field(default_factory=dict)


class TemporalStabilizer:
    """One instance per ordered render stream or stabilization block."""

    def __init__(self, fps=30.0, min_cutoff=0.05, beta=0.02):
        self.fps = fps or 30.0
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.tracks = {}
        self.frame = None
        self.thumbnail = None
        self.histogram = None
        self.next_id = -1

    def begin_frame(self, frame, index, cut=False):
        thumb = cv2.resize(frame, (48, 32), interpolation=cv2.INTER_LINEAR)
        hist = cv2.calcHist([thumb], [0, 1, 2], None, [8, 8, 8], [0, 256] * 3)
        if self.frame is not None and index == self.frame + 1:
            mad = cv2.norm(thumb, self.thumbnail, cv2.NORM_L1) / (thumb.size * 255)
            distance = cv2.compareHist(self.histogram, hist, cv2.HISTCMP_BHATTACHARYYA)
            cut = cut or (mad > 0.19 and distance > 0.38) or mad > 0.43
        if cut or (self.frame is not None and index != self.frame + 1):
            self.tracks.clear()
        else:
            self.tracks = {k: v for k, v in self.tracks.items() if v.frame == index - 1}
        self.frame, self.thumbnail, self.histogram = index, thumb, hist
        return cut

    def associate(self, bbox):
        """Local ID for live modes without a tracker reservation."""
        center = (bbox[:2] + bbox[2:]) * 0.5
        best_id, best_distance = None, 0.55
        for track, state in self.tracks.items():
            if track >= 0 or state.frame == self.frame or state.raw_bbox is None:
                continue
            old = state.raw_bbox
            distance = np.linalg.norm(center - (old[:2] + old[2:]) * 0.5) / max(1, *(old[2:] - old[:2]))
            if distance < best_distance:
                best_id, best_distance = track, distance
        if best_id is None:
            best_id = self.next_id
            self.next_id -= 1
        return best_id

    @staticmethod
    def _filter(state, key, value, alpha, period=None):
        value = np.asarray(value, np.float32)
        previous = state.values.get(key)
        if previous is not None and previous.shape == value.shape:
            delta = value - previous
            if period is not None:
                delta = _angle_delta(delta, period)
            value = previous + alpha * delta
        state.values[key] = value
        return value

    def observe_face(self, track_id, face):
        points, bbox = face.get('kps'), face.get('bbox')
        if points is None or bbox is None or not np.isfinite(points).all():
            return None
        state = self.tracks.setdefault(track_id, _Track())
        if state.frame == self.frame:
            return None
        if state.raw_bbox is not None and _bbox_jump(state.raw_bbox, bbox):
            state = self.tracks[track_id] = _Track()
            face['_stage2_reset'] = True
        if state.raw_kps is not None:
            speed = float(_speed(points - state.raw_kps))
            # The derivative low-pass suppresses jitter. The raw innovation
            # opens the cutoff immediately on the first frame of a fast turn.
            a = 3 / (3 + self.fps / (2 * math.pi))
            state.speed += a * (speed - state.speed)
            state.alpha = float(_alpha(max(speed, state.speed), self.fps, self.min_cutoff, self.beta))
        state.frame, state.raw_kps, state.raw_bbox = self.frame, points, bbox
        return state

    def geometry(self, track_id, face, landmarks=True):
        state = self.observe_face(track_id, face)
        if state is None:
            return
        pose = _pose(face)
        if pose is not None:
            value = self._filter(state, '_stabilized_pose', pose, state.alpha, 360)
            face['_stabilized_pose'] = _angle_delta(value, 360)
        for key in (GEOMETRY if landmarks else GEOMETRY[len(LANDMARKS):]):
            value = face.get(key)
            if key != '_stabilized_pose' and value is not None and np.isfinite(value).all():
                face[key] = self._filter(state, key, value, state.alpha)
            elif value is None:
                state.values.pop(key, None)

    def affine(self, track_id, matrix, sar=1.0):
        state = self.tracks.get(track_id)
        if state is None or state.frame != self.frame:
            return matrix
        display = np.array(matrix, copy=True)
        display[:, 0] /= sar
        params = similarity_parameters(display)
        if not np.isfinite(params).all():
            return matrix
        previous = state.values.get('affine')
        if previous is not None:
            params[1] = previous[1] + _angle_delta(params[1] - previous[1], 2 * math.pi)
        filtered = similarity_matrix(self._filter(state, 'affine', params, state.alpha))
        filtered[:, 0] *= sar
        return filtered

    def raw_kps(self, track_id):
        return self.tracks[track_id].raw_kps

    def crop_landmarks(self, track_id, role, points):
        """Causal filtering for landmarker output available only after the swap."""
        state = self.tracks.setdefault(track_id, _Track())
        state.frame = self.frame
        key = ('crop_landmarks', role)
        raw_key = ('raw_crop_landmarks', role)
        frame_key = ('crop_landmark_frame', role)
        last = state.values.get(frame_key)
        if last == self.frame:
            return state.values[key]
        previous = state.values.get(raw_key) if last == self.frame - 1 else None
        alpha = 1.0
        if previous is not None and previous.shape == points.shape:
            alpha = _alpha(_speed(points - previous), self.fps, self.min_cutoff, self.beta)
        state.values[raw_key] = points
        state.values[frame_key] = self.frame
        return self._filter(state, key, points, alpha)


@lru_cache(maxsize=12)
def flow_grid(height, width):
    return np.stack(np.meshgrid(np.arange(width, dtype=np.float32),
                                np.arange(height, dtype=np.float32)), axis=-1)


def flow_reprojection(shape, current_gray, previous_gray, flow):
    """Build a backward-flow sampling grid and surface confidence once per ROI."""
    fh, fw = flow.shape[:2]
    h, w = shape
    small_map = cv2.add(flow_grid(fh, fw), flow)
    old_gray = cv2.remap(previous_gray, small_map, None, cv2.INTER_LINEAR)
    residual = cv2.absdiff(current_gray, old_gray)
    confidence = np.clip((22.0 - residual.astype(np.float32)) / 16.0, 0.0, 1.0)
    valid = ((small_map[..., 0] >= 0) & (small_map[..., 0] <= fw - 1)
             & (small_map[..., 1] >= 0) & (small_map[..., 1] <= fh - 1))
    confidence *= valid
    if (h, w) != (fh, fw):
        flow = cv2.resize(flow, (w, h), interpolation=cv2.INTER_LINEAR)
        cv2.multiply(flow, (w / fw, h / fh, 0, 0), dst=flow)
        confidence = cv2.resize(confidence, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.add(flow_grid(h, w), flow), confidence



def _pose(face):
    from roop.face_util import solve_pose_5pt
    return solve_pose_5pt(face.get('kps'))
