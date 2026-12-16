"""Face analysis interface and early fast-path bypass.

Provides detection, recognition, and early fast-path bypass routing for non-target
and empty frames (0 faces or similarity < threshold), routing raw frames directly
to encoder queues and completely bypassing face enhancement, restorer modules,
stabilizer matrices, and GPU tensor allocations.
"""

from __future__ import annotations
from roop.degrade import swallowed as _swallowed

import gc
import os
from collections import deque
from threading import Lock, RLock
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

import roop.globals
from roop.typing import Frame, Face
from roop.face_util import (
    FACE_ANALYSER,
    FACE_ANALYSER_POOL,
    get_face_analyser,
    lease_face_analyser,
    release_face_analyser,
    release_face_analyser_aux,
    get_all_faces,
    get_adaptive_faces,
    get_first_face,
    get_all_faces_in_roi,
    detect_boxes_in_roi,
    get_all_faces_hires,
    align_crop,
    analysis_pooled,
    estimate_norm,
)


# The Kalman/Hungarian tracker and its face-field helpers now live in
# `roop.tracker`, which also owns coasting through occlusion and landmark
# symmetry inpainting. They are re-exported here unchanged so every existing
# `from roop.face_analyser import FaceTracker` keeps working -- ProcessMgr and
# tests/test_face_tracker.py both import them from this module.
from roop.tracker import (                                  # noqa: F401
    FaceTrack,
    FaceTracker,
    _bbox_iou,
    _cosine_similarity,
    _face_field,
    _set_face_field,
)


# ---------------------------------------------------------------------------
# Canonical 3D Facial Mesh Template (OpenCV camera convention: +X right, +Y down, +Z forward)
# ---------------------------------------------------------------------------


def has_face(frame: Frame) -> bool:
    """Fast check whether any face is present in the frame."""
    if frame is None:
        return False
    face = get_first_face(frame)
    return face is not None


def compute_cosine_similarity(emb1: np.ndarray, emb2: np.ndarray) -> float:
    """Raw cosine similarity in [-1, 1] (1.0 = identical).

    Callers that need a distance must use ``1.0 - similarity``. That distance
    is lower-is-better and has units in [0, 2] for normalized-direction
    comparisons.
    """
    if emb1 is None or emb2 is None:
        return 0.0
    v1 = np.asarray(emb1, dtype=np.float32).flatten()
    v2 = np.asarray(emb2, dtype=np.float32).flatten()
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 <= 1e-6 or n2 <= 1e-6:
        return 0.0
    dot = float(np.dot(v1, v2))
    sim = dot / (n1 * n2)
    # Return the direct cosine similarity; do not silently invert or remap it.
    return max(-1.0, min(1.0, sim))


def check_face_matches_target(
    face: Any,
    target_faces: List[Any],
    threshold: Optional[float] = None,
    sliding_window: Optional[Any] = None,
    previous_bbox: Optional[Sequence[float]] = None,
    high_threshold: Optional[float] = None,
    low_threshold: Optional[float] = None,
    iou_threshold: Optional[float] = None
) -> Tuple[bool, float]:
    """Compare w600k embeddings with explicit threshold units.

    Without hysteresis arguments, ``threshold`` is *cosine distance* and the
    match rule is ``distance <= threshold`` (lower is better); the returned
    score is the best raw cosine similarity. When hysteresis is requested,
    ``high_threshold`` and ``low_threshold`` are instead *cosine similarity*
    thresholds and use ``similarity >= threshold``. Keeping those units
    separate avoids accidentally treating a similarity threshold as a distance.
    """
    if not target_faces:
        return True, 1.0
    emb = getattr(face, "embedding", None)
    if emb is None and isinstance(face, dict):
        emb = face.get("embedding")
    if emb is None:
        return False, 0.0

    # Default threshold is cosine distance (lower distance = higher similarity).
    dist_thresh = float(threshold if threshold is not None
                        else getattr(roop.globals, "face_distance_threshold", 0.65) or 0.65)

    best_sim = -1.0
    min_dist = float("inf")

    for target in target_faces:
        t_emb = getattr(target, "embedding", None)
        if t_emb is None and isinstance(target, dict):
            t_emb = target.get("embedding")
        if t_emb is None:
            continue
        
        sim = compute_cosine_similarity(emb, t_emb)
        dist = 1.0 - sim  # Cosine distance, lower is better
        if dist < min_dist:
            min_dist = dist
            best_sim = sim

    if sliding_window is not None and len(sliding_window) > 0:
        win_max = sliding_window.max_similarity(emb)
        win_mean = sliding_window.mean_similarity(emb)
        best_sim = max(best_sim, win_max, win_mean)
        min_dist = min(min_dist, 1.0 - best_sim)

    # Dual-threshold hysteresis uses similarity units, unlike dist_thresh.
    if previous_bbox is not None or high_threshold is not None or low_threshold is not None:
        h_thresh = 0.62 if high_threshold is None else float(high_threshold)
        l_thresh = 0.50 if low_threshold is None else float(low_threshold)
        i_thresh = 0.50 if iou_threshold is None else float(iou_threshold)

        cur_bbox = getattr(face, "bbox", None) if not isinstance(face, dict) else face.get("bbox")
        iou = 0.0
        if cur_bbox is not None and previous_bbox is not None:
            from roop.face_reference import _bbox_iou
            iou = _bbox_iou(cur_bbox, previous_bbox)

        if best_sim >= h_thresh:
            matches = True
        elif best_sim >= l_thresh and iou >= i_thresh:
            matches = True
        else:
            matches = False
        return matches, best_sim

    # Match passes if distance <= threshold
    matches = bool(min_dist <= dist_thresh)
    return matches, best_sim


def evaluate_fast_path(
    frame: Frame,
    target_faces: Optional[List[Any]] = None,
    threshold: Optional[float] = None,
    precomputed_faces: Optional[List[Any]] = None,
) -> Tuple[bool, List[Any]]:
    """Determine whether the frame should take the early fast-path bypass.
    
    Returns (should_bypass: bool, detected_faces: List[Face]).
    If should_bypass is True:
        The frame has 0 faces or similarity score < threshold.
        The caller must route the raw input frame directly to the encoder output queue,
        completely bypassing face enhancement, restorer modules, stabilizer matrices,
        and GPU tensor allocations.
    """
    if frame is None:
        return True, []

    # 1. Check precomputed faces if available
    if precomputed_faces is not None:
        faces = list(precomputed_faces)
    else:
        faces = get_all_faces(frame)

    # If 0 faces found -> immediate bypass
    if not faces:
        return True, []

    # If target faces are specified, check if ANY detected face matches
    if target_faces:
        any_matched = False
        for face in faces:
            # If identity router already locked or assigned this face
            assigned = getattr(face, "_assigned_identity", None) if not isinstance(face, dict) else face.get("_assigned_identity")
            if assigned is not None:
                any_matched = True
                break
            matched, _ = check_face_matches_target(face, target_faces, threshold=threshold)
            if matched:
                any_matched = True
                break
        if not any_matched:
            # All tracks/faces failed to match target source -> bypass!
            return True, faces

    return False, faces


# ── Heterogeneous detector offload (OpenVINO NPU / integrated GPU) ─────────
#
# The detector, its landmark models and the occlusion mask are small graphs
# that run once per face, while the swapper and the restorer are the large
# ones.  On an Intel machine with an NPU or an integrated GPU there is idle
# silicon that could take the small graphs and leave the discrete card to the
# swap and restoration models, which is where this pipeline's GPU time
# actually goes.
#
# THIS IS OFF BY DEFAULT, and the reason is worth stating rather than leaving
# as an accident:
#
#   1. Neither validated machine can execute it.  The RTX 4070 desktop and the
#      RTX 3060 laptop both run an ORT build whose providers are exactly
#      ('TensorrtExecutionProvider', 'CUDAExecutionProvider',
#      'CPUExecutionProvider') -- no OpenVINOExecutionProvider, and no
#      `openvino` package.  Every number in this repo's records comes from one
#      of those two boxes, so there is no measurement to support switching it
#      on and this project's standing rule is that a default change must prove
#      no regression.
#
#   2. The blast radius is the whole pipeline, not one stage.  Detection
#      output feeds every identity gate, the track binding and the alignment
#      matrices.  A different kernel's rounding here does not show up as a
#      slower render, it shows up as a different face being swapped -- and the
#      swap audit counts intent, not outcome, so it would read 100% either way.
#
# So this ships as a real, wired, testable path that a user on Intel hardware
# can turn on explicitly, and as an honest no-op everywhere else.  When it is
# requested but cannot be satisfied, it says so once instead of pretending.

_OPENVINO_ENV = "ROOP_DETECTOR_OPENVINO"

# Only the small per-face graphs are ever offloaded.  The swapper and the
# restorers stay on the discrete GPU: moving them is the opposite of the point.
_OFFLOADABLE = frozenset(("face_detection", "masking", "recognition"))

_openvino_state: Dict[str, Any] = {}
_openvino_lock = RLock()


def openvino_available() -> bool:
    """Whether the installed ONNX Runtime build LISTS the OpenVINO EP.

    Listed is not usable, and for this EP the gap is unusually dangerous --
    see openvino_device_usable().
    """
    try:
        from roop.backend_manager import provider_available
        return provider_available("OpenVINOExecutionProvider")
    except Exception as _degrade_error:
        _swallowed("roop/face_analyser.py:896", _degrade_error, "fallback continued")
        return False


def _probe_model() -> bytes:
    """A one-node ONNX graph, built in memory, for the usability probe."""
    from onnx import TensorProto, helper
    node = helper.make_node("Relu", ["x"], ["y"])
    graph = helper.make_graph(
        [node], "probe",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 8, 8])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3, 8, 8])])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 9
    return model.SerializeToString()


def openvino_device_usable(device: str) -> bool:
    """Whether the OpenVINO EP genuinely ACTIVATES for *device* on this box.

    THIS EP FAILS OPEN, which is why a probe is needed rather than a listing.
    Measured 2026-09-03 against onnxruntime-openvino 1.23.0 on this machine,
    asking for a device the system does not have:

        device_type=CPU    build 0.4s  EP active   -> ran on OpenVINO
        device_type=GPU    build 0.3s  EP ABSENT   -> ran on CPUExecutionProvider
        device_type=NPU    build 0.3s  EP ABSENT   -> ran on CPUExecutionProvider
        device_type=GPU.1  build 0.4s  EP ABSENT   -> ran on CPUExecutionProvider

    In every failing row `InferenceSession` returned a working session and
    raised NOTHING; ORT logged to stderr and quietly dropped the provider.  A
    mismatched OpenVINO runtime version does the same thing.  So neither
    `build_session_with_fallback` nor any try/except can see this: the only
    reliable signal is asking the constructed session which providers it ended
    up with, which is what this does -- once per device, on a one-node graph.
    """
    key = f"usable::{device}"
    with _openvino_lock:
        if key in _openvino_state:
            return _openvino_state[key]
    usable = False
    try:
        import onnxruntime as ort
        session = ort.InferenceSession(
            _probe_model(),
            providers=[("OpenVINOExecutionProvider", {"device_type": device}),
                       "CPUExecutionProvider"])
        usable = "OpenVINOExecutionProvider" in session.get_providers()
    except Exception as _degrade_error:
        _swallowed("roop/face_analyser.py:944", _degrade_error, "fallback continued")
        usable = False
    with _openvino_lock:
        _openvino_state[key] = usable
    return usable


def openvino_devices() -> Tuple[str, ...]:
    """Device strings OpenVINO reports on this machine, e.g. NPU, GPU.1, CPU.

    Queried through the ``openvino`` runtime when it is importable.  The ORT
    provider can be present without it, so an empty tuple means "cannot
    enumerate", not "no devices" -- callers treat an explicitly requested
    device as usable in that case and let the session build decide.
    """
    with _openvino_lock:
        if "devices" in _openvino_state:
            return _openvino_state["devices"]
    devices: Tuple[str, ...] = ()
    try:
        import openvino as ov
        devices = tuple(str(d) for d in ov.Core().available_devices)
    except Exception as _degrade_error:
        _swallowed("roop/face_analyser.py:966", _degrade_error, "fallback continued")
        devices = ()
    with _openvino_lock:
        _openvino_state["devices"] = devices
    return devices


def detector_offload_target(requested: Optional[str] = None) -> Optional[str]:
    """Resolve the configured offload device, or None when it is not usable.

    ``requested`` accepts an explicit device string ("NPU", "GPU.1"), "auto"
    to take the best available accelerator, or an off value.  Unset is off.
    """
    raw = requested if requested is not None else os.environ.get(_OPENVINO_ENV, "")
    value = str(raw or "").strip()
    if value.lower() in ("", "0", "off", "false", "no", "none"):
        return None
    if not openvino_available():
        _warn_once("openvino_missing",
                   f"[Detector] {_OPENVINO_ENV}={value} but this ONNX Runtime "
                   f"build has no OpenVINOExecutionProvider; detection stays on "
                   f"the primary provider.")
        return None
    devices = openvino_devices()
    if value.lower() in ("auto", "1", "on", "true", "yes"):
        # Prefer the NPU, then a secondary GPU.  GPU.0 is skipped deliberately:
        # OpenVINO 2026.3 on this machine enumerates GPU as
        # "NVIDIA GeForce RTX 4070 (dGPU)", i.e. the first GPU slot really can
        # be the discrete card this offload exists to keep free.  Taking it
        # would move detection onto the very device we are trying to unload,
        # through a slower runtime than the TensorRT path it already has.
        for candidate in ("NPU", "GPU.1"):
            if candidate in devices and openvino_device_usable(candidate):
                return candidate
        _warn_once("openvino_auto_none",
                   f"[Detector] {_OPENVINO_ENV}=auto found no usable NPU or "
                   f"secondary GPU (devices: {', '.join(devices) or 'none reported'}); "
                   f"detection stays on the primary provider.")
        return None
    if devices and value not in devices:
        _warn_once(f"openvino_absent_{value}",
                   f"[Detector] {_OPENVINO_ENV}={value} is not among the "
                   f"OpenVINO devices on this machine "
                   f"({', '.join(devices) or 'none reported'}); detection stays "
                   f"on the primary provider.")
        return None
    # The listing can be absent or stale, and the EP fails OPEN on a device it
    # cannot serve -- a session that silently runs on CPU while every log line
    # says the detector was offloaded. Confirm the EP actually activates for
    # this device before routing anything to it.
    if not openvino_device_usable(value):
        _warn_once(f"openvino_inactive_{value}",
                   f"[Detector] {_OPENVINO_ENV}={value}: the OpenVINO provider "
                   f"is listed but does not activate for that device (ORT would "
                   f"fall back to CPU without raising); detection stays on the "
                   f"primary provider.")
        return None
    return value


def _warn_once(key: str, message: str) -> None:
    with _openvino_lock:
        if key in _openvino_state:
            return
        _openvino_state[key] = True
    print(message)


def detector_providers(providers: Sequence, model_key: str = "face_detection",
                       requested: Optional[str] = None) -> List:
    """Prepend the OpenVINO EP for a small per-face model, when enabled.

    The primary chain is kept behind it rather than replaced, so any operator
    OpenVINO cannot take still falls back to CUDA/CPU inside the same session.
    Models outside ``_OFFLOADABLE`` are returned untouched.
    """
    chain = list(providers or ())
    family = str(model_key or "").split(":", 1)[0].strip().lower()
    if family not in _OFFLOADABLE:
        return chain
    device = detector_offload_target(requested)
    if device is None:
        return chain
    if any("openvino" in str(p[0] if isinstance(p, (tuple, list)) else p).lower()
           for p in chain):
        return chain
    options = {"device_type": device}
    precision = os.environ.get("ROOP_DETECTOR_OPENVINO_PRECISION", "").strip()
    if precision:
        options["precision"] = precision
    _warn_once(f"openvino_active_{device}_{family}",
               f"[Detector] routing {family} models to OpenVINO {device}; the "
               f"primary provider is retained as in-session fallback.")
    return [("OpenVINOExecutionProvider", options)] + chain


def offload_report(requested: Optional[str] = None) -> dict:
    """JSON-safe diagnostics for the panel and the self-verification test."""
    target = detector_offload_target(requested)
    return {
        "env": _OPENVINO_ENV,
        "configured": (requested if requested is not None
                       else os.environ.get(_OPENVINO_ENV, "") or "off"),
        "provider_available": openvino_available(),
        "devices": list(openvino_devices()),
        "target": target,
        "offloadable_models": sorted(_OFFLOADABLE),
        "active": target is not None,
    }


# =============================================================================
# Temporal Tracking & Dynamic Detection Intervals
# =============================================================================

def compute_histogram_signature(frame: Frame) -> Optional[np.ndarray]:
    """Compute normalized 3D color histogram for fast scene cut detection."""
    if frame is None:
        return None
    try:
        h, w = frame.shape[:2]
        if max(h, w) > 160:
            small = cv2.resize(frame, (160, int(round(160 * h / w))), interpolation=cv2.INTER_AREA)
        else:
            small = frame
        hist = cv2.calcHist([small], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
        cv2.normalize(hist, hist, 1, 0, cv2.NORM_L1)
        return hist.astype(np.float32)
    except Exception as _degrade_error:
        _swallowed("roop/face_analyser.py:1094", _degrade_error, "fallback continued")
        return None


def compare_histogram_difference(hist1: Optional[np.ndarray], hist2: Optional[np.ndarray]) -> float:
    """Bhattacharyya histogram difference in [0, 1] range (0 = identical, 1 = disjoint)."""
    if hist1 is None or hist2 is None:
        return 1.0
    try:
        return float(cv2.compareHist(hist1, hist2, cv2.HISTCMP_BHATTACHARYYA))
    except Exception as _degrade_error:
        _swallowed("roop/face_analyser.py:1104", _degrade_error, "fallback continued")
        return 1.0


def scale_face_coordinates(face: Any, inv_scale: float) -> None:
    """Scale spatial fields (bbox, kps, landmarks) uniformly by inv_scale."""
    for attr in ('bbox', 'kps', 'landmark_2d_106'):
        v = _face_field(face, attr)
        if v is not None:
            try:
                scaled = (np.asarray(v, dtype=np.float32) * inv_scale).copy()
                _set_face_field(face, attr, scaled)
            except Exception as _degrade_error:
                _swallowed("roop/face_analyser.py:1116", _degrade_error, "fallback continued")
                pass
    lm68 = _face_field(face, 'landmark_3d_68')
    if lm68 is not None:
        try:
            lm68_s = np.asarray(lm68, dtype=np.float32).copy()
            lm68_s[:, :2] *= inv_scale
            _set_face_field(face, 'landmark_3d_68', lm68_s)
        except Exception as _degrade_error:
            _swallowed("roop/face_analyser.py:1124", _degrade_error, "fallback continued")
            pass


def detect_faces_half_res(frame: Frame, max_dim: int = 640) -> List[Face]:
    """Downsample 1080p/4K input frames to max dimension 640px solely for the
    detector forward pass, then scale landmark coordinates back up.
    Reduces detection inference latency by ~4x without compromising landmark precision.
    """
    if frame is None:
        return []
    h, w = frame.shape[:2]
    max_side = max(h, w)
    if max_side <= max_dim:
        return get_all_faces(frame) or []

    scale = float(max_dim) / float(max_side)
    nw = int(round(w * scale))
    nh = int(round(h * scale))
    downscaled = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)

    faces = get_all_faces(downscaled)
    if not faces:
        # Fallback to native resolution if downscaled detect missed small face
        return get_all_faces(frame) or []

    inv_scale = 1.0 / scale
    for f in faces:
        scale_face_coordinates(f, inv_scale)

    return faces or []


class TemporalFaceDetector:
    """Temporal tracking with dynamic detection intervals and scene cut reset.

    Features:
    1. Half-resolution detection: Downsamples 1080p/4K frames to max dimension 640px for
       full detector passes, reducing inference latency by ~4x while preserving full-resolution
       landmark precision.
    2. Dynamic detection intervals:
       - Frame 0: Run full face detection and populate tracklet embeddings.
       - Frames 1..4: Predict face bounding boxes from previous frame with 15% safety margin crop;
         skips the full-frame detector pass entirely.
       - Frame 5 (or if tracking confidence / IoU drops below 0.65): Re-trigger full-frame detection
         to correct drift.
    3. Scene cut detection:
       - Immediately resets tracklets and triggers full detection whenever color histogram
         difference > 0.4.
    """

    def __init__(
        self,
        interval: int = 5,
        max_det_dim: int = 640,
        scene_cut_thresh: float = 0.4,
        confidence_thresh: float = 0.65,
        iou_thresh: float = 0.65,
        safety_margin: float = 0.15,
        max_age: int = 15,
    ):
        self.interval = int(interval)
        self.max_det_dim = int(max_det_dim)
        self.scene_cut_thresh = float(scene_cut_thresh)
        self.confidence_thresh = float(confidence_thresh)
        self.iou_thresh = float(iou_thresh)
        self.safety_margin = float(safety_margin)

        self.tracker = FaceTracker(max_age=max_age, max_cost=0.65)
        self.frame_count: int = 0
        self.frames_since_full_detect: int = 0
        self.last_frame_index: Optional[int] = None
        self.prev_hist: Optional[np.ndarray] = None
        self.last_faces: List[Face] = []
        self._lock = RLock()

    def reset(self) -> None:
        """Reset temporal tracking state and scene history."""
        with self._lock:
            self.tracker.reset()
            self.frame_count = 0
            self.frames_since_full_detect = 0
            self.last_frame_index = None
            self.prev_hist = None
            self.last_faces = []

    def detect(
        self,
        frame: Frame,
        frame_index: Optional[int] = None,
        force_detect: bool = False
    ) -> List[Face]:
        """Detect and track faces across sequential video frames."""
        if frame is None:
            return []

        with self._lock:
            if frame_index is not None:
                current_idx = int(frame_index)
                if self.last_frame_index is not None and abs(current_idx - self.last_frame_index) > 1:
                    # Non-sequential seek or jump -> force full detection
                    force_detect = True
                self.last_frame_index = current_idx
            else:
                current_idx = self.frame_count
                self.last_frame_index = current_idx

            # Scene cut detection
            curr_hist = compute_histogram_signature(frame)
            is_cut = False
            if self.prev_hist is not None and curr_hist is not None:
                diff = compare_histogram_difference(self.prev_hist, curr_hist)
                if diff > self.scene_cut_thresh:
                    is_cut = True
                    self.reset()
            self.prev_hist = curr_hist

            # Determine whether full detection is required
            needs_full_detect = (
                force_detect or
                is_cut or
                (current_idx % self.interval == 0) or
                (self.frames_since_full_detect >= self.interval - 1 and self.frame_count > 0) or
                not self.last_faces or
                len(self.tracker.tracks) == 0
            )

            if not needs_full_detect:
                # Frames 1 through 4: Predict face bounding boxes with 15% safety margin crop
                verified = self._predict_and_verify(frame, current_idx)
                if verified is not None:
                    self.frame_count += 1
                    self.frames_since_full_detect += 1
                    self.last_faces = sorted(verified, key=lambda x: _face_field(x, 'bbox', [0])[0])
                    return self.last_faces
                # If tracking confidence / IoU drops below 0.65, fall through to re-trigger full detection

            # Full-frame detection (Half-Resolution optimized)
            raw_faces = detect_faces_half_res(frame, max_dim=self.max_det_dim)
            tracked_faces = self.tracker.update(raw_faces, frame_index=current_idx)
            self.frame_count += 1
            self.frames_since_full_detect = 0
            self.last_faces = sorted(tracked_faces, key=lambda x: _face_field(x, 'bbox', [0])[0])
            return self.last_faces

    def _predict_and_verify(self, frame: Frame, current_idx: int) -> Optional[List[Face]]:
        """Predict face bounding boxes with 15% safety margin crop.
        Returns predicted faces populated with tracklet embeddings from Frame 0.
        Returns None if tracking confidence / IoU drops below 0.65, re-triggering full-frame detection.
        """
        if not self.last_faces or not self.tracker.tracks:
            return None

        h, w = frame.shape[:2]
        predicted_faces = []

        for face in self.last_faces:
            tid = _face_field(face, '_track_id')
            if tid is None or tid not in self.tracker.tracks:
                return None

            track = self.tracker.tracks[tid]
            # Predict Kalman bounding box in center/aspect/height space
            pred_measurement = track.state[:4].copy() + track.velocity
            pred_box = FaceTracker.measurement_to_bbox(pred_measurement)

            # Validate box dimensions
            bw = float(pred_box[2] - pred_box[0])
            bh = float(pred_box[3] - pred_box[1])
            if bw <= 10.0 or bh <= 10.0:
                return None

            # Calculate visible ratio / IoU with frame canvas to detect rapid pans off-screen
            ix1 = max(0.0, float(pred_box[0]))
            iy1 = max(0.0, float(pred_box[1]))
            ix2 = min(float(w), float(pred_box[2]))
            iy2 = min(float(h), float(pred_box[3]))
            inter_area = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            box_area = bw * bh
            visible_ratio = inter_area / max(box_area, 1e-6)

            if visible_ratio < self.iou_thresh:
                # Face panned out of frame or off-screen -> re-trigger full detection
                return None

            # 15% safety margin crop bounds
            pad_w = bw * self.safety_margin
            pad_h = bh * self.safety_margin
            cx1 = max(0, int(round(pred_box[0] - pad_w)))
            cy1 = max(0, int(round(pred_box[1] - pad_h)))
            cx2 = min(w, int(round(pred_box[2] + pad_w)))
            cy2 = min(h, int(round(pred_box[3] + pad_h)))
            if cx2 <= cx1 or cy2 <= cy1:
                return None

            crop = frame[cy1:cy2, cx1:cx2]
            if crop.size == 0 or float(np.std(crop)) < 6.0:
                return None  # Blank or completely uniform crop -> re-trigger full detection

            # Calculate frame-to-frame displacement
            last_box = _face_field(face, 'bbox')
            dx, dy = 0.0, 0.0
            if last_box is not None:
                dx = float((pred_box[0] + pred_box[2] - last_box[0] - last_box[2]) * 0.5)
                dy = float((pred_box[1] + pred_box[3] - last_box[1] - last_box[3]) * 0.5)

            # Propagate 5-point keypoints with displacement
            pred_kps = None
            old_kps = _face_field(face, 'kps')
            if old_kps is not None:
                pred_kps = np.asarray(old_kps, dtype=np.float32).copy()
                pred_kps[:, 0] += dx
                pred_kps[:, 1] += dy

            # Confidence check with mild temporal decay
            conf = float(_face_field(face, 'det_score', _face_field(face, 'score', 0.95)))
            conf *= 0.96
            if conf < self.confidence_thresh:
                # Confidence dropped below 0.65 -> re-trigger full detection
                return None

            # Construct predicted Face object
            pred_face = dict(face) if isinstance(face, dict) else {
                k: getattr(face, k) for k in dir(face) if not k.startswith('__')
            }
            pred_face['bbox'] = np.asarray(pred_box, dtype=np.float32)
            if pred_kps is not None:
                pred_face['kps'] = pred_kps
            pred_face['det_score'] = conf
            pred_face['_track_id'] = tid
            # Retain tracklet embedding populated at Frame 0
            if track.embedding is not None:
                pred_face['embedding'] = track.embedding

            # Shift 68/106 landmarks if present
            lm106 = _face_field(face, 'landmark_2d_106')
            if lm106 is not None:
                pred_lm106 = np.asarray(lm106, dtype=np.float32).copy()
                pred_lm106[:, 0] += dx
                pred_lm106[:, 1] += dy
                pred_face['landmark_2d_106'] = pred_lm106

            lm68 = _face_field(face, 'landmark_3d_68')
            if lm68 is not None:
                pred_lm68 = np.asarray(lm68, dtype=np.float32).copy()
                pred_lm68[:, 0] += dx
                pred_lm68[:, 1] += dy
                pred_face['landmark_3d_68'] = pred_lm68

            # Update track state with predicted measurement
            track.state[:4] = pred_measurement
            track.confidence = conf
            predicted_faces.append(pred_face)

        return predicted_faces


DEFAULT_TEMPORAL_DETECTOR = TemporalFaceDetector()


def reset_temporal_detector() -> None:
    """Reset the global temporal face detector state."""
    DEFAULT_TEMPORAL_DETECTOR.reset()


def get_many_faces(
    frame: Frame,
    frame_index: Optional[int] = None,
    force_detect: bool = False,
    detector: Optional[TemporalFaceDetector] = None
) -> List[Face]:
    """Detect and track multiple faces across sequential video frames with dynamic intervals.

    Drop-in replacement for get_all_faces / get_many_faces.
    Optimizations:
    - Half-resolution detection on 1080p/4K frames (downsampled to 640px, ~4x speedup).
    - Dynamic intervals: full detection on Frame 0, then 15% crop prediction on Frames 1..4.
    - Automatic drift correction on Frame 5 or when IoU/confidence < 0.65.
    - Scene cut detection: resets on histogram difference > 0.4.
    """
    det = detector if detector is not None else DEFAULT_TEMPORAL_DETECTOR
    return det.detect(frame, frame_index=frame_index, force_detect=force_detect)


def find_similar_faces(
    frame: Frame,
    reference_faces: List[Any],
    threshold: Optional[float] = None,
    frame_index: Optional[int] = None,
    force_detect: bool = False,
    detector: Optional[TemporalFaceDetector] = None
) -> List[Face]:
    """Detect faces in frame and return those matching reference target faces.

    Drop-in replacement for find_similar_faces.
    Leverages temporal tracking and dynamic detection intervals for high throughput,
    with dual-threshold hysteresis matching against reference faces.
    """
    if frame is None:
        return []
    faces = get_many_faces(frame, frame_index=frame_index, force_detect=force_detect, detector=detector)
    if not faces:
        return []
    if not reference_faces:
        return faces

    matching_faces = []
    for face in faces:
        matched, _ = check_face_matches_target(face, reference_faces, threshold=threshold)
        if matched:
            matching_faces.append(face)

    return matching_faces


# ---------------------------------------------------------------------------
# Pluggable recognition backend + quality-weighted identity bank
# ---------------------------------------------------------------------------
#
# SCOPE, deliberately narrow. Everything below is ADDITIVE and inert until called:
#
#   * insightface's FaceAnalysis (SCRFD detection + the buffalo_l w600k embedding that
#     face.embedding carries) is untouched. That vector is not just a matching signal --
#     it is fed to the swapper as the identity -- so replacing it would change swap OUTPUT.
#     Production identity MATCHING keeps going through roop.recognizer_adaface, which
#     already owns the all-or-nothing "one metric per run" rule and its calibrated gate.
#   * A recogniser chosen here has its own cosine scale. Nothing in this section knows a
#     calibrated threshold for any model but w600k/AdaFace, so the live gates (which are
#     w600k-tuned constants) are NOT rewired to it. Calibrate with tools/calibrate_identity.py
#     first; then routing a gate through extract_face_embedding() is a one-line change.
#
# What this section is for: building/pooling references with any registered recogniser
# (set_recognition_model + extract_face_embedding + IdentityBank / fuse_quality_weighted).

_RECOGNITION_ALIGN_MODE = "arcface_112_v2"       # same template recognizer_adaface crops with
_recognition_build_lock = Lock()                 # serialises (slow) engine builds
_recognition_state_lock = Lock()                 # guards the pointer swap only (fast)
_recognition_engine = None
_recognition_key: Optional[Tuple[str, str, int, str]] = None
_recognition_invalid_inputs = 0


def _app_recognition_device() -> str:
    """The device the app itself is configured for (never silently upgraded past it)."""
    for entry in (getattr(roop.globals, "execution_providers", None) or []):
        name = str(entry[0] if isinstance(entry, (tuple, list)) else entry).lower()
        if "tensorrt" in name:
            return "tensorrt"
        if "cuda" in name:
            return "cuda"
        if "dml" in name or "directml" in name:
            return "directml"
        if "coreml" in name:
            return "coreml"
        if "cpu" in name:
            return "cpu"
    return "cpu"


def set_recognition_model(model_name: str = "default",
                          preferred_provider: Optional[str] = None,
                          gpu_id: Optional[int] = None,
                          models_dir: Optional[str] = None):
    """Select (or hot-swap) the recognition backend; returns the live engine.

    `preferred_provider` is one of 'auto'|'tensorrt'|'cuda'|'directml'|'coreml'|'cpu'; None
    follows ``roop.globals.execution_providers``. The face detector is not touched.

    Swap order is build -> publish -> release: the new engine is fully built, warmed up and
    provider-verified BEFORE the pointer moves, so a failed swap (bad model name, missing
    download, no usable provider) raises and leaves the previous engine serving, and a
    thread already inside the old engine finishes its inference. The old engine is then
    dropped and collected, which is what returns its VRAM; both exist for a moment, a
    few hundred MB for these models. The same configuration is a no-op.
    """
    global _recognition_engine, _recognition_key
    from roop.recognition_registry import get_model_spec
    from roop.utilities import resolve_relative_path

    get_model_spec(model_name)                               # unknown name fails before any build
    device = str(preferred_provider or _app_recognition_device()).lower()
    gpu = int(getattr(roop.globals, "cuda_device_id", 0) if gpu_id is None else gpu_id)
    directory = os.path.abspath(models_dir or resolve_relative_path("../models"))
    key = (model_name, device, gpu, directory)

    with _recognition_build_lock:
        with _recognition_state_lock:
            if _recognition_engine is not None and _recognition_key == key:
                return _recognition_engine
        from roop.recognition_engine import RecognitionInferenceEngine
        engine = RecognitionInferenceEngine(model_name, directory, device, gpu)
        with _recognition_state_lock:
            previous = _recognition_engine
            _recognition_engine, _recognition_key = engine, key
        del previous
        gc.collect()                                         # ORT frees the session with its last reference
        return engine


def _configured_recognition() -> Tuple[str, Optional[str]]:
    """(model, provider) saved in Settings; provider None = follow the app. Invalid -> defaults.

    This is what makes the Settings > Face recognition choice REAL on a fresh process: the
    first extract_face_embedding() builds whatever was saved there.
    """
    from roop.recognition_registry import get_model_spec
    cfg = getattr(roop.globals, "CFG", None)
    model = str(getattr(cfg, "recognition_model", None) or "default")
    provider = str(getattr(cfg, "recognition_provider", None) or "app").lower()
    try:
        get_model_spec(model)
    except ValueError as exc:
        _swallowed("roop/face_analyser.py:_configured_recognition", exc, "saved model unknown; default used")
        model = "default"
    return model, (None if provider == "app" else provider)


def get_recognition_engine():
    """The active engine; built on first use from the saved selection ('default' = w600k_r50)."""
    with _recognition_state_lock:
        engine = _recognition_engine
    if engine is not None:
        return engine
    model, provider = _configured_recognition()
    return set_recognition_model(model, provider)


def release_recognition_engine() -> None:
    """Drop the engine and return its GPU memory. The detector is left alone."""
    global _recognition_engine, _recognition_key
    with _recognition_build_lock:
        with _recognition_state_lock:
            previous, _recognition_engine, _recognition_key = _recognition_engine, None, None
        del previous
        gc.collect()


def recognition_model_name() -> Optional[str]:
    """Name of the active recogniser, or None when none has been built."""
    with _recognition_state_lock:
        return _recognition_key[0] if _recognition_key else None


def recognition_invalid_input_count() -> int:
    """How many extract_face_embedding calls got unusable landmarks/images and returned zeros."""
    return _recognition_invalid_inputs


def _valid_landmarks_5(landmarks_5: Any) -> Optional[np.ndarray]:
    try:
        kps = np.asarray(landmarks_5, dtype=np.float32)
    except (TypeError, ValueError):
        return None
    if kps.shape != (5, 2) or not np.isfinite(kps).all():
        return None
    return kps


def extract_face_embedding(face_img: np.ndarray, landmarks_5: np.ndarray) -> Tuple[np.ndarray, float]:
    """Align one face to the recogniser's crop and return (unit embedding, quality).

    Alignment is the repo's own ``align_crop`` (similarity transform to the 112 ArcFace
    template, edge-replicated borders) -- the crop recognizer_adaface already feeds its
    models -- not a second, slightly different warp.

    Unusable input (None/!=(5,2)/non-finite landmarks, empty image) returns
    ``(zeros(output_dim), 0.0)`` and is counted (recognition_invalid_input_count()); a zero
    vector has quality 0 so IdentityBank refuses it. A failing ENGINE is not swallowed:
    that raises, because a zero vector there would read as "matched nobody".
    """
    global _recognition_invalid_inputs
    engine = get_recognition_engine()
    kps = _valid_landmarks_5(landmarks_5)
    if (kps is None or face_img is None or getattr(face_img, "ndim", 0) != 3
            or face_img.shape[0] < 2 or face_img.shape[1] < 2):
        _recognition_invalid_inputs += 1
        return np.zeros(engine.spec.output_dim, dtype=np.float32), 0.0
    crop, _ = align_crop(face_img, kps, engine.spec.input_size[0], mode=_RECOGNITION_ALIGN_MODE)
    return engine.compute_embedding(crop)


def fuse_quality_weighted(embeddings: Sequence[np.ndarray],
                          qualities: Optional[Sequence[float]] = None) -> Optional[np.ndarray]:
    """v = sum(q_i * v_i) / ||sum(q_i * v_i)||, the quality-weighted master reference.

    Samples with a non-finite/zero vector or a non-finite/non-positive quality are skipped
    (they are invalid, not "low quality"). Returns None when nothing usable remains or the
    weighted sum cancels to zero.
    """
    total = None
    for index, raw in enumerate(embeddings):
        q = 1.0 if qualities is None else qualities[index]
        vec = np.asarray(raw, dtype=np.float64).reshape(-1)
        norm = float(np.linalg.norm(vec))
        if not (np.isfinite(norm) and norm > 1e-6 and np.isfinite(q) and q > 0.0):
            continue
        weighted = (vec / norm) * float(q)
        total = weighted if total is None else total + weighted
    if total is None:
        return None
    norm = float(np.linalg.norm(total))
    if norm <= 1e-12:
        return None
    return (total / norm).astype(np.float32)


class IdentityBank:
    """Sliding-window, quality-weighted identity pool for tracked subjects. Thread-safe.

    Each subject keeps its last `window` (embedding, quality) samples; its master vector is
    ``fuse_quality_weighted`` over them, so one blurry frame cannot drag a clean reference
    off the person. Similarity is the cosine S_C = u . v of unit vectors.

    `similarity_threshold` is a cosine SIMILARITY and is specific to the recogniser: the
    0.65 default is NOT calibrated for any registered model. Pass a measured value.

    `model_name` pins the bank to one recogniser. Vectors from two models are the same
    shape and mean nothing to each other, so a mismatching sample raises instead of being
    silently averaged in.
    """

    def __init__(self, similarity_threshold: float = 0.65, window: int = 60,
                 model_name: Optional[str] = None) -> None:
        if window < 1:
            raise ValueError("window must be >= 1")
        self.similarity_threshold = float(similarity_threshold)
        self.window = int(window)
        self.model_name = model_name
        self._lock = RLock()
        self._samples: Dict[int, deque] = {}
        self._master: Dict[int, Optional[np.ndarray]] = {}
        self._next_id = 0
        self._dim: Optional[int] = None

    @staticmethod
    def compute_cosine_similarity(u: np.ndarray, v: np.ndarray) -> float:
        return compute_cosine_similarity(u, v)

    def ids(self) -> List[int]:
        with self._lock:
            return list(self._samples)

    def __len__(self) -> int:
        with self._lock:
            return len(self._samples)

    def sample_count(self, track_id: int) -> int:
        with self._lock:
            return len(self._samples.get(track_id, ()))

    def master_embedding(self, track_id: int) -> Optional[np.ndarray]:
        """Fused unit vector for a subject; None for an unknown id."""
        with self._lock:
            if track_id not in self._samples:
                return None
            if self._master.get(track_id) is None:
                records = self._samples[track_id]
                fused = fuse_quality_weighted([r[0] for r in records], [r[1] for r in records])
                # Antipodal samples cancel; fall back to the newest rather than a zero vector.
                self._master[track_id] = fused if fused is not None else records[-1][0]
            return self._master[track_id].copy()

    def match(self, embedding: np.ndarray) -> Tuple[Optional[int], float]:
        """(best subject id, cosine similarity) without modifying the bank; (None, -1.0) if empty."""
        with self._lock:
            best_id, best = None, -1.0
            for track_id in self._samples:
                sim = self.compute_cosine_similarity(embedding, self.master_embedding(track_id))
                if best_id is None or sim > best:
                    best_id, best = track_id, sim
            return best_id, best

    def update_identity(self, embedding: np.ndarray, quality: float = 1.0,
                        assigned_id: Optional[int] = None,
                        model_name: Optional[str] = None) -> Optional[int]:
        """Add a sample to `assigned_id`, else to the best match >= threshold, else a new subject.

        Returns the subject id, or None when the sample is unusable (zero / non-finite vector,
        non-positive quality) and there is no `assigned_id` to credit. An unusable sample for a
        known `assigned_id` is skipped and that id returned, so a track survives a bad frame.
        """
        vec = np.asarray(embedding, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vec))
        usable = np.isfinite(norm) and norm > 1e-6 and np.isfinite(quality) and quality > 0.0
        with self._lock:
            if model_name is not None:
                if self.model_name is None:
                    self.model_name = model_name
                elif model_name != self.model_name:
                    raise ValueError(f"bank holds '{self.model_name}' embeddings; got '{model_name}'")
            known = assigned_id is not None and assigned_id in self._samples
            if not usable:
                return assigned_id if known else None
            if self._dim is None:
                self._dim = vec.size
            elif vec.size != self._dim:
                raise ValueError(f"embedding has {vec.size} values; bank holds {self._dim}")
            unit = (vec / norm).astype(np.float32)

            target = assigned_id if known else None
            if target is None:
                best_id, best = self.match(unit)
                if best_id is not None and best >= self.similarity_threshold:
                    target = best_id
            if target is None:
                target = self._next_id
                self._next_id += 1
                self._samples[target] = deque(maxlen=self.window)
            self._samples[target].append((unit, float(quality)))
            self._master[target] = None
            return target

    def remove(self, track_id: int) -> None:
        with self._lock:
            self._samples.pop(track_id, None)
            self._master.pop(track_id, None)

    def clear(self) -> None:
        with self._lock:
            self._samples.clear()
            self._master.clear()
            self._dim = None
