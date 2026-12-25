"""Versioned, deterministic FaceSet V2 metadata and identity-bank helpers.

The original ``.fsz`` contract is a ZIP containing root-level PNG reference
images.  V2 keeps those exact members and adds ``metadata.json``.  The image
members remain the source of truth for the legacy loader; the metadata is an
index and cached analysis layer, so loading an old archive never requires a
format rewrite and the video path never needs to recompute these measurements.

This module intentionally uses only classical image operations during FaceSet
creation.  It does not create an inference session or add per-video neural
work.  Detector-produced face objects are accepted as dicts or InsightFace
Face instances, keeping the existing extraction and provider paths intact.
"""

from __future__ import annotations
from typing import Any, Optional
from roop.degrade import swallowed as _swallowed

import hashlib
import json
import math
import os
import copy
import re
import tempfile
import zipfile

import cv2
import numpy as np

from roop.identity_detail import (aggregate_detail_representations,
                                   build_detail_representation)
from roop.safe_archive import open_validated_zip, read_member_bounded


FORMAT_NAME = "roop.fsz"
FORMAT_VERSION = 2
METADATA_MEMBER = "metadata.json"
FORMAT_NAME_V3 = "roop.fsz3d"
FORMAT_VERSION_V3 = 3
MANIFEST_V3_MEMBER = "manifest.json"
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_M01_EPS = 1e-10
DEFAULT_MIN_QUALITY = 0.35
# About 1.2 GB decoded: 32 references of 12 megapixels. Compressed-size limits cannot see this.
MAX_REFERENCE_PIXELS = 400_000_000
DEFAULT_MAX_ENTRIES = 32
DEFAULT_MAX_PER_BIN = 6

POSE_BINS = (
    "profile_left",
    "strong_left",
    "left",
    "slight_left",
    "frontal",
    "slight_right",
    "right",
    "strong_right",
    "profile_right",
)
POSE_MATRIX_YAW_BINS = ("left", "center", "right")
POSE_MATRIX_PITCH_BINS = ("down", "center", "up")
POSE_MATRIX_YAW_NAMES = POSE_MATRIX_YAW_BINS
POSE_MATRIX_PITCH_NAMES = POSE_MATRIX_PITCH_BINS
POSE_MATRIX_YAW_EDGES = (-25.0, 25.0)
POSE_MATRIX_PITCH_EDGES = (-15.0, 15.0)
POSE_MATRIX_CELLS = tuple((y, p) for y in POSE_MATRIX_YAW_NAMES
                          for p in POSE_MATRIX_PITCH_NAMES)
POSE_MATRIX_CELLS = tuple(
    (yaw_bin, pitch_bin)
    for yaw_bin in POSE_MATRIX_YAW_BINS
    for pitch_bin in POSE_MATRIX_PITCH_BINS
)
_POSE_MATRIX_YAW_EDGE = 25.0
_POSE_MATRIX_PITCH_EDGE = 15.0

# Absolute motion-blur floor, applied to the native-resolution face crop.
#
# Measured before it was chosen, on the 190 reference images across the 38
# facesets in this install: native-resolution crop variance runs p05 143.6 /
# p50 242.0 / p95 432.3, and a floor of 100 rejects 0.5% of them (1 image).
# On the two existing V2 archives, whose crops are the population this gate
# actually reads, native crop variance is 211-361 and the floor rejects 0 of
# 10. It is a catastrophic-blur floor, not a selectivity knob -- the composite
# `quality.score` gate above already does the grading. Raising it towards 200
# would start rejecting 28% of real material.
DEFAULT_LAPLACIAN_FLOOR = 100.0

# Cosine-similarity floor against the median identity centroid.
#
# RE-MEASURED on the whole 38-archive library (224 detected faces), because the
# first calibration used 10 crops from 2 clean, frontal-ish archives and that
# population was not representative. Full distribution: p01 0.488 / p05 0.723 /
# p50 0.906. Two separable populations sit at the bottom:
#
#   < 0.60   n=4,  face 119-146 px  -- background bystanders in group photos,
#                                      all BELOW the library's p05 face size
#                                      (161 px)
#   0.67-0.71 n=6, face 333-452 px  -- the SUBJECT turned to profile
#
# The widest gap anywhere in the 0.55-0.75 band is 0.591 -> 0.668, exactly
# where those two populations separate, so the floor sits at 0.60.
#
# 0.70 -- the value this gate was first written with -- rejects 10 of 224, and
# 6 of those 10 are large-face profile references of the subject themselves.
# That is actively counterproductive: profile coverage is what the pose bank
# exists to provide, so discarding it degrades exactly the lateral-angle case
# the V2 format was built to improve. Do not raise this back to 0.70 without
# re-measuring; the small-n calibration that produced it is recorded here so
# the mistake is not repeated.
DEFAULT_MIN_IDENTITY_COSINE = 0.60

# A median is only a cluster statistic once there is a cluster. With two
# references the median is their midpoint and both sit equidistant from it, so
# "outlier" is undefined and the gate is skipped rather than guessed.
MIN_ENTRIES_FOR_OUTLIER_REJECTION = 3


def _get(obj, name, default=None):
    if isinstance(obj, dict):
        return obj.get(name, default)
    try:
        return getattr(obj, name, default)
    except Exception as _degrade_error:
        _swallowed("roop/faceset_v2.py:100", _degrade_error, "fallback continued")
        return default


def _array(value, shape=None):
    if value is None:
        return None
    try:
        out = np.asarray(value, dtype=np.float32)
    except (TypeError, ValueError):
        return None
    if out.size == 0 or not np.isfinite(out).all():
        return None
    if shape is not None and out.shape != shape:
        return None
    return out.copy()


def _normalised(value):
    out = _array(value)
    if out is None:
        return None
    out = out.reshape(-1)
    norm = float(np.linalg.norm(out))
    if norm <= 1e-8:
        return None
    return (out / norm).astype(np.float32)


def _json_array(value, decimals=None):
    arr = _array(value)
    if arr is None:
        return None
    if decimals is not None:
        arr = np.round(arr, decimals=decimals)
    return arr.tolist()


def _json_float(value, default=None):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    return value if math.isfinite(value) else default


def _clamp01(value, default=0.0):
    value = _json_float(value, default)
    return max(0.0, min(1.0, value))


def _bbox(face):
    out = _array(_get(face, "bbox"))
    if out is None or out.size != 4:
        return None
    out = out.reshape(4)
    if out[2] <= out[0] or out[3] <= out[1]:
        return None
    return out


def _crop_for_face(image, bbox):
    if image is None or bbox is None:
        return None
    try:
        h, w = image.shape[:2]
        x0 = max(0, min(w - 1, int(math.floor(float(bbox[0])))))
        y0 = max(0, min(h - 1, int(math.floor(float(bbox[1])))))
        x1 = max(x0 + 1, min(w, int(math.ceil(float(bbox[2])))))
        y1 = max(y0 + 1, min(h, int(math.ceil(float(bbox[3])))))
        crop = image[y0:y1, x0:x1]
        return crop.copy() if crop.size else None
    except Exception as _degrade_error:
        _swallowed("roop/faceset_v2.py:172", _degrade_error, "fallback continued")
        return None


def _landmarks_2d(face):
    for name in ("landmark_2d_106", "landmark_2d_68", "landmarks_2d", "kps"):
        value = _array(_get(face, name))
        if value is not None and value.ndim == 2 and value.shape[1] >= 2:
            return value[:, :2].astype(np.float32)
    return None


def _landmarks_68(face):
    for name in ("landmark_2d_68", "landmarks_68"):
        value = _array(_get(face, name))
        if value is not None and value.ndim == 2 and value.shape[0] >= 68 and value.shape[1] >= 2:
            return value[:68, :2].astype(np.float32)
    value = _array(_get(face, "landmark_3d_68"))
    if value is not None and value.ndim == 2 and value.shape[0] >= 68 and value.shape[1] >= 2:
        return value[:68, :2].astype(np.float32)
    return None


def _landmarks_3d(face):
    value = _array(_get(face, "landmark_3d_68"))
    if value is not None and value.ndim == 2 and value.shape[0] >= 68 and value.shape[1] >= 3:
        return value[:68, :3].astype(np.float32)
    return None


def _pose(face):
    """Return ``(pitch, yaw, roll)`` using InsightFace's pose ordering."""
    raw = _array(_get(face, "pose"))
    if raw is not None and raw.size >= 2:
        raw = raw.reshape(-1)
        pitch = _json_float(raw[0], 0.0)
        yaw = _json_float(raw[1], 0.0)
        roll = _json_float(raw[2], 0.0) if raw.size >= 3 else 0.0
        return pitch, yaw, roll
    yaw = _json_float(_get(face, "yaw"), 0.0)
    pitch = _json_float(_get(face, "pitch"), 0.0)
    roll = _json_float(_get(face, "roll"), 0.0)
    return pitch, yaw, roll


def _pose_bin(yaw):
    yaw = _json_float(yaw, 0.0)
    if yaw <= -65.0:
        return "profile_left"
    if yaw <= -45.0:
        return "strong_left"
    if yaw <= -25.0:
        return "left"
    if yaw <= -10.0:
        return "slight_left"
    if yaw < 10.0:
        return "frontal"
    if yaw < 25.0:
        return "slight_right"
    if yaw < 45.0:
        return "right"
    if yaw < 65.0:
        return "strong_right"
    return "profile_right"


def pose_matrix_cell(pose):
    """Map ``(yaw, pitch)`` degrees to a ``(yaw_bin, pitch_bin)`` 3x3 cell."""
    yaw = pitch = None
    if pose is not None:
        try:
            seq = list(pose)
            if len(seq) >= 1:
                yaw = _json_float(seq[0])
            if len(seq) >= 2:
                pitch = _json_float(seq[1])
        except TypeError:
            pass
    if yaw is None or not (-_POSE_MATRIX_YAW_EDGE > yaw or yaw > _POSE_MATRIX_YAW_EDGE):
        yaw_bin = "center"
    elif yaw < -_POSE_MATRIX_YAW_EDGE:
        yaw_bin = "left"
    else:
        yaw_bin = "right"
    if pitch is None or not (-_POSE_MATRIX_PITCH_EDGE > pitch or pitch > _POSE_MATRIX_PITCH_EDGE):
        pitch_bin = "center"
    elif pitch < -_POSE_MATRIX_PITCH_EDGE:
        pitch_bin = "down"
    else:
        pitch_bin = "up"
    return (yaw_bin, pitch_bin)


def pose_matrix_key(cell):
    """Serialize a ``(yaw_bin, pitch_bin)`` cell to its metadata key."""
    yaw_bin, pitch_bin = cell
    return f"{yaw_bin}_{pitch_bin}"


def parse_pose_matrix_key(key):
    """Parse a serialized 3x3 pose matrix key, or return ``None`` if invalid."""
    if not isinstance(key, str):
        return None
    parts = key.split("_")
    if len(parts) != 2:
        return None
    cell = (parts[0], parts[1])
    return cell if cell in POSE_MATRIX_CELLS else None


def _sharpness(crop):
    if crop is None or crop.size == 0:
        return 0.0, 0.0
    try:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (160, 160), interpolation=cv2.INTER_AREA)
        variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        return _clamp01(variance / 350.0), variance
    except Exception as _degrade_error:
        _swallowed("roop/faceset_v2.py:248", _degrade_error, "fallback continued")
        return 0.0, 0.0


def _native_laplacian_variance(crop):
    """Laplacian variance on the crop at its own resolution.

    Deliberately separate from `_sharpness`, which resizes to 160x160 first so
    its 0-1 score is comparable across differently sized references. That
    resize also rescales the variance (the same crops read 148-745 resized
    against 99-513 native), so a threshold calibrated on one scale is wrong on
    the other. This is the value the documented floor is calibrated against.
    """
    if crop is None or getattr(crop, "size", 0) == 0:
        return 0.0
    try:
        gray = crop if crop.ndim == 2 else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        value = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        return value if math.isfinite(value) else 0.0
    except Exception as _degrade_error:
        _swallowed("roop/faceset_v2.py:267", _degrade_error, "fallback continued")
        return 0.0


def _exposure_saturation(crop):
    if crop is None or crop.size == 0:
        return 0.5, 0.5, {}
    try:
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        mean_l = float(gray.mean())
        std_l = float(gray.std())
        exposure = _clamp01(1.0 - abs(mean_l - 0.5) / 0.5)
        saturation_mean = float(hsv[..., 1].mean()) / 255.0
        saturation = _clamp01(1.0 - max(0.0, saturation_mean - 0.72) / 0.28)
        return exposure, saturation, {
            "mean": mean_l, "std": std_l,
            "p10": float(np.percentile(gray, 10)),
            "p50": float(np.percentile(gray, 50)),
            "p90": float(np.percentile(gray, 90)),
            "saturation_mean": saturation_mean,
        }
    except Exception as _degrade_error:
        _swallowed("roop/faceset_v2.py:332", _degrade_error, "fallback continued")
        return 0.5, 0.5, {}


def _appearance(crop):
    if crop is None or crop.size == 0:
        return {
            "luminance": {}, "skin_color_bgr": {}, "local_contrast": 0.0,
            "color_temperature": 1.0, "shadow_fraction": 0.0,
            "highlight_fraction": 0.0,
        }
    try:
        small = cv2.resize(crop, (128, 128), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        ycrcb = cv2.cvtColor(small, cv2.COLOR_BGR2YCrCb)
        y = ycrcb[..., 0].astype(np.float32) / 255.0
        # Conservative skin region. If the crop is monochrome, back off to an
        # elliptical central face region rather than inventing color statistics.
        skin = ((hsv[..., 0] <= 35) & (hsv[..., 1] >= 18)
                & (hsv[..., 2] >= 25) & (ycrcb[..., 1] >= 125)
                & (ycrcb[..., 2] <= 190))
        yy, xx = np.ogrid[:128, :128]
        ellipse = (((xx - 64.0) / 52.0) ** 2 + ((yy - 64.0) / 60.0) ** 2) <= 1.0
        mask = skin & ellipse
        if int(mask.sum()) < 128:
            mask = ellipse
        pixels = small[mask].astype(np.float32)
        luminance = {
            "mean": float(y.mean()), "std": float(y.std()),
            "p10": float(np.percentile(y, 10)),
            "p50": float(np.percentile(y, 50)),
            "p90": float(np.percentile(y, 90)),
        }
        bgr_mean = pixels.mean(axis=0)
        bgr_std = pixels.std(axis=0)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
        local_contrast = _clamp01(float(cv2.Laplacian(gray, cv2.CV_32F).std()) / 48.0)
        b, g, r = [float(v) for v in bgr_mean]
        return {
            "luminance": luminance,
            "skin_color_bgr": {"mean": bgr_mean.tolist(), "std": bgr_std.tolist()},
            "local_contrast": local_contrast,
            "color_temperature": r / max(1.0, b),
            "shadow_fraction": float((y < 0.16).mean()),
            "highlight_fraction": float((y > 0.88).mean()),
        }
    except Exception as _degrade_error:
        _swallowed("roop/faceset_v2.py:378", _degrade_error, "fallback continued")
        return {
            "luminance": {}, "skin_color_bgr": {}, "local_contrast": 0.0,
            "color_temperature": 1.0, "shadow_fraction": 0.0,
            "highlight_fraction": 0.0,
        }


def _proportions(lm68, bbox):
    if lm68 is None or lm68.shape[0] < 68 or bbox is None:
        return {}
    try:
        eye_l = lm68[36:42].mean(axis=0)
        eye_r = lm68[42:48].mean(axis=0)
        mouth_l, mouth_r = lm68[48], lm68[54]
        eye_dist = float(np.linalg.norm(eye_r - eye_l))
        face_w = max(1.0, float(bbox[2] - bbox[0]))
        face_h = max(1.0, float(bbox[3] - bbox[1]))
        eye_mouth = float(np.linalg.norm((eye_l + eye_r) * 0.5 - (mouth_l + mouth_r) * 0.5))
        return {
            "face_width_height": face_w / face_h,
            "eye_distance_face_width": eye_dist / face_w,
            "eye_mouth_distance_face_height": eye_mouth / face_h,
            "mouth_width_face_width": float(np.linalg.norm(mouth_r - mouth_l)) / face_w,
        }
    except Exception as _degrade_error:
        _swallowed("roop/faceset_v2.py:403", _degrade_error, "fallback continued")
        return {}


def _expression(lm68, bbox):
    if lm68 is None or lm68.shape[0] < 68 or bbox is None:
        return {}
    try:
        face_w = max(1.0, float(bbox[2] - bbox[0]))
        eye_l = lm68[36:42]
        eye_r = lm68[42:48]
        eye_width = max(1.0, float(np.linalg.norm(eye_l[3] - eye_l[0])))
        eye_width_r = max(1.0, float(np.linalg.norm(eye_r[3] - eye_r[0])))
        eye_open = (float(np.linalg.norm(eye_l[1] - eye_l[5]))
                    + float(np.linalg.norm(eye_l[2] - eye_l[4]))) / (2.0 * eye_width)
        eye_open_r = (float(np.linalg.norm(eye_r[1] - eye_r[5]))
                      + float(np.linalg.norm(eye_r[2] - eye_r[4]))) / (2.0 * eye_width_r)
        mouth_width = max(1.0, float(np.linalg.norm(lm68[54] - lm68[48])))
        mouth_open = float(np.linalg.norm(lm68[51] - lm68[57])) / mouth_width
        smile = mouth_width / face_w
        return {
            "eye_open_score": _clamp01((eye_open + eye_open_r) / 0.55),
            "mouth_open_score": _clamp01(mouth_open / 0.75),
            "smile_width_score": _clamp01(smile / 0.42),
            "descriptor": [float(eye_open), float(eye_open_r), float(mouth_open), float(smile)],
        }
    except Exception as _degrade_error:
        _swallowed("roop/faceset_v2.py:429", _degrade_error, "fallback continued")
        return {}


def _identity_detail_crop(image, face, fallback):
    """Return a canonical source crop for V2 detail extraction when possible."""
    kps = _array(_get(face, "kps"))
    if image is not None and kps is not None and kps.shape == (5, 2):
        try:
            from roop.face_util import align_crop
            aligned, _ = align_crop(image, kps, 128, mode="arcface")
            if aligned is not None and aligned.size:
                return aligned
        except Exception as _degrade_error:
            _swallowed("roop/faceset_v2.py:442", _degrade_error, "fallback continued")
            pass
    return fallback


def _identity_details(crop, sharp_score, image=None, face=None):
    """Cache a compact high-frequency map and candidate detail masks.

    These are deliberately candidates, never definitive mole/scar labels. A
    later consumer can compare them across selected references without adding a
    neural call to the video path.
    """
    if crop is None or crop.size == 0:
        return {"descriptor_shape": [16, 16], "descriptor": [], "mask": [], "candidates": []}
    try:
        detail_crop = _identity_detail_crop(image, face, crop)
        gray = cv2.cvtColor(cv2.resize(detail_crop, (64, 64), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
        base = cv2.GaussianBlur(gray, (0, 0), 2.0)
        residual = gray - base
        magnitude = np.abs(residual)
        descriptor = cv2.resize(magnitude, (16, 16), interpolation=cv2.INTER_AREA)
        descriptor = np.clip(descriptor / 32.0, 0.0, 1.0)
        threshold = float(np.percentile(magnitude[4:-4, 4:-4], 92.0)) if magnitude.size else 0.0
        mask = (magnitude >= max(5.0, threshold)).astype(np.uint8)
        candidates = []
        work = magnitude.copy()
        for _ in range(8):
            y, x = np.unravel_index(int(np.argmax(work)), work.shape)
            value = float(work[y, x])
            if value < max(5.0, threshold):
                break
            if x < 5 or y < 5 or x >= 59 or y >= 59:
                work[max(0, y - 5):min(64, y + 6), max(0, x - 5):min(64, x + 6)] = 0
                continue
            patch = residual[y - 3:y + 4, x - 3:x + 4]
            candidates.append({
                "position": [round(float(x) / 63.0, 5), round(float(y) / 63.0, 5)],
                "confidence": round(_clamp01(value / 32.0) * _clamp01(sharp_score + 0.25), 5),
                "polarity": "dark" if float(patch.mean()) < 0.0 else "light",
                "mask": (np.abs(patch) >= max(3.0, value * 0.35)).astype(np.uint8).tolist(),
            })
            work[max(0, y - 5):min(64, y + 6), max(0, x - 5):min(64, x + 6)] = 0
        representation = build_detail_representation(detail_crop, sharp_score)
        return {
            "descriptor_shape": [16, 16],
            "descriptor": np.round(descriptor, 5).tolist(),
            "mask_shape": [64, 64],
            "mask": mask.tolist(),
            "candidates": candidates,
            "high_frequency": representation,
        }
    except Exception as _degrade_error:
        _swallowed("roop/faceset_v2.py:493", _degrade_error, "fallback continued")
        return {"descriptor_shape": [16, 16], "descriptor": [], "mask": [], "candidates": []}


def _entry(face, image, source_index):
    bbox = _bbox(face)
    crop = _crop_for_face(image, bbox)
    # A freshly uploaded single-face source may retain only the cropped gallery
    # thumbnail in `ui_input_thumbs`, while its detector bbox is expressed in
    # the original frame. The image is still valid reference material; use the
    # whole stored crop for appearance/detail scoring instead of rejecting it
    # because the old coordinate space is unavailable.
    if crop is None and image is not None and getattr(image, "size", 0):
        crop = image
    lm2d = _landmarks_2d(face)
    lm68 = _landmarks_68(face)
    lm3d = _landmarks_3d(face)
    pitch, yaw, roll = _pose(face)
    pose_bin = _pose_bin(yaw)
    pose_cell = pose_matrix_key(pose_matrix_cell((yaw, pitch)))
    raw_embedding = _array(_get(face, "embedding"))
    normalized = _normalised(_get(face, "normed_embedding"))
    if normalized is None:
        normalized = _normalised(raw_embedding)
    embedding_space_id = _recognition_space_id(face)
    sharp_score, sharp_var = _sharpness(crop)
    laplacian_variance = _native_laplacian_variance(crop)
    exposure_score, saturation_score, luminance = _exposure_saturation(crop)
    appearance = _appearance(crop)
    face_px = 0.0 if bbox is None else min(float(bbox[2] - bbox[0]), float(bbox[3] - bbox[1]))
    detector_conf = _clamp01(_get(face, "det_score", 0.0))
    explicit_lm_conf = _get(face, "landmark_confidence", None)
    landmark_conf = (_clamp01(explicit_lm_conf) if explicit_lm_conf is not None
                     else (1.0 if lm68 is not None or (lm2d is not None and lm2d.shape[0] >= 5) else 0.0))
    explicit_occ = _get(face, "occlusion", _get(face, "occlusion_score", None))
    occlusion = _clamp01(explicit_occ, 0.75) if explicit_occ is not None else 0.75
    face_size_score = _clamp01((face_px - 48.0) / 176.0)
    quality_parts = {
        "face_size": face_size_score,
        "sharpness": sharp_score,
        "blur": 1.0 - sharp_score,
        "detector_confidence": detector_conf,
        "landmark_confidence": landmark_conf,
        "exposure": exposure_score,
        "saturation": saturation_score,
        "occlusion": occlusion,
    }
    weights = {"face_size": 0.20, "sharpness": 0.22, "detector_confidence": 0.18,
               "landmark_confidence": 0.13, "exposure": 0.11, "saturation": 0.06,
               "occlusion": 0.10}
    quality = sum(quality_parts[key] * weight for key, weight in weights.items())
    return {
        "source_index": int(source_index),
        "reference_member": "",
        "pose_bin": pose_bin,
        "pose_cell": pose_cell,
        "identity": {
            "embedding_space_id": embedding_space_id,
            "arcface_embedding": _json_array(raw_embedding),
            "embedding": _json_array(raw_embedding),
            "normalized_embedding": _json_array(normalized),
            "quality_confidence": round(float(quality), 6),
        },
        "geometry": {
            "bbox": _json_array(bbox),
            "yaw": round(float(yaw), 5),
            "pitch": round(float(pitch), 5),
            "roll": round(float(roll), 5),
            "landmarks_68": _json_array(lm68),
            "landmarks_68_3d": _json_array(lm3d),
            "landmarks_2d": _json_array(lm2d),
            "face_scale": {"pixels": round(face_px, 5),
                            "relative_height": round(face_px / max(1.0, float(image.shape[0])) if image is not None else 0.0, 6),
                            "relative_width": round(face_px / max(1.0, float(image.shape[1])) if image is not None else 0.0, 6)},
            "facial_proportions": _proportions(lm68, bbox),
        },
        "quality": {**{key: round(float(value), 6) for key, value in quality_parts.items()},
                    "sharpness_variance": round(float(sharp_var), 5),
                    "laplacian_variance": round(float(laplacian_variance), 5),
                    "face_pixels": round(face_px, 5),
                    "score": round(float(quality), 6)},
        "appearance": appearance,
        "expression": _expression(lm68, bbox),
        "identity_details": _identity_details(crop, sharp_score, image=image, face=face),
    }


def _recognition_space_id(face):
    value = _get(face, "embedding_space_id")
    if value is None:
        value = _get(face, "_normed_embedding_space_id")
    if value is None:
        return None
    if not isinstance(value, str) or not _HEX64_RE.fullmatch(value):
        raise ValueError("FaceSet recognition embedding namespace is invalid")
    from roop.recognition_registry import RECOGNITION_REGISTRY
    if value not in {spec.embedding_space_id for spec in RECOGNITION_REGISTRY.values()}:
        raise ValueError("FaceSet recognition embedding namespace is not registered")
    return value


def _embedding(entry):
    return _normalised((entry.get("identity") or {}).get("normalized_embedding"))


def _cosine_distance(a, b):
    a, b = _normalised(a), _normalised(b)
    if a is None or b is None or a.shape != b.shape:
        return None
    return float(1.0 - np.dot(a, b))


def _image_bytes(image):
    if image is None or not hasattr(image, "size") or image.size == 0:
        raise ValueError("reference image is empty")
    ok, encoded = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise ValueError("could not encode reference image")
    return bytes(encoded)


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def _reject_blurred(entries, laplacian_floor):
    """Drop references below the absolute motion-blur floor.

    Returns ``(kept_indices, rejections)``. Runs before identity clustering so
    a smeared frame cannot drag the median centroid it would then be measured
    against.
    """
    kept, rejected = [], []
    for i, entry in enumerate(entries):
        variance = float((entry.get("quality") or {}).get("laplacian_variance", 0.0))
        if variance < laplacian_floor:
            rejected.append({"index": int(i), "reason": "motion_blur",
                             "laplacian_variance": round(variance, 5),
                             "threshold": round(float(laplacian_floor), 5)})
        else:
            kept.append(i)
    return kept, rejected


def _reject_identity_outliers(entries, candidates, min_cosine):
    """Drop references whose identity disagrees with the primary cluster.

    The reference is the per-component MEDIAN of the candidate embeddings, not
    their mean: the mean is dragged by the very outlier being looked for, so a
    single wrong-person frame in a small bank can pull the centroid far enough
    towards itself to survive its own test. The median is not.
    """
    kept, rejected = [], []
    vectors = {i: _embedding(entries[i]) for i in candidates}
    usable = [i for i in candidates if vectors[i] is not None]
    if len(usable) < MIN_ENTRIES_FOR_OUTLIER_REJECTION:
        return list(candidates), []
    sizes = {vectors[i].shape for i in usable}
    if len(sizes) != 1:
        # Mixed embedding widths cannot be clustered; leave selection to the
        # quality gate rather than rejecting on an incomparable measurement.
        return list(candidates), []
    centroid = _normalised(np.median(np.stack([vectors[i] for i in usable]), axis=0))
    if centroid is None:
        return list(candidates), []
    for i in candidates:
        vector = vectors[i]
        if vector is None:
            # No embedding to disagree with; the quality gate still governs it.
            kept.append(i)
            continue
        similarity = float(np.dot(centroid, vector))
        if similarity < min_cosine:
            rejected.append({"index": int(i), "reason": "identity_outlier",
                             "cosine_similarity": round(similarity, 6),
                             "threshold": round(float(min_cosine), 6)})
        else:
            kept.append(i)
    if not kept:
        # Every reference disagreed with the median, which means the median is
        # not describing a cluster. Refusing the whole set on that basis would
        # be a worse answer than declining to reject.
        return list(candidates), []
    return kept, rejected


def _select_candidates(entries, min_quality, max_entries, max_per_bin, allowed=None):
    valid = []
    rejected = []
    allowed = range(len(entries)) if allowed is None else allowed
    for i in allowed:
        entry = entries[i]
        q = float((entry.get("quality") or {}).get("score", 0.0))
        face_px = float((entry.get("quality") or {}).get("face_pixels", 0.0))
        if q < min_quality or face_px < 32.0:
            rejected.append({"index": int(i), "reason": "quality", "score": round(q, 6)})
        else:
            valid.append(i)
    if not valid:
        raise ValueError("no reference image met the FaceSet V2 quality threshold")

    by_bin = {name: [] for name in POSE_BINS}
    for i in sorted(valid, key=lambda j: (-float(entries[j]["quality"]["score"]), j)):
        bin_name = entries[i].get("pose_bin", "frontal")
        bucket = by_bin.setdefault(bin_name, [])
        if len(bucket) >= max_per_bin:
            rejected.append({"index": int(i), "reason": "pose_bin_full",
                             "pose_bin": bin_name,
                             "score": round(float(entries[i]["quality"]["score"]), 6)})
            continue
        emb = _embedding(entries[i])
        if emb is not None and any(
            _cosine_distance(emb, _embedding(entries[j])) is not None
            and _cosine_distance(emb, _embedding(entries[j])) < 0.08
            for j in bucket
        ):
            rejected.append({"index": int(i), "reason": "near_duplicate",
                             "pose_bin": bin_name,
                             "score": round(float(entries[i]["quality"]["score"]), 6)})
            continue
        bucket.append(i)

    chosen = []
    while len(chosen) < max_entries:
        added = False
        for bin_name in POSE_BINS:
            bucket = by_bin.get(bin_name) or []
            if bucket and len(chosen) < max_entries:
                chosen.append(bucket.pop(0))
                added = True
        if not added:
            break
    for bin_name, leftover in by_bin.items():
        for i in leftover:
            rejected.append({"index": int(i), "reason": "max_entries",
                             "pose_bin": bin_name,
                             "score": round(float(entries[i]["quality"]["score"]), 6)})
    return chosen[:max_entries], rejected


def _dermal_patch(entries):
    """Pick the sharpest, highest-resolution frontal reference's detail map."""
    def rank(index):
        quality = entries[index].get("quality") or {}
        return (float(quality.get("laplacian_variance", 0.0)),
                float(quality.get("face_pixels", 0.0)),
                -index)

    usable = [
        index for index in range(len(entries))
        if ((entries[index].get("identity_details") or {}).get("high_frequency") or {}).get("residual_q")
    ]
    if not usable:
        return {}

    tiers = (
        ([i for i in usable if entries[i].get("pose_cell") == "center_center"], True, "pose_cell_center"),
        ([i for i in usable if (entries[i].get("pose_cell") or "").startswith("center_")], True, "yaw_center"),
        (usable, False, "none"),
    )
    for pool, is_frontal, basis in tiers:
        if not pool:
            continue
        index = sorted(pool, key=rank, reverse=True)[0]
        detail = entries[index]["identity_details"]["high_frequency"]
        quality = entries[index].get("quality") or {}
        return {
            "source_index": int(index),
            "is_frontal": is_frontal,
            "frontal_basis": basis,
            "laplacian_variance": round(float(quality.get("laplacian_variance", 0.0)), 5),
            "face_pixels": round(float(quality.get("face_pixels", 0.0)), 5),
            "texture": detail,
            "uv_anchors": _detail_uv_anchors(),
        }
    return {}


def _detail_uv_anchors():
    """Normalized 0-1 UV positions of the 5 landmarks the patch is anchored to.

    `_identity_detail_crop` aligns with ``align_crop(..., 128, mode="arcface")``,
    so the anchors are asked of the project's own `swap_template_points` for
    that exact size. Reconstructing them as ``arcface_dst * 128/112`` is the
    documented trap: 128 takes the ``% 128`` branch, which scales by size/128
    and shifts x by 8, and the naive guess is wrong by 13px at 128 while still
    looking plausible.
    """
    try:
        from roop.face_util import swap_template_points
        points = np.asarray(swap_template_points(128, "arcface"), dtype=np.float32)
        if points.shape != (5, 2) or not np.isfinite(points).all():
            return None
        return {
            "space": "arcface_128",
            "order": ["left_eye", "right_eye", "nose", "left_mouth", "right_mouth"],
            "uv": np.round(points / 128.0, 6).tolist(),
        }
    except Exception as _degrade_error:
        _swallowed("roop/faceset_v2.py:801", _degrade_error, "fallback continued")
        return None


def prepare_faceset_v2(faces, images, source_name="", min_quality=None,
                       max_entries=None, max_per_bin=None,
                       laplacian_floor=None, min_identity_cosine=None):
    """Analyze and select source images, returning ``(metadata, indices)``."""
    min_quality = float(os.environ.get("ROOP_FACESET_V2_MIN_QUALITY", DEFAULT_MIN_QUALITY)
                        if min_quality is None else min_quality)
    max_entries = int(os.environ.get("ROOP_FACESET_V2_MAX_ENTRIES", DEFAULT_MAX_ENTRIES)
                      if max_entries is None else max_entries)
    max_per_bin = int(os.environ.get("ROOP_FACESET_V2_MAX_PER_BIN", DEFAULT_MAX_PER_BIN)
                      if max_per_bin is None else max_per_bin)
    laplacian_floor = float(os.environ.get("ROOP_FACESET_V2_BLUR_FLOOR", DEFAULT_LAPLACIAN_FLOOR)
                            if laplacian_floor is None else laplacian_floor)
    min_identity_cosine = float(
        os.environ.get("ROOP_FACESET_V2_MIN_IDENTITY_COSINE", DEFAULT_MIN_IDENTITY_COSINE)
        if min_identity_cosine is None else min_identity_cosine)
    faces = list(faces or [])
    images = list(images or [])
    entries = []
    for i, image in enumerate(images):
        face = faces[i] if i < len(faces) else (faces[0] if faces else {})
        entries.append(_entry(face, image, i))
    if not entries:
        raise ValueError("FaceSet has no reference images")
    embedding_spaces = {
        (entry.get("identity") or {}).get("embedding_space_id")
        for entry in entries
        if _embedding(entry) is not None
    }
    if len(embedding_spaces) > 1:
        raise ValueError("FaceSet references contain mixed or unknown recognition namespaces")
    embedding_space_id = next(iter(embedding_spaces), None)

    # Pre-screen: motion blur first, then identity outliers against the median
    # of what survives. Both are absolute floors and run before the relative
    # quality/pose selection so a smeared or wrong-person frame can neither win
    # a pose slot nor shift the centroid it is measured against.
    screened, blur_rejected = _reject_blurred(entries, laplacian_floor)
    if not screened:
        raise ValueError(
            "every reference image was below the FaceSet V2 motion-blur floor "
            f"(laplacian variance < {laplacian_floor:g})")
    screened, identity_rejected = _reject_identity_outliers(
        entries, screened, min_identity_cosine)

    chosen, rejected = _select_candidates(
        entries, min_quality, max_entries, max_per_bin, allowed=screened)
    rejected = blur_rejected + identity_rejected + rejected
    selected_entries = [entries[i] for i in chosen]
    pose_bank = {name: [] for name in POSE_BINS}
    pose_bin_members = {}
    for new_index, entry in enumerate(selected_entries):
        entry["source_index"] = int(chosen[new_index])
        entry["reference_member"] = f"{new_index}.png"
        pose_bank.setdefault(entry.get("pose_bin", "frontal"), []).append(new_index)
        cell_key = entry.get("pose_cell") or pose_matrix_key(
            pose_matrix_cell(((entry.get("geometry") or {}).get("yaw"),
                              (entry.get("geometry") or {}).get("pitch"))))
        pose_bin_members.setdefault(cell_key, []).append(new_index)

    pose_bins = {}
    for key in sorted(pose_bin_members):
        parsed_cell = parse_pose_matrix_key(key)
        if parsed_cell is None:
            continue
        members = pose_bin_members[key]
        cell_vectors = []
        cell_weights = []
        for idx in members:
            vector = _embedding(selected_entries[idx])
            if vector is not None:
                cell_vectors.append(vector)
                cell_weights.append(max(0.01, float((selected_entries[idx].get("quality") or {}).get("score", 0.0))))
        centroid = None
        if cell_vectors:
            centroid = _normalised(np.average(np.asarray(cell_vectors), axis=0, weights=np.asarray(cell_weights)))
        pose_bins[key] = {
            "yaw_bin": parsed_cell[0],
            "pitch_bin": parsed_cell[1],
            "members": members,
            "support": len(members),
            "embedding": _json_array(centroid),
        }

    vectors = []
    weights = []
    for entry in selected_entries:
        vector = _embedding(entry)
        if vector is not None:
            vectors.append(vector)
            weights.append(max(0.01, float(entry["quality"]["score"])))
    global_embedding = None
    if vectors:
        global_embedding = np.average(np.asarray(vectors), axis=0, weights=np.asarray(weights))
        global_embedding = _normalised(global_embedding)

    dermal_patch = _dermal_patch(selected_entries)
    descriptor_vectors = []
    detail_vectors = []
    entry_weights = [max(0.01, float((entry.get("quality") or {}).get("score", 0.0)))
                     for entry in selected_entries]
    for entry, weight in zip(selected_entries, entry_weights):
        desc = (entry.get("identity_details") or {}).get("descriptor")
        if desc:
            descriptor_vectors.append((np.asarray(desc, dtype=np.float32), weight))
        detail = (entry.get("identity_details") or {}).get("high_frequency")
        if detail:
            detail_vectors.append((detail, weight))
    global_details = {}
    if descriptor_vectors:
        total_weight = sum(w for _, w in descriptor_vectors)
        global_details = {
            "descriptor_shape": [16, 16],
            "descriptor": np.average(np.asarray([d for d, _ in descriptor_vectors]), axis=0,
                                      weights=np.asarray([w for _, w in descriptor_vectors])).round(5).tolist(),
            "support": len(descriptor_vectors),
            "confidence": round(min(1.0, total_weight / max(1.0, len(selected_entries))), 6),
        }

    persistent_detail = aggregate_detail_representations(
        [item for item, _ in detail_vectors],
        [weight for _, weight in detail_vectors]) if detail_vectors else {}
    global_details["high_frequency"] = persistent_detail

    metadata = {
        "schema": FORMAT_NAME,
        "version": FORMAT_VERSION,
        "embedding_space_id": embedding_space_id,
        "source_name": str(source_name or ""),
        "compatibility": {
            "legacy_root_png_members": True,
            "legacy_fields_preserved": ["faces", "ref_images", "embedding_average", "embeddings_backup", "face_3d", "face_3d_bank", "face_poses"],
        },
        "identity": {
            "embedding_space_id": embedding_space_id,
            "arcface_embedding": _json_array(global_embedding),
            "embedding": _json_array(global_embedding),
            "normalized_embedding": _json_array(global_embedding),
            "mean_embedding": _json_array(global_embedding),
            "aggregation": "quality_weighted_mean_of_pose_specific_embeddings",
        },
        "identity_details": global_details,
        # Spec'd V2 surface. `default_embedding` is the same vector as
        # `identity.normalized_embedding`, hoisted to the top level so a reader
        # needs no knowledge of the nested identity block; `pose_bins` is the
        # 3x3 yaw/pitch matrix; `dermal_patch` is the single sharpest frontal
        # texture. `pose_bank` (the nine-way yaw ladder) is retained unchanged
        # beside them because `final_quality_gate` requires the key and
        # `pose_source_selector` drives runtime selection from `sources`.
        "default_embedding": _json_array(global_embedding),
        "mean_embedding": _json_array(global_embedding),
        "pose_bank": pose_bank,
        "pose_bins": pose_bins,
        "dermal_patch": dermal_patch,
        "sources": selected_entries,
        "rejected": rejected,
        "gates": {
            "laplacian_floor": round(float(laplacian_floor), 5),
            "min_identity_cosine": round(float(min_identity_cosine), 6),
            "min_quality": round(float(min_quality), 6),
            "rejected_motion_blur": len(blur_rejected),
            "rejected_identity_outlier": len(identity_rejected),
        },
        "index": {
            "embedding_metric": "cosine_distance",
            "normalized_embeddings": [_json_array(_embedding(entry)) for entry in selected_entries],
            "reference_members": [entry["reference_member"] for entry in selected_entries],
        },
    }
    return metadata, chosen


def _canonical_json(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _zip_write(zf, name, data):
    info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    info.create_system = 0
    info.external_attr = 0o600 << 16
    zf.writestr(info, data, compresslevel=6)


def write_faceset_v2(path, faceset, images, source_name="", min_quality=None,
                     max_entries=None, max_per_bin=None,
                     laplacian_floor=None, min_identity_cosine=None):
    """Write a V2 archive atomically while retaining root-level PNG members."""
    faces = getattr(faceset, "faces", None) or []
    # V1 loading may have placed the original first embedding in
    # `embeddings_backup` before replacing face[0].embedding with its legacy
    # average. Recover that pose-specific value for V2 serialization without
    # mutating the live FaceSet or changing the old runtime path.
    if faces and getattr(faceset, "embeddings_backup", None) is not None:
        if isinstance(faces[0], dict):
            first = dict(faces[0])
        else:
            try:
                first = type(faces[0])(faces[0])
            except Exception as _degrade_error:
                _swallowed("roop/faceset_v2.py:964", _degrade_error, "fallback continued")
                first = copy.copy(faces[0])
        try:
            first["embedding"] = np.asarray(faceset.embeddings_backup).copy()
            faces = [first] + list(faces[1:])
        except Exception as _degrade_error:
            _swallowed("roop/faceset_v2.py:969", _degrade_error, "fallback continued")
            pass
    metadata, selected = prepare_faceset_v2(
        faces, images, source_name=source_name, min_quality=min_quality,
        max_entries=max_entries, max_per_bin=max_per_bin,
        laplacian_floor=laplacian_floor, min_identity_cosine=min_identity_cosine)
    encoded_images = [_image_bytes(images[i]) for i in selected]
    metadata["integrity"] = {
        "sha256": {f"{j}.png": _sha256(data) for j, data in enumerate(encoded_images)},
    }
    metadata_bytes = _canonical_json(metadata)
    parent = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(parent, exist_ok=True)
    fd, temp_path = tempfile.mkstemp(prefix=".faceset-v2-", suffix=".fsz", dir=parent)
    os.close(fd)
    try:
        with zipfile.ZipFile(temp_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            _zip_write(zf, METADATA_MEMBER, metadata_bytes)
            for i, data in enumerate(encoded_images):
                _zip_write(zf, f"{i}.png", data)
        os.replace(temp_path, path)
    except Exception:
        try:
            os.remove(temp_path)
        except OSError:
            pass
        raise
    return metadata


def validate_metadata(metadata):
    """Validate a decoded metadata object and return a compact report."""
    try:
        return _validate_metadata(metadata)
    except (AttributeError, KeyError, OverflowError, TypeError) as exc:
        raise ValueError("FaceSet metadata has a field of the wrong type") from exc


def _validate_metadata(metadata):
    if not isinstance(metadata, dict):
        raise ValueError("FaceSet metadata is not an object")
    if metadata.get("schema") != FORMAT_NAME:
        raise ValueError("unsupported FaceSet schema")
    if int(metadata.get("version", -1)) != FORMAT_VERSION:
        raise ValueError(f"unsupported FaceSet version: {metadata.get('version')}")
    top_space = metadata.get("embedding_space_id")
    if top_space is not None and (not isinstance(top_space, str) or not _HEX64_RE.fullmatch(top_space)):
        raise ValueError("FaceSet recognition embedding namespace is invalid")
    sources = metadata.get("sources")
    if not isinstance(sources, list) or not sources:
        raise ValueError("FaceSet metadata has no sources")
    members = []
    source_spaces = set()
    for source in sources:
        if not isinstance(source, dict):
            raise ValueError("FaceSet source entry is not an object")
        source_space = (source.get("identity") or {}).get("embedding_space_id")
        if source_space is not None:
            if not isinstance(source_space, str) or not _HEX64_RE.fullmatch(source_space):
                raise ValueError("FaceSet source recognition embedding namespace is invalid")
            source_spaces.add(source_space)
            if top_space is not None and source_space != top_space:
                raise ValueError("FaceSet source recognition namespace differs from the archive")
        member = source.get("reference_member")
        if not isinstance(member, str) or os.path.basename(member) != member or not member.endswith(".png"):
            raise ValueError("FaceSet source member is unsafe")
        members.append(member)
    if len(set(members)) != len(members):
        raise ValueError("FaceSet source members are duplicated")
    if len(source_spaces) > 1:
        raise ValueError("FaceSet sources contain mixed recognition namespaces")
    if top_space is not None and source_spaces and source_spaces != {top_space}:
        raise ValueError("FaceSet archive recognition namespace does not match its sources")
    index_block = metadata.get("index")
    if index_block is not None:
        if not isinstance(index_block, dict):
            raise ValueError("FaceSet index metadata is not an object")
        ref_members = index_block.get("reference_members")
        if ref_members is not None:
            if not isinstance(ref_members, list):
                raise ValueError("FaceSet index reference_members is not a list")
            for member in ref_members:
                if (not isinstance(member, str)
                        or not member
                        or os.path.basename(member) != member
                        or member in (".", "..")
                        or "/" in member or "\\" in member
                        or not member.endswith(".png")):
                    raise ValueError("FaceSet index reference member is unsafe")
    for source in sources:
        geometry = source.get("geometry") or {}
        bbox = geometry.get("bbox")
        if bbox is not None:
            try:
                values = [float(v) for v in bbox]
                if len(values) != 4 or not np.isfinite(values).all() or values[2] <= values[0] or values[3] <= values[1]:
                    raise ValueError("FaceSet source bbox is invalid")
            except (TypeError, ValueError) as exc:
                raise ValueError("FaceSet source bbox is invalid") from exc
        for key in ("yaw", "pitch", "roll"):
            if geometry.get(key) is not None and _json_float(geometry.get(key)) is None:
                raise ValueError(f"FaceSet source {key} is invalid")
        detail = (source.get("identity_details") or {}).get("high_frequency")
        if detail:
            shape = detail.get("shape")
            if detail.get("schema") != "roop.identity_detail.v1" or shape != [64, 64]:
                raise ValueError("FaceSet identity detail representation is invalid")
            expected = 64 * 64
            for key in ("residual_q", "confidence_q", "mask_q"):
                values = detail.get(key)
                if not isinstance(values, list) or len(values) != expected:
                    raise ValueError("FaceSet identity detail channel is invalid")
    global_detail = (metadata.get("identity_details") or {}).get("high_frequency")
    if global_detail:
        if global_detail.get("schema") != "roop.identity_detail.v1" or global_detail.get("shape") != [64, 64]:
            raise ValueError("FaceSet global identity detail representation is invalid")
        for key in ("residual_q", "confidence_q", "mask_q"):
            values = global_detail.get(key)
            if not isinstance(values, list) or len(values) != 64 * 64:
                raise ValueError("FaceSet global identity detail channel is invalid")
    pose_bank = metadata.get("pose_bank") or {}
    if not isinstance(pose_bank, dict):
        raise ValueError("FaceSet pose bank is not an object")
    for indexes in pose_bank.values():
        if not isinstance(indexes, list) or any(not isinstance(i, int) or i < 0 or i >= len(sources) for i in indexes):
            raise ValueError("FaceSet pose bank index is invalid")

    pose_bins = metadata.get("pose_bins")
    if pose_bins is not None:
        if not isinstance(pose_bins, dict):
            raise ValueError("FaceSet pose bins is not an object")
        for key, cell in pose_bins.items():
            parsed_cell = parse_pose_matrix_key(key)
            if parsed_cell is None or not isinstance(cell, dict):
                raise ValueError(f"FaceSet pose bin key is invalid: {key!r}")
            if (cell.get("yaw_bin"), cell.get("pitch_bin")) != parsed_cell:
                raise ValueError(f"FaceSet pose bin coordinates mismatch: {key!r}")
            cell_members = cell.get("members")
            if (not isinstance(cell_members, list)
                    or any(not isinstance(i, int) or i < 0 or i >= len(sources) for i in cell_members)):
                raise ValueError(f"FaceSet pose bin members are invalid: {key!r}")
            if cell.get("embedding") is not None and _normalised(cell.get("embedding")) is None:
                raise ValueError(f"FaceSet pose bin embedding is invalid: {key!r}")

    # The three keys below are optional: V2 archives written before they
    # existed (and `migrate_legacy_fsz` output from those builds) stay valid,
    # so they are checked for shape only when present.
    default_embedding = metadata.get("default_embedding")
    if default_embedding is not None and _normalised(default_embedding) is None:
        raise ValueError("FaceSet default embedding is invalid")

    mean_embedding = metadata.get("mean_embedding")
    if mean_embedding is not None and _normalised(mean_embedding) is None:
        raise ValueError("FaceSet mean embedding is invalid")

    dermal = metadata.get("dermal_patch")
    if dermal:
        if not isinstance(dermal, dict):
            raise ValueError("FaceSet dermal patch is not an object")
        index = dermal.get("source_index")
        if not isinstance(index, int) or index < 0 or index >= len(sources):
            raise ValueError("FaceSet dermal patch source index is invalid")
        texture = dermal.get("texture") or {}
        if texture.get("schema") != "roop.identity_detail.v1" or texture.get("shape") != [64, 64]:
            raise ValueError("FaceSet dermal patch texture is invalid")
        for key in ("residual_q", "confidence_q", "mask_q"):
            values = texture.get(key)
            if not isinstance(values, list) or len(values) != 64 * 64:
                raise ValueError("FaceSet dermal patch channel is invalid")
        anchors = dermal.get("uv_anchors")
        if anchors is not None:
            uv = _array((anchors or {}).get("uv"))
            if uv is None or uv.shape != (5, 2):
                raise ValueError("FaceSet dermal patch UV anchors are invalid")

    hashes = ((metadata.get("integrity") or {}).get("sha256") or {})
    if not isinstance(hashes, dict):
        raise ValueError("FaceSet integrity metadata is invalid")
    for member, digest in hashes.items():
        if member not in members or not isinstance(digest, str) or len(digest) != 64:
            raise ValueError("FaceSet checksum metadata is invalid")
    return {"version": FORMAT_VERSION, "sources": len(sources), "members": tuple(members),
            "embedding_space_id": top_space or next(iter(source_spaces), None)}


def _reject_json_constant(token):
    raise ValueError(f"FaceSet JSON contains non-finite value: {token}")


def _finite_f64(value):
    arr = np.asarray(value, dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ValueError("nonfinite input")
    return arr


def _unit_f64(value):
    arr = _finite_f64(value)
    scale = float(np.max(np.abs(arr))) if arr.size else 0.0
    if scale == 0.0:
        raise ValueError("zero vector")
    arr = arr / scale
    return arr / float(np.linalg.norm(arr))


def weighted_unit_mean(vectors, weights):
    """M01 float64 weighted spherical centroid returning ``(unit_vec, n_eff)``."""
    vecs = _finite_f64(vectors)
    q = _finite_f64(weights)
    if q.ndim != 1 or q.size == 0 or np.any(q < 0.0):
        raise ValueError("invalid weights")
    q_max = float(np.max(q))
    if q_max <= 0.0:
        raise ValueError("zero-sum weights")
    if vecs.ndim != 2 or vecs.shape[0] != q.shape[0] or vecs.shape[1] == 0:
        raise ValueError("vectors and weights shape mismatch")
    norms = np.linalg.norm(vecs, axis=1)
    if not np.allclose(norms, 1.0, atol=_M01_EPS, rtol=0.0):
        raise ValueError("non-unit vector")
    q_scaled = q / q_max
    p = q_scaled / float(np.sum(q_scaled))
    v = p @ vecs
    if float(np.linalg.norm(v)) <= _M01_EPS:
        raise ValueError("antipodal cancellation")
    n_eff = float(1.0 / np.dot(p, p))
    return _unit_f64(v), n_eff


def validate_v3_manifest(manifest, *, expected_namespace=None, expected_members=None):
    """Validate a decoded V3 (``.fsz3d``) manifest dict and return a summary report."""
    if not isinstance(manifest, dict):
        raise ValueError("FaceSet V3 manifest is not an object")
    if manifest.get("schema") != FORMAT_NAME_V3:
        raise ValueError("unsupported FaceSet V3 schema")
    version = manifest.get("version")
    if type(version) is not int or version != FORMAT_VERSION_V3:
        raise ValueError(f"unsupported FaceSet V3 version: {version!r}")

    geometry_tier = manifest.get("geometry_tier")
    if geometry_tier != "none":
        raise ValueError(f"unsupported FaceSet V3 geometry_tier: {geometry_tier!r}")

    if manifest.get("scope") != "local-only":
        raise ValueError("FaceSet V3 manifest requires scope 'local-only'")

    namespace = manifest.get("embedding_namespace")
    if not isinstance(namespace, dict):
        raise ValueError("FaceSet V3 manifest requires embedding_namespace")
    model_id = namespace.get("model_id")
    output_dim = namespace.get("output_dim")
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("FaceSet V3 embedding_namespace.model_id is required")
    if type(output_dim) is not int or output_dim <= 0:
        raise ValueError("FaceSet V3 embedding_namespace.output_dim must be a positive int")
    if expected_namespace is not None:
        exp_model = expected_namespace["model_id"] if isinstance(expected_namespace, dict) else expected_namespace.name
        exp_dim = expected_namespace["output_dim"] if isinstance(expected_namespace, dict) else expected_namespace.output_dim
        if model_id != exp_model:
            raise ValueError(
                f"FaceSet V3 embedding namespace model_id mismatch: expected {exp_model!r}, got {model_id!r}"
            )
        if output_dim != exp_dim:
            raise ValueError(
                f"FaceSet V3 embedding namespace output_dim mismatch: expected {exp_dim}, got {output_dim}"
            )

    for emb_key in ("default_embedding", "mean_embedding"):
        vec = manifest.get(emb_key)
        if vec is not None:
            try:
                arr = np.asarray(vec, dtype=np.float64)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"FaceSet V3 {emb_key} is invalid") from exc
            if arr.ndim != 1 or arr.shape[0] != output_dim or not np.isfinite(arr).all():
                raise ValueError(
                    f"FaceSet V3 {emb_key} dimension or value mismatch (expected {output_dim})"
                )

    integrity = manifest.get("integrity")
    members = integrity.get("members") if isinstance(integrity, dict) else None
    if not isinstance(members, dict):
        raise ValueError("FaceSet V3 manifest requires integrity.members object")
    for member, entry in members.items():
        if (not isinstance(member, str) or not member or member == MANIFEST_V3_MEMBER
                or "\\" in member or member.startswith("/")
                or any(ord(c) < 0x20 or ord(c) == 0x7F for c in member)
                or any(part in ("", ".", "..") for part in member.split("/"))):
            raise ValueError(f"FaceSet V3 member name is invalid: {member!r}")
        if not isinstance(entry, dict):
            raise ValueError(f"FaceSet V3 integrity entry is invalid for {member!r}")
        size = entry.get("size")
        digest = entry.get("sha256")
        if type(size) is not int or size < 0:
            raise ValueError(f"FaceSet V3 integrity size is invalid for {member!r}")
        if not isinstance(digest, str) or not _HEX64_RE.match(digest):
            raise ValueError(f"FaceSet V3 integrity sha256 is invalid for {member!r}")

    if expected_members is not None:
        expected_list = list(expected_members)
        expected_set = set(expected_list)
        if len(expected_list) != len(expected_set):
            raise ValueError("FaceSet V3 archive contains duplicate entries")
        declared_set = set(members.keys())
        missing = sorted(declared_set - expected_set)
        extra = sorted(expected_set - declared_set)
        if missing:
            raise ValueError(f"FaceSet V3 manifest references missing member(s): {missing}")
        if extra:
            raise ValueError(f"FaceSet V3 archive contains undeclared member(s): {extra}")

    return {
        "schema": FORMAT_NAME_V3,
        "version": FORMAT_VERSION_V3,
        "geometry_tier": geometry_tier,
        "embedding_namespace": {"model_id": model_id, "output_dim": output_dim},
        "members": tuple(sorted(members.keys())),
    }


def _parse_v3_from_zip(zf, *, expected_namespace=None):
    infos = zf.infolist()
    raw_names = [info.filename for info in infos]
    if len(raw_names) != len(set(raw_names)):
        raise ValueError("FaceSet V3 archive contains duplicate entries")
    if any(info.is_dir() for info in infos):
        raise ValueError("FaceSet V3 archive must not contain directory entries")
    if MANIFEST_V3_MEMBER not in raw_names:
        raise ValueError(f"FaceSet V3 archive missing {MANIFEST_V3_MEMBER}")
    manifest_bytes = read_member_bounded(zf, zf.getinfo(MANIFEST_V3_MEMBER))
    manifest = json.loads(manifest_bytes.decode("utf-8"), parse_constant=_reject_json_constant)
    if manifest_bytes != _canonical_json(manifest):
        raise ValueError("FaceSet V3 manifest must be canonical JSON")
    non_manifest = [name for name in raw_names if name != MANIFEST_V3_MEMBER]
    report = validate_v3_manifest(
        manifest,
        expected_namespace=expected_namespace,
        expected_members=non_manifest,
    )
    declared = manifest["integrity"]["members"]
    for member in report["members"]:
        entry = declared[member]
        data = read_member_bounded(zf, zf.getinfo(member))
        if len(data) != entry["size"]:
            raise ValueError(f"FaceSet V3 member size mismatch: {member}")
        if _sha256(data) != entry["sha256"]:
            raise ValueError(f"FaceSet V3 member sha256 mismatch: {member}")
    return manifest


def read_faceset_v3_archive(path, *, expected_namespace=None):
    """Read and strictly validate a V3 (``.fsz3d``) archive."""
    try:
        with open_validated_zip(path) as zf:
            return _parse_v3_from_zip(zf, expected_namespace=expected_namespace)
    except zipfile.BadZipFile as exc:
        raise ValueError("invalid or corrupt .fsz3d ZIP archive") from exc
    except UnicodeDecodeError as exc:
        raise ValueError("FaceSet V3 manifest is not UTF-8 JSON") from exc
    except json.JSONDecodeError as exc:
        raise ValueError("FaceSet V3 manifest is invalid JSON") from exc


def read_faceset_archive(path):
    """Read and validate a V2 or V3 archive, or return ``None`` for a legacy archive."""
    try:
        with open_validated_zip(path) as zf:
            infos = zf.infolist()
            names = {info.filename for info in infos}
            if MANIFEST_V3_MEMBER in names:
                return _parse_v3_from_zip(zf)
            if METADATA_MEMBER not in names:
                for info in infos:
                    read_member_bounded(zf, info)
                return None
            metadata = json.loads(read_member_bounded(zf, zf.getinfo(METADATA_MEMBER)).decode("utf-8"),
                                  parse_constant=_reject_json_constant)
            report = validate_metadata(metadata)
            for member in report["members"]:
                if member not in names:
                    raise ValueError(f"FaceSet metadata references missing member: {member}")
            hashes = ((metadata.get("integrity") or {}).get("sha256") or {})
            checked = {METADATA_MEMBER}
            for member in report["members"]:
                data = read_member_bounded(zf, zf.getinfo(member))
                checked.add(member)
                expected = hashes.get(member)
                if hashes and not expected:
                    # An archive that lists digests must list one for EVERY member, or a member could be swapped.
                    raise ValueError(f"FaceSet checksum missing for member: {member}")
                if expected and _sha256(data) != expected:
                    raise ValueError(f"FaceSet checksum mismatch: {member}")
            for info in infos:
                if info.filename not in checked:
                    read_member_bounded(zf, info)
            return metadata
    except zipfile.BadZipFile as exc:
        raise ValueError("invalid or corrupt .fsz ZIP archive") from exc
    except UnicodeDecodeError as exc:
        raise ValueError("FaceSet metadata is not UTF-8 JSON") from exc
    except json.JSONDecodeError as exc:
        raise ValueError("FaceSet metadata is invalid JSON") from exc


def read_faceset_metadata(path):
    """V2 metadata for a ``.fsz`` or ``.fsz3d``: the V3 archive's own ``metadata.json``, or ``None`` if it has none.

    A V3 manifest has already verified every member's sha256 in ``read_faceset_archive``, so the metadata is
    used exactly as a V2 archive's is.
    """
    manifest = read_faceset_archive(path)
    if manifest is None or manifest.get("schema") != FORMAT_NAME_V3:
        return manifest
    with open_validated_zip(path) as zf:
        if METADATA_MEMBER not in zf.namelist():
            return None
        raw = read_member_bounded(zf, zf.getinfo(METADATA_MEMBER))
    metadata = json.loads(raw.decode("utf-8"), parse_constant=_reject_json_constant)
    validate_metadata(metadata)
    metadata["_archive_format"] = FORMAT_NAME_V3
    return metadata


def migrate_legacy_fsz(path, output_path=None, faceset=None, images=None,
                       source_name=""):
    """Create a V2 archive from a legacy archive or an already-loaded FaceSet.

    Passing ``faceset`` and ``images`` preserves detector-derived embeddings and
    geometry. Without them, migration remains lossless for the reference PNGs
    but records empty analysis fields; the normal source-gallery loader can then
    enrich the in-memory FaceSet when it detects those references.
    """
    # Never convert in place: the legacy archive is the only copy until the caller has checked the new one.
    if output_path is None or os.path.normcase(os.path.realpath(output_path)) == os.path.normcase(os.path.realpath(path)):
        raise ValueError("migrate_legacy_fsz needs an output_path different from the source archive")
    if faceset is not None:
        return write_faceset_v2(output_path, faceset, images or getattr(faceset, "ref_images", None) or [], source_name=source_name)
    with open_validated_zip(path) as zf:
        infos = zf.infolist()
        name_to_info = {info.filename: info for info in infos}
        names = sorted(n for n in name_to_info if os.path.basename(n) == n and n.lower().endswith(".png"))
        if not names:
            raise ValueError("legacy FaceSet contains no root PNG references")
        for info in infos:
            if info.filename not in names:
                read_member_bounded(zf, info)
        images_bytes = [read_member_bounded(zf, name_to_info[name]) for name in names]
    entries = []
    for i, data in enumerate(images_bytes):
        entries.append({
            "source_index": i, "reference_member": f"{i}.png",
            "identity": {"embedding": None, "normalized_embedding": None, "quality_confidence": 0.0},
            "geometry": {}, "quality": {"score": 0.0, "face_pixels": 0.0},
            "appearance": {}, "expression": {}, "identity_details": {},
        })
    metadata = {
        "schema": FORMAT_NAME, "version": FORMAT_VERSION, "source_name": source_name,
        "compatibility": {"legacy_root_png_members": True, "migrated_without_detection": True},
        "identity": {"embedding": None, "normalized_embedding": None, "aggregation": "none"},
        "identity_details": {},
        "sources": entries, "rejected": [],
        "index": {"embedding_metric": "cosine_distance", "normalized_embeddings": [None] * len(entries),
                  "reference_members": [e["reference_member"] for e in entries]},
        "integrity": {"sha256": {f"{i}.png": _sha256(data) for i, data in enumerate(images_bytes)}},
    }
    metadata_bytes = _canonical_json(metadata)
    parent = os.path.dirname(os.path.abspath(output_path)) or "."
    os.makedirs(parent, exist_ok=True)
    fd, temp_path = tempfile.mkstemp(prefix=".faceset-migrate-", suffix=".fsz", dir=parent)
    os.close(fd)
    try:
        with zipfile.ZipFile(temp_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            _zip_write(zf, METADATA_MEMBER, metadata_bytes)
            for i, data in enumerate(images_bytes):
                _zip_write(zf, f"{i}.png", data)
        os.replace(temp_path, output_path)
    except Exception:
        try:
            os.remove(temp_path)
        except OSError:
            pass
        raise
    return metadata


def read_faceset_reference_images(path):
    """Read RGB reference images from a validated ``.fsz`` or ``.fsz3d`` archive without mutation."""
    try:
        with open_validated_zip(path) as zf:
            infos = zf.infolist()
            name_to_info = {info.filename: info for info in infos}
            if MANIFEST_V3_MEMBER in name_to_info:
                _parse_v3_from_zip(zf)  # verifies every member; its references then read as V1/V2
            if METADATA_MEMBER in name_to_info:
                metadata = json.loads(read_member_bounded(zf, name_to_info[METADATA_MEMBER]).decode("utf-8"),
                                      parse_constant=_reject_json_constant)
                report = validate_metadata(metadata)
                hashes = ((metadata.get("integrity") or {}).get("sha256") or {})
                members = list(report["members"])
                for member in members:
                    if member not in name_to_info:
                        raise ValueError(f"FaceSet metadata references missing member: {member}")
            else:
                hashes = {}
                members = sorted(
                    n for n in name_to_info
                    if os.path.basename(n) == n and n.lower().endswith(".png")
                )
                if not members:
                    raise ValueError("FaceSet contains no root PNG references")
            checked = {METADATA_MEMBER} if METADATA_MEMBER in name_to_info else set()
            decoded = []
            pixels = 0
            for member in members:
                data = read_member_bounded(zf, name_to_info[member])
                checked.add(member)
                expected = hashes.get(member)
                if hashes and not expected:
                    # An archive that lists digests must list one for EVERY member, or a member could be swapped.
                    raise ValueError(f"FaceSet checksum missing for member: {member}")
                if expected and _sha256(data) != expected:
                    raise ValueError(f"FaceSet checksum mismatch: {member}")
                if data[:8] == b"\x89PNG\r\n\x1a\n":  # IHDR holds the size, so a bomb is refused undecoded
                    pixels += int.from_bytes(data[16:20], "big") * int.from_bytes(data[20:24], "big")
                if pixels > MAX_REFERENCE_PIXELS:
                    raise ValueError("FaceSet reference images are too large to decode")
                bgr = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
                if bgr is None:
                    raise ValueError(f"could not decode FaceSet reference image: {member}")
                decoded.append((member, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
            for info in infos:
                if info.filename not in checked:
                    read_member_bounded(zf, info)
            return decoded
    except zipfile.BadZipFile as exc:
        raise ValueError("invalid or corrupt .fsz ZIP archive") from exc
    except UnicodeDecodeError as exc:
        raise ValueError("FaceSet metadata is not UTF-8 JSON") from exc
    except json.JSONDecodeError as exc:
        raise ValueError("FaceSet metadata is invalid JSON") from exc


def select_reference_index(metadata, pose=None):
    """Select the closest reference index for ``pose=(yaw, pitch)``."""
    sources = (metadata or {}).get("sources") or []
    if not sources:
        return 0
    yaw = pitch = 0.0
    if pose is not None:
        try:
            seq = list(pose)
            if len(seq) >= 1:
                yaw = _json_float(seq[0], 0.0)
            if len(seq) >= 2:
                pitch = _json_float(seq[1], 0.0)
        except TypeError:
            pass
    best_index = 0
    best_score = float("inf")
    for i, entry in enumerate(sources):
        geometry = (entry.get("geometry") or {}) if isinstance(entry, dict) else {}
        sy = _json_float(geometry.get("yaw"), 0.0)
        sp = _json_float(geometry.get("pitch"), 0.0)
        quality = float(((entry.get("quality") or {}) if isinstance(entry, dict) else {}).get("score", 0.0))
        score = math.hypot(yaw - sy, pitch - sp) - 0.05 * quality
        if score < best_score:
            best_score = score
            best_index = i
    return int(best_index)


def measure_lighting(image, bbox=None):
    """Cheap frame lighting vector for optional runtime source selection."""
    crop = _crop_for_face(image, _array(bbox).reshape(4) if bbox is not None else None)
    return _appearance(crop)


def stored_space_is_foreign(metadata):
    """True when the archive's vectors were recorded under a recogniser other than the swap space's."""
    from roop.recognition_registry import get_model_spec
    spaces = {metadata.get("embedding_space_id")}
    spaces.update((s.get("identity") or {}).get("embedding_space_id")
                  for s in metadata.get("sources") or [] if isinstance(s, dict))
    return bool(spaces - {None, get_model_spec("default").embedding_space_id})


def slerp_vectors(v0, v1, t: float, eps: float = 1e-7):
    """Spherical linear interpolation between two normalized vectors on GPU/CPU."""
    import torch
    is_tensor = isinstance(v0, torch.Tensor)
    if not is_tensor:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        t0 = torch.as_tensor(v0, dtype=torch.float32, device=device)
        t1 = torch.as_tensor(v1, dtype=torch.float32, device=device)
    else:
        t0 = v0.float()
        t1 = v1.float()

    t0_norm = torch.nn.functional.normalize(t0, p=2, dim=-1)
    t1_norm = torch.nn.functional.normalize(t1, p=2, dim=-1)

    dot = torch.clamp(torch.sum(t0_norm * t1_norm, dim=-1, keepdim=True), -1.0, 1.0)
    if dot < -0.9995:
        raise ValueError("antipodal embeddings have no unique interpolation")
    if dot > 0.9995:
        res = (1.0 - t) * t0_norm + t * t1_norm
        out = torch.nn.functional.normalize(res, p=2, dim=-1)
        return out if is_tensor else out.cpu().numpy()

    theta_0 = torch.acos(dot)
    sin_theta_0 = torch.sin(theta_0)
    theta_t = theta_0 * t
    sin_theta_t = torch.sin(theta_t)

    s0 = torch.sin(theta_0 - theta_t) / (sin_theta_0 + eps)
    s1 = sin_theta_t / (sin_theta_0 + eps)

    res = (s0 * t0_norm) + (s1 * t1_norm)
    out = torch.nn.functional.normalize(res, p=2, dim=-1)
    return out if is_tensor else out.cpu().numpy()


def get_pose_matched_embedding(bank_or_faceset, target_yaw: float, target_pitch: float,
                               device=None, eps: float = 1e-6, smooth: bool = False):
    """Return a unit pose embedding; ``smooth`` selects a continuous Gaussian view blend."""
    import torch
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    def _first_present(*values):
        for v in values:
            if v is not None:
                return v
        return None

    candidates = []
    fallback_vec = None
    if isinstance(bank_or_faceset, dict):
        sources = bank_or_faceset.get("sources") or []
        ident_block = bank_or_faceset.get("identity") or {}
        fallback_vec = _first_present(
            bank_or_faceset.get("mean_embedding"),
            bank_or_faceset.get("default_embedding"),
            ident_block.get("normalized_embedding"),
            ident_block.get("embedding"),
        )
    else:
        meta = getattr(bank_or_faceset, "faceset_metadata", None) or {}
        sources = meta.get("sources") or getattr(bank_or_faceset, "face_metadata", None) or []
        fallback_vec = _first_present(
            getattr(bank_or_faceset, "mean_embedding", None),
            getattr(bank_or_faceset, "identity_embedding", None),
            getattr(bank_or_faceset, "default_embedding", None),
        )

    foreign = stored_space_is_foreign(bank_or_faceset if isinstance(bank_or_faceset, dict) else meta)
    if foreign and isinstance(bank_or_faceset, dict):
        return None
    dimension = None
    for entry in [] if foreign else sources:
        if not isinstance(entry, dict):
            continue
        geom = entry.get("geometry") or {}
        ident = entry.get("identity") or {}
        vec = (ident.get("normalized_embedding")
               if ident.get("normalized_embedding") is not None
               else ident.get("arcface_embedding", ident.get("embedding")))
        if vec is None:
            continue
        arr = _array(vec).reshape(-1)
        if arr.size == 0 or not np.isfinite(arr).all():
            continue
        norm = float(np.linalg.norm(arr))
        if norm <= 1e-8:
            continue
        if dimension is not None and arr.size != dimension:
            continue
        dimension = arr.size
        yaw = _json_float(geom.get("yaw"))
        pitch = _json_float(geom.get("pitch"))
        if yaw is None or pitch is None:
            continue
        dist = math.hypot(yaw - float(target_yaw), pitch - float(target_pitch))
        candidates.append((dist, arr / norm))

    if not candidates and not isinstance(bank_or_faceset, dict):
        faces = getattr(bank_or_faceset, "faces", None) or []
        poses = getattr(bank_or_faceset, "face_poses", None)
        if not poses and callable(getattr(bank_or_faceset, "canonical_poses", None)):
            poses = bank_or_faceset.canonical_poses()
        poses = poses or []
        for idx, face in enumerate(faces):
            if idx < len(sources):  # face_poses stores an unrecorded pose as (0, 0)
                geom = sources[idx].get("geometry") or {}
                if _json_float(geom.get("yaw")) is None or _json_float(geom.get("pitch")) is None:
                    continue
            vec = face.get("embedding") if isinstance(face, dict) else getattr(face, "embedding", None)
            if vec is None:
                continue
            arr = _array(vec).reshape(-1)
            if arr.size == 0 or not np.isfinite(arr).all():
                continue
            norm = float(np.linalg.norm(arr))
            if norm <= 1e-8:
                continue
            if idx >= len(poses) or poses[idx] is None:
                continue
            if dimension is not None and arr.size != dimension:
                continue
            dimension = arr.size
            yaw, pitch = poses[idx]
            if yaw is None or pitch is None:
                continue
            dist = math.hypot(float(yaw or 0.0) - float(target_yaw),
                              float(pitch or 0.0) - float(target_pitch))
            candidates.append((dist, arr / norm))

    if not candidates:
        if fallback_vec is None:
            return None
        arr = _array(fallback_vec).reshape(-1)
        if arr.size == 0 or not np.isfinite(arr).all():
            return None
        norm = float(np.linalg.norm(arr))
        if norm <= 1e-8:
            return None
        t_fb = torch.as_tensor(arr / norm, dtype=torch.float32, device=device)
        return torch.nn.functional.normalize(t_fb, p=2, dim=-1)

    if len(candidates) == 1:
        blended = candidates[0][1]
    elif not smooth:
        candidates.sort(key=lambda item: item[0])
        top = candidates[:3]
        if top[0][0] <= 1e-3:
            blended = top[0][1]
        else:
            weights = [1.0 / (distance + eps) for distance, _ in top]
            acc = torch.as_tensor(top[0][1], dtype=torch.float32, device=device)
            acc = torch.nn.functional.normalize(acc, p=2, dim=-1)
            total = weights[0]
            for (_, vector), weight in zip(top[1:], weights[1:]):
                next_vector = torch.as_tensor(vector, dtype=torch.float32, device=device)
                updated = total + weight
                try:
                    acc = slerp_vectors(acc, next_vector, weight / updated, eps=eps)
                except ValueError:
                    continue
                total = updated
            return torch.nn.functional.normalize(acc, p=2, dim=-1)
    else:
        sigma = 25.0
        angular = np.asarray([item[0] for item in candidates], np.float64)
        weights = np.exp(-0.5 * (angular / sigma) ** 2)
        vectors = np.asarray([item[1] for item in candidates], np.float64)
        blended = weights @ vectors
        norm = float(np.linalg.norm(blended))
        if not np.isfinite(norm) or norm <= eps:
            blended = candidates[int(np.argmin(angular))][1]
        else:
            blended = blended / norm
    result = torch.as_tensor(blended, dtype=torch.float32, device=device)
    return torch.nn.functional.normalize(result, p=2, dim=-1)


__all__ = [
    "FORMAT_NAME", "FORMAT_VERSION", "METADATA_MEMBER",
    "FORMAT_NAME_V3", "FORMAT_VERSION_V3", "MANIFEST_V3_MEMBER",
    "POSE_BINS", "POSE_MATRIX_YAW_BINS", "POSE_MATRIX_PITCH_BINS",
    "POSE_MATRIX_CELLS", "pose_matrix_cell", "pose_matrix_key",
    "parse_pose_matrix_key", "select_reference_index",
    "weighted_unit_mean", "validate_v3_manifest", "read_faceset_v3_archive",
    "prepare_faceset_v2", "write_faceset_v2", "read_faceset_archive",
    "read_faceset_reference_images", "read_faceset_metadata",
    "validate_metadata", "migrate_legacy_fsz", "measure_lighting",
    "slerp_vectors", "get_pose_matched_embedding",
]
