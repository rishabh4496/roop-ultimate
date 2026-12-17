"""3DDFA_V2 (MIT, cleardusk/3DDFA_V2) 3DMM fit: mb1_120x120 MobileNet regressor + BFM noneck v3 mesh.

The network sees an upright 120 x 120 window around each face (rotated by the face's keypoint roll, so it never sees an
upside-down crop) and regresses 62 parameters: a scaled rotation + offset (12), 40 shape and 10 expression
coefficients. `fit_faces` stores them on each Face as packed frame-space state (`face['_geom']`, face_geometry.pack),
which the Stage 2 cache serialises and Stage 3 turns into a FaceGeometry.

Runs on ONNX Runtime through the repo's chain: providers_for (precision + the dynamic-batch TensorRT profile, FP16 on
the conv backbone), aux_canary per-GPU check, strict GPU session; CPU EP when there is no GPU. Every frame-space step
after the network is float64 numpy. Missing weights (offline, CI) leave faces without `_geom`: the 2-D path.
"""
from __future__ import annotations

import math
import os
import pickle
import sys
import threading
from typing import List, Optional

import cv2
import numpy as np

import roop.globals
from roop.degrade import swallowed as _swallowed
from roop.geometry import face_geometry as fg

MODEL_SUBDIR = "3ddfa_v2"
ONNX_FILE = "mb1_120x120.onnx"
BFM_FILE = "bfm_noneck_v3.pkl"
PARAM_FILE = "param_mean_std_62d_120x120.pkl"
TRI_FILE = "tri.pkl"              # the noneck triangulation (the BFM pickle's own `tri` indexes the full BFM)
_HF = "https://huggingface.co/Stable-Human/3ddfa_v2/resolve/main/"
URLS = [_HF + ONNX_FILE, _HF + BFM_FILE, _HF + PARAM_FILE, _HF + TRI_FILE]
INPUT = 120
MODEL_KEY = "geometry:3ddfa"
MAX_ANCHOR_ERROR = 0.06         # see anchor_error; calibrated on angle.mp4 (probe numbers in the commit)
VERTEX_STRIDE = 4               # mesh subsample for the rasterized maps (38365 -> ~9.6k vertices + the 68 landmarks)
_C = np.array([1.0, -1.0, -1.0])  # BFM (y up, z toward camera) -> head frame (y down, z into the head)


def model_dir() -> str:
    from roop.utilities import resolve_relative_path
    return resolve_relative_path("../models/" + MODEL_SUBDIR)


class _NumpyOnly(pickle.Unpickler):
    """The BFM / normalisation pickles hold numpy arrays only; refuse any other global."""
    _OK = {("numpy", "dtype"), ("numpy", "ndarray"), ("numpy.core.multiarray", "_reconstruct"),
           ("numpy._core.multiarray", "_reconstruct")}

    def find_class(self, module, name):
        if (module, name) in self._OK:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"refused global {module}.{name}")


def load_pickle(path: str):
    with open(path, "rb") as fh:
        return _NumpyOnly(fh, encoding="latin1").load()


class Mesh:
    """BFM noneck v3 in head space (face_geometry's frame), subsampled for rasterization."""

    def __init__(self, bfm: dict, tri, stride: int = VERTEX_STRIDE):
        u = np.asarray(bfm["u"], np.float64).reshape(-1, 3) * _C
        w = np.concatenate([np.asarray(bfm["w_shp"], np.float64)[:, :fg.N_SHP],
                            np.asarray(bfm["w_exp"], np.float64)[:, :fg.N_EXP]], 1)
        w = w.reshape(-1, 3, fg.N_SHP + fg.N_EXP) * _C[None, :, None]
        tri = np.asarray(tri, np.int64)
        tri = tri.T if tri.shape[0] == 3 else tri
        kp = np.asarray(bfm["keypoints"], np.int64).reshape(-1)[::3] // 3          # 68 vertex indices

        # vertex normals of the mean face, oriented outward (the face looks toward -z)
        fn = np.cross(u[tri[:, 1]] - u[tri[:, 0]], u[tri[:, 2]] - u[tri[:, 0]])
        vn = np.zeros_like(u)
        for k in range(3):
            np.add.at(vn, tri[:, k], fn)
        vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12
        if vn[:, 2].mean() > 0:
            vn = -vn

        rows = np.unique(np.concatenate([np.arange(0, len(u), stride), kp]))
        self.base = u[rows].astype(np.float32)
        self.basis = w[rows].astype(np.float32)                                    # (m, 3, 50)
        self.normals = vn[rows]
        self.kp_rows = np.searchsorted(rows, kp)

        def _anchor(arr):
            pts = [arr[kp[36:42]].mean(0), arr[kp[42:48]].mean(0), arr[kp[30]], arr[kp[48]], arr[kp[54]]]
            return np.asarray(pts, np.float64)
        self.anchors = _anchor(u)                                                  # image-left eye first
        an = _anchor(vn)
        self.anchor_normals = an / np.linalg.norm(an, axis=1, keepdims=True)

    def vertices(self, shp, exp, rows=None) -> np.ndarray:
        coef = np.concatenate([np.asarray(shp, np.float32), np.asarray(exp, np.float32)])
        if rows is None:
            return self.base + self.basis @ coef
        return self.base[rows] + self.basis[rows] @ coef


def roi_window(face) -> Optional[np.ndarray]:
    """Frame -> 120 x 120 window affine: 3DDFA_V2's parse_roi_box_from_bbox, rotated upright by the keypoint roll."""
    bbox = np.asarray(getattr(face, "bbox", None), np.float64).reshape(-1)
    kps = np.asarray(getattr(face, "kps", None), np.float64)
    if (bbox.shape != (4,) or not np.isfinite(bbox).all() or np.any(bbox[2:] <= bbox[:2])
            or kps.shape != (5, 2) or not np.isfinite(kps).all()):
        return None
    roll = fg.roll_from_kps(kps)
    a = math.radians(roll)
    c, s = abs(math.cos(a)), abs(math.sin(a))
    old = 0.5 * ((bbox[2] - bbox[0]) + (bbox[3] - bbox[1])) / (c + s)         # the axis-aligned box of a rolled face
    if not np.isfinite(old) or old < 4:
        return None
    down = np.array([-math.sin(a), math.cos(a)])                                # the face's own "down" in the frame
    centre = np.array([0.5 * (bbox[0] + bbox[2]), 0.5 * (bbox[1] + bbox[3])]) + 0.14 * old * down
    return fg.upright_window(centre, old * 1.58, roll, INPUT)


def landmark_window(pts, roll: float) -> Optional[np.ndarray]:
    """3DDFA_V2's parse_roi_box_from_landmark (its second pass), in the face's upright frame."""
    rz = fg.rot_z(-roll)[:2, :2]
    up = np.asarray(pts, np.float64) @ rz.T
    lo, hi = up.min(0), up.max(0)
    centre = rz.T @ (0.5 * (lo + hi))
    side = float((hi - lo).max()) * math.sqrt(2.0)
    if not math.isfinite(side) or side <= 0.0:
        return None
    return fg.upright_window(centre, side, roll, INPUT)


def frame_points(mesh, r, s, t, shp, exp, rows) -> np.ndarray:
    return s * (mesh.vertices(shp, exp, rows).astype(np.float64) @ np.asarray(r).T)[:, :2] + np.asarray(t)[:2]


def anchor_error(mesh, r, s, t, shp, exp, kps, bbox) -> float:
    """Mean distance of the fit's 5 anchors (eye centres, nose tip, mouth corners) from the detector keypoints, as a
    fraction of the face box diagonal: how far the 3DMM disagrees with the detector."""
    p = frame_points(mesh, r, s, t, shp, exp, mesh.kp_rows)
    a = np.stack([p[36:42].mean(0), p[42:48].mean(0), p[30], p[48], p[54]])
    b = np.asarray(bbox, np.float64).reshape(-1)
    diag = math.hypot(b[2] - b[0], b[3] - b[1]) or 1.0
    return float(np.linalg.norm(a - np.asarray(kps, np.float64).reshape(5, 2), axis=1).mean() / diag)


def decode(param, window) -> Optional[tuple]:
    """62 de-normalised parameters + the window affine -> frame-space (R, s, t_xy, shp, exp)."""
    p = np.asarray(param, np.float64)
    if not np.isfinite(p).all():
        return None
    P = p[:12].reshape(3, 4)
    r1, r2 = P[0, :3], P[1, :3]
    n1, n2 = np.linalg.norm(r1), np.linalg.norm(r2)
    if min(n1, n2) <= 1e-8:
        return None
    a, b = r1 / n1, r2 / n2
    normal = np.cross(a, b)
    if np.linalg.norm(normal) <= 1e-8:
        return None
    s = 0.5 * (n1 + n2)
    r_bfm = fg.project_so3(np.stack([a, b, normal]))
    r_view = np.diag(_C) @ r_bfm @ np.diag(_C)
    # upstream similar_transform: x - 1, y = size - y (window pixels)
    t_win = np.array([P[0, 3] - 1.0, INPUT - P[1, 3]])
    inv = fg.invert_affine(window)
    scale = math.hypot(inv[0, 0], inv[1, 0])
    roll0 = math.degrees(math.atan2(inv[1, 0], inv[0, 0]))
    return (fg.rot_z(roll0) @ r_view, s * scale, fg.apply_affine(inv, t_win)[0], p[12:12 + fg.N_SHP],
            p[12 + fg.N_SHP:12 + fg.N_SHP + fg.N_EXP])


class TDDFA:
    def __init__(self, folder: str, providers=None):
        self.mesh = Mesh(load_pickle(os.path.join(folder, BFM_FILE)), load_pickle(os.path.join(folder, TRI_FILE)))
        ms = load_pickle(os.path.join(folder, PARAM_FILE))
        self.mean = np.asarray(ms["mean"], np.float32).reshape(-1)
        self.std = np.asarray(ms["std"], np.float32).reshape(-1)
        self.model_path = os.path.join(folder, ONNX_FILE)
        self.session = self._session(providers)
        self.input_name = self.session.get_inputs()[0].name
        try:
            from roop.trt_shape_profile import _batch_band
            self._max_batch = max(1, int(_batch_band(self.session_path)[2])) if self.batched else 1
        except Exception as exc:
            _swallowed("roop/geometry/tddfa3d_trt.py:_max_batch", exc, "default batch cap")
            self._max_batch = 8 if self.batched else 1
        # shortcut: one session behind a lock (a batch of every face in the frame is ~1 ms); add a SessionPool lease if
        # a profile ever shows workers queueing here.
        self._lock = threading.Lock()

    def _session(self, providers):
        import onnxruntime as ort
        path = self.model_path
        try:                                            # the shipped graph is batch 1: a verified dynamic-batch copy
            from face_engine.utils.onnx_batch import batched_model
            path = str(batched_model(self.model_path) or self.model_path)
        except Exception as exc:
            _swallowed("roop/geometry/tddfa3d_trt.py:batched_model", exc, "3DMM runs one face per call")
        self.batched = path != self.model_path
        self.session_path = path
        chain = list(providers if providers is not None
                     else getattr(roop.globals, "execution_providers", None) or ["CPUExecutionProvider"])
        if providers is not None or not any("CUDA" in str(p) or "Tensorrt" in str(p) for p in chain):
            return ort.InferenceSession(path, providers=chain if providers is not None else ["CPUExecutionProvider"])
        from roop import aux_canary
        from roop.precision_policy import providers_for
        from roop.strict_session import create_strictly_accelerated_session
        from roop.utilities import get_onnx_session_options
        chain, _precision = providers_for(MODEL_KEY, chain, path)
        opts = get_onnx_session_options()
        session, _used = aux_canary.guarded_build(
            aux_canary.stem_of(path), path, chain,
            lambda c: create_strictly_accelerated_session(path, providers=c, sess_options=opts, tag=MODEL_KEY))
        return session

    def regress(self, crops: np.ndarray) -> np.ndarray:
        """(N, 120, 120, 3) uint8 BGR -> (N, 62) de-normalised parameters."""
        if len(crops) == 0:
            return np.zeros((0, 62), np.float32)
        x = (crops.astype(np.float32).transpose(0, 3, 1, 2) - 127.5) / 128.0
        step = max(1, int(getattr(self, "_max_batch", 8 if self.batched else 1)))
        with self._lock:
            if len(x) <= step:
                out = self.session.run(None, {self.input_name: np.ascontiguousarray(x)})[0]
            else:
                out = np.concatenate([
                    self.session.run(None, {self.input_name: np.ascontiguousarray(x[i:i + step])})[0]
                    for i in range(0, len(x), step)
                ])
        return out.reshape(len(crops), -1)[:, :62] * self.std + self.mean

    def _pass(self, frame, windows):
        crops = np.stack([cv2.warpAffine(frame, w, (INPUT, INPUT), flags=cv2.INTER_LINEAR,
                                         borderMode=cv2.BORDER_CONSTANT, borderValue=0) for w in windows])
        return [decode(p, w) for p, w in zip(self.regress(crops), windows)]

    def fit(self, frame, faces) -> int:
        """Store packed 3DMM state on every face with a bbox and keypoints whose fit agrees with its keypoints;
        returns how many were fitted. Two passes, as 3DDFA_V2 runs on video: the box crop, then a crop re-centred on
        the first pass's 68 landmarks."""
        todo, windows = [], []
        for f in faces:
            w = roi_window(f)
            if w is not None:
                todo.append(f)
                windows.append(w)
        if not todo:
            return 0
        refined, windows_next = [], []
        for f, fit in zip(todo, self._pass(frame, windows)):
            f["_geom"] = FIT_FAILED
            if fit is None:
                continue
            w = landmark_window(frame_points(self.mesh, *fit, self.mesh.kp_rows), fg.roll_from_kps(f.kps))
            if w is not None:
                refined.append(f)
                windows_next.append(w)
        if not refined:
            return 0
        fitted = 0
        for f, fit in zip(refined, self._pass(frame, windows_next)):
            if fit is None:
                continue
            r, s, t, shp, exp = fit
            if not anchor_error(self.mesh, r, s, t, shp, exp, f.kps, f.bbox) <= MAX_ANCHOR_ERROR:
                continue
            f["_geom"] = fg.pack(fg.quat_from_matrix(r), s, [t[0], t[1], 0.0], shp, exp, f.kps)
            fitted += 1
        return fitted


#: `_geom` of a face the fit was tried on and rejected (an ndarray, so the Stage 2 cache carries it like any other).
FIT_FAILED = np.zeros(0, np.float32)

_STATE = {"model": None, "tried": False}
_INIT_LOCK = threading.Lock()


def _files_present(folder: str) -> bool:
    return all(os.path.isfile(os.path.join(folder, n)) for n in (ONNX_FILE, BFM_FILE, PARAM_FILE, TRI_FILE))


def get_regressor() -> Optional[TDDFA]:
    """The shared regressor, or None when 3DMM geometry is off or its weights are unavailable (tried once)."""
    if not getattr(roop.globals, "use_3dmm_geometry", True):
        return None
    if _STATE["tried"]:
        return _STATE["model"]
    with _INIT_LOCK:
        if _STATE["tried"]:
            return _STATE["model"]
        folder = model_dir()
        try:
            if not _files_present(folder) and "pytest" not in sys.modules:
                from roop.utilities import conditional_download
                conditional_download(folder, URLS, required=False)
            if _files_present(folder):
                _STATE["model"] = TDDFA(folder)
                print("[Geometry] 3DMM (3DDFA_V2 mb1) ready", flush=True)
            else:
                print("[Geometry] 3DMM weights unavailable: 2-D alignment only", flush=True)
        except Exception as exc:
            _swallowed("roop/geometry/tddfa3d_trt.py:get_regressor", exc, "3DMM off: 2-D alignment only")
        _STATE["tried"] = True
        return _STATE["model"]


def release() -> None:
    with _INIT_LOCK:
        _STATE["model"], _STATE["tried"] = None, False


def fit_faces(frame, faces: List) -> int:
    """Fit every face in `faces` that has no `_geom` yet; 0 when the regressor is unavailable."""
    todo = [f for f in faces or () if isinstance(f, dict) and f.get("_geom") is None]     # insightface Faces are dicts
    if not todo:
        return 0
    model = get_regressor()
    if model is None:
        return 0
    try:
        return model.fit(frame, todo)
    except Exception as exc:
        _swallowed("roop/geometry/tddfa3d_trt.py:fit_faces", exc, "faces keep the 2-D path")
        return 0


def restore_gates(face, geometry=None):
    """((eye_l, eye_r), mouth): the plate-restore strengths at this face's 3-D pose (FaceGeometry.eye_restore_gates /
    mouth_restore_gate), or None = restore at full strength as before (no 3DMM state, or the setting is off).
    `geometry`: the face's FaceGeometry when the caller already built one (the swap does)."""
    if not getattr(roop.globals, "pose_gated_anatomical_restores", True):
        return None
    geo = geometry if geometry is not None else geometry_for(face, (1, 1), 112, "arcface")
    if geo is None or geo.landmark_facing is None:
        return None
    return geo.eye_restore_gates(), geo.mouth_restore_gate()


def geometry_for(face, frame_shape, crop_size: int, template: str, full: bool = False, kps=None, kps_weights=None):
    """The FaceGeometry of `face` for the crop the swap uses, or None (no 3DMM state: the 2-D path).
    `kps` / `kps_weights`: occlusion-repaired keypoints and their confidence (visibility_alignment)."""
    packed = face.get("_geom") if hasattr(face, "get") else None
    if not fg.valid_packed(packed):
        return None
    model = get_regressor()
    if model is None:
        return None
    geometry = fg.FaceGeometry.build(
        packed, face.kps if kps is None else kps, model.mesh, crop_size, template, frame_shape,
        roll_pre_rot_deg=float(face.get("_roll_pre_rot", 0.0) or 0.0), full=full,
        kps_weights=kps_weights)
    dense = face.get("_trajectory_68")
    if dense is not None and kps is None:
        from dataclasses import replace

        geometry = replace(geometry, kps_68_2d=fg._ro(dense, np.float32))
    return geometry
