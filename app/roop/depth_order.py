"""Who is nearer the camera: a relative depth map for `layer_composite`, and a gate for when it is worth making one.

`geometry` (the default) uses only what the render already has: apparent face size, head pose, who owns the pixels
where two people masks meet, how much of a face is covered, and optionally how fast it moves (parallax). Faces and
foreground occluders get a value in 0..1 (larger = nearer), the background 0.

`depth_anything_v2` is an empty slot. Its weights are not shipped and not approved; it runs only when the owner puts
`depth_anything_v2*.onnx` in app/models AND `require_admitted_model_file` accepts it. Anything else: `geometry`.
"""
from __future__ import annotations

import glob
import math
import os
import threading
from typing import Any, List, Optional, Sequence

import cv2
import numpy as np

import roop.globals
from roop import vram_governor
from roop.degrade import swallowed as _swallowed
from roop.face_contact import contact_closeness

_MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models')
_DA_NAME = 'depth_anything_v2'
_DA_NEEDS_MB = 1500
_DA_SIDE = 518                    # a multiple of the network's 14 px patch
_said: set = set()


def _once(text: str) -> None:
    if text not in _said:
        _said.add(text)
        print('[DepthOrder] ' + text, flush=True)


def _field(face: Any, name: str):
    return face.get(name) if isinstance(face, dict) else getattr(face, name, None)


class DepthOrderEstimator:
    def __init__(self, backend: Optional[str] = None, ema_alpha: float = 0.5, work_side: int = 512,
                 model_dir: str = _MODEL_DIR):
        """`backend`: 'auto' | 'geometry' | 'depth_anything_v2' (default: roop.globals.occlusion_depth_backend).
        `ema_alpha`: weight of the current frame in the temporal average. One estimator per shot."""
        backend = backend or getattr(roop.globals, 'occlusion_depth_backend', 'auto') or 'auto'
        self.ema_alpha = min(1.0, max(0.0, float(ema_alpha)))
        self.work_side = int(work_side)
        self._lock = threading.Lock()
        self._previous = None
        self._previous_index = None
        self._session = None if backend == 'geometry' else self._load(model_dir)
        self.backend = 'geometry' if self._session is None else _DA_NAME

    def _load(self, model_dir):
        found = sorted(glob.glob(os.path.join(glob.escape(model_dir), _DA_NAME + '*.onnx')))
        if not found:
            _once('no %s model installed; using geometry' % _DA_NAME)
            return None
        try:
            from roop.model_integrity import require_admitted_model_file
            path = require_admitted_model_file(found[0])
            if 'CUDA' not in str(getattr(roop.globals, 'execution_providers', None)):
                raise RuntimeError('the run does not use CUDA')
            if not vram_governor.admit_transient(_DA_NAME, _DA_NEEDS_MB):
                raise RuntimeError('not enough free VRAM')
            from roop.strict_session import create_strictly_accelerated_session
            # CUDA EP only: no TensorRT precision has been measured for this network.
            return create_strictly_accelerated_session(
                path, providers=['CUDAExecutionProvider', 'CPUExecutionProvider'], tag='depth:anything_v2')
        except Exception as exc:                          # noqa: BLE001 - refused or unloadable: geometry
            vram_governor.release_transient(_DA_NAME)
            _swallowed('roop/depth_order.py:load', exc, 'geometry depth')
            _once('%s not used (%s); using geometry' % (os.path.basename(found[0]), exc))
            return None

    def reset(self) -> None:
        with self._lock:
            self._previous = self._previous_index = None

    def close(self) -> None:
        with self._lock:
            had, self._session = self._session, None
            self.backend = 'geometry'
            self._previous = self._previous_index = None
        if had is not None:
            del had
            vram_governor.free_transient(_DA_NAME)

    def estimate(self, frame_bgr: np.ndarray, faces: Sequence[Any], masks: Optional[Sequence[Any]] = None,
                 occ_fg_mask: Optional[np.ndarray] = None, flow: Optional[np.ndarray] = None,
                 frame_index: Optional[int] = None) -> np.ndarray:
        """float32 (H, W) in 0..1, larger = nearer. `masks`: per face a picture-sized people mask or None.
        `occ_fg_mask`: picture-sized hands / props in front. `flow`: picture-sized (H, W, 2) optical flow.
        With `frame_index`, a jump (another worker's frame, a cut) starts the average again."""
        height, width = frame_bgr.shape[:2]
        scale = min(1.0, self.work_side / float(max(height, width)))
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        depth = self._network(frame_bgr, size) if self._session is not None else None
        if depth is None:
            depth = self._geometry(faces, masks, occ_fg_mask, flow, size, scale)
        depth = cv2.bilateralFilter(depth, 7, 0.1, 5)                 # smooths flat parts, keeps depth edges
        with self._lock:
            previous, index = self._previous, self._previous_index
            jumped = frame_index is not None and index is not None and frame_index != index + 1
            if previous is not None and previous.shape == depth.shape and not jumped:
                depth = previous + (depth - previous) * np.float32(self.ema_alpha)
            self._previous, self._previous_index = depth, frame_index
        return np.clip(cv2.resize(depth, (width, height), interpolation=cv2.INTER_LINEAR), 0.0, 1.0)

    def _network(self, frame_bgr, size) -> Optional[np.ndarray]:
        try:
            entry = self._session.get_inputs()[0]
            high, wide = (v if isinstance(v, int) else _DA_SIDE for v in entry.shape[2:4])
            image = cv2.resize(frame_bgr, (wide, high), interpolation=cv2.INTER_CUBIC)[:, :, ::-1]
            image = (image.astype(np.float32) / 255.0 - (0.485, 0.456, 0.406)) / (0.229, 0.224, 0.225)
            kind = np.float16 if entry.type == 'tensor(float16)' else np.float32
            image = np.ascontiguousarray(image.transpose(2, 0, 1)[None], dtype=kind)
            out = np.squeeze(self._session.run(None, {entry.name: image})[0]).astype(np.float32)
            low, top = np.percentile(out, (2, 98))            # inverse depth: already larger = nearer
            out = np.clip((out - low) / max(float(top - low), 1e-6), 0.0, 1.0).astype(np.float32)
            return cv2.resize(out, size, interpolation=cv2.INTER_LINEAR)
        except Exception as exc:                              # noqa: BLE001
            _swallowed('roop/depth_order.py:run', exc, 'geometry depth')
            _once('%s failed (%s); using geometry from here on' % (_DA_NAME, exc))
            self.close()
            return None

    def _geometry(self, faces, masks, occ_fg_mask, flow, size, scale) -> np.ndarray:
        wide, high = size
        out = np.zeros((high, wide), np.float32)
        boxes, areas, regions = [], [], []
        for i, face in enumerate(faces or ()):
            box = np.asarray(_field(face, 'bbox'), float) * scale
            boxes.append(box)
            face_size = box[3] - box[1]
            kps = _field(face, 'kps')
            if kps is not None:
                eyes = np.asarray(kps, float)[:2]
                face_size = max(face_size, 2.5 * float(np.linalg.norm(eyes[1] - eyes[0])) * scale)
            areas.append(max(face_size, 1.0))
            mask = None if masks is None or i >= len(masks) or masks[i] is None else masks[i]
            if mask is None:
                region = np.zeros((high, wide), np.uint8)
                centre = (int((box[0] + box[2]) / 2), int((box[1] + box[3]) / 2))
                axes = (max(1, int((box[2] - box[0]) / 2)), max(1, int((box[3] - box[1]) / 2)))
                cv2.ellipse(region, centre, axes, 0, 0, 360, 1, -1)
                regions.append((region > 0, False))
            else:
                region = cv2.resize(np.asarray(mask, np.float32), size, interpolation=cv2.INTER_LINEAR)
                regions.append((region > 0.5, True))

        if boxes:
            reference = math.exp(float(np.mean(np.log(areas))))
            values = np.array([0.5 + 0.25 * math.log2(a / reference) for a in areas])     # per doubling
            forward = []
            for face in faces:
                pose = _field(face, 'pose')                            # (pitch, yaw, roll) degrees
                pitch, yaw = (0.0, 0.0) if pose is None else (math.radians(float(v)) for v in pose[:2])
                forward.append(math.cos(pitch) * math.cos(yaw))
            values += 0.04 * (np.array(forward) - np.mean(forward))    # a face turned here reaches further forward
            values -= 0.15 * np.array([float(_field(f, 'occlusion_ratio') or 0.0) for f in faces])
            for i in range(len(boxes)):
                for j in range(i + 1, len(boxes)):
                    a, b = boxes[i], boxes[j]
                    left, top = (int(max(a[n], b[n])) for n in (0, 1))
                    right, bottom = (int(math.ceil(min(a[n], b[n]))) for n in (2, 3))
                    if not (regions[i][1] and regions[j][1]) or right <= left or bottom <= top:
                        continue                                      # two ellipses say nothing about order
                    n, m = (int(regions[k][0][max(top, 0):bottom, max(left, 0):right].sum()) for k in (i, j))
                    if n + m:
                        share = (n - m) / float(n + m)
                        values[i] += 0.25 * share
                        values[j] -= 0.25 * share
            if flow is not None:
                motion = np.asarray(flow, np.float32)
                motion = cv2.resize(motion, size, interpolation=cv2.INTER_LINEAR) * scale
                camera = np.median(motion.reshape(-1, 2), axis=0)
                speed = np.array([float(np.median(np.linalg.norm(motion[r] - camera, axis=1))) if r.any() else 0.0
                                  for r, _ in regions])
                values += np.clip(0.1 * (speed - speed.mean()) / (speed.mean() + 1.0), -0.1, 0.1)
            values = np.clip(values, 0.05, 1.0)
            for i in np.argsort(values, kind='stable'):
                out[regions[i][0]] = values[i]

        if occ_fg_mask is not None:
            front = cv2.resize(np.asarray(occ_fg_mask, np.float32), size, interpolation=cv2.INTER_LINEAR) > 0.5
            out[front] = min(1.0, float(out.max()) + 0.2) if boxes else 1.0
        return out


class OcclusionGate:
    """Is this frame one where faces can cover each other? False = the plain path is enough.

    True while two boxes overlap or are within a quarter of a face of each other, or something is over a face, and
    for `cooldown_frames` frames after, so the path does not switch back and forth at entry and exit."""

    def __init__(self, cooldown_frames: int = 10, near: float = 0.8):
        self.cooldown_frames = int(cooldown_frames)
        self.near = float(near)                     # contact_closeness: 0.8 is a gap of a quarter of a face
        self._left = 0

    def update(self, boxes: List[Any], occluded: bool = False) -> bool:
        boxes = [np.asarray(b, float).reshape(4) for b in boxes]
        hit = bool(occluded)
        for i, a in enumerate(boxes):
            for b in boxes[i + 1:]:
                face = float(np.mean([max(x[2] - x[0], x[3] - x[1]) for x in (a, b)]))
                hit = hit or (face > 0 and contact_closeness(a, b, face) >= self.near)
        if hit:
            self._left = self.cooldown_frames
            return True
        if self._left > 0:
            self._left -= 1
            return True
        return False

    def reset(self) -> None:
        self._left = 0
