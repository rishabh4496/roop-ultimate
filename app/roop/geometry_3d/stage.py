"""Between tracking and the swap: a 3D head for every swapped face, left on its record as plain numbers.

Reads the clip once more, measures 68 points on every swapped face (and on whoever touches one), solves one head shape
per person and shot and then the pose and expression of each frame. The record keeps one float32 array (`HEAD`), so the
project checkpoint stores it like any other field and a resumed render uses the very same numbers.
"""
from __future__ import annotations

import contextlib
import os
from typing import Any, Callable, Dict, Iterable, List, Mapping, NamedTuple, Optional

import cv2
import numpy as np

from roop import tracking_config
from roop.sam2_runs import people_in_shots
from roop.samurai_sentry import TARGET
from roop.stage2_plan import _field

from .base import Camera, HeadFit
from .fitter import fit_head, fit_identity, smooth
from .ict_model import IctModel

HEAD = "_head_3d"
PARTS = np.cumsum([9, 3, 3, 100, 53, 1])       # R, t, camera, identity, expression, error
WORST = 0.10                 # of the face width: a fit this far off its points is not used; smooth() bridges 5 frames
ASTRAY = 0.05                # of the face: 68 points this far from the tracker's five lie on another face. Usual: under 0.02, a covered face 0.1 up
OFF = 0.08                   # and a finished head this far from them is not used: a hand, a gap or the edge of the picture led it astray
VIEWS = 24                   # frames of a shot the head shape is solved from
NEAR = 0.25                  # of the face box: another face this close may cover it


class Result(NamedTuple):
    heads: int
    people: int
    missed: int


def pack(fit: HeadFit) -> np.ndarray:
    c = fit.camera
    return np.concatenate([fit.R.ravel(), fit.t, (c.f, c.cx, c.cy), fit.alpha, fit.beta, (fit.error,)]).astype(np.float32)


def unpack(face: Any) -> Optional[HeadFit]:
    row = _field(face, HEAD)
    if row is None or np.shape(row) != (PARTS[-1],) or not np.isfinite(row).all():
        return None
    R, t, camera, alpha, beta, error = np.split(np.asarray(row), PARTS[:-1])
    return HeadFit(R.reshape(3, 3), t, alpha, beta, Camera(*(float(x) for x in camera)), float(error[0]))


def run(faces: Mapping[int, List[Any]], source_map: Mapping[Any, Any], cuts: Optional[Iterable[int]], frame_count: int,
        feed: Any, measure: Callable[[np.ndarray, List[Any]], List[Optional[np.ndarray]]], model: IctModel,
        amount: float, going: Callable[[], bool] = lambda: True) -> Result:
    """`measure(picture, faces)` gives 68 pixel points per face, or None. Leaves `HEAD` on the records."""
    with _one_core():
        return _run(faces, source_map, cuts, frame_count, feed, measure, model, amount, going)


def _one_core():
    """The equations are small: shared out over all cores they took 60 ms a frame, on one 1.5 ms."""
    try:
        from threadpoolctl import threadpool_limits
        return threadpool_limits(1, "blas")
    except ImportError:
        return contextlib.nullcontext()


def _run(faces, source_map, cuts, frame_count, feed, measure, model, amount, going) -> Result:
    heads = people_seen = missed = 0
    for first, last, people in people_in_shots(faces, source_map, cuts, frame_count):
        wanted = _wanted(people)
        if not wanted:
            continue
        points: List[Dict[int, np.ndarray]] = [{} for _ in people]
        height, width = feed.shape
        for f, picture in feed.frames(min(wanted), max(wanted)):
            if not going():
                return Result(heads, people_seen, missed)
            here = wanted.get(f)
            if here:
                seen = measure(picture.permute(1, 2, 0).cpu().numpy(), [people[k][1][f] for k in here])
                for k, found in zip(here, seen):
                    if found is not None:
                        found = np.asarray(found, np.float64)[:, :2]
                        if _on_face(found, people[k][1][f], ASTRAY):
                            points[k][f] = found
        for k, (_, sights) in enumerate(people):
            at = sorted(points[k])
            missed += sum(k in here for here in wanted.values())
            if not at:
                continue
            people_seen += 1
            some = [at[i] for i in np.unique(np.linspace(0, len(at) - 1, VIEWS).astype(int))]
            alpha = fit_identity(model, [(points[k][f], (width, height)) for f in some])
            fits, before = {}, None
            for f in at:
                fit = fit_head(model, alpha, points[k][f], (width, height), before)
                if fit is not None and fit.error <= WORST:
                    fits[f] = before = fit
            for f, fit in _eased(fits, amount).items():
                if f in sights and _on_face(fit.camera.project(model.landmarks(fit.alpha, fit.beta) @ fit.R.T + fit.t), sights[f], OFF):
                    sights[f][HEAD] = pack(fit)
                    heads, missed = heads + 1, missed - 1
    return Result(heads, people_seen, missed)


def five(points: np.ndarray) -> np.ndarray:
    """The eyes, the nose and the corners of the mouth out of the 68."""
    return np.stack([points[36:42].mean(0), points[42:48].mean(0), points[30], points[48], points[54]])


def _on_face(points: np.ndarray, face: Any, limit: float) -> bool:
    """Do these 68 points lie on this face? In the box of somebody covered the network finds the person in front, and a
    head that is not on its face would cut the swap away."""
    kps, box = _field(face, "kps"), np.asarray(_field(face, "bbox"), float)
    size = max(*(box[2:4] - box[:2]), 1.0)
    return kps is None or np.linalg.norm(five(points) - np.asarray(kps, float), axis=1).mean() <= limit * size


def _wanted(people) -> Dict[int, List[int]]:
    """{frame: which of `people` to measure there}: every swapped one, and whoever is at one."""
    out: Dict[int, List[int]] = {}
    for f in sorted({f for person, sights in people if person.role == TARGET for f in sights}):
        boxes = {k: np.asarray(_field(sights[f], "bbox"), float) for k, (_, sights) in enumerate(people) if f in sights}
        targets = [k for k in boxes if people[k][0].role == TARGET]
        out[f] = [k for k in boxes if k in targets or any(_close(boxes[k], boxes[t]) for t in targets)]
    return out


def _close(a: np.ndarray, b: np.ndarray) -> bool:
    reach = NEAR * (b[2:] - b[:2])
    return bool((a[:2] < b[2:] + reach).all() and (a[2:] > b[:2] - reach).all())


def _eased(fits: Dict[int, HeadFit], amount: float) -> Dict[int, HeadFit]:
    """`amount` of the way from each frame's own fit to the smoothed one; frames that were bridged are taken as they are."""
    if amount <= 0 or not fits:
        return fits
    out = smooth(fits)
    for f, own in fits.items() if amount < 1 else ():
        calm = out[f]
        turn = cv2.Rodrigues(own.R.T @ calm.R)[0] * amount
        out[f] = HeadFit(own.R @ cv2.Rodrigues(turn)[0], own.t + (calm.t - own.t) * amount, own.alpha,
                         own.beta + (calm.beta - own.beta) * amount, own.camera, own.error)
    return out


class Points68:
    """The 68 point network of the buffalo_l pack in a session of its own, turned upright first. Freed with the stage:
    asking the shared analyser for these points would also change the head angles other parts of the render use."""

    def __init__(self) -> None:
        import roop.globals
        from insightface.model_zoo import get_model
        path = os.path.join(os.path.dirname(tracking_config.HEAD_ASSET), "buffalo_l", "1k3d68.onnx")
        cpu = roop.globals.CFG is not None and roop.globals.CFG.force_cpu
        # shortcut: no TensorRT here, its engine takes longer to build than most clips take to measure
        chain = [p for p in roop.globals.execution_providers or [] if "Tensorrt" not in str(p)]
        self._net = get_model(path, providers=["CPUExecutionProvider"] if cpu or not chain else chain)

    def __call__(self, picture: np.ndarray, faces: List[Any]) -> List[Optional[np.ndarray]]:
        from insightface.utils import face_align
        net, crops, back = self._net, [], []
        size = net.input_size[0]
        for face in faces:
            x0, y0, x1, y1 = (float(v) for v in _field(face, "bbox"))
            kps = _field(face, "kps")
            across = None if kps is None else np.asarray(kps[1], float) - np.asarray(kps[0], float)
            # a profile's eyes lie on top of each other: their line says nothing about the roll
            roll = 0.0 if across is None or np.hypot(*across) < 0.15 * (x1 - x0) else np.degrees(np.arctan2(*across[::-1]))
            crop, M = face_align.transform(picture, ((x0 + x1) / 2, (y0 + y1) / 2), size,
                                           size / (max(x1 - x0, y1 - y0, 1.0) * 1.5), -roll)
            crops.append(cv2.dnn.blobFromImage(crop, 1.0 / net.input_std, (size, size), (net.input_mean,) * 3, swapRB=True))
            back.append(cv2.invertAffineTransform(M))
        out: List[Optional[np.ndarray]] = []
        for crop, M in zip(crops, back):
            found = net.session.run(net.output_names, {net.input_name: crop})[0][0].reshape(-1, 3)[-68:, :2]
            found = (found + 1) * (size // 2)
            out.append(found @ M[:, :2].T + M[:, 2] if np.isfinite(found).all() else None)
        return out

    def close(self) -> None:
        self._net = None
