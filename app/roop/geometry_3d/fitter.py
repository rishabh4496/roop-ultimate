"""Deterministic CPU pose, expression and track fitting for ICT landmarks."""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import cv2
import numpy as np

from .base import Camera, HeadFit


_ALPHA = 100
_BETA = 53
# What an ordinary face looks like, against which the points are weighed. 68 points alone say little about the cheeks:
# without this they were puffed up to explain a point or two.
_NOISE = 0.007               # of the face: how far the point finder is off
_EXPRESSION = 0.3            # how strong an expression usually is, 0..1
_CHANGE = 0.15               # and how much of it changes from one frame to the next
_GOOD = 0.06                 # of the face width: above it the frame is also fitted from nothing


def _project(points: np.ndarray, R: np.ndarray, t: np.ndarray, camera: Camera) -> tuple[np.ndarray, np.ndarray]:
    cam = points @ R.T + t
    z = np.maximum(cam[:, 2], 1e-6)
    return cam[:, :2] * (camera.f / z[:, None]) + (camera.cx, camera.cy), cam


def _basis(model: object, name: str, beta: bool) -> np.ndarray:
    cached = getattr(model, "_lm_exp" if beta else "_lm_id", None)
    if cached is not None:
        return np.asarray(cached, dtype=np.float64).reshape(_BETA if beta else _ALPHA, 68, 3)
    deltas = np.asarray(getattr(model, "exp_deltas" if beta else "id_deltas"), dtype=np.float32)
    indices = np.asarray(model.lm_68_idx, dtype=np.intp)
    return deltas[:, indices, :].astype(np.float64)


def _normals(points: np.ndarray, supplied: np.ndarray | None = None) -> np.ndarray:
    """Approximate outward landmark normals from the local face shape."""
    if supplied is not None and np.asarray(supplied).shape == (68, 3):
        value = np.asarray(supplied, dtype=np.float64)
        length = np.linalg.norm(value, axis=1)
        if np.count_nonzero(length > 0.5) > 40:
            value = value / np.maximum(length[:, None], 1e-8)
            if np.all(length > 0.5):
                return value
            return np.where((length > 0.5)[:, None], value, _normals(points))
    center = np.median(points, axis=0)
    span = np.maximum(np.ptp(points, axis=0), 1e-3)
    normals = np.column_stack(((points[:, 0] - center[0]) / (0.55 * span[0]),
                               (points[:, 1] - center[1]) / (0.7 * span[1]),
                               np.ones(len(points))))
    return normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)


def _visibility(points: np.ndarray, R: np.ndarray, normals: np.ndarray | None = None) -> np.ndarray:
    view = R.T @ np.array((0.0, 0.0, -1.0))
    facing = _normals(points, normals) @ view
    return 0.08 + 0.92 * np.square(np.maximum(facing, 0.0))


def _valid_pose(R: np.ndarray, t: np.ndarray, points: np.ndarray) -> bool:
    return (np.isfinite(R).all() and np.isfinite(t).all() and t[2] > 0.0
            and float((R @ np.array((0.0, 0.0, 1.0)))[2]) < 0.18
            and np.all((points @ R.T + t)[:, 2] > 1e-3))


def _candidate_error(points3: np.ndarray, observed: np.ndarray, R: np.ndarray, t: np.ndarray,
                     camera: Camera, user_weight: np.ndarray, normals: np.ndarray | None,
                     rigid: np.ndarray) -> float:
    projected, cam = _project(points3, R, t, camera)
    if not _valid_pose(R, t, points3):
        return float("inf")
    residual = np.linalg.norm(projected - observed, axis=1)[rigid]
    weight = (user_weight * _visibility(points3, R, normals))[rigid]
    order = np.argsort(residual)
    # A trimmed objective makes a handful of bad detector points unable to choose a pose.
    count = max(12, int(np.count_nonzero(weight) * 0.78))
    chosen = order[:count]
    return float(np.average(np.minimum(residual[chosen], 12.0), weights=weight[chosen]))


def _solve_pose(points3: np.ndarray, observed: np.ndarray, camera: Camera, user_weight: np.ndarray,
                before: HeadFit | None, normals: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray] | None:
    K = camera.matrix()
    obj = np.ascontiguousarray(points3, dtype=np.float64)
    img = np.ascontiguousarray(observed, dtype=np.float64)
    rigid = np.zeros(68, dtype=bool)
    rigid[17:48] = True
    rigid &= user_weight > 0
    if np.count_nonzero(rigid) < 8:
        rigid = user_weight > 0
    candidates: list[tuple[np.ndarray, np.ndarray]] = []

    def add(result: tuple[bool, np.ndarray | None, np.ndarray | None]) -> None:
        ok, rv, tv = result
        if ok and rv is not None and tv is not None:
            R, _ = cv2.Rodrigues(rv)
            t = tv.reshape(3)
            if _valid_pose(R, t, obj):
                candidates.append((R, t))

    try:
        add(cv2.solvePnP(obj[rigid], img[rigid], K, None, flags=cv2.SOLVEPNP_EPNP))
    except cv2.error:
        pass
    if before is not None:
        rv, _ = cv2.Rodrigues(np.asarray(before.R, dtype=np.float64))
        tv = np.asarray(before.t, dtype=np.float64).reshape(3, 1).copy()
        try:
            add(cv2.solvePnP(obj[rigid], img[rigid], K, None, rv, tv, True, cv2.SOLVEPNP_ITERATIVE))
        except cv2.error:
            pass
    if not candidates:
        # Seed the fallback in the known front-facing hemisphere.
        R0 = np.diag((1.0, -1.0, -1.0))
        center = np.mean(obj, axis=0)
        face_size = max(float(np.ptp(obj[:, 0])), float(np.ptp(obj[:, 1])), 1.0)
        image_size = max(float(np.ptp(img[:, 0])), float(np.ptp(img[:, 1])), 1.0)
        depth = camera.f * face_size / image_size
        mean_pixel = np.average(img, axis=0, weights=np.maximum(user_weight, 1e-3))
        tc = np.array(((mean_pixel[0] - camera.cx) * depth / camera.f,
                       (mean_pixel[1] - camera.cy) * depth / camera.f, depth)) - R0 @ center
        rv0, _ = cv2.Rodrigues(R0)
        try:
            add(cv2.solvePnP(obj[rigid], img[rigid], K, None, rv0, tc.reshape(3, 1), True, cv2.SOLVEPNP_ITERATIVE))
        except cv2.error:
            pass
    if not candidates:
        return None

    R, t = min(candidates, key=lambda pose: _candidate_error(
        obj, img, *pose, camera, user_weight, normals, rigid))
    for _ in range(1):
        projected, _ = _project(obj, R, t, camera)
        residual = np.linalg.norm(projected - img, axis=1)
        vis = _visibility(obj, R, normals)
        med = float(np.median(residual[rigid]))
        mad = float(np.median(np.abs(residual[rigid] - med)))
        keep = rigid & (residual <= max(3.5, med + 3.0 * 1.4826 * mad)) & (vis >= 0.18)
        if np.count_nonzero(keep) < 8:
            keep = rigid & (residual <= max(5.0, med + 4.0 * 1.4826 * mad))
        if np.count_nonzero(keep) < 8:
            break
        rv, _ = cv2.Rodrigues(R)
        tv = t.reshape(3, 1).copy()
        try:
            ok, rv, tv = cv2.solvePnP(obj[keep], img[keep], K, None, rv, tv, True, cv2.SOLVEPNP_ITERATIVE)
        except cv2.error:
            break
        if not ok:
            break
        Rnew, _ = cv2.Rodrigues(rv)
        tnew = tv.reshape(3)
        if _valid_pose(Rnew, tnew, obj):
            R, t = Rnew, tnew
    return R, t


def _robust_weights(points3: np.ndarray, observed: np.ndarray, R: np.ndarray, t: np.ndarray,
                    camera: Camera, user: np.ndarray, normals: np.ndarray | None = None) -> np.ndarray:
    predicted, _ = _project(points3, R, t, camera)
    residual = np.linalg.norm(predicted - observed, axis=1)
    robust = np.minimum(1.0, 3.0 / np.maximum(residual, 1e-6))
    return user * _visibility(points3, R, normals) * robust


def _refine(model: object, alpha: np.ndarray, beta: np.ndarray, points: np.ndarray, R: np.ndarray, t: np.ndarray,
            camera: Camera, user: np.ndarray, prior: np.ndarray | None = None, rounds: int = 4) -> HeadFit | None:
    """Pose and expression solved together, from a start nearby. Weights that reach 0 or 1 are held there and the rest is
    solved again: cutting them off afterwards leaves a pose that made room for an expression nobody can have."""
    normals = getattr(model, "_lm_normals", None)
    rest = model.landmarks(alpha, np.zeros(_BETA, np.float32)).astype(np.float64)
    basis = _basis(model, "exp_deltas", True)
    rows, moves = basis.reshape(_BETA, -1), basis.transpose(1, 2, 0)
    R, t, beta = np.array(R, np.float64), np.array(t, np.float64), np.clip(beta, 0.0, 1.0).astype(np.float64)
    some = np.arange(6, 6 + _BETA)
    noise = (_NOISE * max(float(np.ptp(points[:, 0])), float(np.ptp(points[:, 1])))) ** 2      # square pixels
    for _ in range(rounds):
        shape = rest + (beta @ rows).reshape(68, 3)
        turned = shape @ R.T
        cam = turned + t
        z = cam[:, 2]
        if not np.isfinite(cam).all() or z.min() <= 1e-3:
            return None
        jac = np.zeros((68, 2, 3))
        jac[:, 0, 0] = jac[:, 1, 1] = camera.f / z
        jac[:, :, 2] = -camera.f * cam[:, :2] / (z * z)[:, None]
        left = points - (cam[:, :2] * (camera.f / z)[:, None] + (camera.cx, camera.cy))
        weight = np.sqrt(_robust_weights(shape, points, R, t, camera, user, normals))
        design = np.empty((68, 2, 6 + _BETA))
        for k in range(3):                                      # a small turn about axis k moves a point by k x point
            i, j = (k + 1) % 3, (k + 2) % 3
            design[:, :, k] = jac[:, :, j] * turned[:, i, None] - jac[:, :, i] * turned[:, j, None]
        design[:, :, 3:6] = jac
        design[:, :, 6:] = jac @ R @ moves
        A = (design * weight[:, None, None]).reshape(136, -1)
        gram, right = A.T @ A, A.T @ (left * weight[:, None]).ravel()
        rest_pull, last_pull = noise / _EXPRESSION ** 2, 0.0 if prior is None else noise / _CHANGE ** 2
        gram[some, some] += rest_pull + last_pull
        right[6:] -= (rest_pull + last_pull) * beta - (0.0 if prior is None else last_pull * prior)
        free, step = np.ones(6 + _BETA, bool), np.zeros(6 + _BETA)
        for _ in range(3):
            step[free] = np.linalg.solve(gram[np.ix_(free, free)], right[free] - gram[np.ix_(free, ~free)] @ step[~free])
            reached = np.clip(beta + step[6:], 0.0, 1.0) - beta
            past = np.r_[np.zeros(6, bool), reached != step[6:]] & free
            step[6:] = reached
            if not past.any():
                break
            free &= ~past
        R, t, beta = cv2.Rodrigues(step[:3])[0] @ R, t + step[3:6], beta + step[6:]
    shape = rest + (beta @ rows).reshape(68, 3)
    if not _valid_pose(R, t, shape):
        return None
    seen, _ = _project(shape, R, t, camera)
    width = max(float(np.ptp(seen[:, 0])), 0.15 * float(np.ptp(seen[:, 1])), 1.0)
    error = float(np.median(np.linalg.norm(seen - points, axis=1)) / width)
    return HeadFit(R, t, alpha.copy(), np.clip(beta, 0.0, 1.0).astype(np.float32), camera, error)


def fit_head(model: object, alpha: np.ndarray, points: np.ndarray, size: tuple[int, int],
             before: HeadFit | None = None, weights: np.ndarray | None = None) -> HeadFit | None:
    """Pose and expression of one frame. `before`, the fit of the frame before, is where it starts from while that works."""
    try:
        obs = np.asarray(points, dtype=np.float64)
        a = np.asarray(alpha, dtype=np.float32).reshape(-1)
        width, height = map(int, size)
        if obs.shape != (68, 2) or a.shape != (_ALPHA,) or width < 2 or height < 2 or not np.isfinite(obs).all():
            return None
        user = np.ones(68, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
        if user.shape != (68,) or not np.isfinite(user).all() or np.any(user < 0) or np.count_nonzero(user) < 8:
            return None
        if np.ptp(obs[:, 0]) < 2.0 or np.ptp(obs[:, 1]) < 2.0:
            return None
        camera, best = Camera.of(width, height), None
        if before is not None:
            best = _refine(model, a, before.beta, obs, before.R, before.t, camera, user, before.beta)
        if best is None or best.error > _GOOD:
            beta = np.zeros(_BETA, np.float32)
            pose = _solve_pose(model.landmarks(a, beta).astype(np.float64), obs, camera, user, None,
                               getattr(model, "_lm_normals", None))
            anew = None if pose is None else _refine(model, a, beta, obs, *pose, camera, user, rounds=8)
            best = min((x for x in (best, anew) if x is not None), key=lambda x: x.error, default=None)
        return best if best is not None and best.error <= 0.25 else None
    except (ValueError, TypeError, AttributeError, cv2.error, np.linalg.LinAlgError):
        return None


def fit_identity(model: object, views: Sequence[tuple[np.ndarray, tuple[int, int]]]) -> np.ndarray:
    """Jointly estimate one identity while letting each photo keep its own pose and expression."""
    alpha = np.zeros(_ALPHA, dtype=np.float32)
    valid: list[tuple[np.ndarray, Camera, np.ndarray]] = []
    for points, size in views:
        obs = np.asarray(points, dtype=np.float64)
        try:
            width, height = map(int, size)
        except (TypeError, ValueError):
            continue
        if obs.shape == (68, 2) and np.isfinite(obs).all() and width >= 2 and height >= 2:
            valid.append((obs, Camera.of(width, height), np.ones(68, dtype=np.float64)))
    if not valid:
        return alpha
    fits: list[HeadFit | None] = [None] * len(valid)
    for _ in range(3):
        for i, (obs, camera, weight) in enumerate(valid):
            fits[i] = fit_head(model, alpha, obs, (int(camera.cx * 2), int(camera.cy * 2)), fits[i], weight)
        rows, targets, row_weights = [], [], []
        # the same faults of the point finder are in every view, so more views do not make them count for less
        noise = sum((_NOISE * max(np.ptp(o[:, 0]), np.ptp(o[:, 1]))) ** 2 for o, _, _ in valid)
        basis = _basis(model, "id_deltas", False)
        for (obs, camera, user), fit in zip(valid, fits):
            if fit is None:
                continue
            shape = model.landmarks(alpha, fit.beta).astype(np.float64)
            predicted, cam = _project(shape, fit.R, fit.t, camera)
            dcam = np.einsum("ij,kpj->kpi", fit.R, basis, optimize=False)
            z = np.maximum(cam[:, 2], 1e-6)
            jac = np.zeros((68, 2, 3), dtype=np.float64)
            jac[:, 0, 0] = camera.f / z
            jac[:, 0, 2] = -camera.f * cam[:, 0] / (z * z)
            jac[:, 1, 1] = camera.f / z
            jac[:, 1, 2] = -camera.f * cam[:, 1] / (z * z)
            rows.append(np.einsum("pij,kpj->pik", jac, dcam, optimize=False).reshape(136, _ALPHA))
            targets.append((obs - predicted).reshape(-1))
            row_weights.append(np.repeat(np.sqrt(_robust_weights(
                shape, obs, fit.R, fit.t, camera, user, getattr(model, "_lm_normals", None))), 2))
        if not rows:
            break
        A = np.concatenate(rows, axis=0)
        y = np.concatenate(targets)
        w = np.concatenate(row_weights)
        A, y = A * w[:, None], y * w
        gram = A.T @ A
        try:
            alpha += np.linalg.solve(gram + noise * np.eye(_ALPHA), A.T @ y - noise * alpha).astype(np.float32)
        except np.linalg.LinAlgError:
            break
        alpha = np.clip(alpha, -3.0, 3.0)
    return alpha.astype(np.float32)


def _matrix_to_quaternion(R: np.ndarray) -> np.ndarray:
    q = np.empty(4, dtype=np.float64)
    trace = float(np.trace(R))
    if trace > 0:
        s = np.sqrt(trace + 1.0) * 2.0
        q[:] = (0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s,
                (R[1, 0] - R[0, 1]) / s)
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = np.sqrt(max(1.0 + R[i, i] - R[j, j] - R[k, k], 1e-12)) * 2.0
        q[0] = (R[k, j] - R[j, k]) / s
        q[i + 1] = 0.25 * s
        q[j + 1] = (R[j, i] + R[i, j]) / s
        q[k + 1] = (R[k, i] + R[i, k]) / s
    q /= np.linalg.norm(q)
    return -q if q[0] < 0 else q


def _quaternion_to_matrix(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / np.linalg.norm(q)
    return np.array(((1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
                     (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
                     (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y))))


def _slerp(R0: np.ndarray, R1: np.ndarray, amount: float) -> np.ndarray:
    q0, q1 = _matrix_to_quaternion(R0), _matrix_to_quaternion(R1)
    dot = float(np.dot(q0, q1))
    if dot < 0:
        q1, dot = -q1, -dot
    if dot > 0.9995:
        return _quaternion_to_matrix((1.0 - amount) * q0 + amount * q1)
    theta = np.arccos(np.clip(dot, -1.0, 1.0))
    return _quaternion_to_matrix((np.sin((1.0 - amount) * theta) * q0 + np.sin(amount * theta) * q1) / np.sin(theta))


def smooth(fits: Mapping[int, HeadFit]) -> dict[int, HeadFit]:
    """Smooth each nearby run symmetrically so steady turns keep their timing."""
    if not fits:
        return {}
    source = dict(sorted(fits.items()))
    keys = list(source)
    expanded = dict(source)
    for left, right in zip(keys, keys[1:]):
        gap = right - left - 1
        if 0 < gap <= 5:
            a, b = source[left], source[right]
            for frame in range(left + 1, right):
                u = (frame - left) / (right - left)
                expanded[frame] = HeadFit(_slerp(a.R, b.R, u), (1 - u) * a.t + u * b.t,
                                          (1 - u) * a.alpha + u * b.alpha, (1 - u) * a.beta + u * b.beta,
                                          a.camera, (1 - u) * a.error + u * b.error)
    out = dict(expanded)
    ordered = sorted(expanded)
    runs: list[list[int]] = []
    for frame in ordered:
        if not runs or frame - runs[-1][-1] > 1:
            runs.append([frame])
        else:
            runs[-1].append(frame)
    kernel = np.array((1.0, 2.0, 3.0, 2.0, 1.0)) / 9.0
    for run in runs:
        if len(run) < 2:
            continue
        values = [expanded[frame] for frame in run]
        if all(np.array_equal(values[0].R, item.R) and np.array_equal(values[0].t, item.t)
               and np.array_equal(values[0].beta, item.beta) for item in values[1:]):
            continue
        n = len(run)
        step_left, _ = cv2.Rodrigues(values[0].R.T @ values[1].R)
        step_right, _ = cv2.Rodrigues(values[-2].R.T @ values[-1].R)
        for pos, frame in enumerate(run):
            center = expanded[frame]
            neighbors = []
            trans_values, beta_values, rotations = [], [], []
            for offset in (-2, -1, 0, 1, 2):
                index = pos + offset
                if index < 0:
                    item = values[0]
                    trans_values.append(item.t + index * (values[1].t - values[0].t))
                    beta_values.append(item.beta + index * (values[1].beta - values[0].beta))
                    step, _ = cv2.Rodrigues(step_left * index)
                    rotations.append(item.R @ step)
                elif index >= n:
                    item = values[-1]
                    extra = index - (n - 1)
                    trans_values.append(item.t + extra * (values[-1].t - values[-2].t))
                    beta_values.append(item.beta + extra * (values[-1].beta - values[-2].beta))
                    step, _ = cv2.Rodrigues(step_right * extra)
                    rotations.append(item.R @ step)
                else:
                    item = values[index]
                    trans_values.append(item.t)
                    beta_values.append(item.beta)
                    rotations.append(item.R)
            trans = sum(weight * value for weight, value in zip(kernel, trans_values))
            beta = sum(weight * value for weight, value in zip(kernel, beta_values))
            logs = []
            for rotation in rotations:
                delta, _ = cv2.Rodrigues(center.R.T @ rotation)
                logs.append(delta.reshape(3))
            tangent = sum(weight * value for weight, value in zip(kernel, logs))
            delta, _ = cv2.Rodrigues(tangent.reshape(3, 1))
            R = center.R @ delta
            out[frame] = HeadFit(R, trans, center.alpha, np.clip(beta, 0.0, 1.0), center.camera, center.error)
    return dict(sorted(out.items()))
