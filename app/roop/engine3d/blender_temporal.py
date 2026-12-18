"""Per-track causal temporal filtering and CPU reference compositing (Stage 6).

This module is an isolated numerical reference. It consumes observed states and
linear RGB arrays; it does not qualify assets or connect the 3D path to the app.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Sequence

import cv2
import numpy as np
from numpy.typing import NDArray

from .contracts import TrackState
from .kinematics import so3_exp, so3_log
from .poisson_solver import PoissonResult, solve_screened_poisson

_F32 = np.dtype(np.float32)


def _array(name: str, value: object, *, ndim: int | None = None) -> NDArray:
    result = np.asarray(value, dtype=np.float64)
    if (ndim is not None and result.ndim != ndim) or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a finite {ndim}-D array" if ndim is not None else f"{name} must be finite")
    return result


def _rotation(value: object) -> NDArray:
    result = _array("rotation", value, ndim=2)
    if result.shape != (3, 3) or not np.allclose(result.T @ result, np.eye(3), atol=2e-5) or not np.isclose(np.linalg.det(result), 1.0, atol=2e-5):
        raise ValueError("rotation must be a proper SO(3) matrix")
    return result


def _alpha(cutoff: float, dt: float) -> float:
    if not np.isfinite(cutoff) or cutoff <= 0.0 or not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("cutoff and dt must be finite and positive")
    tau = 1.0 / (2.0 * np.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


@dataclass(frozen=True, slots=True)
class OneEuroConfig:
    min_cutoff: float = 1.0
    beta: float = 0.0
    derivative_cutoff: float = 1.0
    max_cutoff: float = 30.0

    def __post_init__(self) -> None:
        if not all(np.isfinite(v) for v in (self.min_cutoff, self.beta, self.derivative_cutoff, self.max_cutoff)):
            raise ValueError("One-Euro parameters must be finite")
        if self.min_cutoff <= 0.0 or self.derivative_cutoff <= 0.0 or self.beta < 0.0 or self.max_cutoff < self.min_cutoff:
            raise ValueError("invalid One-Euro cutoff or beta")


@dataclass(slots=True)
class _VectorState:
    raw: NDArray
    smooth: NDArray
    derivative: NDArray


def _filter_vector(raw: NDArray, previous: _VectorState, dt: float, config: OneEuroConfig) -> _VectorState:
    if raw.shape != previous.raw.shape:
        return _VectorState(raw.copy(), raw.copy(), np.zeros_like(raw))
    derivative = (raw - previous.raw) / dt
    da = _alpha(config.derivative_cutoff, dt)
    derivative_hat = (1.0 - da) * previous.derivative + da * derivative
    cutoff = float(np.clip(config.min_cutoff + config.beta * np.linalg.norm(derivative_hat), config.min_cutoff, config.max_cutoff))
    a = _alpha(cutoff, dt)
    smooth = (1.0 - a) * previous.smooth + a * raw
    return _VectorState(raw.copy(), smooth, derivative_hat)


@dataclass(slots=True)
class _TrackHistory:
    frame_id: int
    pts: float
    raw_q: NDArray
    smooth_q: NDArray
    speed: float
    pivot_H: NDArray
    pivot_translation: _VectorState
    groups: dict[str, _VectorState]


class TemporalBlender:
    """Causal One-Euro filter over observed SO(3) and scalar/vector groups.

    ``history`` is accepted for the original interface; state is maintained per
    track so callers need not retain raw histories. ``expression_closure`` and
    cuts pass raw values through and reseed the track instead of weakening a
    closure observation with temporal averaging.
    """

    def __init__(
        self,
        *,
        rotation_min_cutoff: float = 1.0,
        rotation_beta: float = 0.08,
        scalar_min_cutoff: float = 1.0,
        derivative_cutoff: float = 1.0,
        max_cutoff: float = 30.0,
        max_gap_seconds: float = 0.5,
        max_frame_gap: int | None = None,
        pi_reset_margin: float = 1e-3,
    ) -> None:
        if (not np.isfinite(max_gap_seconds) or max_gap_seconds <= 0.0 or
                (max_frame_gap is not None and max_frame_gap < 1) or pi_reset_margin <= 0.0):
            raise ValueError("invalid temporal reset limits")
        self.rotation = OneEuroConfig(rotation_min_cutoff, rotation_beta, derivative_cutoff, max_cutoff)
        self.translation = OneEuroConfig(scalar_min_cutoff, 0.1, derivative_cutoff, max_cutoff)
        self.jaw = OneEuroConfig(scalar_min_cutoff, 0.05, derivative_cutoff, max_cutoff)
        self.expression = OneEuroConfig(scalar_min_cutoff, 0.02, derivative_cutoff, max_cutoff)
        self.gaze = OneEuroConfig(scalar_min_cutoff, 0.05, derivative_cutoff, max_cutoff)
        self.light = OneEuroConfig(scalar_min_cutoff, 0.01, derivative_cutoff, max_cutoff)
        self.max_gap_seconds = float(max_gap_seconds)
        self.max_frame_gap = None if max_frame_gap is None else int(max_frame_gap)
        self.pi_reset_margin = float(pi_reset_margin)
        self._tracks: dict[str, _TrackHistory] = {}

    @staticmethod
    def _seed(current: TrackState) -> _TrackHistory:
        q = _rotation(current.Q)
        pivot = np.asarray(current.pivot_H, dtype=np.float64)
        camera_flip = np.diag((1.0, -1.0, -1.0))
        r_ch = q @ camera_flip
        t_p = r_ch @ pivot + np.asarray(current.t, dtype=np.float64)
        vectors = {
            "jaw": np.asarray([current.jaw], dtype=np.float64),
            "psi": np.asarray(current.psi, dtype=np.float64),
            "gaze": np.asarray(current.gaze, dtype=np.float64),
            "light": np.asarray(current.light, dtype=np.float64),
        }
        groups = {name: _VectorState(x.copy(), x.copy(), np.zeros_like(x)) for name, x in vectors.items()}
        if current.jaw_components is not None:
            x = np.asarray(current.jaw_components, dtype=np.float64)
            groups["jaw_components"] = _VectorState(x.copy(), x.copy(), np.zeros_like(x))
        return _TrackHistory(current.frame_id, current.PTS, q.copy(), q.copy(), 0.0,
                             pivot.copy(), _VectorState(t_p.copy(), t_p.copy(), np.zeros_like(t_p)), groups)

    def reset(self, track_id: str | None = None) -> None:
        if track_id is None:
            self._tracks.clear()
        else:
            self._tracks.pop(track_id, None)

    def filter(
        self,
        history: Sequence[TrackState],
        current: TrackState,
        *,
        cut: bool = False,
        expression_closure: bool = False,
    ) -> TrackState:
        del history  # Raw observations are retained internally; never differentiate filtered output.
        q_raw = _rotation(current.Q)
        q = q_raw.copy()
        current_vectors = {
            "jaw": np.asarray([current.jaw], dtype=np.float64),
            "psi": _array("psi", current.psi, ndim=1),
            "gaze": _array("gaze", current.gaze, ndim=1),
            "light": _array("light", current.light, ndim=1),
        }
        if current.jaw_components is not None:
            current_vectors["jaw_components"] = _array("jaw_components", current.jaw_components, ndim=1)
        t_raw = _array("translation", current.t, ndim=1)
        pivot = _array("pivot", current.pivot_H, ndim=1)
        if t_raw.shape != (3,) or pivot.shape != (3,):
            raise ValueError("translation and pivot must be 3-vectors")

        previous = self._tracks.get(current.track_id)
        reset = cut or expression_closure or previous is None
        if previous is not None and not np.allclose(pivot, previous.pivot_H, rtol=0.0, atol=1e-9):
            raise ValueError("pivot_H must remain fixed for a temporal track")
        dt = 0.0
        if previous is not None and not reset:
            dt = float(current.PTS - previous.pts)
            frame_delta = current.frame_id - previous.frame_id
            if (dt <= 0.0 or dt > self.max_gap_seconds or frame_delta <= 0 or
                    (self.max_frame_gap is not None and frame_delta > self.max_frame_gap)):
                reset = True
            else:
                raw_delta = np.asarray(so3_log(previous.raw_q.T @ q_raw), dtype=np.float64)
                raw_angle = float(np.linalg.norm(raw_delta))
                if not np.isfinite(raw_angle) or raw_angle >= np.pi - self.pi_reset_margin:
                    reset = True
        if reset:
            seeded = self._seed(current)
            self._tracks[current.track_id] = seeded
            # A cut/closure is a pass-through frame; reacquisition starts cleanly.
            return current

        assert previous is not None
        raw_delta = np.asarray(so3_log(previous.raw_q.T @ q_raw), dtype=np.float64)
        speed = float(np.linalg.norm(raw_delta)) / dt
        ad = _alpha(self.rotation.derivative_cutoff, dt)
        speed_hat = (1.0 - ad) * previous.speed + ad * speed
        cutoff = float(np.clip(self.rotation.min_cutoff + self.rotation.beta * speed_hat,
                               self.rotation.min_cutoff, self.rotation.max_cutoff))
        gain = _alpha(cutoff, dt)
        correction = np.asarray(so3_log(previous.smooth_q.T @ q_raw), dtype=np.float64)
        q_smooth = previous.smooth_q @ np.asarray(so3_exp(gain * correction), dtype=np.float64)

        r_ch_raw = q_raw @ np.diag((1.0, -1.0, -1.0))
        pivot_raw = r_ch_raw @ pivot + t_raw
        translation_state = _filter_vector(pivot_raw, previous.pivot_translation, dt, self.translation)
        r_ch_smooth = q_smooth @ np.diag((1.0, -1.0, -1.0))
        t_smooth = translation_state.smooth - r_ch_smooth @ pivot

        groups: dict[str, _VectorState] = {}
        configs = {"jaw": self.jaw, "jaw_components": self.jaw, "psi": self.expression,
                   "gaze": self.gaze, "light": self.light}
        smoothed: dict[str, NDArray] = {}
        for name, raw in current_vectors.items():
            old = previous.groups.get(name)
            state = _filter_vector(raw, old, dt, configs[name]) if old is not None else _VectorState(raw.copy(), raw.copy(), np.zeros_like(raw))
            groups[name] = state
            smoothed[name] = state.smooth

        updates: dict[str, object] = {
            "Q": q_smooth.astype(np.asarray(current.Q).dtype, copy=False),
            "t": t_smooth.astype(np.asarray(current.t).dtype, copy=False),
            "jaw": float(smoothed["jaw"][0]),
            "psi": smoothed["psi"].astype(np.asarray(current.psi).dtype, copy=False),
            "gaze": smoothed["gaze"].astype(np.asarray(current.gaze).dtype, copy=False),
            "light": smoothed["light"].astype(np.asarray(current.light).dtype, copy=False),
        }
        if "jaw_components" in smoothed:
            components = smoothed["jaw_components"].copy()
            components[0] = updates["jaw"]
            updates["jaw_components"] = components.astype(np.asarray(current.jaw_components).dtype, copy=False)
        self._tracks[current.track_id] = _TrackHistory(
            current.frame_id, current.PTS, q_raw.copy(), q_smooth.copy(), speed_hat,
            pivot.copy(), translation_state, groups)
        return replace(current, **updates)


def _image(value: object, name: str) -> NDArray:
    image = np.asarray(value)
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype.kind != "f" or not np.isfinite(image).all():
        raise ValueError(f"{name} must be finite floating linear RGB [H,W,3]")
    return image


def _mask(value: object, shape: tuple[int, int], name: str) -> NDArray:
    mask = np.asarray(value, dtype=np.float64)
    if mask.shape != shape or not np.isfinite(mask).all() or np.any(mask < 0.0) or np.any(mask > 1.0):
        raise ValueError(f"{name} must match image size and be finite in [0,1]")
    return mask


def _down(image: NDArray) -> NDArray:
    return cv2.pyrDown(image, borderType=cv2.BORDER_REFLECT_101)


def _up(image: NDArray, size: tuple[int, int]) -> NDArray:
    h, w = size
    return cv2.pyrUp(image, dstsize=(w, h), borderType=cv2.BORDER_REFLECT_101)


def _gaussian_pyramid(image: NDArray, levels: int) -> list[NDArray]:
    result = [image]
    for _ in range(1, levels):
        result.append(_down(result[-1]))
    return result


def _laplacian_pyramid(gaussian: list[NDArray]) -> list[NDArray]:
    return [gaussian[k] - _up(gaussian[k + 1], gaussian[k].shape[:2]) for k in range(len(gaussian) - 1)] + [gaussian[-1]]


def _reconstruct_laplacian(laplacian: Sequence[NDArray]) -> NDArray:
    result = laplacian[-1]
    for index in range(len(laplacian) - 2, -1, -1):
        result = laplacian[index] + _up(result, laplacian[index].shape[:2])
    return result


def multiband_blend(
    I_s: object,
    I_t: object,
    W_geo: object,
    W_high: object,
    W_low: object | None = None,
    *,
    support: object | None = None,
    levels: int = 6,
) -> NDArray:
    """Blend linear RGB using scale-correct masks and at most six bands.

    Output is only a candidate. ``support`` and foreground opacity are restored
    once downstream with :func:`protected_composite`.
    """
    source, target = _image(I_s, "I_s"), _image(I_t, "I_t")
    if source.shape != target.shape:
        raise ValueError("I_s and I_t must have identical dimensions")
    h, w = target.shape[:2]
    if h == 0 or w == 0:
        return target.copy()
    geo = _mask(W_geo, (h, w), "W_geo")
    high = _mask(W_high, (h, w), "W_high")
    low = high if W_low is None else _mask(W_low, (h, w), "W_low")
    valid_support = geo > 0.0 if support is None else (_mask(support, (h, w), "support") > 0.0)
    if not np.any(valid_support) or not np.any(geo > 0.0):
        return target.copy()
    allowed = geo * valid_support
    high = np.minimum(high, allowed)
    low = np.minimum(low, allowed)
    if not isinstance(levels, int) or levels < 1:
        raise ValueError("levels must be a positive integer")
    count = min(levels, 6, 1 + int(np.floor(np.log2(max(1, min(h, w))))))

    # Pad symmetrically to a multiple of 2**(L-1), then crop exactly back.
    scale = 1 << (count - 1)
    pad_h = (-h) % scale
    pad_w = (-w) % scale
    pads = ((0, pad_h), (0, pad_w))
    def padded(image: NDArray) -> NDArray:
        return np.pad(image, pads + ((0, 0),), mode="reflect") if pad_h or pad_w else image
    src = padded(source)
    tgt = padded(target)
    # Do not let invalid source colors seed Gaussian/Laplacian support.
    support_pad = padded(valid_support[..., None].astype(np.float64)) > 0.0
    src = np.where(support_pad, src, tgt)
    high_pad = np.pad(high, pads, mode="reflect") if pad_h or pad_w else high
    low_pad = np.pad(low, pads, mode="reflect") if pad_h or pad_w else low
    gs, gt = _gaussian_pyramid(src, count), _gaussian_pyramid(tgt, count)
    ls, lt = _laplacian_pyramid(gs), _laplacian_pyramid(gt)
    wh, wl = _gaussian_pyramid(high_pad, count), _gaussian_pyramid(low_pad, count)
    bands: list[NDArray] = []
    for level, (a, b) in enumerate(zip(ls, lt)):
        mask = wh[level] if level <= 2 else wl[level]
        bands.append(mask[..., None] * a + (1.0 - mask[..., None]) * b)
    result = _reconstruct_laplacian(bands)[:h, :w]
    # Hard-protected points are exact even before Stage 6B restoration.
    result[~valid_support] = target[~valid_support]
    return result.astype(np.result_type(source.dtype, target.dtype), copy=False)


def protected_composite(candidate: object, target: object, U_final: object, K_occ: object) -> NDArray:
    """Apply verified support and foreground eligibility exactly once."""
    proposal, plate = _image(candidate, "candidate"), _image(target, "target")
    if proposal.shape != plate.shape:
        raise ValueError("candidate and target must have identical dimensions")
    shape = plate.shape[:2]
    support = _mask(U_final, shape, "U_final")
    eligible = _mask(K_occ, shape, "K_occ")
    alpha = support * eligible
    output = plate + alpha[..., None] * (proposal - plate)
    output[alpha == 0.0] = plate[alpha == 0.0]
    return output


def screened_poisson_blend(
    I_s: object,
    I_t: object,
    W_geo: object,
    fixed_mask: object,
    mu: object,
    *,
    tolerance: float = 1e-6,
    max_iterations: int = 2000,
) -> PoissonResult:
    """Run the independent screened-Poisson CPU solver with no fractional occlusion."""
    source, target = _image(I_s, "I_s"), _image(I_t, "I_t")
    if source.shape != target.shape:
        raise ValueError("I_s and I_t must have identical dimensions")
    shape = target.shape[:2]
    weight = _mask(W_geo, shape, "W_geo")
    fixed = np.asarray(fixed_mask)
    if fixed.shape != shape or fixed.dtype.kind != "b":
        raise ValueError("fixed_mask must be a boolean image matching the image dimensions")
    screening = np.asarray(mu, dtype=np.float64)
    if screening.ndim == 0:
        screening = np.full(shape, float(screening), dtype=np.float64)
    if screening.shape != shape or not np.isfinite(screening).all() or np.any(screening < 0.0):
        raise ValueError("mu must be finite, nonnegative and image-shaped or scalar")
    if not np.isfinite(tolerance) or tolerance <= 0.0 or not isinstance(max_iterations, (int, np.integer)) or max_iterations <= 0:
        raise ValueError("tolerance and max_iterations must be positive")
    try:
        return solve_screened_poisson(source, target, weight, fixed, screening,
                                      tolerance=tolerance, max_iterations=max_iterations)
    except np.linalg.LinAlgError:
        # The Poisson reference rejects unanchored/singular or unconverged
        # systems. Fall back to the bounded multiband candidate; the result
        # keeps ``converged=False`` so callers cannot mistake it for Poisson.
        support = (weight > 0.0) & ~fixed
        candidate = multiband_blend(source, target, weight, weight, weight, support=support)
        return PoissonResult(candidate, float("inf"), 0, False)
