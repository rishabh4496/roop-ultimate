"""CPU reference math for confidence-weighted flow and dynamic wrinkle transfer.

All inputs are explicit arrays. In particular, ``predicted_flow`` must be the
flow implied by the already-locked rigid pose; this module never estimates or
updates rigid pose.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from .contracts import TrackState


def _confidence_values(confidences: object) -> tuple[np.ndarray, np.ndarray | None]:
    """Read a confidence array (or a flow-confidence result) without coupling."""
    valid = None
    source = confidences
    if not isinstance(source, np.ndarray):
        for name in ("confidence", "confidences", "weights", "weight"):
            value = getattr(source, name, None)
            if value is not None:
                confidences = value
                break
        for name in ("valid", "valid_mask", "mask"):
            value = getattr(source, name, None)
            if value is not None:
                valid = np.asarray(value, dtype=bool)
                break
    weights = np.asarray(confidences, dtype=np.float64)
    if not np.all(np.isfinite(weights)) or np.any((weights < 0.0) | (weights > 1.0)):
        raise ValueError("flow confidences must be finite and in [0, 1]")
    if valid is not None and valid.shape != weights.shape:
        raise ValueError("flow validity mask must match confidence shape")
    return weights, valid


def flow_tracking_residual(
    observed_flow: NDArray,
    predicted_flow: NDArray,
    confidences: object,
    *,
    d_face: float = 1.0,
    sigma_flow: float = 1.0,
) -> float:
    """Return V4's confidence-weighted robust flow loss against locked-pose flow.

    ``observed_flow`` contains current projected points and ``predicted_flow``
    contains fixed goals (previous projection plus observed target flow).
    Errors are normalized by ``d_face`` before applying the bounded robust
    penalty. Invalid/nonfinite flow samples with zero confidence are ignored;
    absent valid evidence contributes zero loss.
    """
    observed = np.asarray(observed_flow, dtype=np.float64)
    predicted = np.asarray(predicted_flow, dtype=np.float64)
    if observed.shape != predicted.shape or observed.ndim < 1 or observed.shape[-1] != 2:
        raise ValueError("observed and predicted flow must have matching [..., 2] shapes")
    if not np.isfinite(d_face) or d_face <= 0.0:
        raise ValueError("d_face must be finite and positive")
    if not np.isfinite(sigma_flow) or sigma_flow <= 0.0:
        raise ValueError("sigma_flow must be finite and positive")
    weights, valid = _confidence_values(confidences)
    if weights.shape != observed.shape[:-1]:
        raise ValueError("confidence shape must match flow sample dimensions")
    finite = np.all(np.isfinite(observed), axis=-1) & np.all(np.isfinite(predicted), axis=-1)
    active = weights > 0.0
    if valid is not None:
        active &= valid
    if np.any(active & ~finite):
        raise ValueError("active flow samples must be finite")
    if not np.any(active):
        return 0.0
    error = np.linalg.norm(observed[active] - predicted[active], axis=-1) / float(d_face)
    w = weights[active]
    squared = error * error
    penalty = squared / (squared + float(sigma_flow) ** 2)
    return float(np.dot(w, penalty) / np.sum(w))


def expression_strain(
    vertices_neutral: NDArray,
    vertices_current: NDArray,
    edges: NDArray,
    *,
    edge_weights: NDArray | None = None,
    min_rest_length: float = 1e-8,
) -> NDArray[np.float64]:
    """Compute per-vertex rest-edge compression, invariant to rigid transforms.

    Each edge contributes its fractional shortening to both incident vertices;
    the returned vertex value is the mean over incident valid rest edges.
    Edge expansion contributes zero.
    """
    rest = np.asarray(vertices_neutral, dtype=np.float64)
    current = np.asarray(vertices_current, dtype=np.float64)
    edge_array = np.asarray(edges)
    if rest.ndim != 2 or rest.shape[1] != 3 or current.shape != rest.shape:
        raise ValueError("neutral and current vertices must have matching [N, 3] shapes")
    if not np.all(np.isfinite(rest)) or not np.all(np.isfinite(current)):
        raise ValueError("vertices must be finite")
    if not np.isfinite(min_rest_length) or min_rest_length <= 0.0:
        raise ValueError("min_rest_length must be finite and positive")
    if edge_array.ndim != 2 or edge_array.shape[1] != 2 or not np.issubdtype(edge_array.dtype, np.integer):
        raise ValueError("edges must be an integer [E, 2] array")
    if np.any(edge_array < 0) or np.any(edge_array >= len(rest)):
        raise ValueError("edge index out of range")
    if np.any(edge_array[:, 0] == edge_array[:, 1]):
        raise ValueError("edges cannot connect a vertex to itself")
    strain = np.zeros(len(rest), dtype=np.float64)
    counts = np.zeros(len(rest), dtype=np.float64)
    if not len(edge_array):
        return strain
    i, j = edge_array.T
    if edge_weights is None:
        weights = np.ones(len(edge_array), dtype=np.float64)
    else:
        weights = np.asarray(edge_weights, dtype=np.float64)
        if weights.shape != (len(edge_array),) or not np.all(np.isfinite(weights)) or np.any(weights < 0.0):
            raise ValueError("edge_weights must be finite, nonnegative, and shaped [E]")
    rest_lengths = np.linalg.norm(rest[i] - rest[j], axis=1)
    current_lengths = np.linalg.norm(current[i] - current[j], axis=1)
    keep = (rest_lengths > min_rest_length) & (weights > 0.0)
    if not np.any(keep):
        return strain
    i, j = i[keep], j[keep]
    edge_weights_kept = weights[keep]
    rest_lengths, current_lengths = rest_lengths[keep], current_lengths[keep]
    edge_strain = np.maximum(0.0, (rest_lengths - current_lengths) / rest_lengths)
    np.add.at(strain, i, edge_strain * edge_weights_kept)
    np.add.at(strain, j, edge_strain * edge_weights_kept)
    np.add.at(counts, i, edge_weights_kept)
    np.add.at(counts, j, edge_weights_kept)
    np.divide(strain, counts, out=strain, where=counts > 0.0)
    return strain


def apply_dynamic_wrinkle(
    S_base: NDArray,
    S_t: NDArray,
    H_0: NDArray | None,
    expression_strain: NDArray,
    confidences: object,
    *,
    kappa: float,
    h_max: float,
    S_low: NDArray | None = None,
) -> NDArray[np.float64]:
    """Transfer only expression-dependent high-frequency log detail.

    ``H_0`` is subtracted from ``log(S_t) - log(S_low)``; the wrinkle
    multiplier is applied to the separately supplied shadow-blended
    ``S_base``. This cancels static target detail under partial shadow
    confidence. A missing baseline disables transfer. If ``S_low`` is
    omitted, ``S_base`` is treated as the low-frequency reference.
    """
    base = np.asarray(S_base, dtype=np.float64)
    if not np.all(np.isfinite(base)) or np.any(base <= 0.0):
        raise ValueError("S_base must be finite and strictly positive")
    if H_0 is None:
        return base.copy()
    current = np.asarray(S_t, dtype=np.float64)
    low = base if S_low is None else np.asarray(S_low, dtype=np.float64)
    baseline = np.asarray(H_0, dtype=np.float64)
    strain = np.asarray(expression_strain, dtype=np.float64)
    if not np.all(np.isfinite(current)) or np.any(current <= 0.0):
        raise ValueError("S_t must be finite and strictly positive")
    if not np.all(np.isfinite(low)) or np.any(low <= 0.0):
        raise ValueError("S_low must be finite and strictly positive")
    if not np.all(np.isfinite(baseline)):
        raise ValueError("H_0 must be finite")
    if not np.all(np.isfinite(strain)) or np.any((strain < 0.0) | (strain > 1.0)):
        raise ValueError("expression_strain must be finite and in [0, 1]")
    if not np.isfinite(kappa) or not 0.0 <= kappa <= 1.0:
        raise ValueError("kappa must be finite and in [0, 1]")
    if not np.isfinite(h_max) or h_max <= 0.0:
        raise ValueError("h_max must be finite and positive")
    weights, valid = _confidence_values(confidences)
    try:
        residual = np.log(current) - np.log(low) - baseline
        gate = strain * weights
        if valid is not None:
            gate = gate * valid
        if gate.shape == residual.shape[:-1]:
            gate = gate[..., None]
        transfer = np.clip(float(kappa) * gate * residual, -float(h_max), float(h_max))
        log_result = np.log(base) + transfer
        # Guard representable extremes while preserving the requested log bound
        # for ordinary image/texture values.
        limits = np.finfo(np.float64)
        log_result = np.clip(log_result, np.log(limits.tiny), np.log(limits.max))
        result = np.where(transfer == 0.0, base, np.exp(log_result))
    except ValueError as exc:
        raise ValueError("wrinkle inputs must be broadcast-compatible") from exc
    if not np.all(np.isfinite(result)) or np.any(result <= 0.0):
        raise ValueError("wrinkle transfer produced a non-positive or non-finite result")
    return result


class FlowWrinkleModel(Protocol):
    def estimate_detail(
        self, previous_rgb: NDArray, current_rgb: NDArray, previous: TrackState, current: TrackState
    ) -> NDArray: ...
