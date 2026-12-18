"""CPU reference solver for screened, edge-based Poisson image blending."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PoissonResult:
    image: np.ndarray
    residual: float
    iterations: int
    converged: bool


def solve_screened_poisson(
    I_s: np.ndarray,
    I_t: np.ndarray,
    W_geo: np.ndarray,
    fixed_mask: np.ndarray,
    mu: float | np.ndarray,
    *,
    tolerance: float = 1e-6,
    max_iterations: int = 1000,
) -> PoissonResult:
    """Blend source and target by minimizing a screened discrete gradient energy.

    Pixels with positive ``W_geo`` and not in ``fixed_mask`` are unknowns;
    every other pixel is a fixed target value. Each 4-neighbour edge contributes
    unit conductance. Its desired gradient is the target gradient outside the
    geometric support and a confidence-weighted source/target gradient inside.
    ``mu`` is a nonnegative scalar or per-pixel screening strength.
    """
    source = np.asarray(I_s, dtype=np.float64)
    target = np.asarray(I_t, dtype=np.float64)
    weights = np.asarray(W_geo, dtype=np.float64)
    fixed = np.asarray(fixed_mask)
    if source.ndim not in (2, 3) or target.shape != source.shape:
        raise ValueError("I_s and I_t must have the same HxW or HxWxC shape")
    if source.ndim == 3 and source.shape[2] == 0:
        raise ValueError("images must have at least one channel")
    height, width = source.shape[:2]
    if not height or not width or weights.shape != (height, width) or fixed.shape != (height, width):
        raise ValueError("W_geo and fixed_mask must match the nonempty image dimensions")
    if fixed.dtype.kind != "b":
        raise ValueError("fixed_mask must be boolean")
    if (not np.isfinite(source).all() or not np.isfinite(target).all()
            or not np.isfinite(weights).all() or np.any(weights < 0) or np.any(weights > 1)):
        raise ValueError("images and W_geo must be finite; W_geo must lie in [0, 1]")
    if not np.isfinite(tolerance) or tolerance <= 0 or not isinstance(max_iterations, (int, np.integer)) or max_iterations <= 0:
        raise ValueError("tolerance and max_iterations must be positive")
    screening = np.asarray(mu, dtype=np.float64)
    if screening.ndim == 0:
        if not np.isfinite(screening) or screening < 0:
            raise ValueError("mu must be finite and nonnegative")
        screening = np.full((height, width), float(screening))
    elif screening.shape != (height, width) or not np.isfinite(screening).all() or np.any(screening < 0):
        raise ValueError("mu must be finite, nonnegative, scalar or HxW")

    support = (weights > 0) & ~fixed
    flat_support = support.ravel()
    ids = np.full(height * width, -1, dtype=np.int64)
    ids[flat_support] = np.arange(np.count_nonzero(flat_support))
    count = int(np.count_nonzero(flat_support))
    output = target.copy()
    if not count:
        return PoissonResult(output.astype(np.result_type(I_s, I_t, np.float32), copy=False), 0.0, 0, True)

    # Edges are stored as endpoint indices. Their directed gradient is value[v]-value[u].
    u_parts, v_parts = [], []
    grid = np.arange(height * width).reshape(height, width)
    if width > 1:
        u_parts.append(grid[:, :-1].ravel()); v_parts.append(grid[:, 1:].ravel())
    if height > 1:
        u_parts.append(grid[:-1, :].ravel()); v_parts.append(grid[1:, :].ravel())
    if u_parts:
        u, v = np.concatenate(u_parts), np.concatenate(v_parts)
    else:
        u = v = np.empty(0, dtype=np.int64)
    active_edge = flat_support[u] | flat_support[v]
    u, v = u[active_edge], v[active_edge]
    iu, iv = ids[u], ids[v]
    sflat = source.reshape((height * width,) + source.shape[2:])
    tflat = target.reshape((height * width,) + target.shape[2:])
    edge_valid = (weights.ravel()[u] > 0) & (weights.ravel()[v] > 0)
    conf = np.where(edge_valid, (weights.ravel()[u] + weights.ravel()[v]) * 0.5, 0.0)
    # Invalid endpoint edges use target gradients; valid edges mix gradients
    # according to the average endpoint geometry confidence.
    gs, gt = sflat[v] - sflat[u], tflat[v] - tflat[u]
    g = gt + conf.reshape((-1,) + (1,) * (source.ndim - 2)) * (gs - gt)

    diag = screening.ravel()[flat_support].copy()
    for a, b in zip(iu, iv):
        if a >= 0: diag[a] += 1.0
        if b >= 0: diag[b] += 1.0
    # Components without a fixed Dirichlet neighbour or positive screening have
    # a constant nullspace and must not be silently regularized.
    adjacency = [[] for _ in range(count)]
    boundary = np.zeros(count, dtype=bool)
    for a, b in zip(iu, iv):
        if a >= 0 and b >= 0:
            adjacency[a].append(b); adjacency[b].append(a)
        elif a >= 0 or b >= 0:
            boundary[a if a >= 0 else b] = True
    seen = np.zeros(count, dtype=bool)
    screen_flat = screening.ravel()[flat_support]
    for start in range(count):
        if seen[start]: continue
        seen[start] = True
        queue = deque([start]); has_anchor = False
        while queue:
            node = queue.popleft()
            has_anchor |= boundary[node] or screen_flat[node] > 0
            for neighbor in adjacency[node]:
                if not seen[neighbor]: seen[neighbor] = True; queue.append(neighbor)
        if not has_anchor:
            raise np.linalg.LinAlgError("unscreened Poisson component has no fixed boundary")

    channels = 1 if source.ndim == 2 else source.shape[2]
    rhs = np.zeros((count, channels), dtype=np.float64)
    g2 = g.reshape((len(g), channels))
    target_unknown = tflat[flat_support].reshape((count, channels))
    for edge, (a, b) in enumerate(zip(iu, iv)):
        rhs_gradient = g2[edge]
        if a >= 0 and b >= 0:
            rhs[a] -= rhs_gradient
            rhs[b] += rhs_gradient
        elif a >= 0:
            rhs[a] += tflat[v[edge]] - rhs_gradient
        else:
            rhs[b] += tflat[u[edge]] + rhs_gradient
    source_unknown = sflat[flat_support].reshape((count, channels))
    rhs += screen_flat[:, None] * source_unknown

    def matvec_channel(x: np.ndarray) -> np.ndarray:
        y = screen_flat * x
        for a, b in zip(iu, iv):
            if a >= 0 and b >= 0:
                delta = x[a] - x[b]
                y[a] += delta
                y[b] -= delta
            elif a >= 0:
                y[a] += x[a]
            elif b >= 0:
                y[b] += x[b]
        return y

    solution = target_unknown.copy()
    residual_max, iterations = 0.0, 0
    for channel in range(channels):
        x = solution[:, channel].copy()
        r = rhs[:, channel] - matvec_channel(x)
        initial = float(np.linalg.norm(r))
        rhs_norm = float(np.linalg.norm(rhs[:, channel]))
        threshold = tolerance * max(rhs_norm, np.finfo(np.float64).tiny)
        if initial > threshold:
            z = r / diag
            p = z.copy()
            rz = float(r @ z)
            for iteration in range(1, max_iterations + 1):
                ap = matvec_channel(p)
                denom = float(p @ ap)
                if not np.isfinite(denom) or denom <= 0:
                    raise np.linalg.LinAlgError("Poisson CG encountered a non-positive curvature direction")
                alpha = rz / denom
                x += alpha * p
                r -= alpha * ap
                iterations = max(iterations, iteration)
                norm = float(np.linalg.norm(r))
                if norm <= threshold:
                    break
                z = r / diag
                next_rz = float(r @ z)
                p = z + (next_rz / rz) * p
                rz = next_rz
            else:
                raise np.linalg.LinAlgError(f"Poisson CG failed to converge in {max_iterations} iterations")
        solution[:, channel] = x
        actual = rhs[:, channel] - matvec_channel(x)
        relative = float(np.linalg.norm(actual)) / max(rhs_norm, np.finfo(np.float64).tiny)
        residual_max = max(residual_max, relative)
    if not np.isfinite(solution).all() or residual_max > tolerance:
        raise np.linalg.LinAlgError("Poisson solve failed its finite-output/residual gate")

    oflat = output.reshape((height * width, channels))
    oflat[flat_support] = solution
    if source.ndim == 2:
        output = output.reshape(height, width)
    return PoissonResult(output.astype(np.result_type(I_s, I_t, np.float32), copy=False), residual_max, iterations, True)
