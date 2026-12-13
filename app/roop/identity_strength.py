"""Stage 3: identity strength, the source identity interpolated toward the TARGET's own.

`swap_identity_strength` (Settings, ``ROOP_SWAP_IDENTITY_STRENGTH``) is a spherical interpolation on the unit
ArcFace hypersphere between the target face's identity and the source's:

    z = slerp(target, source, strength)          strength 1.0 = the source alone (the default, bit-identical)

The swap nets condition skull, jaw and cheek proportions on the identity vector along with everything else, so
pulling it part of the way back toward the target keeps the target's head shape and proportions and leaves less
of the source's to clash with the target's silhouette (the "bobblehead" edge), at the price of a weaker likeness.
It is a creative control, not a fix. Measured on 18 real crops (hyperswap): ArcFace cosine of the swap to
the source / target is 0.785 / 0.09 at 1.0, 0.755 / 0.19 at 0.85, 0.617 / 0.38 at 0.7, 0.205 / 0.79 at 0.5;
the net is strongly non-linear past 0.7.

The target vector is the pre-pass TRACK's identity mean when the face carries a ``_track_id`` with one (Stage 1:
pose-weighted, so stable through a head turn); a per-frame embedding would make the mixed identity jitter with
the target's own recognition noise. Without a track it falls back to the face's own embedding.

Applied in ``ProcessMgr.process_face`` after the pose-matched source selection and the Identity Blender, to the
vector the swapper will read; image-source swappers, CSCS (its own recogniser space) and DFM models (no identity
input) are skipped.
"""
from __future__ import annotations

import os
from typing import Any, Mapping, Optional

import numpy as np

ENV = "ROOP_SWAP_IDENTITY_STRENGTH"
#: Below this the interpolation is not applied (1.0 within float noise).
_EPS = 1e-3


def strength_from(cfg: Any = None, environ: Mapping[str, str] = os.environ) -> float:
    """The configured strength in [0, 1]; 1.0 when unset or malformed."""
    raw = environ.get(ENV)
    if raw is None:
        raw = getattr(cfg, "swap_identity_strength", 1.0) if cfg is not None else 1.0
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return 1.0
    if not np.isfinite(value):
        return 1.0
    return float(min(1.0, max(0.0, value)))


def _unit(v: Any) -> Optional[np.ndarray]:
    if v is None:
        return None
    a = np.asarray(v, dtype=np.float64).reshape(-1)
    if a.size != 512 or not np.all(np.isfinite(a)):
        return None
    n = float(np.linalg.norm(a))
    return a / n if n > 1e-9 else None


def slerp(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    """Unit-sphere interpolation from ``a`` (t=0) to ``b`` (t=1); both unit vectors."""
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if dot > 0.9995:                                   # nearly parallel: lerp is exact to 1e-7 here
        out = a + t * (b - a)
    else:
        omega = np.arccos(dot)
        s = np.sin(omega)
        out = (np.sin((1.0 - t) * omega) / s) * a + (np.sin(t * omega) / s) * b
    return out / np.linalg.norm(out)


def _get(face: Any, name: str):
    if face is None:
        return None
    getter = getattr(face, "get", None)
    if isinstance(face, dict) or callable(getter):
        v = face.get(name)
        if v is not None:
            return v
    return getattr(face, name, None)


def target_identity(target_face: Any, track_map: Optional[Mapping[int, Any]] = None) -> Optional[np.ndarray]:
    """The target's unit identity: its track's identity mean when known, else its own embedding."""
    tid = _get(target_face, "_track_id")
    if tid is not None and track_map:
        entry = track_map.get(int(tid))
        if entry is not None:
            mean = entry[1] if isinstance(entry, (tuple, list)) and len(entry) > 1 else entry
            u = _unit(mean)
            if u is not None:
                return u
    for name in ("normed_embedding", "embedding"):
        u = _unit(_get(target_face, name))
        if u is not None:
            return u
    return None


def mixed_identity(source_face: Any, target_face: Any, strength: float,
                   track_map: Optional[Mapping[int, Any]] = None) -> Optional[np.ndarray]:
    """The unit vector to swap with, or None to leave the source untouched (strength ~1, or no target vector)."""
    if strength >= 1.0 - _EPS:
        return None
    src = _unit(_get(source_face, "normed_embedding"))
    if src is None:
        src = _unit(_get(source_face, "embedding"))
    tgt = target_identity(target_face, track_map)
    if src is None or tgt is None:
        return None
    return slerp(tgt, src, float(strength)).astype(np.float32)
