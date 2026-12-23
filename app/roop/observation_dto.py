"""Immutable per-frame face observation (V5 P2A): one record, no second face model.

``bbox`` is half-open in pixel-edge coordinates; ``points`` are finite float pixel-centre
coordinates. ``score`` is the raw detector score and is NOT an identity probability.
"""
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
import math
import numbers
from types import MappingProxyType

POINT_STATES = ("observed", "imputed", "missing")


def _finite(name, value):
    if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _require_str(name, value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _freeze(value):
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if hasattr(value, "tolist"):             # numpy arrays stay writable through the caller's reference
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return value


@dataclass(frozen=True)
class ObservationPoint:
    x: float
    y: float
    state: str
    weight: float

    def __post_init__(self):
        object.__setattr__(self, "x", _finite("x", self.x))
        object.__setattr__(self, "y", _finite("y", self.y))
        if self.state not in POINT_STATES:
            raise ValueError(f"point state must be one of {POINT_STATES}")
        object.__setattr__(self, "weight", _finite("weight", self.weight))
        if not 0.0 <= self.weight <= 1.0:
            raise ValueError("point weight must lie in [0, 1]")
        if self.state == "missing" and self.weight != 0.0:
            raise ValueError("a missing point must have weight 0")


@dataclass(frozen=True)
class FaceObservation:
    frame_id: int
    pts: Fraction
    scene_id: str
    generation: int
    detector_id: str
    detector_digest: str
    bbox: tuple                      # half-open (x0, y0, x1, y1)
    score: float                     # raw detector score
    visible_fraction: float
    uncertainty: float
    points: tuple = ()
    flags: frozenset = field(default_factory=frozenset)
    detector_config: object = None
    unclipped_bbox: tuple | None = None
    masks: tuple = ()
    transforms: tuple = ()
    provenance_transform: object = None

    def __post_init__(self):
        if isinstance(self.frame_id, bool) or not isinstance(self.frame_id, int) or self.frame_id < 0:
            raise ValueError("frame_id must be a non-negative integer")
        if not isinstance(self.pts, Fraction):
            raise ValueError("pts must be a fractions.Fraction (rational time)")
        object.__setattr__(self, "scene_id", _require_str("scene_id", self.scene_id))
        object.__setattr__(self, "detector_id", _require_str("detector_id", self.detector_id))
        object.__setattr__(self, "detector_digest", _require_str("detector_digest", self.detector_digest))
        if isinstance(self.generation, bool) or not isinstance(self.generation, int) or self.generation < 0:
            raise ValueError("generation must be a non-negative integer")
        if not isinstance(self.bbox, Sequence) or len(self.bbox) != 4:
            raise ValueError("bbox must have four coordinates")
        x0, y0, x1, y1 = (_finite("bbox", v) for v in self.bbox)
        if not (x1 > x0 and y1 > y0):
            raise ValueError("bbox must be a positive-area half-open box")
        object.__setattr__(self, "bbox", (x0, y0, x1, y1))
        if self.unclipped_bbox is not None:
            if not isinstance(self.unclipped_bbox, Sequence) or len(self.unclipped_bbox) != 4:
                raise ValueError("unclipped_bbox must have four coordinates")
            ux0, uy0, ux1, uy1 = (_finite("unclipped_bbox", v) for v in self.unclipped_bbox)
            if not (ux1 > ux0 and uy1 > uy0):
                raise ValueError("unclipped_bbox must be a positive-area half-open box")
            object.__setattr__(self, "unclipped_bbox", (ux0, uy0, ux1, uy1))
        object.__setattr__(self, "score", _finite("score", self.score))
        vf = _finite("visible_fraction", self.visible_fraction)
        if not 0.0 <= vf <= 1.0:
            raise ValueError("visible_fraction must lie in [0, 1]")
        object.__setattr__(self, "visible_fraction", vf)
        unc = _finite("uncertainty", self.uncertainty)
        if unc < 0.0:
            raise ValueError("uncertainty must be non-negative")
        object.__setattr__(self, "uncertainty", unc)
        pts = tuple(self.points)
        for point in pts:
            if not isinstance(point, ObservationPoint):
                raise ValueError("points must be ObservationPoint records")
        object.__setattr__(self, "points", pts)
        if isinstance(self.flags, str):
            raise ValueError("flags must be a collection of strings")
        object.__setattr__(self, "flags", frozenset(self.flags))
        object.__setattr__(self, "masks", tuple(self.masks))
        object.__setattr__(self, "transforms", _freeze(tuple(self.transforms)))
        object.__setattr__(self, "provenance_transform", _freeze(self.provenance_transform))
        if self.detector_config is not None and not isinstance(self.detector_config, Mapping):
            raise ValueError("detector_config must be a mapping or None")
        object.__setattr__(self, "detector_config", _freeze(self.detector_config))

    @property
    def eligible(self) -> bool:
        """Some of the face was actually seen. The back of a head is never eligible for a swap."""
        return self.visible_fraction > 0.0 and any(p.state == "observed" for p in self.points)
