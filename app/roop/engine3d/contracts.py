"""Typed, validated data contracts for the isolated 3D engine stages."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal, Mapping

import numpy as np
from numpy.typing import NDArray


def _float_array(name: str, value: object, shape: tuple[int, ...] | None = None) -> NDArray:
    array = np.asarray(value)
    if array.dtype.kind != "f" or array.dtype.itemsize < 4:
        raise TypeError(f"{name} must use FP32 or FP64")
    if shape is not None and array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite")
    return array


def _indices(name: str, value: object, shape: tuple[int, ...] | None = None) -> NDArray:
    array = np.asarray(value)
    if array.dtype.kind not in "iu":
        raise TypeError(f"{name} must use an integer dtype")
    if shape is not None and array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {array.shape}")
    return array


def _proper_rotations(name: str, rotations: NDArray) -> None:
    identity = np.eye(3, dtype=np.float64)
    tolerance = 2e-3 if rotations.dtype.itemsize <= 4 else 1e-6
    matrices = rotations.reshape((-1, 3, 3)).astype(np.float64, copy=False)
    if not np.allclose(matrices.transpose(0, 2, 1) @ matrices, identity, atol=tolerance):
        raise ValueError(f"{name} must be orthonormal")
    determinants = np.linalg.det(matrices)
    if not np.allclose(determinants, 1.0, atol=tolerance):
        raise ValueError(f"{name} must contain proper rotations (det=+1)")


@dataclass(frozen=True, slots=True)
class Calibration:
    """Per-shot pinhole calibration and the full-frame-to-crop transform."""

    image_size: tuple[int, int]  # width, height
    K: NDArray
    distortion: NDArray | None
    crop_transform: NDArray
    rectified: bool
    shot_id: str
    metric_quality: Literal["calibrated", "assumed", "unknown"]
    distortion_model: Literal["brown_conrady_5"] | None = None
    # Verifiable calibration record (JSON file + sha256). A self-declared metric_quality alone never qualifies.
    evidence: str | None = None
    evidence_sha256: str | None = None

    def __post_init__(self) -> None:
        width, height = self.image_size
        if width <= 0 or height <= 0:
            raise ValueError("image_size must contain positive width and height")
        if not self.shot_id:
            raise ValueError("shot_id must be non-empty")
        K = _float_array("K", self.K, (3, 3))
        A = _float_array("crop_transform", self.crop_transform, (3, 3))
        if K[0, 0] <= 0 or K[1, 1] <= 0:
            raise ValueError("fx and fy must be positive")
        if not np.isclose(K[0, 1], 0.0, atol=1e-12) or not np.isclose(K[1, 0], 0.0, atol=1e-12):
            raise ValueError("K must be rectified and axis-aligned")
        if not np.allclose(K[2], (0.0, 0.0, 1.0), atol=1e-12):
            raise ValueError("K must have homogeneous row [0, 0, 1]")
        if abs(float(np.linalg.det(A))) <= 1e-12:
            raise ValueError("crop_transform must be invertible")
        if self.distortion is None:
            if self.distortion_model is not None:
                raise ValueError("distortion_model requires distortion coefficients")
        else:
            _float_array("distortion", self.distortion, (5,))
            if self.distortion_model != "brown_conrady_5":
                raise ValueError("supported distortion model is brown_conrady_5")


@dataclass(frozen=True, slots=True)
class BarycentricMap:
    """Landmark-to-surface map; face indices address geometry triangles."""

    face_indices: NDArray
    barycentric: NDArray

    def __post_init__(self) -> None:
        faces = _indices("face_indices", self.face_indices)
        bary = _float_array("barycentric", self.barycentric)
        if faces.ndim != 1 or bary.shape != (faces.shape[0], 3):
            raise ValueError("barycentric map shapes must be [L] and [L,3]")
        if np.any(faces < 0):
            raise ValueError("face_indices must be non-negative")
        if np.any(bary < -1e-6) or not np.allclose(bary.sum(axis=1), 1.0, atol=1e-5):
            raise ValueError("each barycentric row must be non-negative and sum to one")


@dataclass(frozen=True, slots=True)
class AssetProvenance:
    source: str
    rights_status: str
    license_id: str | None
    asset_hash: str
    synthetic: bool = False
    # Verifiable rights record (JSON file + sha256). Free-text licence fields alone never qualify an asset.
    rights_record: str | None = None
    rights_record_sha256: str | None = None


@dataclass(frozen=True, slots=True)
class ModelAsset:
    """Validated neutral mesh, independent UV topology, bases, and rig."""

    T_bar: NDArray                 # [N,3], model units
    triangles: NDArray             # [F,3], geometry indices
    uv: NDArray                    # [U,2]
    uv_faces: NDArray              # [F,3], independent UV indices
    S: NDArray                     # [3N,B]
    E: NDArray                     # [3N,E_dim]
    shape_stddev: NDArray          # [B]
    expression_stddev: NDArray     # [E_dim]
    J_reg: NDArray                 # [Kj,N]
    parents: NDArray               # [Kj], one root encoded as -1
    weights: NDArray               # [N,Kj]
    local_frames: NDArray          # [Kj,3,3]
    provenance: AssetProvenance
    landmark_maps: Mapping[str, BarycentricMap] = field(default_factory=dict)
    regions: Mapping[str, NDArray] = field(default_factory=dict)
    P: NDArray | None = None       # [3N,9*(Kj-1)], optional pose correctives
    model_units: str = "unspecified"

    def __post_init__(self) -> None:
        vertices = _float_array("T_bar", self.T_bar)
        if vertices.ndim != 2 or vertices.shape[1] != 3 or vertices.shape[0] == 0:
            raise ValueError("T_bar must have shape [N,3] with N > 0")
        n = vertices.shape[0]
        faces = _indices("triangles", self.triangles)
        if faces.ndim != 2 or faces.shape[1] != 3 or faces.shape[0] == 0:
            raise ValueError("triangles must have shape [F,3] with F > 0")
        if np.any(faces < 0) or np.any(faces >= n):
            raise ValueError("triangle indices must address T_bar")
        uv = _float_array("uv", self.uv)
        uv_faces = _indices("uv_faces", self.uv_faces, faces.shape)
        if uv.ndim != 2 or uv.shape[1] != 2 or uv.shape[0] == 0:
            raise ValueError("uv must have shape [U,2] with U > 0")
        if np.any(uv_faces < 0) or np.any(uv_faces >= uv.shape[0]):
            raise ValueError("uv_faces indices must address uv")

        S = _float_array("S", self.S)
        E = _float_array("E", self.E)
        if S.ndim != 2 or E.ndim != 2 or S.shape[0] != 3 * n or E.shape[0] != 3 * n:
            raise ValueError("S and E must have shape [3N,B] and [3N,E_dim]")
        shape_stddev = _float_array("shape_stddev", self.shape_stddev, (S.shape[1],))
        expression_stddev = _float_array("expression_stddev", self.expression_stddev, (E.shape[1],))
        if np.any(shape_stddev <= 0) or np.any(expression_stddev <= 0):
            raise ValueError("PCA standard deviations must be positive")

        parents = _indices("parents", self.parents)
        if parents.ndim != 1 or parents.size == 0:
            raise ValueError("parents must be a non-empty vector")
        kj = parents.size
        J_reg = _float_array("J_reg", self.J_reg, (kj, n))
        weights = _float_array("weights", self.weights, (n, kj))
        frames = _float_array("local_frames", self.local_frames, (kj, 3, 3))
        if np.any(J_reg < 0) or not np.allclose(J_reg.sum(axis=1), 1.0, atol=1e-4):
            raise ValueError("each J_reg row must be non-negative and sum to one")
        if np.any(weights < 0) or not np.allclose(weights.sum(axis=1), 1.0, atol=1e-4):
            raise ValueError("each skinning-weight row must be non-negative and sum to one")
        roots = np.flatnonzero(parents == -1)
        if roots.size != 1:
            raise ValueError("joint hierarchy must have exactly one root")
        root = int(roots[0])
        for joint, parent in enumerate(parents.tolist()):
            if joint == root:
                continue
            if parent < 0 or parent >= kj or parent == joint:
                raise ValueError(f"invalid parent index for joint {joint}")
            seen: set[int] = set()
            current = joint
            while current != root:
                if current in seen:
                    raise ValueError("joint hierarchy contains a cycle")
                seen.add(current)
                current = int(parents[current])
                if current < 0 or current >= kj:
                    raise ValueError("joint hierarchy does not reach its root")
        _proper_rotations("local_frames", frames)
        if self.P is not None:
            _float_array("P", self.P, (3 * n, 9 * (kj - 1)))
        if not self.provenance.asset_hash:
            raise ValueError("provenance.asset_hash must be non-empty")
        for name, mapping in self.landmark_maps.items():
            if np.any(mapping.face_indices >= faces.shape[0]):
                raise ValueError(f"landmark map {name!r} references an invalid geometry face")
        for name, region in self.regions.items():
            indices = _indices(f"regions[{name}]", region)
            if indices.ndim != 1 or np.any(indices < 0) or np.any(indices >= n):
                raise ValueError(f"region {name!r} must contain valid vertex indices")


@dataclass(frozen=True, slots=True)
class IdentityState:
    beta: NDArray
    neutral_vertices: NDArray
    uv_albedo: NDArray
    observed_mask: NDArray
    coverage: NDArray
    reliability: NDArray
    asset_hash: str
    cache_key: str
    inferred_albedo: NDArray | None = None
    inferred_mask: NDArray | None = None
    observation_count: NDArray | None = None
    weighted_dispersion: NDArray | None = None
    channel_confidence: NDArray | None = None
    beta_uncertainty: NDArray | None = None
    identity_id: str = ""
    identity_role: Literal["source", "target", "unknown"] = "unknown"
    fit_metadata: Mapping[str, object] = field(default_factory=dict)
    chart_ids: NDArray | None = None

    def __post_init__(self) -> None:
        beta = _float_array("beta", self.beta)
        vertices = _float_array("neutral_vertices", self.neutral_vertices)
        albedo = _float_array("uv_albedo", self.uv_albedo)
        if beta.ndim != 1 or vertices.ndim != 2 or vertices.shape[1] != 3:
            raise ValueError("beta and neutral_vertices must have shapes [B] and [N,3]")
        if albedo.ndim != 3 or albedo.shape[2] not in (3, 4):
            raise ValueError("uv_albedo must have shape [H,W,3] or [H,W,4]")
        for name, value in (("observed_mask", self.observed_mask),
                            ("coverage", self.coverage), ("reliability", self.reliability)):
            field_value = _float_array(name, value, albedo.shape[:2])
            if np.any(field_value < 0.0) or np.any(field_value > 1.0):
                raise ValueError(f"{name} must be in [0,1]")
        if self.inferred_albedo is not None:
            inferred = _float_array("inferred_albedo", self.inferred_albedo, albedo.shape)
            if np.any(inferred < 0.0):
                raise ValueError("inferred_albedo cannot be negative")
        if self.inferred_mask is not None:
            inferred_mask = _float_array("inferred_mask", self.inferred_mask, albedo.shape[:2])
            if np.any(inferred_mask < 0.0) or np.any(inferred_mask > 1.0):
                raise ValueError("inferred_mask must be in [0,1]")
        if self.observation_count is not None:
            count = _float_array("observation_count", self.observation_count, albedo.shape[:2])
            if np.any(count < 0.0):
                raise ValueError("observation_count cannot be negative")
        if self.weighted_dispersion is not None:
            dispersion = _float_array("weighted_dispersion", self.weighted_dispersion, albedo.shape)
            if np.any(dispersion < 0.0):
                raise ValueError("weighted_dispersion cannot be negative")
        if self.channel_confidence is not None:
            confidence = _float_array("channel_confidence", self.channel_confidence, albedo.shape)
            if np.any(confidence < 0.0) or np.any(confidence > 1.0):
                raise ValueError("channel_confidence must be in [0,1]")
        if self.beta_uncertainty is not None:
            uncertainty = _float_array("beta_uncertainty", self.beta_uncertainty, beta.shape)
            if np.any(uncertainty < 0.0):
                raise ValueError("beta_uncertainty cannot be negative")
        if self.identity_role not in ("source", "target", "unknown"):
            raise ValueError("identity_role must be source, target, or unknown")
        if self.chart_ids is not None:
            chart_ids = _indices("chart_ids", self.chart_ids, albedo.shape[:2])
        if not self.asset_hash or not self.cache_key:
            raise ValueError("asset_hash and cache_key must be non-empty")


@dataclass(frozen=True, slots=True)
class TrackState:
    track_id: str
    frame_id: int
    PTS: float
    Q: NDArray
    t: NDArray
    pivot_H: NDArray
    beta_tgt: NDArray
    jaw: float
    psi: NDArray
    gaze: NDArray
    light: NDArray
    covariance: NDArray
    visibility: NDArray
    confidence: float
    status: str
    jaw_components: NDArray | None = None

    def __post_init__(self) -> None:
        if not self.track_id or not self.status or self.frame_id < 0:
            raise ValueError("track_id/status must be non-empty and frame_id non-negative")
        if not np.isfinite(self.PTS) or not np.isfinite(self.jaw):
            raise ValueError("PTS and jaw must be finite")
        if not np.isfinite(self.confidence) or not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be finite and in [0,1]")
        _proper_rotations("Q", _float_array("Q", self.Q, (3, 3)))
        for name in ("t", "pivot_H"):
            _float_array(name, getattr(self, name), (3,))
        for name in ("beta_tgt", "psi", "gaze", "light"):
            if _float_array(name, getattr(self, name)).ndim != 1:
                raise ValueError(f"{name} must be a vector")
        if self.jaw_components is not None:
            components = _float_array("jaw_components", self.jaw_components, (3,))
            if not np.isclose(components[0], self.jaw, rtol=0.0, atol=1e-7):
                raise ValueError("jaw must equal jaw_components[0]")
        covariance = _float_array("covariance", self.covariance)
        if covariance.ndim != 2 or covariance.shape[0] != covariance.shape[1]:
            raise ValueError("covariance must be a square matrix")
        visibility = _float_array("visibility", self.visibility)
        if np.any(visibility < 0.0) or np.any(visibility > 1.0):
            raise ValueError("visibility must be in [0,1]")


@dataclass(frozen=True, slots=True)
class RenderBuffers:
    linear_rgb: NDArray
    alpha: NDArray
    camera_depth: NDArray
    face_id: NDArray
    uv: NDArray
    normal: NDArray
    barycentric: NDArray
    surface_confidence: NDArray

    def __post_init__(self) -> None:
        rgb = _float_array("linear_rgb", self.linear_rgb)
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("linear_rgb must have shape [H,W,3]")
        image_shape = rgb.shape[:2]
        for name in ("alpha", "camera_depth", "surface_confidence"):
            _float_array(name, getattr(self, name), image_shape)
        if np.any(self.alpha < 0.0) or np.any(self.alpha > 1.0):
            raise ValueError("alpha must be in [0,1]")
        if np.any(self.surface_confidence < 0.0) or np.any(self.surface_confidence > 1.0):
            raise ValueError("surface_confidence must be in [0,1]")
        face_ids = _indices("face_id", self.face_id, image_shape)
        if np.asarray(self.uv).shape != image_shape + (2,):
            raise ValueError("uv must have shape [H,W,2]")
        if np.asarray(self.normal).shape != image_shape + (3,):
            raise ValueError("normal must have shape [H,W,3]")
        if np.asarray(self.barycentric).shape != image_shape + (3,):
            raise ValueError("barycentric must have shape [H,W,3]")
        _float_array("uv", self.uv)
        _float_array("normal", self.normal)
        _float_array("barycentric", self.barycentric)
        if np.any(face_ids < -1):
            raise ValueError("face_id uses -1 for uncovered pixels; other indices must be non-negative")


@dataclass(frozen=True, slots=True)
class Diagnostics:
    status: str
    reason: str | None
    residuals: Mapping[str, float]
    rank: int | None
    coverage: float | None
    timings_s: Mapping[str, float]
    provider: str | None
    memory_bytes: Mapping[str, int]
    dtype: str | None = None
    device: str | None = None

    def __post_init__(self) -> None:
        if not self.status:
            raise ValueError("diagnostics status must be non-empty")
        if self.rank is not None and self.rank < 0:
            raise ValueError("rank must be non-negative")
        if self.coverage is not None and (not np.isfinite(self.coverage) or not 0.0 <= self.coverage <= 1.0):
            raise ValueError("coverage must be finite and in [0,1]")
        for name, values in (("residuals", self.residuals), ("timings_s", self.timings_s)):
            if any(not np.isfinite(value) for value in values.values()):
                raise ValueError(f"{name} values must be finite")
        if any(value < 0 for value in self.memory_bytes.values()):
            raise ValueError("memory_bytes values must be non-negative")


@dataclass(frozen=True, slots=True)
class EngineFrame:
    """One decoded frame: float [H,W,3], with its exact ID and presentation time (pts_num/pts_den seconds)."""

    frame_id: str
    pts_num: int
    pts_den: int
    image: NDArray


class EngineAdapter(ABC):
    """ABI for an optional engine: prepare -> render* -> close, run only by adapter_host.run_adapter."""

    @abstractmethod
    def prepare(self, config: Mapping[str, Any]) -> None:
        """Load the engine for one job; raise on any unavailable prerequisite."""

    @abstractmethod
    def render(self, frame: EngineFrame) -> EngineFrame:
        """Return the output for one frame with the same frame_id and PTS. The input image is read-only."""

    @abstractmethod
    def close(self) -> None:
        """Release every resource acquired in prepare."""
