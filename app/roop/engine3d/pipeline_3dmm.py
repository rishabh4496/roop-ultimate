"""Opt-in Stage 7 orchestration for the isolated CPU 3DMM reference.

No application route constructs this pipeline. All heavyweight/asset-specific
stages are injected, and execution is denied unless qualification and policy
are explicitly supplied by the caller.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field, fields, replace
from typing import Mapping, Protocol, Sequence

import numpy as np
from numpy.typing import NDArray

from ..degrade import swallowed as _swallowed
from .capabilities import CapabilityRegistry
from .checkpoint import CheckpointIdentity, deterministic_rng_seed
from .contracts import (
    Calibration,
    Diagnostics,
    IdentityState,
    ModelAsset,
    RenderBuffers,
    TrackState,
)
from .pose_solver import PoseFrame


class TargetPoseFit(Protocol):
    def solve(self, asset: ModelAsset, target_identity: IdentityState, calibration: Calibration,
              frame: PoseFrame, prior: TrackState | None = None,
              history: Sequence[TrackState] = ()) -> tuple[TrackState, Diagnostics]: ...


@dataclass(frozen=True, slots=True)
class PipelineContext:
    """Per-call policy and temporal inputs; policy is deliberately OFF by default."""

    enabled: bool = False
    history: Sequence[TrackState] = ()
    prior: TrackState | None = None
    previous_frame_rgb: NDArray | None = None
    foreground_opacity: NDArray | None = None
    checkpoint_data: Mapping[str, object] = field(default_factory=dict)
    checkpoint_identity: CheckpointIdentity | None = None


class TemporalUpdater(Protocol):
    def filter(self, history: Sequence[TrackState], current: TrackState, *,
               cut: bool = False, expression_closure: bool = False) -> TrackState: ...


class MorphologyStage(Protocol):
    def refine(self, asset: ModelAsset, target: IdentityState, track: TrackState) -> NDArray: ...


class SkinningStage(Protocol):
    def deform(self, asset: ModelAsset, target: IdentityState, track: TrackState,
               vertices: NDArray) -> NDArray: ...


class RasterStage(Protocol):
    def render(self, asset: ModelAsset, target: IdentityState, track: TrackState,
               vertices: NDArray, calibration: Calibration, image_size: tuple[int, int]) -> RenderBuffers: ...


class RelightStage(Protocol):
    def apply(self, buffers: RenderBuffers, source: IdentityState, target: IdentityState,
              track: TrackState, frame_rgb: NDArray) -> tuple[RenderBuffers, Diagnostics]: ...


class OralStage(Protocol):
    def apply(self, buffers: RenderBuffers, frame_rgb: NDArray, source: IdentityState,
              target: IdentityState, track: TrackState) -> RenderBuffers: ...


class EyeStage(Protocol):
    def apply(self, asset: ModelAsset, buffers: RenderBuffers, target: IdentityState,
              track: TrackState, calibration: Calibration) -> RenderBuffers: ...


class FlowStage(Protocol):
    def apply(self, previous_frame_rgb: NDArray | None, frame_rgb: NDArray,
              previous: TrackState | None, current: TrackState) -> NDArray: ...


class OpticsStage(Protocol):
    def apply(self, buffers: RenderBuffers, calibration: Calibration,
              foreground_opacity: NDArray, *, rng_seed: int) -> RenderBuffers: ...


class BlendStage(Protocol):
    def blend(self, frame_rgb: NDArray, buffers: RenderBuffers, source: IdentityState,
              detail: NDArray, track: TrackState) -> RenderBuffers: ...


class ProtectedCompositeStage(Protocol):
    def composite(self, frame_rgb: NDArray, candidate: RenderBuffers,
                  foreground_opacity: NDArray) -> RenderBuffers: ...


class CheckpointHook(Protocol):
    def checkpoint(self, track: TrackState, buffers: RenderBuffers,
                   diagnostics: Diagnostics, data: Mapping[str, object]) -> None: ...


@dataclass(frozen=True, slots=True)
class PipelineComponents:
    """Explicitly injected implementations and qualification evidence."""

    asset: ModelAsset
    target_identity: IdentityState
    capabilities: CapabilityRegistry
    provider: str
    pose_solver: TargetPoseFit
    temporal: TemporalUpdater
    morphology: MorphologyStage
    skinning: SkinningStage
    rasterizer: RasterStage
    relighter: RelightStage
    oral: OralStage
    eyes: EyeStage
    flow: FlowStage
    optics: OpticsStage
    blender: BlendStage
    protected_composite: ProtectedCompositeStage
    checkpoint: CheckpointHook


_REQUIRED_SUPPORT = (
    "rigid_fit", "articulated_fit", "temporal", "morphology", "lbs", "raster",
    "relight", "oral", "eye", "flow", "optics", "blend", "protected_composite",
)
_REQUIRED_COMPONENTS = (
    "pose_solver", "temporal", "morphology", "skinning", "rasterizer", "relighter",
    "oral", "eyes", "flow", "optics", "blender", "protected_composite", "checkpoint",
)


def _read_only(array: NDArray) -> NDArray:
    """A view stages cannot write through, so a faulty stage fails instead of altering the caller's data."""
    view = np.asarray(array).view()
    view.setflags(write=False)
    return view


def _read_only_identity(identity: IdentityState) -> IdentityState:
    return replace(identity, **{item.name: _read_only(getattr(identity, item.name)) for item in fields(identity)
                                if isinstance(getattr(identity, item.name), np.ndarray)})


def _finite_buffers(buffers: object, image_shape: tuple[int, int]) -> bool:
    if not isinstance(buffers, RenderBuffers):
        return False
    if np.asarray(buffers.linear_rgb).shape != image_shape + (3,):
        return False
    expected_shapes = {
        "alpha": image_shape, "camera_depth": image_shape, "face_id": image_shape,
        "uv": image_shape + (2,), "normal": image_shape + (3,),
        "barycentric": image_shape + (3,), "surface_confidence": image_shape,
    }
    if any(np.asarray(getattr(buffers, name)).shape != shape for name, shape in expected_shapes.items()):
        return False
    return all(np.isfinite(np.asarray(getattr(buffers, name))).all() for name in (
        "linear_rgb", "alpha", "camera_depth", "uv", "normal", "barycentric", "surface_confidence"
    ))


def _passthrough(frame_rgb: NDArray, status: str, reason: str) -> tuple[RenderBuffers, Diagnostics]:
    """Build a zero-coverage buffer whose RGB samples exactly preserve linear input."""
    frame = np.asarray(frame_rgb)
    height, width = frame.shape[:2]
    rgb = frame.copy()
    zero = np.zeros((height, width), dtype=np.float32)
    buffers = RenderBuffers(
        linear_rgb=rgb,
        alpha=zero,
        camera_depth=zero,
        face_id=np.full((height, width), -1, dtype=np.int32),
        uv=np.zeros((height, width, 2), dtype=np.float32),
        normal=np.zeros((height, width, 3), dtype=np.float32),
        barycentric=np.zeros((height, width, 3), dtype=np.float32),
        surface_confidence=zero,
    )
    return buffers, Diagnostics(
        status=status, reason=reason, residuals={}, rank=None, coverage=0.0,
        timings_s={}, provider=None, memory_bytes={}, dtype=str(rgb.dtype), device="cpu",
    )


def _checkpoint_seed(
    identity: CheckpointIdentity | None,
    calibration: Calibration,
    source: IdentityState,
    target: IdentityState,
    frame: PoseFrame,
) -> tuple[int | None, str | None]:
    if not isinstance(identity, CheckpointIdentity):
        return None, "identity-bound checkpoint data is missing"
    if (identity.shot_id != calibration.shot_id or identity.track_id != frame.track_id
            or identity.pts != frame.pts or identity.frame_index != frame.frame_id):
        return None, "checkpoint identity does not match shot, target track, frame index, and PTS"
    if identity.source_cache_key != source.cache_key or identity.target_cache_key != target.cache_key:
        return None, "checkpoint identity does not match source and target caches"
    if identity.model_hash != target.asset_hash:
        return None, "checkpoint identity does not match the target model"
    return deterministic_rng_seed(identity), None


def _valid_temporal_history(
    history: Sequence[TrackState],
    prior: TrackState | None,
    frame: PoseFrame,
) -> tuple[tuple[TrackState, ...] | None, str | None]:
    if any(not isinstance(state, TrackState) for state in history):
        return None, "temporal history contains an invalid state"
    selected = tuple(state for state in history if state.track_id == frame.track_id)
    previous_frame = previous_pts = None
    for state in selected:
        if state.frame_id >= frame.frame_id or state.PTS >= frame.pts:
            return None, "temporal history contains a future or current-frame state"
        if previous_frame is not None and (state.frame_id <= previous_frame or state.PTS <= previous_pts):
            return None, "temporal history is not strictly increasing in frame_id and PTS"
        previous_frame, previous_pts = state.frame_id, state.PTS
    if prior is not None:
        if not isinstance(prior, TrackState):
            return None, "prior state is invalid"
        if prior.track_id != frame.track_id:
            return None, "prior track does not match target track"
        if prior.frame_id >= frame.frame_id or prior.PTS >= frame.pts:
            return None, "prior state is not strictly before the current frame"
        if selected and (prior.frame_id < selected[-1].frame_id or prior.PTS < selected[-1].PTS):
            return None, "prior state is older than retained temporal history"
    return selected, None


_RECORD_MAX_BYTES = 1024 * 1024


def _verified_record(path: str | None, digest: str | None) -> tuple[dict | None, str | None]:
    """Load a JSON evidence record only when its bytes match the declared sha256 and it names a verifier."""
    if not path or not digest:
        return None, "record path or sha256 is not declared"
    if not os.path.isfile(path):
        return None, "record file is missing or too large"
    try:
        with open(path, "rb") as handle:
            payload = handle.read(_RECORD_MAX_BYTES + 1)
    except OSError:
        return None, "record file is missing or too large"
    if len(payload) > _RECORD_MAX_BYTES:
        return None, "record file is missing or too large"
    if hashlib.sha256(payload).hexdigest().lower() != str(digest).lower():
        return None, "record sha256 does not match the declared digest"
    try:
        record = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError):
        return None, "record is not valid JSON"
    verifier = record.get("verifier") if isinstance(record, dict) else None
    if not isinstance(verifier, str) or not verifier.strip():
        return None, "record does not name a verifier"
    return record, None


def _calibration_evidence_reason(calibration: Calibration | None) -> str | None:
    if calibration is None:
        return "camera calibration evidence is missing"
    record, reason = _verified_record(calibration.evidence, calibration.evidence_sha256)
    if record is None:
        return f"camera calibration evidence does not verify: {reason}"
    try:
        evidence_k = np.asarray(record["K"], dtype=float)
        calibration_k = np.asarray(calibration.K, dtype=float)
        same_k = evidence_k.shape == calibration_k.shape and np.allclose(evidence_k, calibration_k)
        # A lens the record measured must not be claimed as rectified or distortion-free.
        lens, claimed = record["distortion"], calibration.distortion
        same_lens = record["rectified"] is calibration.rectified and (
            lens is None if claimed is None else
            np.array_equal(np.asarray(lens, dtype=float), np.asarray(claimed, dtype=float)))
    except (KeyError, TypeError, ValueError, OverflowError):
        same_k = same_lens = False
    image_size = record.get("image_size")
    if (record.get("shot_id") != calibration.shot_id
            or not isinstance(image_size, list)
            or image_size != list(calibration.image_size) or not same_k or not same_lens):
        return "camera calibration evidence does not match the shot"
    return None


def _qualified(components: PipelineComponents, source_identity: IdentityState,
               calibration: Calibration | None = None) -> tuple[bool, str | None]:
    asset = components.asset
    target = components.target_identity
    if asset.provenance.synthetic:
        return False, "synthetic model asset is not production-qualified"
    if not asset.provenance.license_id or not asset.provenance.rights_status:
        return False, "asset rights/licence is not recorded; geometry stays disabled"
    record, record_reason = _verified_record(asset.provenance.rights_record, asset.provenance.rights_record_sha256)
    if record is None:
        return False, f"asset rights/licence record does not verify ({record_reason}); geometry stays disabled"
    if (record.get("asset_hash") != asset.provenance.asset_hash
            or record.get("license_id") != asset.provenance.license_id
            or record.get("rights_status") != asset.provenance.rights_status
            or record.get("model_units") != asset.model_units):
        return False, "asset rights/licence record does not match the asset's provenance"
    if asset.model_units != "m":
        return False, "asset model_units is not metric 'm'; metric basis is not qualified"
    if target.identity_role != "target" or not target.identity_id:
        return False, "target identity must be explicitly role-qualified"
    target_metadata = target.fit_metadata
    if (target_metadata.get("asset_provenance_hash") != asset.provenance.asset_hash
            or target_metadata.get("model_hash") != target.asset_hash
            or target_metadata.get("identity_role") != "target"):
        return False, "target identity lacks matching qualified model/provenance metadata"
    if source_identity.asset_hash != target.asset_hash:
        return False, "source and target identity model hashes do not match"
    if not np.any(source_identity.observed_mask > 0.0):
        return False, "source identity has no observed UV support"
    if not components.provider:
        return False, "no validated execution provider was selected"
    provider = components.capabilities.providers.get(components.provider)
    if provider is None or provider.preflight_usable is not True or not provider.model_validated:
        return False, "provider lacks explicit usable preflight and 3D model validation"
    capability = components.capabilities.assets.get(target.identity_id)
    if capability is None or capability.synthetic or capability.asset_hash != asset.provenance.asset_hash:
        return False, "target asset lacks matching non-synthetic capability evidence"
    if not capability.geometry_validated or not capability.uv_validated:
        return False, "target asset geometry or UV topology is not validated"
    if capability.provenance_status != "qualified":
        return False, "target asset provenance is not qualified"
    missing = [name for name in (*_REQUIRED_SUPPORT, "source_observed_uv")
               if capability.support.get(name) is not True]
    if missing:
        return False, "asset support is absent or unobserved: " + ", ".join(missing)
    calibration_reason = _calibration_evidence_reason(calibration)
    if calibration_reason:
        return False, calibration_reason
    return True, None


class Pipeline3DMM:
    """Concrete fail-closed orchestration; it does not provide fake stage math."""

    def __init__(self, components: PipelineComponents | None = None) -> None:
        self._components = components

    def render(
        self,
        frame_rgb: NDArray,
        source_identity: IdentityState,
        target_track: PoseFrame,
        calibration: Calibration,
        *,
        components: PipelineComponents | None = None,
        context: PipelineContext | None = None,
    ) -> tuple[RenderBuffers, Diagnostics]:
        frame = np.asarray(frame_rgb)
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype.kind != "f" or frame.dtype.itemsize < 4:
            raise ValueError("frame_rgb must be an HxWx3 FP32-or-better linear RGB array")
        if not np.isfinite(frame).all():
            raise ValueError("frame_rgb must be finite")
        if np.any((frame < 0.0) | (frame > 1.0)):
            raise ValueError("linear frame_rgb values must be in [0,1]")
        try:
            return self._render(_read_only(frame), source_identity, target_track, calibration,
                                components or self._components, context or PipelineContext())
        except Exception as exc:  # any malformed input or stage failure must fall back to the untouched plate
            _swallowed("roop/engine3d/pipeline_3dmm.py:render", exc, "3DMM pipeline returned the original plate")
            return _passthrough(frame, "degraded", f"3DMM pipeline failed: {type(exc).__name__}: {exc}")

    def _render(
        self,
        frame: NDArray,
        source_identity: IdentityState,
        target_track: PoseFrame,
        calibration: Calibration,
        selected: PipelineComponents | None,
        policy: PipelineContext,
    ) -> tuple[RenderBuffers, Diagnostics]:
        if type(policy.enabled) is not bool:
            return _passthrough(frame, "degraded", "pipeline policy enabled value must be bool")
        if not policy.enabled:
            return _passthrough(frame, "unavailable", "3DMM pipeline policy is disabled")
        if not isinstance(calibration, Calibration):
            return _passthrough(frame, "degraded", "camera calibration is missing or invalid")
        if frame.shape[:2] != (calibration.image_size[1], calibration.image_size[0]):
            return _passthrough(frame, "degraded", "frame dimensions do not match calibration")
        if source_identity.identity_role != "source" or not source_identity.identity_id:
            return _passthrough(frame, "degraded", "source identity must be explicitly role-qualified")
        if not isinstance(target_track, PoseFrame):
            return _passthrough(frame, "degraded", "target track must contain validated target observations")
        if target_track.frame_id < 0 or not np.isfinite(target_track.pts):
            return _passthrough(frame, "degraded", "target track frame/time is invalid")
        track_history, history_reason = _valid_temporal_history(
            policy.history, policy.prior, target_track
        )
        if track_history is None:
            return _passthrough(frame, "degraded", history_reason or "temporal history is invalid")
        if calibration.metric_quality != "calibrated":
            return _passthrough(frame, "degraded", "calibration is not metrically qualified")
        if not calibration.rectified and calibration.distortion is None:
            return _passthrough(frame, "degraded", "unrectified camera has no qualified distortion model")
        if selected is None:
            return _passthrough(frame, "unavailable", "required 3DMM stage components are missing")
        if selected.target_identity.identity_role != "target":
            return _passthrough(frame, "degraded", "target identity role is not target")
        if (source_identity.identity_id == selected.target_identity.identity_id
                or source_identity.cache_key == selected.target_identity.cache_key):
            return _passthrough(frame, "degraded", "source and target identities must remain distinct")
        foreground = policy.foreground_opacity
        if foreground is None:
            return _passthrough(frame, "unavailable", "observed foreground protection mask is missing")
        foreground = np.asarray(foreground)
        if foreground.shape != frame.shape[:2] or not np.isfinite(foreground).all() or np.any((foreground < 0) | (foreground > 1)):
            return _passthrough(frame, "degraded", "foreground protection mask is invalid")
        foreground = _read_only(foreground)
        qualified, reason = _qualified(selected, source_identity, calibration)
        if not qualified:
            return _passthrough(frame, "unavailable", reason or "3DMM capability is unavailable")
        missing_components = [name for name in _REQUIRED_COMPONENTS if getattr(selected, name) is None]
        if missing_components:
            return _passthrough(
                frame, "unavailable", "required 3DMM stage components are missing: " + ", ".join(missing_components)
            )

        source_identity = _read_only_identity(source_identity)
        target = _read_only_identity(selected.target_identity)
        previous_rgb = None if policy.previous_frame_rgb is None else _read_only(policy.previous_frame_rgb)
        rng_seed, seed_reason = _checkpoint_seed(
            policy.checkpoint_identity, calibration, source_identity, target, target_track
        )
        if rng_seed is None:
            return _passthrough(frame, "unavailable", seed_reason or "identity-bound random seed unavailable")
        # Stage order is contractual: decode/validate and target-only fit, then temporal update.
        fitted_track, fit_diag = selected.pose_solver.solve(
            selected.asset, target, calibration, target_track, policy.prior, track_history
        )
        if fit_diag.status not in ("valid", "ok"):
            return _passthrough(
                frame, fit_diag.status, fit_diag.reason or "target pose/articulation solve is not qualified"
            )
        current = selected.temporal.filter(
            track_history, fitted_track, cut=target_track.cut
        )
        if current.status not in ("valid", "ok"):
            return _passthrough(frame, current.status, "temporal target pose is not valid")
        if current.track_id != target_track.track_id:
            return _passthrough(frame, "degraded", "temporal stage changed target track identity")

        # Geometry/appearance stages: morphology -> LBS -> raster -> relight/oral/eyes/flow.
        shaped = np.asarray(selected.morphology.refine(selected.asset, target, current))
        if shaped.shape != target.neutral_vertices.shape or not np.isfinite(shaped).all():
            return _passthrough(frame, "degraded", "morphology produced invalid target geometry")
        vertices = np.asarray(selected.skinning.deform(selected.asset, target, current, shaped))
        if vertices.shape != target.neutral_vertices.shape or not np.isfinite(vertices).all():
            return _passthrough(frame, "degraded", "LBS produced invalid target geometry")
        buffers = selected.rasterizer.render(
            selected.asset, target, current, vertices, calibration, calibration.image_size
        )
        if not _finite_buffers(buffers, frame.shape[:2]):
            return _passthrough(frame, "degraded", "rasterizer produced invalid render buffers")
        buffers, relight_diag = selected.relighter.apply(
            buffers, source_identity, target, current, frame
        )
        if not _finite_buffers(buffers, frame.shape[:2]):
            return _passthrough(frame, "degraded", "relighting produced invalid render buffers")
        if relight_diag.status not in ("valid", "ok"):
            return _passthrough(
                frame, relight_diag.status, relight_diag.reason or "surface relight is not qualified"
            )
        buffers = selected.oral.apply(buffers, frame, source_identity, target, current)
        if not _finite_buffers(buffers, frame.shape[:2]):
            return _passthrough(frame, "degraded", "oral stage produced invalid render buffers")
        buffers = selected.eyes.apply(selected.asset, buffers, target, current, calibration)
        if not _finite_buffers(buffers, frame.shape[:2]):
            return _passthrough(frame, "degraded", "eye stage produced invalid render buffers")
        previous = max(
            (*track_history, *((policy.prior,) if policy.prior is not None else ())),
            key=lambda state: state.PTS,
            default=None,
        )
        detail = np.asarray(selected.flow.apply(previous_rgb, frame, previous, current))
        if not np.isfinite(detail).all():
            return _passthrough(frame, "degraded", "flow stage produced non-finite detail")

        # Candidate effects see hard protection only; fractional occlusion is applied once at final composite.
        hard_protection = (foreground >= 1.0).astype(np.float32, copy=False)
        optical = selected.optics.apply(
            buffers, calibration, hard_protection, rng_seed=rng_seed
        )
        if not _finite_buffers(optical, frame.shape[:2]):
            return _passthrough(frame, "degraded", "optics stage produced invalid render buffers")
        blended = selected.blender.blend(frame, optical, source_identity, detail, current)
        if not _finite_buffers(blended, frame.shape[:2]):
            return _passthrough(frame, "degraded", "blend stage produced invalid render buffers")
        final = selected.protected_composite.composite(frame, blended, foreground)
        if not _finite_buffers(final, frame.shape[:2]):
            return _passthrough(frame, "degraded", "3DMM output contains non-finite values")
        protected = (foreground >= 1.0) | (final.alpha <= 0.0)
        if np.any(protected):
            rgb = np.array(final.linear_rgb, dtype=np.result_type(final.linear_rgb, frame), copy=True)
            rgb[protected] = frame[protected]
            alpha = np.array(final.alpha, copy=True)
            alpha[protected] = 0.0
            final = replace(final, linear_rgb=rgb, alpha=alpha)
        residuals = {**fit_diag.residuals, **relight_diag.residuals}
        residuals["source_observed_uv_coverage"] = float(np.mean(source_identity.observed_mask))
        if source_identity.inferred_mask is not None:
            residuals["source_inferred_uv_coverage"] = float(np.mean(source_identity.inferred_mask))
        residuals["camera_metric_calibrated"] = 1.0
        diagnostics = Diagnostics(
            status="ok",
            reason=fit_diag.reason or relight_diag.reason,
            residuals=residuals,
            rank=fit_diag.rank, coverage=float(np.mean(final.alpha)),
            timings_s={**fit_diag.timings_s, **relight_diag.timings_s},
            provider=selected.provider, memory_bytes={**fit_diag.memory_bytes, **relight_diag.memory_bytes},
            dtype=str(final.linear_rgb.dtype), device="cpu",
        )
        selected.checkpoint.checkpoint(current, final, diagnostics, policy.checkpoint_data)
        return final, diagnostics


__all__ = ["Pipeline3DMM", "PipelineComponents", "PipelineContext"]
