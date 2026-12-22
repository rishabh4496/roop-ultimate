"""Data-only QualityEvent contract: what was applied, withheld, and what is proven.

Runtime emits APPLIED_UNVERIFIED; VERIFIED_APPLIED needs an explicit independent
output-verification flag, so telemetry cannot claim proof it does not have.
"""

from dataclasses import dataclass
from enum import Enum
import math
import re


MAX_REASONS = 8
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_EVIDENCE_LEVELS = frozenset({"L0", "L1", "L2", "L3", "L4", "L5"})


class QualityStatus(str, Enum):
    APPLIED_UNVERIFIED = "APPLIED_UNVERIFIED"
    VERIFIED_APPLIED = "VERIFIED_APPLIED"
    NO_TARGET = "NO_TARGET"
    NO_VISIBLE_FACE = "NO_VISIBLE_FACE"
    AMBIGUOUS_ID = "AMBIGUOUS_ID"
    UNQUALIFIED_ALIGNMENT = "UNQUALIFIED_ALIGNMENT"
    OCCLUSION = "OCCLUSION"
    UNQUALIFIED_MODEL = "UNQUALIFIED_MODEL"
    LICENSE_BLOCKED = "LICENSE_BLOCKED"
    STALE_GENERATION = "STALE_GENERATION"
    RESOURCE_LIMIT = "RESOURCE_LIMIT"
    INVALID_OUTPUT = "INVALID_OUTPUT"


@dataclass(frozen=True)
class QualityEvent:
    frame_id: str
    generation: int
    pts_num: int
    pts_den: int
    track_id: str
    selection_intent: str
    active_source_ref: str
    evidence_level: str
    visibility_certainty: float | None      # None = not measured
    ownership_certainty: float | None
    status: QualityStatus
    protected_count: int
    diagnostic_id: str
    source_transform_sha256: str | None
    target_transform_sha256: str | None
    reasons: tuple[str, ...]


def _unit(value) -> bool:
    return type(value) is float and math.isfinite(value) and 0.0 <= value <= 1.0


def _text(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def build_quality_event(
    *,
    frame_id: str,
    generation: int,
    pts_num: int,
    pts_den: int,
    track_id: str,
    selection_intent: str,
    active_source_ref: str,
    evidence_level: str,
    visibility_certainty: float | None,
    ownership_certainty: float | None,
    status: QualityStatus | str,
    protected_count: int,
    diagnostic_id: str,
    source_transform_sha256: str | None = None,
    target_transform_sha256: str | None = None,
    reasons: tuple[str, ...] = (),
    independent_evidence: bool = False,
) -> QualityEvent:
    """Validate and build an event; VERIFIED_APPLIED without independent evidence is downgraded."""
    if not all(_text(v) for v in (frame_id, track_id, selection_intent, active_source_ref, diagnostic_id)):
        raise ValueError("frame_id, track_id, selection_intent, active_source_ref and diagnostic_id are required")
    if type(generation) is not int or generation < 0:
        raise ValueError("generation must be a non-negative integer")
    if type(pts_num) is not int:
        raise ValueError("pts_num must be an integer")
    if type(pts_den) is not int or pts_den <= 0:
        raise ValueError("pts_den must be a positive integer")
    if evidence_level not in _EVIDENCE_LEVELS:
        raise ValueError("evidence_level must be one of L0-L5")
    if not all(c is None or _unit(c) for c in (visibility_certainty, ownership_certainty)):
        raise ValueError("certainties must be finite floats in [0, 1], or None when not measured")
    if type(protected_count) is not int or protected_count < 0:
        raise ValueError("protected_count must be a non-negative integer")
    for digest in (source_transform_sha256, target_transform_sha256):
        if digest is not None and not (isinstance(digest, str) and _SHA256.fullmatch(digest)):
            raise ValueError("transform digests must be lowercase SHA-256 hex or None")
    if not all(isinstance(r, str) for r in reasons):
        raise ValueError("reasons must be strings")

    resolved = QualityStatus(status)
    if resolved is QualityStatus.VERIFIED_APPLIED and not independent_evidence:
        resolved = QualityStatus.APPLIED_UNVERIFIED
    return QualityEvent(
        frame_id=frame_id,
        generation=generation,
        pts_num=pts_num,
        pts_den=pts_den,
        track_id=track_id,
        selection_intent=selection_intent,
        active_source_ref=active_source_ref,
        evidence_level=evidence_level,
        visibility_certainty=visibility_certainty,
        ownership_certainty=ownership_certainty,
        status=resolved,
        protected_count=protected_count,
        diagnostic_id=diagnostic_id,
        source_transform_sha256=source_transform_sha256,
        target_transform_sha256=target_transform_sha256,
        reasons=tuple(reasons[:MAX_REASONS]),
    )
