"""Immutable identity assignment and visibility state for one track/frame.

The record deliberately contains only scalar routing facts.  It does not carry
an embedding, mask, image, or ownership field.  Identity assignment is not
render permission: output also needs current visibility and, for partial
visibility, a mask at the final compositor boundary.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import re
from typing import Any

from roop.degrade import swallowed as _swallowed


_NAMESPACE_ID = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True, slots=True)
class TrackPermission:
    """A frame-scoped source assignment with explicit refusal state.

    ``run_generation`` and ``frame_index`` are ``None`` only when the caller
    cannot provide those identities.  Such a record is always refusing.  A
    face without a persistent tracker ID may still have an exact frame/source
    assignment; ``track_id=None`` records that fact without inventing one.

    ``visibility_state`` preserves the exact state reported at the routing or
    mask boundary. A valid source mapping can remain available for identity
    continuity while output is withheld for coasted, imputed, occluded, or
    unknown visibility. Only current visible evidence may render without a
    mask; partial visibility requires a current mask.
    """

    run_generation: int | None
    frame_index: int | None
    track_id: int | None
    source_index: int | None
    visibility_state: str
    namespace_id: str | None
    refusal_reason: str | None = None

    def __post_init__(self) -> None:
        for name in ("run_generation", "frame_index", "track_id", "source_index"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError(f"{name} must be a non-negative integer or None")
        for name in ("visibility_state",):
            value = getattr(self, name)
            if not isinstance(value, str) or not value or value != value.strip():
                raise ValueError(f"{name} must be a non-empty exact string")
        if self.namespace_id is not None and (
                not isinstance(self.namespace_id, str)
                or not _NAMESPACE_ID.fullmatch(self.namespace_id)):
            raise ValueError("namespace_id must be a full embedding-space SHA-256 or None")
        if self.refusal_reason is not None and (
                not isinstance(self.refusal_reason, str)
                or not self.refusal_reason
                or self.refusal_reason != self.refusal_reason.strip()):
            raise ValueError("refusal_reason must be a non-empty exact string or None")

        facts_are_sufficient = (
            self.run_generation is not None
            and self.frame_index is not None
            and self.source_index is not None
            and self.namespace_id is not None
            and (self.visibility_state not in ("imputed", "coasted")
                 or self.track_id is not None)
        )
        if not facts_are_sufficient and self.refusal_reason is None:
            raise ValueError("a refused permission requires a refusal reason")

    @property
    def identity_authorized(self) -> bool:
        """Whether this record can authorize identity use before freshness checks."""
        return (
            self.run_generation is not None
            and self.frame_index is not None
            and self.source_index is not None
            and self.namespace_id is not None
            and (self.visibility_state not in ("imputed", "coasted")
                 or self.track_id is not None)
            and self.refusal_reason is None
        )

    def allows_identity(self, *, run_generation: Any, frame_index: Any,
                        source_index: Any) -> bool:
        """Require an exact live generation, frame, and source assignment.

        Exact type checks reject booleans, fractional values, and other values
        that could be silently coerced into an apparently current identity.
        """
        return (
            self.identity_authorized
            and type(run_generation) is int
            and type(frame_index) is int
            and type(source_index) is int
            and run_generation == self.run_generation
            and frame_index == self.frame_index
            and source_index == self.source_index
        )

    def allows_render(self, *, run_generation: Any, frame_index: Any,
                      source_index: Any, mask_available: bool = False) -> bool:
        """Require current visibility before the compositor may emit pixels."""
        return (
            self.allows_identity(run_generation=run_generation,
                                 frame_index=frame_index,
                                 source_index=source_index)
            and (self.visibility_state == "visible"
                 or (self.visibility_state == "partial" and mask_available))
        )


def get_track_permission(face: Any) -> TrackPermission | None:
    """Read the permission attached to a dict-like or attribute-based face."""
    if face is None:
        return None
    try:
        value = face.get("_track_permission") if isinstance(face, dict) else getattr(
            face, "_track_permission", None)
    except Exception as exc:
        _swallowed("roop/track_permission.py:get_track_permission", exc, "returning None", strict=False)
        return None
    return value if isinstance(value, TrackPermission) else None


class TrackStatus(str, Enum):
    """What was seen of a track, for reports. Never permission to paint."""

    VISIBLE_VERIFIED = "VISIBLE_VERIFIED"
    PARTIAL_VERIFIED = "PARTIAL_VERIFIED"
    VISIBLE_UNCERTAIN = "VISIBLE_UNCERTAIN"
    OCCLUDED = "OCCLUDED"
    LOST = "LOST"
    REACQUIRING = "REACQUIRING"


def next_track_status(previous: TrackStatus | None,
                      permission: TrackPermission | None) -> TrackStatus:
    """The status after one frame; ``permission=None`` means nothing was observed."""
    if permission is None:
        return TrackStatus.LOST
    state = permission.visibility_state
    if state in ("occluded", "coasted", "imputed"):
        return TrackStatus.OCCLUDED
    if state in ("visible", "partial"):
        if permission.identity_authorized:
            return (TrackStatus.VISIBLE_VERIFIED if state == "visible"
                    else TrackStatus.PARTIAL_VERIFIED)
        if previous in (TrackStatus.OCCLUDED, TrackStatus.LOST, TrackStatus.REACQUIRING):
            return TrackStatus.REACQUIRING
    return TrackStatus.VISIBLE_UNCERTAIN


class TrackStatusBook:
    """Status per track for one worker, whose frames arrive in order."""

    def __init__(self) -> None:
        self.clear()

    def clear(self) -> None:
        self._status: dict[int, TrackStatus] = {}
        self._generation = self._frame = None

    def observe(self, generation: int, frame_index: int, faces: Any) -> list[TrackStatus]:
        """Statuses of this frame's faces, plus one LOST per track that just vanished."""
        if generation != self._generation or (
                self._frame is not None and frame_index < self._frame):
            self.clear()
        self._generation, self._frame = generation, frame_index
        statuses, present = [], set()
        for face in faces:
            permission = get_track_permission(face)
            if permission is None:
                continue
            track = permission.track_id
            status = next_track_status(self._status.get(track), permission)
            statuses.append(status)
            if track is not None:
                self._status[track] = status
                present.add(track)
        for track, status in self._status.items():
            if track not in present and status is not TrackStatus.LOST:
                self._status[track] = TrackStatus.LOST
                statuses.append(TrackStatus.LOST)
        return statuses


__all__ = ["TrackPermission", "TrackStatus", "TrackStatusBook",
           "get_track_permission", "next_track_status"]
