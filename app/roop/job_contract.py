"""Immutable command envelope validation; persistence and execution belong elsewhere."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import re
from typing import Any, Mapping


_DIGEST = re.compile(r"^[0-9a-f]{64}$")


class JobContractError(ValueError):
    """The command envelope is malformed or based on a stale selection."""


class RequestConflict(JobContractError):
    """A request id was reused for a different normalized command."""


@dataclass(frozen=True)
class CommandEnvelope:
    project_id: str
    media_id: str
    selection_revision: int
    generation: int
    config_digest: str
    request_id: str
    fingerprint: str

    def assert_same_request(self, other: "CommandEnvelope") -> None:
        if self.request_id != other.request_id or self.fingerprint != other.fingerprint:
            raise RequestConflict("request id conflicts with a different command payload")


def _canonical(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise JobContractError("config values must be finite")
        return value
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise JobContractError("config keys must be strings")
        return {key: _canonical(value[key]) for key in sorted(value)}
    raise JobContractError("config contains a non-JSON value")


def _identifier(payload: Mapping[str, Any], field: str) -> str:
    value = payload.get(field)
    if not isinstance(value, str) or not value.strip():
        raise JobContractError(f"{field} must be a non-empty string")
    if value != value.strip():
        raise JobContractError(f"{field} cannot have surrounding whitespace")
    return value


def build_command(payload: Mapping[str, Any]) -> CommandEnvelope:
    if not isinstance(payload, Mapping):
        raise JobContractError("command must be an object")
    project_id = _identifier(payload, "project_id")
    media_id = _identifier(payload, "media_id")
    request_id = _identifier(payload, "request_id")
    revision = payload.get("selection_revision")
    generation = payload.get("generation")
    if type(revision) is not int or revision < 0:
        raise JobContractError("selection_revision must be a non-negative integer")
    if type(generation) is not int or generation < 0:
        raise JobContractError("generation must be a non-negative integer")
    digest = payload.get("config_digest")
    if not isinstance(digest, str) or not _DIGEST.fullmatch(digest):
        raise JobContractError("config_digest must be a lowercase SHA-256 hex digest")
    if not isinstance(payload.get("config"), Mapping):
        raise JobContractError("config must be an object")
    config = _canonical(payload["config"])
    encoded = json.dumps(config, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if digest != hashlib.sha256(encoded.encode("utf-8")).hexdigest():
        raise JobContractError("config_digest does not match normalized config")
    fingerprint_payload = {
        "project_id": project_id,
        "media_id": media_id,
        "selection_revision": revision,
        "generation": generation,
        "config_digest": digest,
        "config": config,
    }
    fingerprint = hashlib.sha256(json.dumps(fingerprint_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    return CommandEnvelope(project_id, media_id, revision, generation, digest, request_id, fingerprint)


def request_fingerprint(command: CommandEnvelope) -> str:
    return command.fingerprint


def validate_expected_revision(command: CommandEnvelope, expected_revision: int) -> None:
    if type(expected_revision) is not int or expected_revision != command.selection_revision:
        raise JobContractError("stale selection revision")
