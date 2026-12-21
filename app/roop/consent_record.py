"""P7A consent record and job-start gate: pure checks, no I/O, fail closed.

A record is opaque: a random id, project id, subject label, target ids, the
allowed operations, the intended-use terms version and a validity window. It
holds no government IDs or contact details. A stored record proves only that
a user-facing flow wrote it; the caller must still obtain the real permission.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import secrets
from collections.abc import Mapping
from datetime import datetime, timedelta, timezone

ALLOWED_OPERATIONS = frozenset({"preview", "render", "resume", "export"})
MAX_VALIDITY = timedelta(days=365)
_ID = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")

# shortcut: policy ceilings are generous defaults, not measured limits; tune per hardware profile.
# Sized so a 4K/8K clip of several hours at 60 fps, or a multi-GB phone-camera file, is accepted.
DECODE_LIMITS = {
    "max_side": 8192,
    "max_pixels": 7680 * 4320,
    "max_frames": 2_000_000,
    "max_duration_s": 8 * 3600.0,
    "max_file_bytes": 64 * 1024 ** 3,
    "max_animated_decoded_bytes": 192 * 1024 ** 2,
}


def _utc(value: str) -> datetime:
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        raise ValueError("timestamp needs an explicit UTC offset")
    return dt.astimezone(timezone.utc)


def _check_id(name: str, value: str) -> None:
    if not isinstance(value, str) or not _ID.match(value):
        raise ValueError(f"{name} must be 1-64 chars of [A-Za-z0-9_.-]")


def input_set_sha256(*, target_sha256: str, source_sha256_by_id: Mapping[str, str]) -> str:
    """Fingerprint the exact target and approved source files without including paths."""
    if not isinstance(target_sha256, str) or not _SHA256.fullmatch(target_sha256):
        raise ValueError("target_sha256 must be a lowercase SHA-256 digest")
    if not isinstance(source_sha256_by_id, Mapping) or not source_sha256_by_id:
        raise ValueError("at least one approved source digest is required")
    sources = {}
    for source_id, digest in source_sha256_by_id.items():
        _check_id("source_id", source_id)
        if not isinstance(digest, str) or not _SHA256.fullmatch(digest):
            raise ValueError("source digests must be lowercase SHA-256 values")
        sources[source_id] = digest
    payload = {"schema_version": 1, "target_sha256": target_sha256,
               "sources": dict(sorted(sources.items()))}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("ascii")).hexdigest()


def create_record(*, project_id: str, subject_id: str, target_ids: list[str],
                  source_mapping: Mapping[str, str], input_sha256: str,
                  operations: list[str], terms_version: str,
                  granted_at: str, expires_at: str) -> dict:
    """Build a new record; raises ValueError on any malformed or over-broad input."""
    _check_id("project_id", project_id)
    _check_id("subject_id", subject_id)
    if not isinstance(target_ids, list) or not target_ids:
        raise ValueError("at least one target id is required")
    for target in target_ids:
        _check_id("target_id", target)
    if not isinstance(source_mapping, Mapping) or set(source_mapping) != {subject_id}:
        raise ValueError("source_mapping must bind exactly the granted subject")
    normalized_mapping = {}
    for person_id, source_id in source_mapping.items():
        _check_id("mapped subject_id", person_id)
        _check_id("source_id", source_id)
        normalized_mapping[person_id] = source_id
    if not isinstance(input_sha256, str) or not _SHA256.fullmatch(input_sha256):
        raise ValueError("input_sha256 must be a lowercase SHA-256 digest")
    if not isinstance(operations, list) or any(not isinstance(op, str) for op in operations):
        raise ValueError("operations must be a list of supported operation names")
    ops = set(operations)
    if not ops or not ops <= ALLOWED_OPERATIONS:
        raise ValueError("operations must be a non-empty subset of " + ", ".join(sorted(ALLOWED_OPERATIONS)))
    if not terms_version:
        raise ValueError("terms_version is required")
    granted, expires = _utc(granted_at), _utc(expires_at)
    if not granted < expires <= granted + MAX_VALIDITY:
        raise ValueError("expiry must be after the grant and at most 365 days later")
    return {
        "record_id": secrets.token_hex(16),
        "project_id": project_id,
        "subject_id": subject_id,
        "target_ids": sorted(set(target_ids)),
        "source_mapping": dict(sorted(normalized_mapping.items())),
        "input_sha256": input_sha256,
        "operations": sorted(ops),
        "terms_version": terms_version,
        "granted_at": granted.isoformat(),
        "expires_at": expires.isoformat(),
        "revoked_at": None,
    }


def revoke(record: dict, at: str) -> dict:
    """Return a copy revoked at `at`; an earlier revocation time is kept."""
    revoked = dict(record)
    if revoked.get("revoked_at") is None:
        revoked["revoked_at"] = _utc(at).isoformat()
    return revoked


def still_valid(record: dict | None, *, now: str) -> bool:
    """True while the record is present, not revoked and inside its window.

    Call before every retry, resume or queued start; a revoked record stops future work.
    """
    if not isinstance(record, dict) or record.get("revoked_at") is not None:
        return False
    try:
        current = _utc(now)
        return _utc(record["granted_at"]) <= current < _utc(record["expires_at"])
    except (KeyError, TypeError, ValueError):
        return False


def check_job_start(record: dict | None, *, project_id: str, target_id: str,
                    subject_id: str, source_mapping: Mapping[str, str], operation: str,
                    terms_version: str, input_sha256: str, now: str) -> tuple[bool, str]:
    """Return (allowed, reason). Every mismatch refuses; nothing widens the record's scope."""
    if not isinstance(record, dict):
        return False, "no consent record"
    if not still_valid(record, now=now):
        return False, "consent revoked, expired or not yet valid"
    if not terms_version or record.get("terms_version") != terms_version:
        return False, "terms version not accepted"
    if record.get("project_id") != project_id:
        return False, "project not in consent scope"
    target_ids = record.get("target_ids")
    if not isinstance(target_ids, list) or target_id not in target_ids:
        return False, "target not in consent scope"
    if record.get("subject_id") != subject_id:
        return False, "subject not in consent scope"
    if not isinstance(source_mapping, Mapping) or dict(source_mapping) != record.get("source_mapping"):
        return False, "source mapping does not match the approved scope"
    operations = record.get("operations")
    if not isinstance(operations, list) or operation not in operations:
        return False, "operation not in consent scope"
    if (not isinstance(input_sha256, str) or not _SHA256.fullmatch(input_sha256)
            or not _SHA256.fullmatch(str(record.get("input_sha256", "")))
            or input_sha256 != record["input_sha256"]):
        return False, "input digest does not match the approved digest"
    return True, "ok"


def check_decode_limits(*, width: int, height: int, frames: int, duration_s: float,
                        file_bytes: int) -> str | None:
    """Return the first violated limit, or None. Missing or non-positive metadata is refused."""
    try:
        raw_counts = (width, height, frames, file_bytes)
        if (any(isinstance(v, bool) for v in raw_counts)
                or isinstance(duration_s, bool)):
            return "media metadata missing or non-positive"
        counts = tuple(int(v) for v in raw_counts)
        if any(float(v) != count for v, count in zip(raw_counts, counts)):
            return "media metadata missing or non-positive"
        width, height, frames, file_bytes = counts
        duration_s = float(duration_s)
    except (TypeError, ValueError, OverflowError):
        return "media metadata missing or non-positive"
    if (width <= 0 or height <= 0 or frames <= 0 or file_bytes <= 0
            or not math.isfinite(duration_s) or duration_s <= 0):
        return "media metadata missing or non-positive"
    lim = DECODE_LIMITS
    if max(width, height) > lim["max_side"]:
        return "frame side exceeds limit"
    if width * height > lim["max_pixels"]:
        return "frame pixels exceed limit"
    if frames > lim["max_frames"]:
        return "frame count exceeds limit"
    if duration_s > lim["max_duration_s"]:
        return "duration exceeds limit"
    if file_bytes > lim["max_file_bytes"]:
        return "file size exceeds limit"
    return None


def check_animated_webp_bgr_peak(*, width: int, height: int, frames: int) -> str | None:
    """Bound the WebP all-frame cache plus two full-frame conversion/return buffers."""
    try:
        values = (width, height, frames)
        if any(isinstance(value, bool) for value in values):
            return "media metadata missing or non-positive"
        width, height, frames = (int(value) for value in values)
        if any(float(value) != parsed for value, parsed in zip(values, (width, height, frames))):
            return "media metadata missing or non-positive"
    except (TypeError, ValueError, OverflowError):
        return "media metadata missing or non-positive"
    if width <= 0 or height <= 0 or frames <= 0:
        return "media metadata missing or non-positive"
    if frames == 1:
        return None
    peak_bytes = width * height * 3 * (frames + 2)
    if peak_bytes > DECODE_LIMITS["max_animated_decoded_bytes"]:
        return "decoded animation memory exceeds limit"
    return None
