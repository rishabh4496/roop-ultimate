"""Validate and query the versioned artifact-rights overlay; never acquire assets here."""
from __future__ import annotations

import json
import os
import re
import sys
from collections.abc import Mapping
from datetime import date
from pathlib import Path
from typing import Any


class RegistryError(ValueError):
    """The rights overlay is malformed or internally ambiguous."""


_DISPOSITIONS = {
    "STRICT_FREE", "OPTIONAL_RESTRICTED", "BLOCKED_UNKNOWN",
    "BLOCKED_PAID_OR_GATED", "BLOCKED_INCOMPATIBLE", "CANDIDATE",
}
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_REQUIRED = {
    "id", "role", "publisher_revision", "path", "aliases", "expected_size_bytes", "size_status", "sha256",
    "hash_status", "code_license", "checkpoint_grant", "training_data", "dependency_ids",
    "unresolved_dependencies", "permissions", "cost_access", "notices", "platform_qualification",
    "test_qualification", "requested_mode", "disposition", "evidence", "provenance_urls",
    "acquisition_urls", "retrieval_date", "license_review_date",
    "rights_evidence_status", "test_platform",
    "code_license_text_locator", "code_license_text_sha256",
    "checkpoint_license_text_locator", "checkpoint_license_text_sha256",
}
_RIGHTS_FIELDS = {
    "personal_use", "commercial_use", "redistribution", "modification",
}
_COST_FIELDS = {"fee", "account_or_credentials", "anonymous_public_access"}
_BLOCKED_WORDS = (
    "unverified", "unknown", "unresolved", "blocked", "non-commercial", "noncommercial",
    "not authorized", "not permitted", "not verified", "not licensed", "not_run", "not run",
    "research only", "not free", "paid", "gated", "commercial use requires",
)


def validate_registry(data: Any) -> dict[str, Mapping[str, Any]]:
    """Validate record shape, identities, digest declarations, and dependency closure."""
    if not isinstance(data, Mapping) or data.get("schema_version") != "2.0.0":
        raise RegistryError("unsupported or missing registry schema_version")
    artifacts = data.get("artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        raise RegistryError("artifacts must be a non-empty list")

    records: dict[str, Mapping[str, Any]] = {}
    aliases: set[str] = set()
    paths: dict[str, str] = {}
    digest_sizes: dict[str, int] = {}
    for record in artifacts:
        if not isinstance(record, Mapping) or _REQUIRED - record.keys():
            missing = sorted(_REQUIRED - record.keys()) if isinstance(record, Mapping) else sorted(_REQUIRED)
            raise RegistryError("artifact record missing required fields: " + ", ".join(missing))
        artifact_id = record["id"]
        if not isinstance(artifact_id, str) or not artifact_id.strip() or artifact_id in records:
            raise RegistryError("artifact IDs must be non-empty and unique")
        if not isinstance(record["role"], str) or not record["role"].strip():
            raise RegistryError(f"{artifact_id}: role must be a non-empty string")
        if not isinstance(record["publisher_revision"], str) or not record["publisher_revision"].strip():
            raise RegistryError(f"{artifact_id}: publisher_revision must be a non-empty string")
        if record["path"] is not None and not isinstance(record["path"], str):
            raise RegistryError(f"{artifact_id}: path must be a string or null")
        if record["path"] is not None:
            canonical_path = record["path"].replace(chr(92), "/").casefold()
            if canonical_path in paths:
                raise RegistryError(
                    f"{artifact_id}: duplicate canonical path also declared by {paths[canonical_path]!r}")
            paths[canonical_path] = artifact_id
        size, digest = record["expected_size_bytes"], record["sha256"]
        if size is not None and (type(size) is not int or size <= 0):
            raise RegistryError(f"{artifact_id}: expected_size_bytes must be positive or null")
        if digest is not None and (not isinstance(digest, str) or not _SHA256.fullmatch(digest)):
            raise RegistryError(f"{artifact_id}: sha256 must be 64 lowercase hex characters or null")
        if record["size_status"] == "VERIFIED" and size is None:
            raise RegistryError(f"{artifact_id}: size_status VERIFIED requires expected_size_bytes")
        if record["hash_status"] == "VERIFIED" and digest is None:
            raise RegistryError(f"{artifact_id}: hash_status VERIFIED requires sha256")
        if digest is not None and size is not None:
            previous_size = digest_sizes.setdefault(digest, size)
            if previous_size != size:
                raise RegistryError(f"{artifact_id}: same digest has inconsistent size")
        if not isinstance(record["disposition"], str) or record["disposition"] not in _DISPOSITIONS:
            raise RegistryError(f"{artifact_id}: unknown disposition")
        if record["disposition"] != "STRICT_FREE" and record["acquisition_urls"]:
            raise RegistryError(f"{artifact_id}: unqualified records must not expose acquisition URLs")
        if record["rights_evidence_status"] not in {"UNVERIFIED", "CURRENT", "STALE", "REVOKED"}:
            raise RegistryError(f"{artifact_id}: unknown rights_evidence_status")
        for field in ("retrieval_date", "license_review_date"):
            value = record[field]
            if value is not None:
                if not isinstance(value, str) or not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
                    raise RegistryError(f"{artifact_id}: {field} must be an ISO date or null")
                try:
                    date.fromisoformat(value)
                except ValueError as exc:
                    raise RegistryError(f"{artifact_id}: {field} is not a calendar date") from exc
        for locator_field, digest_field in (
                ("code_license_text_locator", "code_license_text_sha256"),
                ("checkpoint_license_text_locator", "checkpoint_license_text_sha256")):
            locator, text_digest = record[locator_field], record[digest_field]
            if locator is not None and (not isinstance(locator, str) or not locator.strip()):
                raise RegistryError(f"{artifact_id}: {locator_field} must be a non-empty string or null")
            if text_digest is not None and (
                    not isinstance(text_digest, str) or not _SHA256.fullmatch(text_digest)):
                raise RegistryError(f"{artifact_id}: {digest_field} must be 64 lowercase hex characters or null")
            if text_digest is not None and locator is None:
                raise RegistryError(f"{artifact_id}: {digest_field} requires its exact text locator")
        platform = record["test_platform"]
        platform_fields = ("os", "architecture", "hardware", "runtime", "result")
        if (not isinstance(platform, Mapping)
                or any(not isinstance(platform.get(key), str) or not platform[key].strip()
                       for key in platform_fields)
                or platform["result"] not in {"PASS", "NOT_RUN", "UNVERIFIED", "BLOCKED"}):
            raise RegistryError(f"{artifact_id}: test_platform needs OS, architecture, hardware, runtime, and result")
        if platform["result"] == "PASS" and any(
                any(word in platform[key].lower() for word in ("unverified", "unknown", "not_run", "not run"))
                for key in platform_fields[:-1]):
            raise RegistryError(f"{artifact_id}: PASS test_platform cannot contain unverified fields")

        for field in ("aliases", "dependency_ids", "unresolved_dependencies", "notices", "evidence",
                      "provenance_urls", "acquisition_urls"):
            values = record[field]
            if not isinstance(values, list) or any(not isinstance(value, str) or not value.strip()
                                                   for value in values):
                raise RegistryError(f"{artifact_id}: {field} must be a list of non-empty strings")
        if len(record["dependency_ids"]) != len(set(record["dependency_ids"])):
            raise RegistryError(f"{artifact_id}: duplicate dependency ID")
        if not all(isinstance(record[field], str) and record[field].strip()
                   for field in ("size_status", "hash_status", "platform_qualification",
                                 "test_qualification", "requested_mode")):
            raise RegistryError(f"{artifact_id}: qualification/status fields must be non-empty strings")

        for field in ("code_license", "checkpoint_grant"):
            value = record[field]
            if (not isinstance(value, Mapping) or not isinstance(value.get("expression"), str)
                    or not value["expression"].strip() or not isinstance(value.get("evidence"), list)
                    or any(not isinstance(item, str) or not item.strip() for item in value["evidence"])):
                raise RegistryError(f"{artifact_id}: {field} needs an expression and evidence list")
        training = record["training_data"]
        if (not isinstance(training, Mapping)
                or any(not isinstance(training.get(key), str) or not training[key].strip()
                       for key in ("provenance", "conditions"))):
            raise RegistryError(f"{artifact_id}: training_data needs provenance and conditions")
        permissions = record["permissions"]
        if (not isinstance(permissions, Mapping)
                or any(not isinstance(permissions.get(key), str) or not permissions[key].strip()
                       for key in _RIGHTS_FIELDS)):
            raise RegistryError(f"{artifact_id}: permissions must state each use and distribution right")
        cost = record["cost_access"]
        if (not isinstance(cost, Mapping)
                or any(not isinstance(cost.get(key), str) or not cost[key].strip() for key in _COST_FIELDS)):
            raise RegistryError(f"{artifact_id}: cost_access must state fee, account, and anonymous access")

        for alias in record["aliases"]:
            if alias in aliases:
                raise RegistryError(f"{artifact_id}: ambiguous duplicate alias {alias!r}")
            aliases.add(alias)
        records[artifact_id] = record

    if aliases.intersection(records):
        raise RegistryError("an alias collides with a canonical artifact ID")
    for artifact_id, record in records.items():
        missing = set(record["dependency_ids"]) - records.keys()
        if missing:
            raise RegistryError(f"{artifact_id}: unknown dependency ID {sorted(missing)[0]!r}")

    state: dict[str, int] = {}

    def visit(artifact_id: str) -> None:
        if state.get(artifact_id) == 1:
            raise RegistryError(f"dependency cycle includes {artifact_id!r}")
        if state.get(artifact_id) == 2:
            return
        state[artifact_id] = 1
        for dependency in records[artifact_id]["dependency_ids"]:
            visit(dependency)
        state[artifact_id] = 2

    for artifact_id in records:
        visit(artifact_id)
    for artifact_id, record in records.items():
        if record["disposition"] == "STRICT_FREE" and not _qualified(record, records, set()):
            raise RegistryError(f"{artifact_id}: STRICT_FREE requires complete positive rights and qualification evidence")
    return records


def load_registry(path: str | Path | None = None) -> dict[str, Mapping[str, Any]]:
    """Load and validate the checked-in rights overlay without network access."""
    source = Path(path) if path is not None else Path(__file__).resolve().parents[1] / "artifact_registry.json"
    try:
        with source.open("r", encoding="utf-8") as stream:
            return validate_registry(json.load(stream))
    except (OSError, json.JSONDecodeError) as exc:
        raise RegistryError(f"cannot read artifact registry: {exc}") from exc


def _qualified(record: Mapping[str, Any], records: Mapping[str, Mapping[str, Any]], seen: set[str]) -> bool:
    artifact_id = record["id"]
    path = record["path"]
    if (artifact_id in seen or not isinstance(path, str) or not path.strip()
            or path.startswith("/") or chr(92) in path or any(part in {"", ".", ".."} for part in path.split("/"))
            or any(char in path for char in "<>*{}")):
        return False
    revision = record["publisher_revision"].lower()
    if (any(marker in revision for marker in
            ("unverified", "unknown", "unresolved", "mutable", "not pinned", "no pinned"))
            or re.search(r"\b(?:main|master|latest|head)\b", revision)):
        return False
    if record["disposition"] != "STRICT_FREE" or record["unresolved_dependencies"]:
        return False
    if (type(record["expected_size_bytes"]) is not int or record["expected_size_bytes"] <= 0
            or record["sha256"] is None or record["size_status"] != "VERIFIED"
            or record["hash_status"] != "VERIFIED"):
        return False
    if not record["evidence"] or not record["notices"] or not record["code_license"]["evidence"]:
        return False
    if (record["retrieval_date"] is None or record["license_review_date"] is None
            or record["rights_evidence_status"] != "CURRENT"
            or not record["code_license_text_locator"] or not record["code_license_text_sha256"]
            or not record["checkpoint_license_text_locator"] or not record["checkpoint_license_text_sha256"]):
        return False
    if (record["test_platform"]["result"] != "PASS"
            or any(record["test_platform"][key].lower() in {"unverified", "unknown", "not_run", "not run"}
                   for key in ("os", "architecture", "hardware", "runtime"))):
        return False
    if (record["checkpoint_grant"]["expression"].upper() != "NOT_APPLICABLE"
            and not record["checkpoint_grant"]["evidence"]):
        return False
    if ("model" in record["role"].lower()
            and record["checkpoint_grant"]["expression"].upper() == "NOT_APPLICABLE"):
        return False
    legal_text = [record["code_license"]["expression"], record["checkpoint_grant"]["expression"],
                  record["training_data"]["provenance"], record["training_data"]["conditions"]]
    if any(any(word in value.lower() for word in _BLOCKED_WORDS) for value in legal_text):
        return False
    if record["checkpoint_grant"]["expression"].upper() == "NOT_APPLICABLE":
        return False
    if any(record["permissions"][key].lower() not in {"allowed", "permitted", "yes", "granted"}
           for key in _RIGHTS_FIELDS):
        return False
    if record["cost_access"]["fee"].lower() not in {"zero", "0", "none", "no fee", "free"}:
        return False
    if record["cost_access"]["account_or_credentials"].lower() not in {"no", "none", "not required"}:
        return False
    if record["cost_access"]["anonymous_public_access"].lower() not in {"yes", "public", "anonymous"}:
        return False
    if any(word in record[field].lower() for field in ("platform_qualification", "test_qualification")
           for word in ("unverified", "unknown", "not_run", "not run", "blocked", "unsupported", "not supported")):
        return False
    next_seen = seen | {artifact_id}
    return all(_qualified(records[dependency], records, next_seen)
               for dependency in record["dependency_ids"])


def is_admitted(artifact_id: str, *, profile: str = "STRICT_FREE",
                registry_data: Mapping[str, Any] | None = None) -> bool:
    """Return true only for an exact, fully qualified strict-free dependency closure."""
    if profile != "STRICT_FREE" or artifact_id == "user-dfm":
        return False
    try:
        records = validate_registry(registry_data) if registry_data is not None else load_registry()
    except RegistryError:
        return False
    record = records.get(artifact_id)
    return record is not None and _qualified(record, records, set())


def is_admitted_path(path: str | Path, *, profile: str = "STRICT_FREE",
                     registry_data: Mapping[str, Any] | None = None) -> bool:
    """Admit only the exact in-repository path of an artifact with qualified rights."""
    if profile != "STRICT_FREE":
        return False
    try:
        root = Path(__file__).resolve().parents[2]
        candidate = Path(path)
        if not candidate.is_absolute():
            candidate = root / candidate
        if any(part in {".", ".."} for part in candidate.parts):
            return False
        absolute = Path(os.path.abspath(candidate))
        resolved = candidate.resolve(strict=False)
        if os.path.normcase(str(absolute)) != os.path.normcase(str(resolved)):
            return False
        relative = resolved.relative_to(root).as_posix()
        records = validate_registry(registry_data) if registry_data is not None else load_registry()
    except (RegistryError, OSError, RuntimeError, ValueError):
        return False

    canonical = os.path.normcase(relative)
    matches = [
        record for record in records.values()
        if isinstance(record["path"], str)
        and os.path.normcase(record["path"]) == canonical
    ]
    return len(matches) == 1 and _qualified(matches[0], records, set())


# -- owner-local override ----------------------------------------------------------------------
# The strict-free gate has no qualified model today (0 STRICT_FREE). The OWNER may approve the exact
# bytes of weights already on THIS machine for local use only. It is opt-in (ROOP_OWNER_LOCAL_RIGHTS
# names a JSON file), keyed by SHA-256 + size so any other bytes stay blocked, logged on every first
# use, and refused by the release tooling (tools/gen_sbom.py). It never changes a registry record.
OWNER_LOCAL_ENV = "ROOP_OWNER_LOCAL_RIGHTS"
_OWNER_LOCAL_SCHEMA = "roop.owner_local_rights.v1"
_OWNER_LOCAL_SCOPE = "local_machine_only_not_for_release"
_owner_local_logged: set[str] = set()


def owner_local_override_file() -> str | None:
    value = os.environ.get(OWNER_LOCAL_ENV, "").strip()
    return value or None


def _owner_local_entries() -> dict[str, Mapping[str, Any]]:
    """{sha256: entry} from the opted-in file; any defect means NO override (fail closed)."""
    name = owner_local_override_file()
    if name is None:
        return {}
    try:
        with open(name, "r", encoding="utf-8") as stream:
            data = json.load(stream)
        if (not isinstance(data, dict) or data.get("schema") != _OWNER_LOCAL_SCHEMA
                or data.get("approved_by") != "owner" or data.get("scope") != _OWNER_LOCAL_SCOPE
                or not isinstance(data.get("artifacts"), list)):
            raise ValueError("wrong schema, approver or scope")
        found: dict[str, Mapping[str, Any]] = {}
        for entry in data["artifacts"]:
            digest, size, path = entry.get("sha256"), entry.get("size"), entry.get("path")
            if (not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)
                    or type(size) is not int or size <= 0 or not isinstance(path, str) or not path):
                raise ValueError("an artifact entry needs path, integer size and lowercase sha256")
            found[digest] = entry
        return found
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        print(f"[Rights] {OWNER_LOCAL_ENV} ignored (fail closed): {exc}", file=sys.stderr, flush=True)
        return {}


def owner_local_approved(sha256: str | None, size: int | None) -> Mapping[str, Any] | None:
    """The owner's entry for exactly these bytes, or None."""
    entry = _owner_local_entries().get(sha256) if isinstance(sha256, str) else None
    if entry is None or entry["size"] != size:
        return None
    if sha256 not in _owner_local_logged:
        _owner_local_logged.add(sha256)
        print(f"[Rights] OWNER-LOCAL OVERRIDE in use for {entry['path']} (sha256 {sha256[:12]}): "
              f"local machine only, NOT for release", file=sys.stderr, flush=True)
    return entry


def owner_local_entry_for_path(relative: str) -> Mapping[str, Any] | None:
    """The owner's entry that names this repository-relative path (bytes are verified by the caller)."""
    wanted = os.path.normcase(relative)
    for entry in _owner_local_entries().values():
        if os.path.normcase(entry["path"]) == wanted:
            return owner_local_approved(entry["sha256"], entry["size"])
    return None
