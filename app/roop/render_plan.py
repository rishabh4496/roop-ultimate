"""P6A: single immutable render plan, canonical snapshot hash, explicit project migration, command idempotency.

The UI and the headless runner both reach `resolve_render_plan` through `project_checkpoint.render_plan`, so
equal hashes mean the same picture was asked for.  Pure stdlib, no I/O.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass

PROJECT_VERSION = 1
PLAN_VERSION = 1
# Volatile/cosmetic keys never change the rendered output, so they are excluded from the hash at any depth.
VOLATILE_KEYS = frozenset({"updated_at", "saved_at", "timestamp", "cosmetic", "ui_state",
                           "request_id", "selection_version", "consent_attested"})
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
# What decides the picture. The revision is not one of them: saving a marker makes a new revision of the same picture.
PLAN_PARTS = ("settings", "sources", "target", "target_mapping", "timeline", "provider", "output", "artifacts")
_REQUIRED = ("revision", *PLAN_PARTS)


def _check_finite(value, path: str) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"non-finite number at {path}")
    if isinstance(value, dict):
        for k, v in value.items():
            if not isinstance(k, str):
                raise ValueError(f"non-string key at {path}")
            _check_finite(v, f"{path}.{k}")
    elif isinstance(value, (list, tuple)):
        for i, v in enumerate(value):
            _check_finite(v, f"{path}[{i}]")
    elif value is not None and not isinstance(value, (str, int, float, bool)):
        raise ValueError(f"non-serialisable value at {path}")


def _strip_volatile(value):
    if isinstance(value, dict):
        return {k: _strip_volatile(v) for k, v in value.items() if k not in VOLATILE_KEYS}
    if isinstance(value, (list, tuple)):
        return [_strip_volatile(v) for v in value]
    return value


def canonical_json(value) -> bytes:
    """Deterministic bytes: sorted keys, no whitespace, finite numbers only."""
    _check_finite(value, "$")
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False).encode("ascii")


def snapshot_hash(snapshot: dict) -> str:
    """Full content digest of every output-affecting field (volatile/cosmetic keys excluded)."""
    if not isinstance(snapshot, dict) or "version" not in snapshot:
        raise ValueError("snapshot must be a dict with an explicit 'version'")
    return hashlib.sha256(canonical_json(_strip_volatile(snapshot))).hexdigest()


@dataclass(frozen=True)
class RenderPlan:
    plan_version: int
    project_revision: int
    settings: dict
    sources: tuple
    target: dict
    target_mapping: dict
    timeline: dict
    provider: str
    output: dict
    artifacts: dict
    plan_hash: str


def resolve_render_plan(project: dict) -> RenderPlan:
    """Derive the immutable plan. Refuses missing/malformed fields and digests that are not SHA-256 hex."""
    if not isinstance(project, dict):
        raise ValueError("project must be a dict")
    missing = [k for k in _REQUIRED if k not in project]
    if missing:
        raise ValueError(f"missing required keys: {missing}")
    rev = project["revision"]
    if not isinstance(rev, int) or isinstance(rev, bool) or rev < 0:
        raise ValueError("revision must be a non-negative int")
    for key in ("settings", "target", "target_mapping", "timeline", "output", "artifacts"):
        if not isinstance(project[key], dict):
            raise ValueError(f"{key} must be a dict")
    if not isinstance(project["provider"], str):
        raise ValueError("provider must be a string")
    sources = project["sources"]
    if not isinstance(sources, list) or not sources:
        raise ValueError("sources must be a non-empty list")
    for s in [*sources, project["target"]]:
        if not isinstance(s, dict) or not _SHA256.match(str(s.get("sha256", ""))):
            raise ValueError("the target and every source need a lowercase sha256 digest")
    # Through JSON, so a later edit of the project cannot reach into the plan.
    body = json.loads(canonical_json(_strip_volatile({key: project[key] for key in PLAN_PARTS})))
    digest = snapshot_hash({"version": PLAN_VERSION, **body})
    body["sources"] = tuple(body["sources"])
    return RenderPlan(plan_version=PLAN_VERSION, project_revision=rev, plan_hash=digest, **body)


def plan_parts(plan: RenderPlan) -> dict:
    """One digest per part, small enough to store: they name what differs between two plans."""
    return {key: hashlib.sha256(canonical_json(getattr(plan, key))).hexdigest() for key in PLAN_PARTS}


# Registered upgrade steps: MIGRATIONS[v] turns a version-v document into version v+1.
MIGRATIONS: dict = {}


def migrate_project(doc: dict, current: int = PROJECT_VERSION) -> dict:
    """Explicit migration. Newer-than-supported documents are refused; unknown optional keys are kept."""
    if not isinstance(doc, dict) or not isinstance(doc.get("project_version"), int):
        raise ValueError("document needs an integer project_version")
    version = doc["project_version"]
    if isinstance(version, bool) or version < 1:
        raise ValueError("invalid project_version")
    if version > current:
        raise ValueError(f"project_version {version} is newer than supported {current}")
    out = dict(doc)
    while out["project_version"] < current:
        step = MIGRATIONS.get(out["project_version"])
        if step is None:
            raise ValueError(f"no migration from project_version {out['project_version']}")
        out = step(dict(out))
        out["project_version"] += 1
    return out


def command_key(user: str, project: str, job: str, key: str) -> str:
    """Idempotency key scoped to user/project/job; a client-chosen key is never trusted unscoped."""
    return "|".join(str(p) for p in (user, project, job, key))


def decide_command(current_revision: int, revision: int, op_id: str, seen_ops: frozenset) -> str:
    """Return 'duplicate' (op already accepted), 'stale' (not the current revision) or 'accept'."""
    if op_id in seen_ops:
        return "duplicate"
    if revision != current_revision:
        return "stale"
    return "accept"
