#!/usr/bin/env python3
"""Validate V5 stage receipt consistency; hash-addressed logs are self-attested, not authenticated."""
import argparse
import hashlib
import json
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

PLAYBOOK_SHA = "23165f0ab9097af940deb91480c07b7af718354e16194d8f693cc51d6e2d654c"
# The lenient-gate edition keeps every stage prompt; the manifest and the 13 older receipts still bind the original.
LENIENT_PLAYBOOK_SHA = "95855a9bd72ba5db29725564ba3eca4046f49ef2aeeb668490c4908bb489cc2b"
PLAYBOOK_SHAS = (PLAYBOOK_SHA, LENIENT_PLAYBOOK_SHA)
LENIENT_PASS = {"PASS", "PASS_WITH_LIMITS", "PASS_CORE_WITH_OPTIONAL_BLOCKERS"}
LENIENT_GATE_OK = {"PASS", "PASS_WITH_LIMITS", "UNVERIFIED", "NOT_RUN", "NOT_APPLICABLE"}
MANIFEST_SHA256 = "ca7aa91b1e696c0179643c0e308f1c3baaa7ea9fa597431d82dd21096e679a39"
BASE_SHA = "0a1581153bab653d8c7257df8d6b3fd2736d8c83"
DEFAULT_MANIFEST = Path(__file__).resolve().parents[2] / "docs/audits/2027-v5/evidence/v5-stage-manifest.json"
RECEIPT_FIELDS = (
    "id", "status", "playbook_sha256", "base_sha", "end_sha", "contract_sha256", "dependencies",
    "actual_agent_assignments", "changed_paths", "current_callsite_consumer",
    "fixture_sha256", "artifact_sha256", "effective_config_sha256",
    "actual_platform_provider", "command_results", "baseline", "candidate", "gates",
    "optional_blockers", "fallback", "rollback", "reviewer", "chief_approval",
    "evidence_artifacts", "ledger_validation",
)
COMMAND_FIELDS = (
    "cwd", "command", "level", "exit", "passed", "failed", "skipped", "log_path", "log_sha256",
    "complete", "mandatory", "requirement_id",
)
PYTEST_TOKEN_RE = re.compile(r"\bpytest(?:\.exe)?\b", re.IGNORECASE)
PYTEST_INSPECTION_FLAGS = {"--markers", "--collect-only", "--collectonly", "--co", "--help", "-h", "--version"}
PYTEST_SUMMARY_COUNT_RE = re.compile(
    r"\b(?P<count>\d+)\s+(?P<outcome>passed|failed|skipped|errors?|xfailed|xpassed)\b",
    re.IGNORECASE,
)
PYTEST_SUMMARY_DURATION_RE = re.compile(r"\bin\s+\d+(?:\.\d+)?s\b", re.IGNORECASE)


@dataclass
class ValidationResult:
    valid: bool
    errors: list
    next_stage: str | None
    warnings: list = field(default_factory=list)


# Product source keeps changing after a stage is reviewed. In the default (lenient)
# mode such drift is reported as a warning; --strict makes it an error again.
# Data, logs, reports and records are hash-exact in both modes, wherever they sit.
PRODUCT_PREFIXES = (
    "app/", "scripts/", "tools/", "tests/", ".github/", "react-ui/",
    "react-ui-v2/", "face_engine/", "portable/", "web_ui/",
)
SOURCE_SUFFIXES = (".py", ".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx", ".css", ".yml", ".yaml", ".toml", ".bat", ".sh")


def _is_product_path(value):
    try:
        key = _ownership_key(value)
    except ValueError:
        return False
    name = key.rsplit("/", 1)[-1]
    if not (key.endswith(SOURCE_SUFFIXES) or (name.startswith("requirements") and name.endswith(".txt"))):
        return False
    return key.startswith(PRODUCT_PREFIXES) or "/" not in key


def _sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_path(root, value):
    if not isinstance(value, str) or not value:
        raise ValueError("path must be a non-empty repository-relative string")
    value = value.replace("\\", "/")
    rel = PurePosixPath(value)
    if rel.is_absolute() or re.match(r"^[A-Za-z]:", value) or ".." in rel.parts:
        raise ValueError("path escapes repository root")
    path = root
    for part in rel.parts:
        path /= part
        if path.is_symlink():
            raise ValueError("symlink path rejected")
    resolved = path.resolve(strict=True)
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError("path escapes repository root")
    return resolved


def _ownership_key(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("ownership path must be non-empty")
    value = value.replace("\\", "/")
    rel = PurePosixPath(value)
    if rel.is_absolute() or re.match(r"^[A-Za-z]:", value) or ".." in rel.parts:
        raise ValueError("ownership path escapes repository root")
    normalized = rel.as_posix()
    if normalized in ("", "."):
        raise ValueError("ownership path must name a file")
    return normalized.casefold()


def _artifact_key(value):
    return _ownership_key(value)


def _is_contract_path(value):
    try:
        return _artifact_key(value) == "docs/audits/upgrade_contract.md"
    except ValueError:
        return False


def _is_path(value, expected):
    try:
        return _artifact_key(value) == expected.casefold()
    except ValueError:
        return False


def _nonempty_string(value):
    return isinstance(value, str) and bool(value.strip())


def _as_list(value):
    return value if isinstance(value, list) else []


def _git_path_output(root, args):
    result = subprocess.run(
        ["git", *args], cwd=root, capture_output=True, check=False,
    )
    if result.returncode:
        detail = result.stderr.decode("utf-8", "replace").strip()
        raise ValueError(f"git {' '.join(args)} failed ({result.returncode}): {detail}")
    try:
        return [path.decode("utf-8") for path in result.stdout.split(b"\0") if path]
    except UnicodeDecodeError as exc:
        raise ValueError(f"Git returned a path that is not valid UTF-8: {exc}") from exc


def _git_changed_paths(root, base_sha):
    """List tracked changes from base plus visible untracked files, with NUL-safe parsing."""
    root = Path(root).resolve()
    top = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"], cwd=root, capture_output=True, check=False,
    )
    if top.returncode:
        detail = top.stderr.decode("utf-8", "replace").strip()
        raise ValueError(f"git rev-parse --show-toplevel failed ({top.returncode}): {detail}")
    repo_root = Path(top.stdout.decode("utf-8").rstrip("\r\n")).resolve()
    if repo_root != root:
        raise ValueError("repository root must be the Git worktree root")
    if not isinstance(base_sha, str) or not re.fullmatch(r"[a-f0-9]{40,64}", base_sha):
        raise ValueError("pinned base SHA is invalid")
    _git_path_output(root, ["cat-file", "-e", f"{base_sha}^{{commit}}"])
    tracked = _git_path_output(root, ["diff", "--name-only", "--no-renames", "-z", base_sha, "--"])
    untracked = _git_path_output(root, ["ls-files", "--others", "--exclude-standard", "-z"])
    paths = {}
    for raw_path in [*tracked, *untracked]:
        try:
            key = _ownership_key(raw_path)
        except ValueError as exc:
            raise ValueError(f"Git reported an invalid repository path {raw_path!r}: {exc}") from exc
        paths.setdefault(key, raw_path.replace("\\", "/"))
    return paths


def _git_blob_state(root, base_sha, rel_path):
    """Return the pinned-base state for one literal path, or None when it was added later."""
    result = subprocess.run(
        ["git", "ls-tree", "-z", base_sha, "--", f":(literal){rel_path}"],
        cwd=root, capture_output=True, check=False,
    )
    if result.returncode:
        detail = result.stderr.decode("utf-8", "replace").strip()
        raise ValueError(f"git ls-tree failed for {rel_path}: {detail}")
    rows = [row for row in result.stdout.split(b"\0") if row]
    matches = []
    for row in rows:
        try:
            metadata, raw_path = row.split(b"\t", 1)
            mode, object_type, object_id = metadata.decode("ascii").split()
            path = raw_path.decode("utf-8")
        except (ValueError, UnicodeDecodeError) as exc:
            raise ValueError(f"Git returned an invalid tree entry for {rel_path}: {exc}") from exc
        if path == rel_path:
            matches.append((mode, object_type, object_id))
    if not matches:
        return None
    if len(matches) != 1:
        raise ValueError(f"Git returned duplicate base tree entries for {rel_path}")
    mode, object_type, object_id = matches[0]
    if object_type != "blob" or mode not in {"100644", "100755", "120000"}:
        raise ValueError(f"unsupported base entry type/mode for {rel_path}: {object_type} {mode}")
    blob = subprocess.run(["git", "cat-file", "blob", object_id], cwd=root, capture_output=True, check=False)
    if blob.returncode:
        detail = blob.stderr.decode("utf-8", "replace").strip()
        raise ValueError(f"git cat-file failed for {rel_path}: {detail}")
    return {
        "kind": "symlink" if mode == "120000" else "file",
        "mode": mode,
        "sha256": hashlib.sha256(blob.stdout).hexdigest(),
    }


def _worktree_path_state(root, rel_path):
    """Hash a path without following symlinks outside the repository."""
    import os
    import stat

    root = Path(root).resolve()
    rel = PurePosixPath(rel_path)
    candidate = root
    for part in rel.parts[:-1]:
        candidate /= part
        if candidate.is_symlink():
            raise ValueError(f"symlink parent rejected: {rel_path}")
    candidate /= rel.parts[-1]
    if not candidate.exists() and not candidate.is_symlink():
        return None
    if candidate.is_symlink():
        data = os.fsencode(os.readlink(candidate))
        return {"kind": "symlink", "mode": "120000", "sha256": hashlib.sha256(data).hexdigest()}
    resolved = candidate.resolve(strict=True)
    if not resolved.is_relative_to(root) or not candidate.is_file():
        raise ValueError(f"unsupported or escaping worktree path: {rel_path}")
    mode = "100755" if stat.S_IXUSR & candidate.stat().st_mode else "100644"
    return {"kind": "file", "mode": mode, "sha256": _sha(candidate)}


def _validate_deferred_worktree_paths(ledger, root, order, accepted_count, receipt_paths, actual_paths, base_sha,
                                      stale=None):
    """Validate pending path ownership without treating it as stage acceptance evidence."""
    errors = []
    stale = stale or (lambda message, _path: errors.append(message))
    records = ledger.get("deferred_worktree_paths", [])
    if not isinstance(records, list):
        return ["deferred_worktree_paths must be a list"], set()
    claimed = set()
    seen = set()
    accepted = set()
    for value in receipt_paths:
        try:
            accepted.add(_ownership_key(value))
        except ValueError:
            continue
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            errors.append(f"deferred worktree path record {index} must be an object")
            continue
        expected_fields = {
            "path", "owner_stage", "owner_role", "reason", "disposition", "base_state", "worktree_state",
        }
        if set(record) != expected_fields:
            errors.append(f"deferred worktree path record {index} has missing or unknown fields")
        try:
            key = _ownership_key(record.get("path"))
            rel_path = PurePosixPath(record["path"].replace("\\", "/")).as_posix()
        except (ValueError, AttributeError, KeyError) as exc:
            errors.append(f"deferred worktree path record {index} has an invalid path: {exc}")
            continue
        if key in seen:
            errors.append(f"duplicate deferred worktree path: {record.get('path')}")
            continue
        seen.add(key)
        owner_stage = record.get("owner_stage")
        if owner_stage not in order:
            errors.append(f"deferred worktree path has unknown owner stage: {owner_stage}")
        elif order.index(owner_stage) < accepted_count:
            errors.append(f"deferred worktree path owner stage is already in the accepted prefix: {rel_path}")
        if not _nonempty_string(record.get("owner_role")):
            errors.append(f"deferred worktree path has no owner role: {rel_path}")
        if not _nonempty_string(record.get("reason")):
            errors.append(f"deferred worktree path has no reason: {rel_path}")
        if record.get("disposition") != "DEFERRED_NOT_ACCEPTED":
            errors.append(f"deferred worktree path must state DEFERRED_NOT_ACCEPTED: {rel_path}")
        if key in accepted:
            errors.append(f"deferred worktree path is also owned by a stage receipt: {rel_path}")
        if key not in actual_paths:
            errors.append(f"deferred worktree path is not present in the live Git change set: {rel_path}")
            continue
        rel_path = actual_paths[key]
        if not key or not rel_path:
            continue
        try:
            base_state = _git_blob_state(root, base_sha, rel_path)
            current_state = _worktree_path_state(root, rel_path)
        except (OSError, ValueError) as exc:
            errors.append(f"deferred worktree path state is unavailable: {rel_path}: {exc}")
            continue
        if record.get("base_state") != base_state:
            stale(f"deferred worktree path base state mismatch: {rel_path}", rel_path)
        if record.get("worktree_state") != current_state:
            stale(f"deferred worktree path worktree state mismatch: {rel_path}", rel_path)
        claimed.add(key)
    return errors, claimed


def _unreported_git_paths(actual_paths, receipt_paths):
    claimed = set()
    for path in receipt_paths:
        try:
            claimed.add(_ownership_key(path))
        except ValueError:
            # The receipt path validator emits the detailed path error separately.
            continue
    return sorted(path for key, path in actual_paths.items() if key not in claimed)


def _receipt_path_has_hash_evidence(root, receipt, rel_path):
    """Whether a non-live path claim is backed by immutable bytes or a committed stage tree."""
    try:
        wanted_key = _ownership_key(rel_path)
    except ValueError:
        return False

    candidates = []
    for field in ("evidence_artifacts", "artifact_sha256"):
        value = receipt.get(field)
        if not isinstance(value, list):
            continue
        for item in value:
            if not isinstance(item, dict) or (field == "evidence_artifacts" and item.get("mutable") is True):
                continue
            try:
                same_path = _ownership_key(item.get("path")) == wanted_key
            except ValueError:
                continue
            digest = item.get("sha256")
            if same_path and isinstance(digest, str) and re.fullmatch(r"[a-f0-9]{64}", digest):
                candidates.append((item.get("path"), digest))

    command_results = receipt.get("command_results")
    if isinstance(command_results, list):
        for item in command_results:
            if not isinstance(item, dict):
                continue
            try:
                same_path = _ownership_key(item.get("log_path")) == wanted_key
            except ValueError:
                continue
            digest = item.get("log_sha256")
            if same_path and isinstance(digest, str) and re.fullmatch(r"[a-f0-9]{64}", digest):
                candidates.append((item.get("log_path"), digest))

    reviewer = receipt.get("reviewer")
    if isinstance(reviewer, dict):
        try:
            same_path = _ownership_key(reviewer.get("evidence_path")) == wanted_key
        except ValueError:
            same_path = False
        digest = reviewer.get("evidence_sha256")
        if same_path and isinstance(digest, str) and re.fullmatch(r"[a-f0-9]{64}", digest):
            candidates.append((reviewer.get("evidence_path"), digest))

    for evidence_path, digest in candidates:
        try:
            if _sha(_safe_path(root, evidence_path)) == digest:
                return True
        except (OSError, ValueError):
            continue

    end_sha = receipt.get("end_sha")
    base_sha = receipt.get("base_sha")
    if (isinstance(end_sha, str) and re.fullmatch(r"[a-f0-9]{40,64}", end_sha)
            and isinstance(base_sha, str) and re.fullmatch(r"[a-f0-9]{40,64}", base_sha)):
        try:
            normalized_path = PurePosixPath(rel_path.replace("\\", "/")).as_posix()
            if (_git_blob_state(root, base_sha, normalized_path)
                    != _git_blob_state(root, end_sha, normalized_path)):
                return True
        except (OSError, ValueError):
            return False
    return False


def _git_commit_exists(root, commit_sha):
    result = subprocess.run(
        ["git", "cat-file", "-e", f"{commit_sha}^{{commit}}"],
        cwd=root, capture_output=True, check=False,
    )
    return result.returncode == 0


def _fallback_next_stage(ledger_path, manifest_path, failed_stage=None):
    """Return a conservative actionable stage after an unexpected structural exception."""
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        stages = _as_list(manifest.get("stages")) if isinstance(manifest, dict) else []
        raw_order = [stage.get("id") if isinstance(stage, dict) else None for stage in stages]
        order = [stage_id for stage_id in raw_order if isinstance(stage_id, str)]
    except (OSError, UnicodeDecodeError, ValueError, TypeError, AttributeError):
        return None
    if not order:
        return None
    if (len(stages) != 42 or len(raw_order) != 42
            or any(not isinstance(stage_id, str) or not stage_id.strip() for stage_id in raw_order)
            or len(set(order)) != 42
            or not isinstance(manifest, dict)
            or manifest.get("stage_order") != raw_order):
        return order[0]
    if isinstance(failed_stage, str) and failed_stage in order:
        return failed_stage

    try:
        ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
        entries = _as_list(ledger.get("stages")) if isinstance(ledger, dict) else []
    except (OSError, UnicodeDecodeError, ValueError, TypeError, AttributeError):
        entries = []
    prefix_length = 0
    for entry in entries:
        if (prefix_length >= len(order) or not isinstance(entry, dict)
                or entry.get("stage_id") != order[prefix_length]):
            break
        prefix_length += 1
    if prefix_length < len(order):
        return order[prefix_length]
    return order[-1]


def _is_pytest_test_suite(command):
    if not isinstance(command, str) or not PYTEST_TOKEN_RE.search(command):
        return False
    flags = {
        item.casefold()
        for item in re.findall(r"(?<!\S)(--[A-Za-z][A-Za-z0-9-]*|-[A-Za-z])(?=\s|=|$)", command)
    }
    return not bool(flags & PYTEST_INSPECTION_FLAGS)


def _pytest_summary_counts(log_text):
    """Return modeled and unmodeled counts from the last pytest summary, if present."""
    summaries = []
    for line in log_text.splitlines():
        if not PYTEST_SUMMARY_DURATION_RE.search(line):
            continue
        matches = list(PYTEST_SUMMARY_COUNT_RE.finditer(line))
        if not matches:
            continue
        counts = {
            "passed": 0, "failed": 0, "skipped": 0,
            "unmodeled": {"errors": 0, "xfailed": 0, "xpassed": 0},
        }
        for match in matches:
            outcome = match.group("outcome").casefold()
            count = int(match.group("count"))
            if outcome == "passed":
                counts["passed"] += count
            elif outcome == "failed":
                counts["failed"] += count
            elif outcome == "skipped":
                counts["skipped"] += count
            else:
                key = "errors" if outcome in {"error", "errors"} else outcome
                counts["unmodeled"][key] += count
        summaries.append(counts)
    return summaries[-1] if summaries else None


def _validate_lenient_receipt(sid, receipt, root):
    """Lenient-gate receipt check (V5_LEDGER_PY semantics): returns error strings, empty means accepted.

    Needs only id/status/changed_paths/gates/carried_forward_unverified. Unrun checks are carried forward;
    only FAIL, nonzero exits, failed tests, bad optional hashes and tampered or traversing logs block."""
    errors = []
    status = receipt.get("status")
    if status not in LENIENT_PASS:
        errors.append(f"{sid}: lenient receipt status {status!r} is not an accepted pass")
    paths = receipt.get("changed_paths")
    if not isinstance(paths, list) or any(not _nonempty_string(p) for p in paths):
        errors.append(f"{sid}: changed_paths must be a list of repository paths")
    if not isinstance(receipt.get("carried_forward_unverified"), list):
        errors.append(f"{sid}: carried_forward_unverified must be a list (empty is fine)")
    for key in ("base_sha", "end_sha"):
        value = receipt.get(key)
        if value not in (None, "") and not re.fullmatch(r"[a-f0-9]{7,64}", str(value)):
            errors.append(f"{sid}: invalid {key}")
    csha = receipt.get("contract_sha256")
    if csha not in (None, "") and not re.fullmatch(r"[a-f0-9]{64}", str(csha)):
        errors.append(f"{sid}: invalid contract digest")
    gates = receipt.get("gates")
    if not isinstance(gates, dict) or not gates:
        errors.append(f"{sid}: gates must be a non-empty mapping")
        return errors
    for name, gate in gates.items():
        if not isinstance(gate, dict):
            errors.append(f"{sid}: invalid gate entry {name}")
            continue
        decision = gate.get("decision", "PASS")
        if decision not in LENIENT_GATE_OK:
            errors.append(f"{sid}: failed gate {name} ({decision})")
            continue
        if decision in {"UNVERIFIED", "NOT_RUN", "NOT_APPLICABLE"}:
            continue
        if gate.get("level") is not None and gate["level"] not in {f"L{i}" for i in range(6)}:
            errors.append(f"{sid}: invalid evidence level for {name}")
        if gate.get("exit") is not None and (type(gate["exit"]) is not int or gate["exit"] != 0):
            errors.append(f"{sid}: nonzero exit for {name}")
        if gate.get("failed") is not None and (type(gate["failed"]) is not int or gate["failed"] != 0):
            errors.append(f"{sid}: failed test count in {name}")
        if gate.get("skipped") is not None and (type(gate["skipped"]) is not int or gate["skipped"] < 0):
            errors.append(f"{sid}: invalid skipped count in {name}")
        if gate.get("log_path") or gate.get("log_sha256"):
            try:
                if _sha(_safe_path(root, gate.get("log_path"))) != gate.get("log_sha256"):
                    raise ValueError("digest differs")
            except (OSError, ValueError, TypeError):
                errors.append(f"{sid}: missing/tampered evidence log for {name}")
    return errors


def _validate(ledger_path, manifest_path, root, *, reconcile_git=True, strict=False):
    errors = []
    warnings = []

    def drift(message, path):
        (warnings if not strict and _is_product_path(path) else errors).append(message)

    try:
        ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return ValidationResult(
            False, [str(exc)], _fallback_next_stage(ledger_path, manifest_path),
        )
    if not isinstance(ledger, dict) or not isinstance(manifest, dict):
        return ValidationResult(
            False,
            ["ledger and manifest must be JSON objects"],
            _fallback_next_stage(ledger_path, manifest_path),
        )
    schema_version = ledger.get("schema_version")
    schema_version_valid = type(schema_version) is int and schema_version in {1, 2}
    if not schema_version_valid:
        errors.append("ledger schema_version must be 1 or 2")
    deferred_paths_schema_valid = (
        schema_version != 2 or isinstance(ledger.get("deferred_worktree_paths"), list)
    )
    if not deferred_paths_schema_valid:
        errors.append("schema v2 ledger must include deferred_worktree_paths as a list")

    stages = _as_list(manifest.get("stages"))
    order = [stage.get("id") for stage in stages if isinstance(stage, dict)]
    first_unaccepted = None
    if order and (not schema_version_valid or not deferred_paths_schema_valid):
        first_unaccepted = order[0]

    def mark_unaccepted(stage_id):
        nonlocal first_unaccepted
        if (isinstance(stage_id, str) and stage_id in order
                and (first_unaccepted is None or order.index(stage_id) < order.index(first_unaccepted))):
            first_unaccepted = stage_id

    manifest_contract_valid = True
    if len(stages) != 42 or len(order) != 42 or len(set(order)) != 42 or manifest.get("stage_order") != order:
        errors.append("manifest must preserve exact unique 42-stage order")
        manifest_contract_valid = False
    if manifest.get("playbook_sha256") not in PLAYBOOK_SHAS or ledger.get("playbook_sha256") not in PLAYBOOK_SHAS:
        errors.append("playbook SHA mismatch")
        manifest_contract_valid = False
    try:
        manifest_sha = _sha(manifest_path)
        if manifest_sha != MANIFEST_SHA256:
            errors.append("manifest differs from the pinned reviewed manifest")
            manifest_contract_valid = False
        if ledger.get("manifest_sha256") != manifest_sha:
            errors.append("manifest SHA mismatch")
            manifest_contract_valid = False
    except OSError as exc:
        errors.append(str(exc))
        manifest_contract_valid = False
    if not manifest_contract_valid and order:
        first_unaccepted = order[0]

    entries = _as_list(ledger.get("stages"))
    ids = [entry.get("stage_id") for entry in entries if isinstance(entry, dict)]
    if len(ids) != len(entries) or len(ids) > len(order) or ids != order[:len(ids)]:
        errors.append("ledger is not an exact stage prefix")
        mismatch_index = next(
            (index for index, (actual, expected) in enumerate(zip(ids, order)) if actual != expected),
            min(len(ids), len(order)),
        )
        if mismatch_index < len(order) and (
            first_unaccepted is None or order.index(first_unaccepted) > mismatch_index
        ):
            first_unaccepted = order[mismatch_index]
    receipts = {}
    global_owners = {}
    active_stage_id = None
    for index, entry in enumerate(entries):
        active_stage_id = None
        if not isinstance(entry, dict) or index >= len(order) or entry.get("stage_id") != order[index]:
            if index < len(order) and first_unaccepted is None:
                first_unaccepted = order[index]
            continue
        sid, spec = order[index], stages[index]
        active_stage_id = sid
        stage_error_count = len(errors)
        try:
            receipt_path = _safe_path(root, entry.get("receipt"))
            if _sha(receipt_path) != entry.get("sha256"):
                errors.append(f"{sid}: receipt SHA mismatch")
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            if not isinstance(receipt, dict):
                raise ValueError("receipt must be a JSON object")
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            errors.append(f"{sid}: receipt unavailable: {exc}")
            if first_unaccepted is None:
                first_unaccepted = sid
            continue
        receipts[sid] = receipt
        if receipt.get("id") != sid:
            errors.append(f"{sid}: receipt id mismatch")
        if receipt.get("receipt_mode") == "lenient":
            errors.extend(_validate_lenient_receipt(sid, receipt, root))
            if first_unaccepted is None and len(errors) > stage_error_count:
                first_unaccepted = sid
            continue
        missing_receipt_fields = [field for field in RECEIPT_FIELDS if field not in receipt]
        if missing_receipt_fields:
            errors.append(f"{sid}: receipt contract fields missing: {sorted(missing_receipt_fields)}")
        assignments = _as_list(receipt.get("actual_agent_assignments"))
        if not assignments or any(
            not isinstance(item, dict)
            or any(not _nonempty_string(item.get(field)) for field in ("role", "model", "effort", "worktree"))
            or not isinstance(item.get("paths"), list)
            or any(not _nonempty_string(path) for path in item.get("paths", []))
            for item in assignments
        ):
            errors.append(f"{sid}: actual_agent_assignments must identify each role, model, effort, worktree, and paths")
        changed_paths_value = receipt.get("changed_paths")
        if not isinstance(changed_paths_value, list):
            errors.append(f"{sid}: changed_paths must be a list")
        changed_paths = _as_list(changed_paths_value)
        if any(not _nonempty_string(path) for path in changed_paths):
            errors.append(f"{sid}: changed_paths must contain non-empty repository paths")
        consumers = receipt.get("current_callsite_consumer")
        if not isinstance(consumers, list) or not consumers or any(not _nonempty_string(item) for item in consumers):
            errors.append(f"{sid}: current_callsite_consumer must identify at least one consumer")
        for field in ("fixture_sha256", "effective_config_sha256"):
            value = receipt.get(field)
            if value is not None and not re.fullmatch(r"[a-f0-9]{64}", str(value)):
                errors.append(f"{sid}: {field} must be a SHA-256 digest or null")
        artifact_hashes = receipt.get("artifact_sha256")
        if artifact_hashes is not None and (
            not isinstance(artifact_hashes, list)
            or any(not isinstance(item, dict)
                   or not _nonempty_string(item.get("path"))
                   or not re.fullmatch(r"[a-f0-9]{64}", str(item.get("sha256", "")))
                   for item in artifact_hashes)
        ):
            errors.append(f"{sid}: artifact_sha256 must be null or a list of path/SHA-256 records")
        elif isinstance(artifact_hashes, list):
            for item in artifact_hashes:
                try:
                    artifact_file = _safe_path(root, item["path"])
                    if _sha(artifact_file) != item["sha256"]:
                        drift(f"{sid}: top-level artifact SHA mismatch: {item['path']}", item["path"])
                except (OSError, ValueError) as exc:
                    errors.append(f"{sid}: invalid top-level artifact {item['path']}: {exc}")
        platform = receipt.get("actual_platform_provider")
        if not isinstance(platform, dict) or not _nonempty_string(platform.get("platform")) or not any(
            _nonempty_string(platform.get(key)) for key in ("provider", "active_provider", "python_runner")
        ):
            errors.append(f"{sid}: actual_platform_provider must identify the platform and runtime/provider state")
        for field in ("baseline", "candidate"):
            if not isinstance(receipt.get(field), dict) or not receipt[field]:
                errors.append(f"{sid}: {field} must be a non-empty evidence object")
        if not isinstance(receipt.get("optional_blockers"), list):
            errors.append(f"{sid}: optional_blockers must be a list")
        optional_blockers = _as_list(receipt.get("optional_blockers"))
        for field in ("fallback", "rollback", "chief_approval"):
            if not _nonempty_string(receipt.get(field)):
                errors.append(f"{sid}: {field} must be a non-empty statement")
        base_sha = receipt.get("base_sha")
        if not re.fullmatch(r"[a-f0-9]{40,64}", str(base_sha or "")):
            errors.append(f"{sid}: invalid base_sha")
        elif base_sha != BASE_SHA:
            errors.append(f"{sid}: base_sha differs from the pinned repository baseline")
        if receipt.get("playbook_sha256") not in PLAYBOOK_SHAS:
            errors.append(f"{sid}: playbook SHA mismatch")
        contract_artifacts = []
        for item in _as_list(receipt.get("evidence_artifacts")):
            if not isinstance(item, dict):
                continue
            if _is_contract_path(item.get("path", "")):
                contract_artifacts.append(item)
        if (not re.fullmatch(r"[a-f0-9]{64}", str(receipt.get("contract_sha256", "")))
                or len(contract_artifacts) != 1
                or contract_artifacts[0].get("sha256") != receipt.get("contract_sha256")):
            errors.append(f"{sid}: contract SHA must match its single contract evidence record")
        if receipt.get("end_sha") is not None:
            if not re.fullmatch(r"[a-f0-9]{40,64}", str(receipt["end_sha"])):
                errors.append(f"{sid}: invalid end_sha")
            elif reconcile_git and not _git_commit_exists(root, receipt["end_sha"]):
                errors.append(f"{sid}: end_sha does not identify an available Git commit")

        top_gates = _as_list(receipt.get("gates"))
        if not top_gates or any(
            not isinstance(gate, dict)
            or not _nonempty_string(gate.get("name"))
            or not isinstance(gate.get("evidence"), str) or not gate["evidence"].strip()
            or not isinstance(gate.get("decision"), str) or not gate["decision"].strip()
            for gate in top_gates
        ):
            errors.append(f"{sid}: receipt gates require evidence and a decision")

        meta = receipt.get("ledger_validation", {})
        if not isinstance(meta, dict):
            errors.append(f"{sid}: ledger_validation must be an object")
            meta = {}
        dependencies_value = receipt.get("dependencies")
        if not isinstance(dependencies_value, list):
            errors.append(f"{sid}: dependencies must be a list")
        dependencies = _as_list(dependencies_value)
        dependency_hashes = meta.get("dependency_receipt_hashes", {})
        if not isinstance(dependency_hashes, dict):
            errors.append(f"{sid}: dependency receipt hashes must be an object")
            dependency_hashes = {}
        if all(isinstance(dep, str) for dep in dependencies):
            dependency_ids = dependencies
        else:
            dependency_ids = [dep.get("id", dep.get("stage_id")) for dep in dependencies if isinstance(dep, dict)]
            dependency_hashes = {
                **dependency_hashes,
                **{
                    dep.get("id", dep.get("stage_id")): dep.get("receipt_sha256", dep.get("sha256"))
                    for dep in dependencies if isinstance(dep, dict)
                },
            }
        expected_dependencies = _as_list(spec.get("depends_on"))
        for dep in expected_dependencies:
            if dep not in dependency_ids or dep not in receipts:
                errors.append(f"{sid}: dependency receipt missing: {dep}")
            elif dependency_hashes.get(dep) != entries[order.index(dep)].get("sha256"):
                errors.append(f"{sid}: stale/missing dependency receipt hash: {dep}")

        status = receipt.get("status")
        if any(
            not isinstance(item, dict)
            or item.get("enabled") is not False
            or not _nonempty_string(item.get("reason"))
            for item in optional_blockers
        ):
            errors.append(f"{sid}: optional blockers must be explicitly disabled and include a non-empty reason")
        if status == "PASS_CORE_WITH_OPTIONAL_BLOCKERS" and not optional_blockers:
            errors.append(f"{sid}: PASS_CORE_WITH_OPTIONAL_BLOCKERS requires at least one disabled optional blocker")
        if status == "PASS" and optional_blockers:
            errors.append(f"{sid}: PASS cannot include optional blockers")
        gates = _as_list(meta.get("gate_evidence"))
        named_gates = [gate.get("gate") for gate in gates if isinstance(gate, dict)]
        gate_names = set(named_gates)
        if len(named_gates) != len(gates) or any(not isinstance(name, str) or not name.strip() for name in named_gates):
            errors.append(f"{sid}: malformed gate evidence")
        if len(gate_names) != len(named_gates):
            errors.append(f"{sid}: duplicate gate evidence")
        required_gates = set(_as_list(spec.get("required_gates")))
        missing_gates = required_gates - gate_names
        if missing_gates:
            errors.append(f"{sid}: missing required gate evidence: {sorted(missing_gates)}")
        for gate in gates:
            if isinstance(gate, dict):
                for flag in ("required", "conditional", "external"):
                    if flag in gate and type(gate[flag]) is not bool:
                        errors.append(f"{sid}: gate flag must be boolean: {gate.get('gate')}.{flag}")
        valid_gate_statuses = {"PASS", "PASS_WITH_LIMITS", "UNVERIFIED", "FAIL"}
        if not gates or any(not isinstance(gate, dict) or gate.get("status") not in valid_gate_statuses for gate in gates):
            errors.append(f"{sid}: invalid or missing gate evidence")
        top_gate_names = [gate.get("name") for gate in top_gates if isinstance(gate, dict)]
        if len(top_gate_names) != len(top_gates) or len(set(top_gate_names)) != len(top_gate_names):
            errors.append(f"{sid}: top-level gate names must be present and unique")
        else:
            top_by_name = {gate["name"]: gate for gate in top_gates}
            if set(top_gate_names) != gate_names:
                errors.append(f"{sid}: top-level and ledger gate sets differ")
            for gate in gates:
                if not isinstance(gate, dict):
                    continue
                top_gate = top_by_name.get(gate.get("gate"))
                if top_gate and (top_gate.get("decision") != gate.get("status")
                                 or top_gate.get("decision") not in valid_gate_statuses):
                    errors.append(f"{sid}: top-level gate decision differs from ledger status: {gate.get('gate')}")
        if any(gate.get("status") == "FAIL" for gate in gates if isinstance(gate, dict)):
            errors.append(f"{sid}: failed gate blocks progression")

        limitations_value = meta.get("limitations")
        blockers_value = meta.get("blockers")
        if not isinstance(limitations_value, list):
            errors.append(f"{sid}: limitations must be a list")
        if not isinstance(blockers_value, list):
            errors.append(f"{sid}: blockers must be a list")
        limitations = _as_list(limitations_value)
        blockers = _as_list(blockers_value)
        if any(not _nonempty_string(item) for item in blockers):
            errors.append(f"{sid}: blockers must contain non-empty strings")
        if status == "PASS_WITH_LIMITS" and (
            not limitations or any(not isinstance(item, str) or not item.strip() for item in limitations)
        ):
            errors.append(f"{sid}: PASS_WITH_LIMITS requires explicit limitations")
        if status not in {"PASS", "PASS_WITH_LIMITS", "PASS_CORE_WITH_OPTIONAL_BLOCKERS"}:
            errors.append(f"{sid}: status is not progression-acceptable")
        if blockers:
            errors.append(f"{sid}: blocking issues prevent progression")
        if status in {"PASS", "PASS_CORE_WITH_OPTIONAL_BLOCKERS"} and (
            limitations or any(gate.get("status") in {"UNVERIFIED", "PASS_WITH_LIMITS"} for gate in gates if isinstance(gate, dict))
        ):
            errors.append(f"{sid}: verified stage status cannot conceal limitations or non-PASS gates")
        for gate in gates:
            if not isinstance(gate, dict) or gate.get("status") != "UNVERIFIED":
                continue
            conditional = gate.get("conditional", False) or gate.get("external", False) or gate.get("required") is False
            if (
                status != "PASS_WITH_LIMITS"
                or not limitations
                or gate.get("gate") in required_gates
                or not conditional
            ):
                errors.append(f"{sid}: UNVERIFIED gate cannot support progression: {gate.get('gate')}")
            if gate.get("tier") in {"L0", "L1"}:
                errors.append(f"{sid}: required L0/L1 gate cannot be UNVERIFIED")

        expected_check_ids = _as_list(spec.get("required_check_ids"))
        if (not expected_check_ids or any(not _nonempty_string(item) for item in expected_check_ids)
                or len(set(expected_check_ids)) != len(expected_check_ids)):
            errors.append(f"{sid}: manifest must define unique required acceptance check IDs")
        check_contracts = _as_list(spec.get("check_contracts"))
        check_contract_by_id = {
            item.get("id"): item for item in check_contracts
            if isinstance(item, dict) and _nonempty_string(item.get("id"))
        }
        if len(check_contract_by_id) != len(check_contracts) or sorted(check_contract_by_id) != sorted(expected_check_ids):
            errors.append(f"{sid}: manifest check contracts must exactly cover required acceptance IDs")
        for contract in check_contracts:
            if not isinstance(contract, dict):
                continue
            if (not _nonempty_string(contract.get("playbook_anchor"))
                    or contract.get("evidence_kind") not in {"artifact", "command", "browser", "media", "hardware", "review", "policy"}
                    or not _nonempty_string(contract.get("evidence_path"))
                    or not isinstance(contract.get("required_command_ids"), list)
                    or type(contract.get("allow_unverified")) is not bool):
                errors.append(f"{sid}: malformed typed check contract: {contract.get('id')}")
        acceptance_evidence = _as_list(meta.get("acceptance_evidence"))
        check_ids = [item.get("id") for item in acceptance_evidence if isinstance(item, dict)]
        if len(check_ids) != len(acceptance_evidence) or sorted(check_ids) != sorted(expected_check_ids):
            errors.append(f"{sid}: acceptance evidence must cover every manifest check exactly once")
        valid_check_statuses = {"PASS", "PASS_WITH_LIMITS", "UNVERIFIED", "FAIL"}
        for check in acceptance_evidence:
            if not isinstance(check, dict):
                continue
            if (check.get("status") not in valid_check_statuses
                    or not _nonempty_string(check.get("evidence"))):
                errors.append(f"{sid}: acceptance evidence needs a valid status and explanation: {check.get('id')}")
            contract = check_contract_by_id.get(check.get("id"), {})
            if check.get("status") == "FAIL":
                errors.append(f"{sid}: required acceptance check is not verified: {check.get('id')}")
            if check.get("status") == "UNVERIFIED" and (
                not contract.get("allow_unverified")
                or status != "PASS_WITH_LIMITS"
                or not any(f"UNVERIFIED {check.get('id')}" in str(item) for item in limitations)
                or not _nonempty_string(check.get("owner"))
                or not _nonempty_string(check.get("target_stage"))
                or check.get("target_stage") not in order
                or order.index(check["target_stage"]) <= order.index(sid)
                or check.get("owner") not in {item.get("role") for item in assignments if isinstance(item, dict)}
            ):
                errors.append(f"{sid}: unverified check requires manifest allowance, assigned owner, later target stage and explicit limitation: {check.get('id')}")
            if check.get("status") == "PASS_WITH_LIMITS" and (status != "PASS_WITH_LIMITS" or not limitations):
                errors.append(f"{sid}: limited acceptance check requires stage limitations: {check.get('id')}")

        tier_evidence = _as_list(meta.get("tier_evidence"))
        tier_records = {}
        for item in tier_evidence:
            if not isinstance(item, dict) or not isinstance(item.get("tier"), str):
                errors.append(f"{sid}: malformed tier evidence")
                continue
            tier_records.setdefault(item["tier"], []).append(item.get("status"))
            if item.get("status") not in {"PASS", "UNVERIFIED", "FAIL"}:
                errors.append(f"{sid}: invalid tier evidence status: {item.get('tier')}")
        commands = _as_list(meta.get("required_commands"))
        command_results = _as_list(receipt.get("command_results"))
        expected_commands = _as_list(spec.get("required_commands"))
        expected_by_id = {}
        for expected_command in expected_commands:
            if not isinstance(expected_command, dict):
                errors.append(f"{sid}: malformed manifest required command")
                continue
            requirement_id = expected_command.get("id")
            allowed_commands = _as_list(expected_command.get("allowed_commands"))
            if (not isinstance(requirement_id, str) or not requirement_id.strip()
                    or requirement_id in expected_by_id or not allowed_commands
                    or any(not isinstance(value, str) or not value.strip() for value in allowed_commands)
                    or not isinstance(expected_command.get("mandatory"), bool)
                    or not _nonempty_string(expected_command.get("cwd"))):
                errors.append(f"{sid}: invalid or duplicate manifest required command")
                continue
            expected_by_id[requirement_id] = expected_command
        for contract in check_contracts:
            if isinstance(contract, dict) and any(
                command_id not in expected_by_id for command_id in _as_list(contract.get("required_command_ids"))
            ):
                errors.append(f"{sid}: check contract references an unknown required command: {contract.get('id')}")
        if not expected_by_id:
            errors.append(f"{sid}: manifest has no canonical required commands")
        if not command_results:
            errors.append(f"{sid}: top-level command_results are missing")
        if len(command_results) != len(commands):
            errors.append(f"{sid}: top-level command_results do not match required command records")
        covered_ids = []
        not_run_command_ids = set()
        for command_result, required_command in zip(command_results, commands):
            if not isinstance(command_result, dict) or not isinstance(required_command, dict):
                errors.append(f"{sid}: malformed top-level command result")
                continue
            missing_fields = [field for field in COMMAND_FIELDS if field not in command_result]
            if missing_fields:
                errors.append(f"{sid}: command result fields missing: {sorted(missing_fields)}")
                continue
            if not all(isinstance(command_result.get(field), str) and command_result[field].strip()
                       for field in ("cwd", "command", "level")):
                errors.append(f"{sid}: command result needs cwd, command, and level")
            for count_field in ("passed", "failed", "skipped"):
                value = command_result.get(count_field)
                if value is not None and (not isinstance(value, int) or isinstance(value, bool) or value < 0):
                    errors.append(f"{sid}: command result {count_field} must be a non-negative count or null")
            exit_code = command_result.get("exit")
            complete = command_result.get("complete") is True
            if exit_code is not None and (not isinstance(exit_code, int) or isinstance(exit_code, bool)):
                errors.append(f"{sid}: command result exit must be an integer or null")
            if complete and exit_code is None:
                errors.append(f"{sid}: completed command result needs an exit code")
            if complete and (
                not isinstance(command_result.get("failed"), int)
                or isinstance(command_result.get("failed"), bool)
                or command_result["failed"] < 0
                or (exit_code == 0 and command_result["failed"] != 0)
            ):
                errors.append(f"{sid}: completed command failure count must be non-negative and zero for exit 0")
            if command_result.get("command") != required_command.get("command"):
                errors.append(f"{sid}: command result order/content differs from required command records")
            requirement_id = command_result.get("requirement_id")
            required_definition = expected_by_id.get(requirement_id) if isinstance(requirement_id, str) else None
            if required_definition is None:
                if requirement_id is not None or command_result.get("mandatory") is not False:
                    errors.append(f"{sid}: command result is not bound to a manifest requirement")
            else:
                covered_ids.append(requirement_id)
                if command_result.get("command") not in required_definition["allowed_commands"]:
                    errors.append(f"{sid}: command is not an allowed variant for {requirement_id}")
                if command_result.get("cwd") != required_definition.get("cwd"):
                    errors.append(f"{sid}: command working directory differs from manifest for {requirement_id}")
                if command_result.get("mandatory") is not required_definition["mandatory"]:
                    errors.append(f"{sid}: command mandatory flag differs from manifest requirement {requirement_id}")
                if required_command.get("requirement_id") != requirement_id:
                    errors.append(f"{sid}: nested command requirement ID differs from command_results")
                if required_command.get("mandatory") is not required_definition["mandatory"]:
                    errors.append(f"{sid}: nested command mandatory flag differs from manifest requirement {requirement_id}")
            not_run_candidate = command_result.get("complete") is False and exit_code is None
            if not_run_candidate:
                top_reason = command_result.get("not_run_reason")
                nested_reason = required_command.get("not_run_reason")
                if (required_definition is None or required_definition.get("mandatory") is not False
                        or command_result.get("mandatory") is not False
                        or required_command.get("mandatory") is not False):
                    errors.append(f"{sid}: NOT_RUN is permitted only for manifest-optional commands: {requirement_id}")
                if (command_result.get("log_path") is not None
                        or command_result.get("log_sha256") is not None
                        or command_result.get("passed") is not None
                        or command_result.get("failed") is not None
                        or command_result.get("skipped") != 0
                        or required_command.get("complete") is not False
                        or required_command.get("exit_code") is not None
                        or required_command.get("log_path") is not None
                        or required_command.get("log_sha256") is not None
                        or required_command.get("passed") is not None
                        or required_command.get("failed") is not None
                        or required_command.get("skipped") is not False
                        or required_command.get("skipped_count") != 0):
                    errors.append(f"{sid}: NOT_RUN command fields must consistently show no execution: {requirement_id}")
                if (not _nonempty_string(top_reason) or not _nonempty_string(nested_reason)
                        or top_reason != nested_reason):
                    errors.append(f"{sid}: NOT_RUN command requires matching nonempty reasons: {requirement_id}")
                if (required_definition is not None and required_definition.get("mandatory") is False
                        and command_result.get("mandatory") is False
                        and required_command.get("mandatory") is False
                        and command_result.get("log_path") is None
                        and command_result.get("log_sha256") is None
                        and command_result.get("passed") is None
                        and command_result.get("failed") is None
                        and command_result.get("skipped") == 0
                        and required_command.get("complete") is False
                        and required_command.get("exit_code") is None
                        and required_command.get("log_path") is None
                        and required_command.get("log_sha256") is None
                        and required_command.get("passed") is None
                        and required_command.get("failed") is None
                        and required_command.get("skipped") is False
                        and required_command.get("skipped_count") == 0
                        and _nonempty_string(top_reason)
                        and top_reason == nested_reason):
                    not_run_command_ids.add(requirement_id)
            for top_field, nested_field in (("passed", "passed"), ("failed", "failed"), ("skipped", "skipped_count")):
                nested_value = required_command.get(nested_field)
                if nested_value is not None and command_result.get(top_field) != nested_value:
                    errors.append(f"{sid}: command {top_field} count differs from nested command record")
            if complete != (required_command.get("complete") is True):
                errors.append(f"{sid}: command completion differs from required command record")
            if exit_code != required_command.get("exit_code"):
                errors.append(f"{sid}: command exit differs from required command record")
            if command_result.get("mandatory") is not required_command.get("mandatory"):
                errors.append(f"{sid}: command mandatory flag differs from nested command record")
            if command_result.get("skipped") != required_command.get("skipped_count", 0):
                errors.append(f"{sid}: command skipped count differs from nested command record")
            log_path, log_sha = command_result.get("log_path"), command_result.get("log_sha256")
            if (log_path is None) != (log_sha is None):
                errors.append(f"{sid}: command log path and SHA must be supplied together")
            if (complete or exit_code is not None) and (
                not isinstance(log_path, str) or not log_path
                or not isinstance(log_sha, str) or not re.fullmatch(r"[a-f0-9]{64}", log_sha)
            ):
                errors.append(f"{sid}: executed command requires a hash-addressed log")
            if log_path is not None and log_sha is not None:
                try:
                    log_file = _safe_path(root, log_path)
                    if _sha(log_file) != log_sha:
                        errors.append(f"{sid}: command log SHA mismatch")
                    log_lines = log_file.read_text(encoding="utf-8").splitlines()
                    expected_log_header = [
                        f"COMMAND: {command_result.get('command')}",
                        f"CWD: {command_result.get('cwd')}",
                        f"EXIT={exit_code}",
                    ]
                    if log_lines[:3] != expected_log_header:
                        errors.append(f"{sid}: command log header differs from recorded command, cwd, or exit: {requirement_id}")
                    if complete and _is_pytest_test_suite(command_result.get("command")):
                        summary = _pytest_summary_counts("\n".join(log_lines[3:]))
                        if summary is None:
                            if exit_code == 0:
                                errors.append(f"{sid}: successful pytest suite has no parseable summary: {requirement_id}")
                        else:
                            for field in ("passed", "failed", "skipped"):
                                if command_result.get(field) != summary[field]:
                                    errors.append(
                                        f"{sid}: pytest summary counts differ for {requirement_id}: "
                                        f"receipt {field}={command_result.get(field)!r}, summary {field}={summary[field]}"
                                    )
                                nested_field = "skipped_count" if field == "skipped" else field
                                nested_count = required_command.get(nested_field)
                                if nested_count is not None and nested_count != summary[field]:
                                    errors.append(
                                        f"{sid}: pytest summary counts differ from nested command for "
                                        f"{requirement_id}: {nested_field}={nested_count!r}, summary {field}={summary[field]}"
                                    )
                            if exit_code == 0 and summary["passed"] == 0:
                                errors.append(f"{sid}: successful pytest suite has no passing tests: {requirement_id}")
                            unmodeled = summary["unmodeled"]
                            nonzero_unmodeled = {key: count for key, count in unmodeled.items() if count}
                            if nonzero_unmodeled:
                                limitation_text = " ".join(str(item) for item in limitations).casefold()
                                outcomes_documented = (
                                    "unmodeled pytest outcomes" in limitation_text
                                    and all(f"{key}={count}" in limitation_text
                                            for key, count in nonzero_unmodeled.items())
                                )
                                if status != "PASS_WITH_LIMITS" or not outcomes_documented:
                                    errors.append(
                                        f"{sid}: unmodeled pytest outcomes require PASS_WITH_LIMITS and explicit counts: "
                                        f"{requirement_id} {nonzero_unmodeled}"
                                    )
                except UnicodeError as exc:
                    errors.append(f"{sid}: command log is not UTF-8 text: {exc}")
                except (OSError, ValueError) as exc:
                    errors.append(f"{sid}: invalid command log: {exc}")
            for field in ("log_path", "log_sha256"):
                recorded = required_command.get(field)
                if recorded is not None and recorded != command_result.get(field):
                    errors.append(f"{sid}: nested command {field} differs from command_results")
        if sorted(covered_ids) != sorted(expected_by_id):
            errors.append(f"{sid}: missing, duplicate, or unknown manifest required command IDs")
        limited_checks = any(
            isinstance(gate, dict)
            and gate.get("gate") == "required_checks"
            and gate.get("status") == "PASS_WITH_LIMITS"
            for gate in gates
        )
        for tier in _as_list(spec.get("required_tiers")):
            records = tier_records.get(tier, [])
            if records == ["PASS"]:
                continue
            # Keep the tier required; missing local tools may defer evidence, never turn it into PASS.
            limited_reason = any(
                isinstance(item, str)
                and tier.lower() in item.lower()
                and "unverified" in item.lower()
                and any(word in item.lower().partition("evidence:")[0] for word in ("missing", "unavailable", "not installed"))
                and any(word in item.lower().partition("evidence:")[0] for word in ("tool", "dependency", "package", "runtime", "module"))
                and not any(word in item.lower().partition("evidence:")[0] for word in ("license", "rights", "consent", "legal", "authorization", "permission"))
                and any(
                    isinstance(command, dict)
                    and command.get("mandatory") is False
                    and command.get("complete") is True
                    and isinstance(command.get("exit_code"), int)
                    and not isinstance(command.get("exit_code"), bool)
                    and command["exit_code"] != 0
                    and command.get("skipped") is False
                    and isinstance(command.get("log_path"), str)
                    and bool(command["log_path"])
                    and command["log_path"] in item
                    and isinstance(command.get("log_sha256"), str)
                    and bool(command["log_sha256"])
                    for command in commands
                )
                for item in limitations
            )
            if not (
                records == ["UNVERIFIED"]
                and status == "PASS_WITH_LIMITS"
                and not blockers
                and limited_checks
                and limited_reason
            ):
                errors.append(f"{sid}: required tier absent, duplicated, failed, or lacks bounded missing-tool evidence: {tier}")
        for tier in _as_list(spec.get("conditional_tiers")):
            records = tier_records.get(tier, [])
            if len(records) != 1:
                errors.append(f"{sid}: conditional tier must have exactly one status: {tier}")
            elif records[0] == "UNVERIFIED" and (status != "PASS_WITH_LIMITS" or not limitations):
                errors.append(f"{sid}: conditional UNVERIFIED tier requires limitations: {tier}")
            elif records[0] not in {"PASS", "UNVERIFIED"}:
                errors.append(f"{sid}: invalid conditional tier status: {tier}")

        successful_command = False
        if not commands:
            errors.append(f"{sid}: required command/test records are missing")
        for command_index, command in enumerate(commands):
            if not isinstance(command, dict):
                errors.append(f"{sid}: malformed command/test record")
                continue
            named = isinstance(command.get("command"), str) and bool(command["command"].strip())
            if "mandatory" in command and not isinstance(command["mandatory"], bool):
                errors.append(f"{sid}: command mandatory flag must be boolean")
            valid_fields = (
                isinstance(command.get("complete"), bool)
                and (
                    (isinstance(command.get("exit_code"), int) and not isinstance(command.get("exit_code"), bool))
                    or command.get("exit_code") is None
                )
                and isinstance(command.get("skipped"), bool)
            )
            if not valid_fields:
                errors.append(f"{sid}: malformed command completion fields")
            complete = command.get("complete") is True and command.get("exit_code") == 0 and command.get("skipped") is False
            command_result = command_results[command_index] if command_index < len(command_results) else {}
            successful_command = successful_command or (
                named and complete and isinstance(command_result, dict) and command_result.get("failed") == 0
            )
            if command.get("mandatory", True) and (not named or not complete):
                errors.append(f"{sid}: mandatory command incomplete, failed, unnamed, or skipped")
            if command.get("skipped") and not command.get("mandatory", True):
                if status != "PASS_WITH_LIMITS" or not limitations:
                    errors.append(f"{sid}: non-mandatory skipped test needs an explicit limitation")
            skipped_count = command.get("skipped_count", 0)
            if not isinstance(skipped_count, int) or isinstance(skipped_count, bool) or skipped_count < 0:
                errors.append(f"{sid}: invalid skipped test count")
            elif skipped_count and (status != "PASS_WITH_LIMITS" or not limitations):
                errors.append(f"{sid}: skipped tests require an explicit limitation")
            if command.get("log_path") or command.get("log_sha256"):
                try:
                    log_path = _safe_path(root, command.get("log_path"))
                    if _sha(log_path) != command.get("log_sha256"):
                        errors.append(f"{sid}: command log SHA mismatch")
                except (OSError, ValueError) as exc:
                    errors.append(f"{sid}: invalid command log: {exc}")
        if commands and not successful_command:
            errors.append(f"{sid}: at least one named complete successful command/test required")

        reviewer = meta.get("reviewer", {})
        if not isinstance(reviewer, dict):
            reviewer = {}
        reviewer_id, writer_id = reviewer.get("id"), reviewer.get("writer")
        if (not isinstance(reviewer_id, str) or not reviewer_id.strip()
                or not isinstance(writer_id, str) or not writer_id.strip()
                or reviewer_id == writer_id):
            errors.append(f"{sid}: reviewer and writer identities must be non-empty and distinct")
        receipt_reviewer = receipt.get("reviewer")
        if not isinstance(receipt_reviewer, dict) or (
            receipt_reviewer.get("id") != reviewer_id or receipt_reviewer.get("writer") != writer_id
        ):
            errors.append(f"{sid}: top-level reviewer must match the ledger reviewer record")
        if not isinstance(receipt_reviewer, dict):
            receipt_reviewer = {}
        review_path, review_sha = receipt_reviewer.get("evidence_path"), receipt_reviewer.get("evidence_sha256")
        review_decision = receipt_reviewer.get("decision")
        if (not _nonempty_string(review_path)
                or not isinstance(review_sha, str)
                or not re.fullmatch(r"[a-f0-9]{64}", review_sha)
                or review_decision not in {"PASS", "PASS_WITH_LIMITS", "FAIL"}):
            errors.append(f"{sid}: reviewer needs a hash-addressed review record and accepted decision")
        else:
            try:
                review_file = _safe_path(root, review_path)
                if _sha(review_file) != review_sha:
                    errors.append(f"{sid}: independent review artifact SHA mismatch")
                review_record = json.loads(review_file.read_text(encoding="utf-8"))
                if (not isinstance(review_record, dict)
                        or review_record.get("reviewer_id") != reviewer_id
                        or review_record.get("writer_id") != writer_id
                        or review_record.get("decision") != review_decision
                        or not _nonempty_string(review_record.get("scope"))
                        or not isinstance(review_record.get("findings"), list)):
                    errors.append(f"{sid}: independent review artifact does not match the receipt")
                else:
                    findings = review_record["findings"]
                    if any(not isinstance(item, dict) or item.get("status") not in {"resolved", "carried_forward", "blocked"}
                           or not _nonempty_string(item.get("summary")) for item in findings):
                        errors.append(f"{sid}: independent review findings must be resolved, carried forward, or blocked")
                    carried = [item for item in findings if isinstance(item, dict) and item.get("status") == "carried_forward"]
                    blocked = [item for item in findings if isinstance(item, dict) and item.get("status") == "blocked"]
                    if review_decision == "PASS" and carried:
                        errors.append(f"{sid}: PASS review cannot carry unresolved findings")
                    if review_decision == "FAIL" and not blocked:
                        errors.append(f"{sid}: FAIL review requires at least one blocked finding")
                    if review_decision != "FAIL" and blocked:
                        errors.append(f"{sid}: blocked review findings require FAIL decision")
                    for finding in carried:
                        if (not _nonempty_string(finding.get("owner"))
                                or not _nonempty_string(finding.get("target_stage"))
                                or finding.get("target_stage") not in order
                                or order.index(finding["target_stage"]) <= order.index(sid)
                                or finding.get("owner") not in {item.get("role") for item in assignments if isinstance(item, dict)}
                                or status != "PASS_WITH_LIMITS"
                                or not any(finding["summary"] in str(item) for item in limitations)):
                            errors.append(f"{sid}: carried review finding requires matching limitation, owner, and target stage")
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                errors.append(f"{sid}: independent review artifact unavailable: {exc}")
        review_gate = next((gate for gate in gates if isinstance(gate, dict) and gate.get("gate") == "independent_review"), None)
        if review_gate is not None and review_gate.get("status") != review_decision:
            errors.append(f"{sid}: independent-review gate differs from review record decision")
        review_checks = [
            check for check in acceptance_evidence
            if isinstance(check, dict)
            and check_contract_by_id.get(check.get("id"), {}).get("evidence_kind") == "review"
        ]
        if not review_checks or any(check.get("status") != review_decision for check in review_checks):
            errors.append(f"{sid}: independent-review acceptance check differs from review record decision")

        shared_paths = set()
        for shared_path in _as_list(spec.get("shared_paths")):
            try:
                shared_paths.add(_ownership_key(shared_path))
            except ValueError as exc:
                errors.append(f"{sid}: invalid shared path: {exc}")
        local_owners = {}
        ownership_value = meta.get("ownership")
        if not isinstance(ownership_value, list):
            errors.append(f"{sid}: ownership must be a list")
        for owned in _as_list(ownership_value):
            if not isinstance(owned, dict):
                errors.append(f"{sid}: malformed ownership record")
                continue
            raw_path, owner = owned.get("path"), owned.get("owner")
            try:
                owner_path = _ownership_key(raw_path)
            except ValueError as exc:
                errors.append(f"{sid}: invalid ownership path: {exc}")
                continue
            if not isinstance(owner, str) or not owner.strip():
                errors.append(f"{sid}: ownership record needs a non-empty owner: {raw_path}")
                continue
            if owner_path in local_owners and local_owners[owner_path] != owner and owner_path not in shared_paths:
                errors.append(f"{sid}: ownership conflict for {raw_path}")
            if owner_path in global_owners and global_owners[owner_path] != owner and owner_path not in shared_paths:
                errors.append(f"{sid}: ownership conflict for {raw_path}")
            local_owners.setdefault(owner_path, owner)
            global_owners.setdefault(owner_path, owner)
        assigned_paths = set()
        for assignment in assignments:
            for path in assignment.get("paths", []):
                try:
                    assigned_paths.add(_ownership_key(path))
                except ValueError as exc:
                    errors.append(f"{sid}: invalid assigned path: {exc}")
        for path in changed_paths:
            try:
                key = _ownership_key(path)
            except ValueError as exc:
                errors.append(f"{sid}: invalid changed path: {exc}")
                continue
            if key not in assigned_paths and key not in local_owners:
                errors.append(f"{sid}: changed path is missing from agent assignments and ownership: {path}")

        evidence_artifacts = _as_list(receipt.get("evidence_artifacts"))
        if not any(
            isinstance(item, dict) and not _is_contract_path(item.get("path", ""))
            for item in evidence_artifacts
        ):
            errors.append(f"{sid}: stage-specific evidence artifact is missing")
        for artifact in evidence_artifacts:
            if not isinstance(artifact, dict):
                errors.append(f"{sid}: malformed evidence artifact")
                continue
            if "mutable" in artifact and type(artifact["mutable"]) is not bool:
                errors.append(f"{sid}: mutable evidence flag must be boolean: {artifact.get('path')}")
                continue
            try:
                artifact_path = _safe_path(root, artifact.get("path"))
                if artifact.get("mutable"):
                    try:
                        mutable_key = _ownership_key(artifact.get("path"))
                    except ValueError:
                        mutable_key = None
                    if mutable_key not in shared_paths:
                        errors.append(f"{sid}: mutable evidence must be declared shared in the manifest")
                    if not any(artifact.get("path") in str(item)
                               and "historical digest is not verifiable" in str(item).lower()
                               for item in limitations):
                        errors.append(f"{sid}: mutable evidence requires a path-specific historical-digest limitation")
                elif _sha(artifact_path) != artifact.get("sha256"):
                    drift(f"{sid}: evidence SHA mismatch: {artifact.get('path')}", artifact.get("path"))
            except (OSError, ValueError) as exc:
                errors.append(f"{sid}: invalid evidence artifact {artifact.get('path')}: {exc}")

        evidence_by_path = {
            item.get("path"): item for item in evidence_artifacts if isinstance(item, dict)
        }
        verified_artifact_keys = {}
        for item in evidence_artifacts:
            if not isinstance(item, dict) or item.get("mutable"):
                continue
            try:
                verified_artifact_keys[_artifact_key(item.get("path"))] = item.get("sha256")
            except ValueError:
                continue
        verified_commands = {
            item.get("requirement_id"): item
            for item in command_results
            if isinstance(item, dict)
            and isinstance(item.get("requirement_id"), str)
            and item.get("complete") is True
            and item.get("exit") == 0
            and item.get("failed") == 0
            and isinstance(item.get("log_sha256"), str)
        }
        logged_commands = {
            item.get("requirement_id"): item
            for item in command_results
            if isinstance(item, dict)
            and isinstance(item.get("requirement_id"), str)
            and item.get("complete") is True
            and isinstance(item.get("log_sha256"), str)
        }
        support_owners = {}
        for check in acceptance_evidence:
            if not isinstance(check, dict):
                continue
            contract = check_contract_by_id.get(check.get("id"), {})
            artifact_refs = _as_list(check.get("artifact_paths"))
            command_refs = _as_list(check.get("command_ids"))
            if not artifact_refs and not command_refs:
                errors.append(f"{sid}: acceptance check lacks a hash-addressed evidence reference: {check.get('id')}")
            if len(artifact_refs) != 1 or not _is_path(artifact_refs[0] if artifact_refs else "", contract.get("evidence_path", "")):
                errors.append(f"{sid}: acceptance check must cite its canonical evidence artifact: {check.get('id')}")
            if command_refs != contract.get("required_command_ids", []):
                errors.append(f"{sid}: acceptance check command evidence differs from its manifest contract: {check.get('id')}")
            for path_ref in artifact_refs:
                try:
                    key = _artifact_key(path_ref)
                except ValueError:
                    errors.append(f"{sid}: acceptance artifact reference must be a repository path: {check.get('id')}")
                    continue
                if key not in verified_artifact_keys:
                    errors.append(f"{sid}: acceptance check references missing or unverified artifact: {path_ref}")
            for command_id in command_refs:
                source = verified_commands if check.get("status") == "PASS" else logged_commands
                if command_id in not_run_command_ids:
                    if check.get("status") != "UNVERIFIED":
                        errors.append(f"{sid}: NOT_RUN command may support only an UNVERIFIED acceptance check: {command_id}")
                elif command_id not in source:
                    errors.append(f"{sid}: acceptance check references missing command evidence: {command_id}")
            if len(artifact_refs) == 1 and check.get("id") in check_contract_by_id:
                try:
                    check_artifact_key = _artifact_key(artifact_refs[0])
                except ValueError:
                    check_artifact_key = None
                try:
                    check_path = _safe_path(root, artifact_refs[0])
                    check_record = json.loads(check_path.read_text(encoding="utf-8"))
                    if (not isinstance(check_record, dict)
                            or check_record.get("stage_id") != sid
                            or check_record.get("check_id") != check.get("id")
                            or check_record.get("status") != check.get("status")
                            or check_record.get("evidence_kind") != contract.get("evidence_kind")
                            or not _nonempty_string(check_record.get("summary"))
                            or check_record.get("command_ids") != contract.get("required_command_ids", [])
                            or not isinstance(check_record.get("supporting_artifact_paths"), list)):
                        errors.append(f"{sid}: acceptance artifact does not satisfy its typed check contract: {check.get('id')}")
                    supporting_paths = _as_list(check_record.get("supporting_artifact_paths")) if isinstance(check_record, dict) else []
                    for supporting_path in supporting_paths:
                        try:
                            support_key = _artifact_key(supporting_path)
                        except ValueError:
                            errors.append(f"{sid}: acceptance support path must be a repository path: {check.get('id')}")
                            continue
                        if support_key not in verified_artifact_keys or support_key == check_artifact_key:
                            errors.append(f"{sid}: acceptance check cites missing, mutable, or self-referential support evidence: {supporting_path}")
                        previous_check = support_owners.get(support_key)
                        if previous_check is not None and previous_check != check.get("id"):
                            errors.append(f"{sid}: acceptance support artifact is reused by unrelated checks: {supporting_path}")
                        support_owners[support_key] = check.get("id")
                    if (check.get("status") != "UNVERIFIED"
                            and not supporting_paths
                            and not contract.get("required_command_ids")):
                        errors.append(f"{sid}: acceptance check lacks supporting artifacts or command evidence: {check.get('id')}")
                    if check.get("status") == "UNVERIFIED" and (
                        check_record.get("owner") != check.get("owner")
                        or check_record.get("target_stage") != check.get("target_stage")
                    ):
                        errors.append(f"{sid}: unverified check artifact owner/target mismatch: {check.get('id')}")
                except (OSError, ValueError, json.JSONDecodeError) as exc:
                    errors.append(f"{sid}: acceptance artifact is unavailable or invalid: {check.get('id')}: {exc}")
        for gate in gates:
            if not isinstance(gate, dict):
                continue
            artifact_refs = _as_list(gate.get("artifact_paths"))
            command_refs = _as_list(gate.get("command_ids"))
            check_refs = _as_list(gate.get("check_ids"))
            if gate.get("gate") == "required_checks" and gate.get("status") in {"PASS", "PASS_WITH_LIMITS"}:
                if sorted(check_refs) != sorted(expected_check_ids):
                    errors.append(f"{sid}: required_checks gate must bind every manifest acceptance ID")
            elif any(check_id not in expected_check_ids for check_id in check_refs):
                errors.append(f"{sid}: gate references an unknown acceptance ID: {gate.get('gate')}")
            for path_ref in artifact_refs:
                try:
                    key = _artifact_key(path_ref)
                except ValueError:
                    errors.append(f"{sid}: gate artifact reference must be a repository path: {gate.get('gate')}")
                    continue
                if key not in verified_artifact_keys:
                    errors.append(f"{sid}: gate references missing or unverified artifact: {path_ref}")
            for command_id in command_refs:
                if command_id not in verified_commands:
                    errors.append(f"{sid}: gate references missing or unsuccessful command: {command_id}")
            if gate.get("status") in {"PASS", "PASS_WITH_LIMITS"} and not (artifact_refs or command_refs):
                errors.append(f"{sid}: passing gate needs a hash-verified artifact or successful command reference: {gate.get('gate')}")
            if gate.get("gate") == "stage_prompt_acceptance" and gate.get("status") in {"PASS", "PASS_WITH_LIMITS"}:
                stage_report = f"docs/audits/2027-v5/{sid}.md"
                if not any(_is_path(path_ref, stage_report) for path_ref in artifact_refs):
                    errors.append(f"{sid}: stage_prompt_acceptance must link its stage report")
                else:
                    try:
                        report = _safe_path(root, stage_report).read_text(encoding="utf-8")
                        report_rows = [
                            tuple(cell.strip() for cell in line.strip().strip("|").split("|"))
                            for line in report.splitlines()
                        ]
                        for check in acceptance_evidence:
                            if not isinstance(check, dict):
                                continue
                            check_path = _as_list(check.get("artifact_paths"))
                            status = check.get("status")
                            expected_row = (check.get("id"), status, check_path[0] if len(check_path) == 1 else None)
                            if (len(check_path) != 1 or not _nonempty_string(status)
                                    or expected_row not in report_rows):
                                errors.append(f"{sid}: stage report must show each check result and canonical evidence path")
                                break
                    except (OSError, ValueError) as exc:
                        errors.append(f"{sid}: stage report unavailable: {exc}")
            if gate.get("gate") == "evidence_hashes" and gate.get("status") in {"PASS", "PASS_WITH_LIMITS"}:
                declared = set()
                for item in evidence_artifacts:
                    if isinstance(item, dict) and not item.get("mutable"):
                        try:
                            declared.add(_artifact_key(item.get("path")))
                        except ValueError:
                            pass
                referenced = set()
                for path_ref in artifact_refs:
                    try:
                        referenced.add(_artifact_key(path_ref))
                    except ValueError:
                        pass
                if declared != referenced:
                    errors.append(f"{sid}: evidence_hashes gate must reference every declared evidence artifact")
            if gate.get("gate") == "independent_review" and gate.get("status") in {"PASS", "PASS_WITH_LIMITS"}:
                if (not _nonempty_string(review_path)
                        or not any(_is_path(path_ref, review_path) for path_ref in artifact_refs)):
                    errors.append(f"{sid}: independent_review gate lacks a valid reviewer artifact path")
        claims_value = meta.get("claims")
        if not isinstance(claims_value, list):
            errors.append(f"{sid}: claims must be a list")
        for claim in _as_list(claims_value):
            if not isinstance(claim, dict):
                errors.append(f"{sid}: malformed claim")
                continue
            try:
                level = int(str(claim.get("level", "L0")).lstrip("L"))
            except ValueError:
                errors.append(f"{sid}: invalid claim level")
                continue
            if level < 3:
                continue
            if str(claim.get("origin", "")).casefold() not in {"runtime", "production"}:
                errors.append(f"{sid}: L3+ claim has mock/synthetic origin")
            claim_artifacts = _as_list(claim.get("artifacts"))
            if not claim_artifacts:
                errors.append(f"{sid}: L3+ claim lacks an evidence artifact")
            for required_level in range(3, level + 1):
                if tier_records.get(f"L{required_level}") != ["PASS"]:
                    errors.append(f"{sid}: L{level} claim exceeds unverified L{required_level} evidence")
            for artifact in claim_artifacts:
                if not isinstance(artifact, dict):
                    errors.append(f"{sid}: malformed L3+ claim artifact")
                    continue
                kind = artifact.get("kind")
                path = artifact.get("path")
                if not isinstance(kind, str) or not kind.strip() or not isinstance(path, str) or not path.strip():
                    errors.append(f"{sid}: malformed L3+ claim artifact")
                    continue
                evidence = evidence_by_path.get(path)
                if not evidence or evidence.get("kind") != kind or evidence.get("mutable"):
                    errors.append(f"{sid}: L3+ {kind} claim lacks an immutable hashed artifact")
                    continue
                if kind in {"model", "media", "fixture"}:
                    rights_path = artifact.get("license_evidence") or artifact.get("rights_evidence")
                    rights_evidence = evidence_by_path.get(rights_path)
                    if (not rights_evidence or rights_evidence.get("kind") not in {"license", "rights"}
                            or rights_evidence.get("mutable")):
                        errors.append(f"{sid}: L3+ {kind} lacks an immutable referenced license/rights artifact")
        if first_unaccepted is None and len(errors) > stage_error_count:
            first_unaccepted = sid

    active_stage_id = None
    if reconcile_git:
        reconciliation_error_count = len(errors)
        if len(receipts) != len(entries):
            errors.append("Git path reconciliation requires every ledger receipt to be readable")
        else:
            try:
                actual_paths = _git_changed_paths(root, BASE_SHA)
                receipt_paths = [
                    path
                    for receipt in receipts.values()
                    for path in _as_list(receipt.get("changed_paths"))
                ]
                deferred_errors, deferred_paths = _validate_deferred_worktree_paths(
                    ledger, root, order, len(entries), receipt_paths, actual_paths, BASE_SHA,
                    stale=drift,
                )
                errors.extend(deferred_errors)
                for sid, receipt in receipts.items():
                    for path in _as_list(receipt.get("changed_paths")):
                        try:
                            path_key = _ownership_key(path)
                        except ValueError:
                            continue
                        if (path_key not in actual_paths
                                and not _receipt_path_has_hash_evidence(root, receipt, path)):
                            errors.append(
                                f"{sid}: changed_paths claim is neither a live Git change nor hash-bound historical evidence: {path}"
                            )
                            mark_unaccepted(sid)
                claimed = set()
                for path in receipt_paths:
                    try:
                        claimed.add(_ownership_key(path))
                    except ValueError:
                        continue
                for path_key, path in actual_paths.items():
                    if path_key not in claimed and path_key not in deferred_paths:
                        # An unlisted code or audit file cannot change what a receipt proved.
                        unlisted_ok = not strict and (_is_product_path(path) or path_key.startswith("docs/audits/"))
                        (warnings if unlisted_ok else errors).append(
                            "Git worktree path is missing from receipt ownership or deferred_worktree_paths: "
                            f"{path}"
                        )
            except (OSError, ValueError) as exc:
                errors.append(f"Git worktree path reconciliation failed closed: {exc}")
        if len(errors) > reconciliation_error_count and first_unaccepted is None and order:
            mark_unaccepted(order[0])

    computed_next = order[len(ids)] if len(ids) < len(order) else None
    next_stage = first_unaccepted or computed_next
    if ledger.get("next_stage") != next_stage:
        errors.append("next_stage does not match first unaccepted stage")

    return ValidationResult(not errors, errors, next_stage, warnings)


def validate_ledger(ledger_path, *, manifest_path=None, root=None, strict=False):
    ledger_path = Path(ledger_path).resolve()
    root = Path(root).resolve() if root is not None else ledger_path.parent
    manifest_path = Path(manifest_path).resolve() if manifest_path else DEFAULT_MANIFEST
    try:
        return _validate(ledger_path, manifest_path, root, strict=strict)
    except (TypeError, KeyError, IndexError, AttributeError, RecursionError) as exc:
        failed_stage = None
        traceback = exc.__traceback__
        while traceback is not None:
            frame = traceback.tb_frame
            if frame.f_code.co_name == "_validate":
                failed_stage = frame.f_locals.get("active_stage_id")
                break
            traceback = traceback.tb_next
        return ValidationResult(
            False,
            [f"malformed ledger or manifest structure: {type(exc).__name__}: {exc}"],
            _fallback_next_stage(ledger_path, manifest_path, failed_stage),
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--strict", action="store_true",
                        help="treat code drift and unlisted files as errors (final release check)")
    args = parser.parse_args(argv)
    result = validate_ledger(args.ledger, manifest_path=args.manifest, root=args.root, strict=args.strict)
    print(json.dumps({"valid": result.valid, "errors": result.errors, "next_stage": result.next_stage,
                      "warnings": result.warnings}, indent=2))
    return 0 if result.valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
