"""Compatibility-gated updater for the Pinokio project.

The updater deliberately has a narrow apply surface.  A candidate must carry
an immutable, repository-provided ``update_manifest.json`` whose runtime
constraints, hardware profiles, provider policy, checkpoint contract, and
sensitive-file hashes all agree with the current installation.  Only a
source-only fast-forward is currently admissible.  Dependency, model, and
critical-runtime changes are reported for review and are never installed by
this command.

The manifest is generated, never hand-written: ``tools/gen_update_manifest.py``
renders it from the committed dependency contract and CI rejects a commit whose
manifest is missing or stale.  Its identity is the set of ``SENSITIVE_FILES``
hashes, each verified against the fetched candidate tree.  Schema 1 carried a
``source_commit`` field that had to equal the candidate's own commit SHA; a
committed file cannot contain the hash of the commit that contains it, so no
commit in this repository ever shipped a valid schema-1 manifest.
"""

from __future__ import annotations
from roop.degrade import swallowed as _swallowed

import argparse
import base64
import binascii
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from urllib.parse import urlsplit
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from pathlib import PurePosixPath
from typing import Any, Iterable

from update_lock import UpdateLockError, acquire_update_lease


CLASSIFICATIONS = ("SAFE", "REQUIRES REVIEW", "UNVERIFIED", "INCOMPATIBLE")
MANIFEST_PATH = "update_manifest.json"
TRUSTED_KEY_STORE_ENV = "ROOP_UPDATE_TRUSTED_KEYS"
# Schema 2: identity is the tracked-file hash set (verified against the
# candidate tree), not a self-referential commit SHA.
MANIFEST_SCHEMA_VERSION = 2
CHECKPOINT_SCHEMA = 1
PROCESSING_CONTRACT = "segmented-video-v1"
MANDATORY_HARDWARE_PROFILES = {
    "rtx4070_12gb",
    "rtx3060_laptop_6gb",
}
# These are the compute capabilities recorded by the repository's hardware
# evidence for the two mandatory targets (RTX 4070 SM 8.9, RTX 3060 SM 8.6).
MANDATORY_GPU_ARCHITECTURES = {"8.9", "8.6"}
SENSITIVE_FILES = (
    "app/requirements.txt",
    # The torch / onnxruntime / tensorrt pins the manifest's runtime
    # constraints are rendered from.
    "app/provision_runtime.py",
    "app/update_manager.py",
    "app/update_health.py",
    "app/update_lock.py",
    "app/install_state.py",
    "app/verify_ort.py",
    "app/roop/provenance_v2.py",
    "torch.js",
    "scripts/fix_tensorrt.js",
    "update.js",
    "react-ui/package.json",
    "react-ui/package-lock.json",
    "react-ui-v2/package.json",
    "react-ui-v2/package-lock.json",
    "react-ui-v3/package.json",
    "react-ui-v3/package-lock.json",
    "react-ui/scripts/verify-build.mjs",
    "app/artifact_registry.json",
    "app/model_manifest.json",
    # Launchers: they decide what Pinokio runs after an update.
    "install.js",
    "pinokio.js",
    "start_react.js",
    "start_desktop.js",
)
ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT_ROOT = ROOT / ".update-snapshots"
STAGING_ROOT = ROOT / ".update-staging"
TRANSACTION_PATH = ROOT / ".update-transaction.json"
HEALTH_TIMEOUT_SECONDS = 900
TRANSACTION_PHASES = frozenset({
    "PREFLIGHT", "SNAPSHOTTING", "STAGING", "ACTIVATING", "POST_UPDATE_HEALTH",
    "POST_UPDATE_STEPS", "POST_UPDATE_MUTATION", "ROLLING_BACK", "ROLLBACK_FAILED",
    "RECOVERY_REQUIRED", "HEALTHY", "FAILED", "ROLLED_BACK", "ABORTED_PRE_ACTIVATION",
})


class UpdateError(RuntimeError):
    """Raised for an updater operation that cannot produce a safe report."""


def _owned_snapshot_root() -> Path:
    if SNAPSHOT_ROOT.is_symlink():
        raise UpdateError("updater snapshot root is a symlink")
    SNAPSHOT_ROOT.mkdir(parents=True, exist_ok=True)
    root = SNAPSHOT_ROOT.resolve(strict=True)
    try:
        root.relative_to(ROOT.resolve(strict=True))
    except (OSError, ValueError) as exc:
        raise UpdateError("updater snapshot root is outside the repository") from exc
    return root


def _owned_staging_root() -> Path:
    if STAGING_ROOT.is_symlink():
        raise UpdateError("candidate staging root is a symlink")
    STAGING_ROOT.mkdir(parents=True, exist_ok=True)
    root = STAGING_ROOT.resolve(strict=True)
    try:
        root.relative_to(ROOT.resolve(strict=True))
    except (OSError, ValueError) as exc:
        raise UpdateError("candidate staging root is outside the repository") from exc
    return root


@contextmanager
def _transaction_lock(path: Path | None = None):
    """Take the same cross-process lease used by runtime job admission."""
    lock_path = path or (_owned_snapshot_root() / ".transaction.lock")
    try:
        lease = acquire_update_lease(ROOT, path=lock_path)
    except UpdateLockError as exc:
        raise UpdateError(str(exc)) from exc
    try:
        yield
    finally:
        lease.release()


def _run(command: list[str], cwd: Path = ROOT, check: bool = True,
         timeout: int | None = None) -> subprocess.CompletedProcess[str]:
    try:
        result = subprocess.run(command, cwd=str(cwd), text=True,
                                capture_output=True, check=False, timeout=timeout)
    except OSError as exc:
        if check:
            raise UpdateError(f"{command[0]} could not be started: {exc}") from exc
        return subprocess.CompletedProcess(command, 127, "", str(exc))
    except subprocess.TimeoutExpired as exc:
        if check:
            raise UpdateError(f"{command[0]} timed out after {timeout} seconds") from exc
        return subprocess.CompletedProcess(command, 124, exc.stdout or "", exc.stderr or "")
    if check and result.returncode:
        detail = (result.stderr or result.stdout or "command failed").strip()
        raise UpdateError(f"{command[0]} failed: {detail}")
    return result


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    """Write transaction metadata so a torn write cannot look successful."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=str(path.parent),
                                         prefix=f".{path.name}.", suffix=".tmp",
                                         delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(value, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except OSError as exc:
        raise UpdateError(f"atomic metadata write failed for {path}: {exc}") from exc
    finally:
        if temporary is not None and temporary.exists():
            try:
                temporary.unlink()
            except OSError:
                pass


def _atomic_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("wb", dir=str(destination.parent),
                                         prefix=f".{destination.name}.", suffix=".tmp",
                                         delete=False) as handle:
            temporary = Path(handle.name)
            with source.open("rb") as source_handle:
                shutil.copyfileobj(source_handle, handle)
            handle.flush()
            os.fsync(handle.fileno())
        shutil.copystat(source, temporary)
        os.replace(temporary, destination)
    except OSError as exc:
        raise UpdateError(f"atomic snapshot copy failed for {source}: {exc}") from exc
    finally:
        if temporary is not None and temporary.exists():
            try:
                temporary.unlink()
            except OSError:
                pass


def _git(*args: str, check: bool = True) -> str:
    return _run(["git", *args], check=check).stdout.strip()


def _commit_date(reference: str) -> str | None:
    """Committer date of `reference` as ISO-8601, or None if git cannot say."""
    value = _git("log", "-1", "--format=%cI", reference, check=False)
    return value or None


def apply_channel_gated() -> bool | None:
    """Whether Pinokio's Update action runs this gate at all.

    Read the launcher so the answer tracks its live command, not a doc. None
    when update.js cannot be read.
    """
    try:
        source = (ROOT / "update.js").read_text(encoding="utf-8")
    except OSError:
        return None
    return "update_manager.py apply" in source


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _version(value: str | None) -> tuple[int, ...] | None:
    if not value:
        return None
    match = re.search(r"\d+(?:\.\d+)+", str(value))
    if not match:
        return None
    return tuple(int(part) for part in match.group(0).split("."))


def _version_matches(actual: str | None, requirement: str | None) -> bool | None:
    """Evaluate only simple, explicit version constraints.

    Complex specifier syntax is intentionally unknown here.  Returning None
    prevents an unverified constraint from being treated as compatible.
    """
    if not actual or not requirement:
        return None
    requirement = str(requirement).strip()
    if requirement.startswith("=="):
        return actual.lower() == requirement[2:].strip().lower()
    if requirement.startswith(">="):
        left, right = _version(actual), _version(requirement[2:])
        return left is not None and right is not None and left >= right
    if requirement.startswith("<="):
        left, right = _version(actual), _version(requirement[2:])
        return left is not None and right is not None and left <= right
    if requirement.startswith(">"):
        left, right = _version(actual), _version(requirement[1:])
        return left is not None and right is not None and left > right
    if requirement.startswith("<"):
        left, right = _version(actual), _version(requirement[1:])
        return left is not None and right is not None and left < right
    if re.fullmatch(r"\d+(?:\.\d+)+", requirement):
        left, right = _version(actual), _version(requirement)
        return left is not None and right is not None and left == right
    return None


def _distribution_version(*names: str) -> str | None:
    for name in names:
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return None


def _provider_from_config() -> str | None:
    configured = os.environ.get("ROOP_EXECUTION_PROVIDER")
    if configured:
        return configured.strip().lower()
    config = ROOT / "app" / "config.yaml"
    if not config.is_file():
        return None
    for line in config.read_text(encoding="utf-8", errors="replace").splitlines():
        match = re.match(r"^\s*provider\s*:\s*([^#\s]+)", line, re.IGNORECASE)
        if match:
            return match.group(1).strip().lower()
    return None


def _available_providers() -> list[str] | None:
    try:
        from roop.ort_support import available_providers as _ort_providers
        return _ort_providers()
    except Exception as _degrade_error:
        _swallowed("update_manager.py:210", _degrade_error, "fallback continued")
        return None


def _hardware_evidence() -> dict[str, Any]:
    command = ["nvidia-smi", "--query-gpu=name,memory.total,driver_version,compute_cap",
               "--format=csv,noheader,nounits"]
    result = _run(command, check=False)
    if result.returncode:
        return {"profile": None, "gpu": None, "vram_mb": None,
                "driver": None, "compute_capability": None}
    row = next((line.strip() for line in result.stdout.splitlines() if line.strip()), "")
    fields = [item.strip() for item in row.split(",")]
    if len(fields) < 4:
        return {"profile": None, "gpu": None, "vram_mb": None,
                "driver": None, "compute_capability": None}
    gpu, raw_vram, driver, compute = fields[:4]
    try:
        vram_mb = int(float(raw_vram))
    except ValueError:
        vram_mb = None
    lowered = gpu.lower()
    profile = None
    if "4070" in lowered and (vram_mb or 0) >= 11000:
        profile = "rtx4070_12gb"
    elif "3060" in lowered and (vram_mb or 0) < 7000:
        profile = "rtx3060_laptop_6gb"
    return {"profile": profile, "gpu": gpu, "vram_mb": vram_mb,
            "driver": driver, "compute_capability": compute}


def _current_file_hashes() -> dict[str, str | None]:
    """The installed commit's content, not the files on disk: a Windows checkout
    converts line endings. Local edits are caught by the `dirty` flag instead."""
    return _candidate_file_hashes("HEAD")


def _sha256_lf(path: Path) -> str:
    """Hash of a text file that stays the same across line-ending conversion."""
    return _sha256_bytes(path.read_bytes().replace(b"\r\n", b"\n"))


def _active_work() -> list[str]:
    """Find persisted work that makes source activation unsafe right now."""
    # Queue and project state vocabularies are defined in routes_queue.py and
    # project_checkpoint.py.  A paused/recoverable item still binds a future
    # continuation to the current source/runtime generation, so it is not idle
    # for update admission purposes.
    queue_protected = {"QUEUED", "PREPARING", "PROCESSING", "PAUSE_REQUESTED",
                       "PAUSED", "RECOVERABLE", "INTERRUPTED"}
    project_protected = {"PROCESSING", "PAUSED", "INTERRUPTED", "RECOVERABLE"}
    found: list[str] = []
    queue = ROOT / "app" / "queue.json"
    if queue.is_file():
        try:
            value = json.loads(queue.read_text(encoding="utf-8"))
            jobs = value.get("jobs", []) if isinstance(value, dict) else value
            if isinstance(jobs, list):
                for job in jobs:
                    if isinstance(job, dict) and str(job.get("state", "")) in queue_protected:
                        found.append(f"queue job {job.get('id', 'unknown')} is {job['state']}")
        except (OSError, ValueError, json.JSONDecodeError):
            found.append("queue state exists but could not be validated")
    projects = ROOT / "app" / "projects"
    if projects.is_dir():
        for path in projects.glob("*.json"):
            try:
                value = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(value, dict) and value.get("state") in project_protected:
                    found.append(f"project {value.get('id', path.stem)} is {value['state']}")
            except (OSError, ValueError, json.JSONDecodeError):
                found.append(f"project checkpoint {path.name} could not be validated")
    return found


def _current_identity() -> dict[str, Any]:
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    sha = _git("rev-parse", "HEAD")
    describe = _git("describe", "--tags", "--always")
    remote = _git("remote", "get-url", "origin", check=False)
    dirty = bool(_git("status", "--porcelain", "--untracked-files=no"))
    hardware = _hardware_evidence()
    providers = _available_providers()
    runtime = {
        "torch": _distribution_version("torch"),
        "onnxruntime": _distribution_version("onnxruntime-gpu", "onnxruntime"),
        "tensorrt": _distribution_version("tensorrt", "tensorrt-cu12"),
    }
    try:
        import torch
        runtime["cuda"] = str(getattr(torch.version, "cuda", "") or "") or None
    except Exception as _degrade_error:
        _swallowed("update_manager.py:298", _degrade_error, "fallback continued")
        runtime["cuda"] = None
    ffmpeg = _run(["ffmpeg", "-version"], check=False)
    runtime["ffmpeg"] = (ffmpeg.stdout.splitlines()[0] if ffmpeg.returncode == 0
                          and ffmpeg.stdout else None)
    return {
        "branch": branch,
        "sha": sha,
        "date": _commit_date("HEAD"),
        "version": f"{branch}@{describe}",
        "remote": remote,
        "dirty": dirty,
        "platform": sys.platform,
        "python": platform.python_version(),
        "provider": _provider_from_config(),
        "available_providers": providers,
        "runtime": runtime,
        "hardware": hardware,
        "tracked_file_hashes": _current_file_hashes(),
        "active_work": _active_work(),
    }


def _candidate_file_hashes(reference: str) -> dict[str, str | None]:
    values: dict[str, str | None] = {}
    for relative in SENSITIVE_FILES:
        try:
            result = subprocess.run(["git", "cat-file", "blob", f"{reference}:{relative}"],
                                    cwd=str(ROOT), capture_output=True, check=False)
        except OSError:
            result = None
        values[relative] = (_sha256_bytes(result.stdout)
                            if result is not None and result.returncode == 0 else None)
    return values


def _load_candidate_manifest(reference: str) -> dict[str, Any] | None:
    result = _run(["git", "show", f"{reference}:{MANIFEST_PATH}"], check=False)
    if result.returncode:
        return None
    try:
        value = json.loads(result.stdout, object_pairs_hook=_unique_json_object)
    except (json.JSONDecodeError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _unique_json_object(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"duplicate JSON key {key!r}")
        value[key] = item
    return value


def _candidate_commit_binding(manifest: dict[str, Any], candidate_sha: str) -> bytes:
    """Domain-separate the detached release claim for one manifest and exact commit."""
    from roop import provenance_v2
    if not re.fullmatch(r"[0-9a-f]{40}", candidate_sha):
        raise ValueError("candidate commit must be a full lowercase SHA-1 object ID")
    canonical_manifest = provenance_v2._canonical(manifest)
    return (b"roop-update-release-v1\0" + candidate_sha.encode("ascii") + b"\0"
            + hashlib.sha256(canonical_manifest).digest())


def _canonical_https_origin(value: Any) -> str | None:
    """Canonicalize one exact HTTPS repository remote; reject credentials and URL ambiguity."""
    if not isinstance(value, str) or not value or value != value.strip():
        return None
    if any(ord(char) < 0x20 or char == "\\" for char in value):
        return None
    try:
        parsed = urlsplit(value)
        if (parsed.scheme.lower() != "https" or not parsed.hostname or parsed.username is not None
                or parsed.password is not None or parsed.query or parsed.fragment):
            return None
        hostname = parsed.hostname.encode("idna").decode("ascii").lower().rstrip(".")
        port = parsed.port
    except (UnicodeError, ValueError):
        return None
    if not hostname:
        return None
    path = parsed.path.rstrip("/")
    if not path or path.startswith("//"):
        return None
    path_parts = path.split("/")
    if any(part in (".", "..") for part in path_parts):
        return None
    if path.lower().endswith(".git"):
        path = path[:-4]
    if not path or path == "/":
        return None
    host = f"[{hostname}]" if ":" in hostname else hostname
    port_text = f":{port}" if port and port != 443 else ""
    return f"https://{host}{port_text}{path}"


def _load_trusted_key_store(store: Path | None = None) -> dict[str, Any]:
    """Read publisher keys and exact HTTPS remote allowlist from an external trust root.

    The environment variable must point to an absolute JSON file outside the
    repository. Candidate files cannot add or replace their own trust roots.
    """
    raw_path = str(store or os.environ.get(TRUSTED_KEY_STORE_ENV, "")).strip()
    if not raw_path:
        raise UpdateError(f"{TRUSTED_KEY_STORE_ENV} is not configured")
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        raise UpdateError(f"{TRUSTED_KEY_STORE_ENV} must be an absolute path")
    if path.is_symlink():
        raise UpdateError("trusted publisher key store must not be a symlink")
    try:
        trusted_path = path.resolve(strict=True)
        try:
            trusted_path.relative_to(ROOT.resolve(strict=True))
        except ValueError:
            # A different drive or a path outside ROOT is expected. Only a
            # successful relative_to means the candidate can replace the store.
            pass
        else:
            raise UpdateError("trusted publisher key store must be outside the update tree")
    except ValueError as exc:
        raise UpdateError(f"trusted publisher key store path is invalid: {exc}") from exc
    except OSError as exc:
        raise UpdateError(f"trusted publisher key store could not be resolved: {exc}") from exc
    if not trusted_path.is_file():
        raise UpdateError("trusted publisher key store is not a regular file")
    try:
        document = json.loads(trusted_path.read_text(encoding="utf-8"),
                              object_pairs_hook=_unique_json_object)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        raise UpdateError(f"trusted publisher key store is unreadable or malformed: {exc}") from exc
    if (not isinstance(document, dict) or document.get("schema_version") != 1
            or not isinstance(document.get("allowed_origins"), list)
            or not document.get("allowed_origins") or not isinstance(document.get("keys"), list)):
        raise UpdateError("trusted publisher key store must declare schema_version, allowed_origins, and keys")
    origins = []
    for raw_origin in document["allowed_origins"]:
        canonical = _canonical_https_origin(raw_origin)
        if canonical is None:
            raise UpdateError("trusted publisher key store contains a non-HTTPS or malformed allowed origin")
        origins.append(canonical)
    if len(origins) != len(set(origins)):
        raise UpdateError("trusted publisher key store contains duplicate allowed origins")

    from roop import provenance_v2
    trusted_keys: dict[str, bytes] = {}
    revoked_keys: set[str] = set()
    for entry in document["keys"]:
        if not isinstance(entry, dict) or set(entry) - {"key_id", "public_key", "revoked"}:
            raise UpdateError("trusted publisher key store contains a malformed key entry")
        key_id, encoded = entry.get("key_id"), entry.get("public_key")
        revoked = entry.get("revoked", False)
        if (not isinstance(key_id, str) or not key_id or not isinstance(encoded, str)
                or type(revoked) is not bool):
            raise UpdateError("trusted publisher key store contains an incomplete key entry")
        try:
            public_key = base64.b64decode(encoded, validate=True)
        except (ValueError, binascii.Error) as exc:
            raise UpdateError(f"trusted publisher key {key_id!r} is not valid base64") from exc
        if (len(public_key) != 32 or provenance_v2.key_id_for_public_key(public_key) != key_id):
            raise UpdateError(f"trusted publisher key {key_id!r} has invalid bytes or key ID")
        if key_id in trusted_keys or key_id in revoked_keys:
            raise UpdateError(f"trusted publisher key store repeats key ID {key_id!r}")
        if revoked:
            revoked_keys.add(key_id)
        else:
            trusted_keys[key_id] = public_key
    release_signatures = document.get("release_signatures", [])
    if not isinstance(release_signatures, list):
        raise UpdateError("trusted publisher store release_signatures must be a list")
    seen_signatures: set[tuple[str, str]] = set()
    validated_signatures = []
    for signature_doc in release_signatures:
        expected_fields = {"schema_version", "algorithm", "key_id", "candidate_sha",
                           "manifest_sha256", "signature"}
        if (not isinstance(signature_doc, dict) or set(signature_doc) != expected_fields
                or signature_doc.get("schema_version") != 1
                or signature_doc.get("algorithm") != "Ed25519"
                or not isinstance(signature_doc.get("key_id"), str)
                or not re.fullmatch(r"[0-9a-f]{40}", str(signature_doc.get("candidate_sha", "")))
                or not re.fullmatch(r"[0-9a-f]{64}", str(signature_doc.get("manifest_sha256", "")))
                or not isinstance(signature_doc.get("signature"), str)):
            raise UpdateError("trusted publisher store contains a malformed release signature")
        signature_key = (signature_doc["candidate_sha"], signature_doc["manifest_sha256"])
        if signature_key in seen_signatures:
            raise UpdateError("trusted publisher store repeats a candidate manifest signature")
        try:
            signature = base64.b64decode(signature_doc["signature"], validate=True)
        except (ValueError, binascii.Error) as exc:
            raise UpdateError("trusted publisher store release signature is not valid base64") from exc
        if len(signature) != 64:
            raise UpdateError("trusted publisher store release signature must be exactly 64 bytes")
        seen_signatures.add(signature_key)
        validated_signatures.append(dict(signature_doc))
    return {"allowed_origins": frozenset(origins), "keys": trusted_keys,
            "revoked_keys": frozenset(revoked_keys),
            "release_signatures": tuple(validated_signatures)}


def _load_candidate_signature(candidate_sha: str, manifest: dict[str, Any] | None,
                              trusted_store: dict[str, Any]) -> dict[str, Any] | None:
    """Find a detached release attestation provisioned outside the candidate tree."""
    if not isinstance(manifest, dict):
        return None
    from roop import provenance_v2
    manifest_digest = hashlib.sha256(provenance_v2._canonical(manifest)).hexdigest()
    matches = [signature for signature in trusted_store.get("release_signatures", ())
               if signature.get("candidate_sha") == candidate_sha
               and signature.get("manifest_sha256") == manifest_digest]
    return matches[0] if len(matches) == 1 else None


def _verify_publisher_signature(manifest: dict[str, Any], signature_doc: dict[str, Any] | None,
                                candidate_sha: str, current_origin: Any,
                                trusted_store: dict[str, Any]) -> dict[str, Any]:
    """Verify canonical manifest plus exact commit binding and allowlisted HTTPS origin."""
    origin = _canonical_https_origin(current_origin)
    if origin is None:
        return {"publisher_authentication": "UNVERIFIED",
                "publisher_origin_authentication": "UNVERIFIED",
                "publisher_authentication_reason": "configured origin is not an unambiguous HTTPS repository URL"}
    if origin not in trusted_store.get("allowed_origins", frozenset()):
        return {"publisher_authentication": "UNVERIFIED",
                "publisher_origin_authentication": "UNVERIFIED",
                "publisher_authentication_reason": "configured HTTPS origin is not allowlisted"}
    if (not isinstance(signature_doc, dict)
            or set(signature_doc) != {"schema_version", "algorithm", "key_id", "candidate_sha",
                                     "manifest_sha256", "signature"}
            or signature_doc.get("schema_version") != 1
            or signature_doc.get("algorithm") != "Ed25519"):
        return {"publisher_authentication": "UNVERIFIED",
                "publisher_origin_authentication": "VERIFIED",
                "publisher_authentication_reason": "candidate has no supported detached Ed25519 signature"}
    key_id = signature_doc.get("key_id")
    from roop import provenance_v2
    if signature_doc.get("candidate_sha") != candidate_sha:
        reason = "publisher signature is not bound to the fetched immutable candidate SHA"
    elif signature_doc.get("manifest_sha256") != hashlib.sha256(
            provenance_v2._canonical(manifest)).hexdigest():
        reason = "publisher signature is not bound to the fetched canonical manifest digest"
    elif not isinstance(key_id, str) or not key_id:
        reason = "candidate signature key ID is malformed"
    elif key_id in trusted_store.get("revoked_keys", frozenset()):
        reason = f"publisher key {key_id} is revoked"
    else:
        public_key = trusted_store.get("keys", {}).get(key_id)
        if public_key is None:
            reason = f"publisher key {key_id} is unknown"
        else:
            try:
                signature = base64.b64decode(signature_doc["signature"], validate=True)
                if len(signature) != 64:
                    raise ValueError("Ed25519 signature must be exactly 64 bytes")
                verifier = provenance_v2.Ed25519PublicKey.from_public_bytes(public_key)
                verifier.verify(signature, _candidate_commit_binding(manifest, candidate_sha))
            except Exception as exc:
                _swallowed("update_manager.py:_verify_publisher_signature", exc, "returning UNVERIFIED", strict=False)
                reason = f"Ed25519 signature is malformed or invalid: {exc}"
            else:
                return {"publisher_authentication": "VERIFIED",
                        "publisher_origin_authentication": "VERIFIED",
                        "publisher_key_id": key_id,
                        "publisher_origin": origin,
                        "publisher_authentication_reason": "trusted Ed25519 key and allowlisted HTTPS origin verified"}
    return {"publisher_authentication": "UNVERIFIED",
            "publisher_origin_authentication": "VERIFIED",
            "publisher_authentication_reason": reason}


def _add_list(value: Any, label: str, unknown: list[str]) -> list[Any] | None:
    if not isinstance(value, list) or any(not isinstance(item, (str, int, float)) for item in value):
        unknown.append(f"manifest field '{label}' is missing or malformed")
        return None
    return value


def manifest_integrity(manifest: dict[str, Any] | None,
                       candidate_files: dict[str, str | None] | None) -> dict[str, Any]:
    """Is the candidate's manifest one this checker can evaluate at all?

    Present, the supported schema, the verified activation mode, and every
    tracked hash equal to the fetched tree.  This is the "gated" question --
    whether the commit carries valid evidence -- as distinct from whether that
    evidence is compatible with THIS installation (evaluate_manifest).  A
    commit that fails here cannot pass compatibility checks on any machine.
    """
    if not isinstance(manifest, dict):
        return {"present": False, "valid": False,
                "problems": [f"candidate does not contain a valid {MANIFEST_PATH}"]}
    problems: list[str] = []
    if manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        problems.append("update manifest schema is missing or unsupported")
    if manifest.get("activation") != "fast_forward_only":
        problems.append("activation policy is not the verified fast-forward-only mode")
    declared_hashes = manifest.get("tracked_file_hashes")
    if not isinstance(declared_hashes, dict):
        problems.append("tracked_file_hashes is missing")
    else:
        for relative in SENSITIVE_FILES:
            declared = declared_hashes.get(relative)
            candidate_hash = (candidate_files or {}).get(relative)
            if not declared or not candidate_hash or declared != candidate_hash:
                problems.append(f"candidate hash for {relative} is missing or does not match the fetched tree")
    return {"present": True, "valid": not problems, "problems": problems}


def evaluate_manifest(manifest: dict[str, Any] | None, candidate_sha: str,
                      current: dict[str, Any], candidate_files: dict[str, str | None] | None = None,
                      *, signature_doc: dict[str, Any] | None = None,
                      trusted_store: dict[str, Any] | None = None) -> dict[str, Any]:
    """Classify one immutable candidate using compatibility and publisher evidence."""
    reasons: list[str] = []
    review: list[str] = []
    unknown: list[str] = []
    incompatible: list[str] = []
    if not isinstance(manifest, dict):
        # Still name the commit: "a newer commit exists and is ungated" is a
        # different fact from "nothing to report".
        return {"classification": "UNVERIFIED", "publisher_authentication": "UNVERIFIED",
                "publisher_origin_authentication": "UNVERIFIED", "reasons": [
            f"candidate does not contain a valid {MANIFEST_PATH}"
        ], "manifest": None, "candidate_sha": candidate_sha,
            "candidate_manifest": manifest_integrity(None, candidate_files)}

    integrity = manifest_integrity(manifest, candidate_files)
    unknown.extend(problem for problem in integrity["problems"]
                   if not problem.startswith("candidate hash for "))

    compatibility = manifest.get("compatibility")
    if not isinstance(compatibility, dict):
        unknown.append("manifest compatibility block is missing")
        compatibility = {}
    platforms = _add_list(compatibility.get("platforms"), "compatibility.platforms", unknown)
    current_platform = str(current.get("platform") or sys.platform)
    if platforms is not None and current_platform not in [str(item) for item in platforms]:
        incompatible.append(f"platform '{current_platform}' is not supported by the candidate")
    python_rules = compatibility.get("python")
    if not isinstance(python_rules, dict):
        unknown.append("Python compatibility range is missing")
    else:
        result = _version_matches(current.get("python"), f">={python_rules.get('min')}" if python_rules.get("min") else None)
        if result is None:
            unknown.append("current Python or candidate minimum Python is unknown")
        elif not result:
            incompatible.append(f"Python {current.get('python')} is below candidate minimum {python_rules.get('min')}")
        if python_rules.get("max"):
            result = _version_matches(current.get("python"), f"<={python_rules['max']}")
            if result is None:
                unknown.append("candidate maximum Python constraint is not evaluable")
            elif not result:
                incompatible.append(f"Python {current.get('python')} exceeds candidate maximum {python_rules['max']}")

    providers = _add_list(compatibility.get("providers"), "compatibility.providers", unknown)
    provider = current.get("provider")
    if providers is not None:
        normalized = {str(item).lower().replace("executionprovider", "") for item in providers}
        if not provider:
            unknown.append("effective execution provider is not known from the current installation")
        elif str(provider).lower().replace("executionprovider", "") not in normalized:
            incompatible.append(f"provider '{provider}' is not supported by the candidate")
    available_providers = current.get("available_providers")
    if not isinstance(available_providers, list):
        unknown.append("ONNX Runtime execution providers could not be enumerated")
    elif not provider:
        unknown.append("effective execution provider is not known from the current installation")
    elif str(provider).lower().replace("executionprovider", "") not in {
            str(item).lower().replace("executionprovider", "") for item in available_providers}:
        incompatible.append(f"configured provider '{provider}' is not available in the current ONNX Runtime")

    hardware_profiles = _add_list(compatibility.get("hardware_profiles"),
                                  "compatibility.hardware_profiles", unknown)
    if hardware_profiles is not None:
        advertised = {str(item) for item in hardware_profiles}
        missing_profiles = MANDATORY_HARDWARE_PROFILES - advertised
        if missing_profiles:
            incompatible.append("candidate does not declare both mandatory GPU profiles: "
                                + ", ".join(sorted(missing_profiles)))
        current_profile = (current.get("hardware") or {}).get("profile")
        if not current_profile:
            unknown.append("current NVIDIA GPU profile could not be verified")
        elif current_profile not in advertised:
            incompatible.append(f"current GPU profile '{current_profile}' is not supported")

    gpu_architectures = _add_list(compatibility.get("gpu_architectures"),
                                  "compatibility.gpu_architectures", unknown)
    if gpu_architectures is not None:
        advertised_architectures = {str(item) for item in gpu_architectures}
        missing_architectures = MANDATORY_GPU_ARCHITECTURES - advertised_architectures
        if missing_architectures:
            incompatible.append("candidate does not declare both mandatory GPU architectures: "
                                + ", ".join(sorted(missing_architectures)))
        current_architecture = str((current.get("hardware") or {}).get("compute_capability") or "")
        if not current_architecture:
            unknown.append("current GPU compute architecture could not be verified")
        elif current_architecture not in advertised_architectures:
            incompatible.append(f"current GPU compute architecture '{current_architecture}' is not supported")

    contract = compatibility.get("application_contract")
    if not isinstance(contract, dict):
        unknown.append("application checkpoint contract is missing")
    else:
        if contract.get("project_schema") != CHECKPOINT_SCHEMA:
            incompatible.append("candidate project checkpoint schema is incompatible")
        if contract.get("processing_contract") != PROCESSING_CONTRACT:
            incompatible.append("candidate processing checkpoint contract is incompatible")

    requirements_policy = compatibility.get("application_requirements")
    if not isinstance(requirements_policy, dict):
        unknown.append("application requirements compatibility policy is missing")
    elif requirements_policy.get("policy") == "unchanged":
        pass
    elif requirements_policy.get("policy") == "review":
        review.append("candidate application requirements require explicit review")
    else:
        unknown.append("application requirements compatibility policy is unknown")

    model_policy = compatibility.get("models")
    if not isinstance(model_policy, dict):
        unknown.append("model compatibility policy is missing")
    elif model_policy.get("policy") == "unchanged":
        pass
    elif model_policy.get("policy") == "review":
        review.append("candidate model compatibility requires explicit review")
    else:
        unknown.append("model compatibility policy is unknown")

    for field, label in (("critical_runtime_changes", "critical runtime changes"),
                         ("dependency_changes", "dependency changes"),
                         ("model_changes", "model changes")):
        values = manifest.get(field)
        if values is None:
            unknown.append(f"manifest field '{field}' is missing")
        elif not isinstance(values, list):
            unknown.append(f"manifest field '{field}' is malformed")
        elif values:
            review.append(f"candidate declares {label}: " + ", ".join(str(item) for item in values))

    runtime_rules = compatibility.get("runtime")
    if not isinstance(runtime_rules, dict):
        unknown.append("runtime compatibility block is missing or malformed")
        runtime_rules = {}
    for name in ("torch", "onnxruntime", "tensorrt", "cuda"):
        if name not in runtime_rules:
            unknown.append(f"runtime compatibility for {name} is not declared")
    for name, requirement in runtime_rules.items():
        actual = (current.get("runtime") or {}).get(str(name))
        result = _version_matches(actual, str(requirement))
        if result is None:
            unknown.append(f"runtime compatibility for {name} cannot be verified (current={actual!r})")
        elif not result:
            incompatible.append(f"current {name} version {actual} does not satisfy {requirement}")

    # Hash-vs-tree problems come from manifest_integrity (the "gated"
    # question); here the verified hashes are compared with what is installed,
    # which is the per-installation review signal.
    unknown.extend(problem for problem in integrity["problems"]
                   if problem.startswith("candidate hash for "))
    declared_hashes = manifest.get("tracked_file_hashes")
    if isinstance(declared_hashes, dict):
        for relative in SENSITIVE_FILES:
            declared = declared_hashes.get(relative)
            candidate_hash = (candidate_files or {}).get(relative)
            current_hash = (current.get("tracked_file_hashes") or {}).get(relative)
            if (declared and candidate_hash and declared == candidate_hash
                    and current_hash and candidate_hash != current_hash):
                review.append(f"sensitive file changes: {relative}")

    if current.get("dirty"):
        review.append("tracked working-tree changes exist; update activation requires a clean checkout")
    if current.get("active_work"):
        review.append("active or unvalidated processing state exists: "
                      + "; ".join(str(item) for item in current["active_work"]))

    # A detached signature binds the canonical manifest to a key provisioned
    # outside the update tree. A trusted key alone is insufficient: the exact
    # HTTPS repository origin must also be allowlisted by that external store.
    if trusted_store is None:
        publisher_result = {"publisher_authentication": "UNVERIFIED",
                            "publisher_origin_authentication": "UNVERIFIED",
                            "publisher_authentication_reason":
                                f"no external trusted publisher store was supplied ({TRUSTED_KEY_STORE_ENV})"}
    else:
        publisher_result = _verify_publisher_signature(
            manifest, signature_doc, candidate_sha, current.get("remote"), trusted_store)
    publisher_authentication = publisher_result["publisher_authentication"]
    if publisher_authentication != "VERIFIED":
        unknown.append("publisher authentication is not verified: "
                       + publisher_result.get("publisher_authentication_reason", "unknown trust failure"))

    reasons.extend(incompatible)
    reasons.extend(unknown)
    reasons.extend(review)
    if incompatible:
        classification = "INCOMPATIBLE"
    elif unknown:
        classification = "UNVERIFIED"
    elif review:
        classification = "REQUIRES REVIEW"
    else:
        classification = "SAFE"
        reasons.append("candidate satisfies the explicit compatibility manifest and changes no sensitive dependency/model/runtime files")
    return {"classification": classification, "reasons": reasons,
            **publisher_result,
            "manifest": manifest, "candidate_sha": candidate_sha,
            "candidate_manifest": integrity}


def _candidate_report(current: dict[str, Any]) -> dict[str, Any]:
    branch = current.get("branch")
    remote_url = current.get("remote")
    if not branch or branch == "HEAD":
        return {"classification": "UNVERIFIED", "available": False,
                "current": current, "reasons": ["the current checkout is detached; candidate branch is unknown"]}
    if not remote_url:
        return {"classification": "UNVERIFIED", "available": False,
                "current": current, "reasons": ["origin remote is not configured"]}
    try:
        trusted_store = _load_trusted_key_store()
    except UpdateError as exc:
        return {"classification": "UNVERIFIED", "available": False,
                "current": current,
                "publisher_authentication": "UNVERIFIED",
                "publisher_origin_authentication": "UNVERIFIED",
                "reasons": [f"publisher trust configuration is unavailable: {exc}"]}
    canonical_origin = _canonical_https_origin(remote_url)
    if canonical_origin is None or canonical_origin not in trusted_store["allowed_origins"]:
        return {"classification": "UNVERIFIED", "available": False,
                "current": current,
                "publisher_authentication": "UNVERIFIED",
                "publisher_origin_authentication": "UNVERIFIED",
                "reasons": ["configured origin is not an allowlisted HTTPS repository; remote was not contacted"]}
    remote_name = "origin"
    remote_sha_result = _run(["git", "ls-remote", remote_name, f"refs/heads/{branch}"], check=False)
    if remote_sha_result.returncode:
        return {"classification": "UNVERIFIED", "available": False,
                "current": current, "reasons": ["remote candidate could not be reached or verified"]}
    remote_sha = next((line.split()[0] for line in remote_sha_result.stdout.splitlines()
                       if line.split()), None)
    if not remote_sha or not re.fullmatch(r"[0-9a-f]{40}", remote_sha):
        return {"classification": "UNVERIFIED", "available": False,
                "current": current, "reasons": ["remote did not return an immutable commit SHA"]}
    if remote_sha == current.get("sha"):
        return {"classification": "SAFE", "available": False,
                "current": current, "candidate_sha": remote_sha,
                "publisher_authentication": "NOT_REQUIRED",
                "publisher_origin_authentication": "VERIFIED",
                "candidate_date": current.get("date"),
                "candidate_manifest": manifest_integrity(
                    _load_candidate_manifest("HEAD"), _candidate_file_hashes("HEAD")),
                "reasons": ["no newer commit is available on the configured branch"]}

    fetch_ref = f"+refs/heads/{branch}:refs/remotes/{remote_name}/{branch}"
    fetched = _run(["git", "fetch", "--no-tags", remote_name, fetch_ref], check=False)
    if fetched.returncode:
        return {"classification": "UNVERIFIED", "available": True,
                "current": current, "candidate_sha": remote_sha,
                "reasons": ["candidate commit was found but could not be fetched for manifest verification"]}
    reference = f"{remote_name}/{branch}"
    # Fetch can race a remote branch move after ls-remote. Resolve the actual
    # fetched object once, then use its immutable SHA for all checks and later
    # staging/activation. Never mix the earlier ls-remote SHA with a newer tree.
    fetched_sha_result = _run(["git", "rev-parse", "--verify", reference], check=False)
    candidate_sha = fetched_sha_result.stdout.strip()
    if fetched_sha_result.returncode or not re.fullmatch(r"[0-9a-f]{40}", candidate_sha):
        return {"classification": "UNVERIFIED", "available": True,
                "current": current,
                "reasons": ["fetched candidate did not resolve to an immutable commit SHA"]}
    if candidate_sha == current.get("sha"):
        return {"classification": "SAFE", "available": False, "current": current,
                "candidate_sha": candidate_sha, "candidate_date": current.get("date"),
                "publisher_authentication": "NOT_REQUIRED",
                "publisher_origin_authentication": "VERIFIED",
                "candidate_manifest": manifest_integrity(
                    _load_candidate_manifest(candidate_sha), _candidate_file_hashes(candidate_sha)),
                "reasons": ["remote branch moved to the current commit before candidate inspection"]}
    manifest = _load_candidate_manifest(candidate_sha)
    signature_doc = _load_candidate_signature(candidate_sha, manifest, trusted_store)
    result = evaluate_manifest(manifest, candidate_sha, current,
                               _candidate_file_hashes(candidate_sha),
                               signature_doc=signature_doc, trusted_store=trusted_store)
    result["candidate_date"] = _commit_date(candidate_sha)
    ancestry = _run(["git", "merge-base", "--is-ancestor", current["sha"], candidate_sha], check=False)
    if result.get("classification") == "SAFE":
        if ancestry.returncode == 1:
            result["classification"] = "REQUIRES REVIEW"
            result["reasons"].append("candidate is not a fast-forward descendant of the current commit")
        elif ancestry.returncode != 0:
            result["classification"] = "UNVERIFIED"
            result["reasons"].append("candidate ancestry could not be verified")
    result.update({"available": True, "current": current,
                   "candidate_ref": candidate_sha})
    return result


def check() -> dict[str, Any]:
    try:
        return _candidate_report(_current_identity())
    except UpdateError as exc:
        return {"classification": "UNVERIFIED", "available": False,
                "reasons": [f"compatibility evidence collection failed: {exc}"]}


def _text_report(report: dict[str, Any]) -> str:
    lines = ["UPDATE COMPATIBILITY CHECK",
             f"Classification: {report.get('classification', 'UNVERIFIED')}",
             f"Publisher authentication: {report.get('publisher_authentication', 'UNVERIFIED')}",
             "Manifest/compatibility checks do not establish publisher identity; apply also requires verified publisher authentication."]
    current = report.get("current") or {}
    if current:
        lines.append(f"Current application: {current.get('version', 'UNKNOWN')}")
        lines.append(f"Python: {current.get('python', 'UNKNOWN')}")
        lines.append(f"Provider: {current.get('provider') or 'UNKNOWN'}")
        hardware = current.get("hardware") or {}
        lines.append(f"GPU profile: {hardware.get('profile') or 'UNKNOWN'}")
    if report.get("candidate_sha"):
        lines.append(f"Candidate commit: {report['candidate_sha']}")
    lines.append("Reasons:")
    lines.extend(f"- {reason}" for reason in report.get("reasons", []))
    if report.get("classification") != "SAFE" or report.get("available"):
        lines.append("No update was installed unless the candidate was explicitly manifest-gated SAFE.")
    return "\n".join(lines)


def _transaction(phase: str, **values: Any) -> dict[str, Any]:
    state = {
        "schema_version": 1,
        "phase": phase,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    state.update(values)
    _atomic_json(TRANSACTION_PATH, state)
    return state


def _read_transaction() -> dict[str, Any] | None:
    if not TRANSACTION_PATH.exists():
        return None
    try:
        state = json.loads(TRANSACTION_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise UpdateError(f"update transaction record is unreadable: {exc}") from exc
    if (not isinstance(state, dict) or type(state.get("schema_version")) is not int
            or state.get("schema_version") != 1
            or not isinstance(state.get("phase"), str)
            or state.get("phase") not in TRANSACTION_PHASES
            or not isinstance(state.get("updated_at"), str) or not state.get("updated_at")):
        raise UpdateError("update transaction record has an unsupported or malformed schema")
    return state


def _validate_snapshot(snapshot: Path, prior_sha: str) -> dict[str, Any]:
    """Validate snapshot inventory and hashes before it is allowed to roll back."""
    if snapshot.is_symlink():
        raise UpdateError("rollback snapshot path is a symlink")
    root = snapshot.resolve(strict=True)
    try:
        root.relative_to(_owned_snapshot_root())
    except (OSError, ValueError) as exc:
        raise UpdateError("rollback snapshot is outside the updater snapshot root") from exc
    metadata_path = snapshot / "snapshot.json"
    if metadata_path.is_symlink() or not metadata_path.is_file():
        raise UpdateError("rollback snapshot metadata is missing or unsafe")
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise UpdateError(f"interrupted transaction snapshot metadata is unreadable: {exc}") from exc
    backup_ref = metadata.get("backup_ref") if isinstance(metadata, dict) else None
    if (not isinstance(metadata, dict) or metadata.get("schema_version") != 1
            or metadata.get("prior_commit") != prior_sha
            or not isinstance(backup_ref, str)
            or not backup_ref.startswith("refs/roop-update-backups/")):
        raise UpdateError("interrupted transaction snapshot does not match its recorded prior source")
    files = metadata.get("files")
    # Schema-1 snapshots written before absent-file tracking remain safe: the
    # field's absence means no known missing files were part of that snapshot.
    absent_files = metadata.get("absent_files", [])
    if not isinstance(files, dict) or not isinstance(absent_files, list):
        raise UpdateError("rollback snapshot file inventory is missing or malformed")
    if any(item != "app/config.yaml" for item in absent_files) or len(set(absent_files)) != len(absent_files):
        raise UpdateError("rollback snapshot has an unsupported absent-file inventory")
    expected_snapshots: set[str] = set()
    for repository_path, record in files.items():
        if (not isinstance(repository_path, str) or "\\" in repository_path
                or not repository_path or not isinstance(record, dict)):
            raise UpdateError("rollback snapshot contains a malformed file record")
        repo_relative = PurePosixPath(repository_path)
        if (repo_relative.is_absolute() or any(part in {"", ".", ".."} for part in repo_relative.parts)
                or repo_relative.as_posix() != repository_path):
            raise UpdateError("rollback snapshot contains an unsafe repository file path")
        if repository_path != "app/config.yaml":
            raise UpdateError("rollback snapshot lists a file outside the supported backup inventory")
        raw_snapshot_path = record.get("snapshot")
        digest = record.get("sha256")
        if (not isinstance(raw_snapshot_path, str) or "\\" in raw_snapshot_path
                or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)):
            raise UpdateError("rollback snapshot contains a malformed snapshot path or hash")
        relative_snapshot = PurePosixPath(raw_snapshot_path)
        if (relative_snapshot.is_absolute()
                or any(part in {"", ".", ".."} for part in relative_snapshot.parts)
                or relative_snapshot.as_posix() != raw_snapshot_path):
            raise UpdateError("rollback snapshot contains a traversal path")
        snapshot_file = snapshot.joinpath(*relative_snapshot.parts)
        try:
            resolved_file = snapshot_file.resolve(strict=True)
            resolved_file.relative_to(root)
        except (OSError, ValueError) as exc:
            raise UpdateError("rollback snapshot file is missing or outside the snapshot root") from exc
        if snapshot_file.is_symlink() or not resolved_file.is_file():
            raise UpdateError("rollback snapshot file is not a regular owned file")
        if _sha256_file(resolved_file) != digest:
            raise UpdateError(f"rollback snapshot hash mismatch for {repository_path}")
        expected_snapshots.add(relative_snapshot.as_posix())
    if set(files).intersection(absent_files):
        raise UpdateError("rollback snapshot file inventory marks a path both present and absent")

    actual_snapshots: set[str] = set()
    for item in snapshot.rglob("*"):
        if item.is_symlink():
            raise UpdateError("rollback snapshot contains an unexpected symlink")
        if item.is_file() and item != metadata_path:
            actual_snapshots.add(item.relative_to(snapshot).as_posix())
    if actual_snapshots != expected_snapshots:
        raise UpdateError("rollback snapshot file inventory does not match its metadata")
    return metadata


def _recover_interrupted_transaction() -> dict[str, Any]:
    """Idempotently roll back a candidate left active by an interrupted update."""
    state = _read_transaction()
    if state is None:
        return {"ok": True, "status": "NONE"}
    phase = state["phase"]
    mutation_started = bool(state.get("environment_mutation_started")) or phase == "POST_UPDATE_MUTATION"
    if phase == "ROLLED_BACK" and mutation_started:
        result = {"ok": True, "status": "ROLLED_BACK", "detail": state.get("failure", "source restored")}
        return _environment_recovery_result(
            state, result, "update process stopped after Python/Node package mutation started")
    if phase in {"HEALTHY", "FAILED", "ROLLED_BACK", "ABORTED_PRE_ACTIVATION"}:
        return {"ok": True, "status": phase}
    if phase == "RECOVERY_REQUIRED":
        return {"ok": False, "status": phase, "detail": state.get("failure", "manual recovery is required")}
    if phase not in {"PREFLIGHT", "SNAPSHOTTING", "STAGING", "ACTIVATING",
                     "POST_UPDATE_HEALTH", "POST_UPDATE_STEPS", "POST_UPDATE_MUTATION",
                     "ROLLING_BACK", "ROLLBACK_FAILED"}:
        raise UpdateError(f"update transaction has unknown phase {phase!r}")

    prior_sha = state.get("current_sha")
    candidate_sha = state.get("candidate_sha")
    if (not isinstance(prior_sha, str) or not re.fullmatch(r"[0-9a-f]{40}", prior_sha)
            or not isinstance(candidate_sha, str) or not re.fullmatch(r"[0-9a-f]{40}", candidate_sha)):
        raise UpdateError("interrupted transaction has invalid source or candidate identity")
    current_sha = _git("rev-parse", "HEAD")
    if current_sha == prior_sha and mutation_started:
        # A no-op source transaction has prior_sha == candidate_sha. If a
        # package/UI mutation had started, source staying at that same SHA is
        # not proof that the environment is healthy. Keep runtime fenced until
        # an install repair and explicit repair-complete verification.
        result = {"ok": True, "status": "ROLLED_BACK",
                  "detail": "source remained at the recorded commit; environment mutation may be partial"}
        return _environment_recovery_result(
            state, result, "update process stopped after Python/Node package mutation started")
    if (current_sha == prior_sha and phase == "ACTIVATING"
            and _git("status", "--porcelain", "--untracked-files=no")):
        # HEAD moves last, so a cut-off merge leaves new files under the old
        # commit. Restoring them could destroy local edits: leave it to the owner.
        raise UpdateError("the update stopped part-way through activation and tracked files differ from "
                          f"commit {prior_sha}; review them with git status, restore them, then run recover again")
    if current_sha == prior_sha and phase not in {"ROLLING_BACK", "ROLLBACK_FAILED"}:
        _transaction("ABORTED_PRE_ACTIVATION", current_sha=prior_sha, candidate_sha=candidate_sha,
                     snapshot=state.get("snapshot"), reason="recovered before candidate activation")
        return {"ok": True, "status": "ABORTED_PRE_ACTIVATION"}
    if current_sha not in {prior_sha, candidate_sha}:
        raise UpdateError(
            f"interrupted transaction found unexpected HEAD {current_sha}; expected {prior_sha} or {candidate_sha}")

    raw_snapshot = state.get("snapshot")
    if not isinstance(raw_snapshot, str) or not raw_snapshot:
        raise UpdateError("active interrupted transaction has no rollback snapshot")
    try:
        snapshot = Path(raw_snapshot).resolve(strict=True)
        snapshot.relative_to(_owned_snapshot_root())
    except (OSError, ValueError) as exc:
        raise UpdateError("interrupted transaction snapshot is missing or outside the updater snapshot root") from exc
    metadata = _validate_snapshot(snapshot, prior_sha)
    backup_ref = metadata["backup_ref"]
    if _git("rev-parse", backup_ref, check=False) != prior_sha:
        raise UpdateError("interrupted transaction rollback ref does not resolve to its recorded prior source")

    _transaction("ROLLING_BACK", current_sha=prior_sha, candidate_sha=candidate_sha,
                 snapshot=str(snapshot), failure="recovered after interrupted activation",
                 environment_mutation_started=mutation_started)
    rollback = _rollback(snapshot, prior_sha)
    final_phase = "ROLLED_BACK" if rollback.get("ok") else "ROLLBACK_FAILED"
    _record_snapshot(snapshot, rollback=rollback, status=final_phase)
    _transaction(final_phase, current_sha=prior_sha, candidate_sha=candidate_sha,
                 snapshot=str(snapshot), failure=rollback.get("detail"),
                 environment_mutation_started=mutation_started)
    result = {"ok": bool(rollback.get("ok")), "status": final_phase,
              "detail": rollback.get("detail", "")}
    if rollback.get("ok") and mutation_started:
        return _environment_recovery_result(
            state, result, "update process stopped after Python/Node package mutation started")
    return result


def recover_interrupted_transaction() -> dict[str, Any]:
    """Serialize recovery with any active updater transaction."""
    with _transaction_lock():
        return _recover_interrupted_transaction()


def _create_snapshot(current: dict[str, Any]) -> Path:
    """Capture the reversible part of the current installation.

    Git owns tracked source, so the backup ref is the authoritative source
    snapshot.  The ignored user configuration is copied separately. Models,
    environments, outputs, and project data are intentionally not copied: an
    active persisted job blocks admission and those artifacts need their own
    future content-addressed backup contract.
    """
    sha = str(current.get("sha") or "")
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise UpdateError("cannot snapshot an invalid current commit SHA")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    snapshot = _owned_snapshot_root() / f"{stamp}-{sha[:12]}"
    snapshot.mkdir(parents=True, exist_ok=False)
    backup_ref = f"refs/roop-update-backups/{stamp}-{sha[:12]}"
    _run(["git", "update-ref", backup_ref, sha])
    files: dict[str, Any] = {}
    absent_files: list[str] = []
    config = ROOT / "app" / "config.yaml"
    if config.is_file():
        _atomic_copy(config, snapshot / "config.yaml")
        files["app/config.yaml"] = {
            "sha256": _sha256_file(config),
            "snapshot": "config.yaml",
        }
    else:
        absent_files.append("app/config.yaml")
    registry = ROOT / "app" / "artifact_registry.json"
    metadata = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "SNAPSHOT_READY",
        "rights_registry_sha256": _sha256_lf(registry) if registry.is_file() else None,
        "prior_commit": sha,
        "backup_ref": backup_ref,
        "current_identity": current,
        "files": files,
        "absent_files": absent_files,
        "artifacts_not_copied": [
            "app/env",
            "app/models",
            "app/output",
            "app/projects",
            "app/queue.json",
        ],
        "artifact_policy": "active work is admission-blocking; model, environment, output, and project content are not rollback-copied",
    }
    _atomic_json(snapshot / "snapshot.json", metadata)
    return snapshot


def _record_snapshot(snapshot: Path, **values: Any) -> None:
    metadata_path = snapshot / "snapshot.json"
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise UpdateError(f"snapshot metadata could not be reopened: {exc}") from exc
    metadata.update(values)
    _atomic_json(metadata_path, metadata)


def _run_health(source_root: Path, data_root: Path, skip_launch: bool = False) -> dict[str, Any]:
    script = source_root / "app" / "update_health.py"
    if not script.is_file():
        return {"healthy": False, "checks": [{
            "name": "health-worker",
            "ok": False,
            "detail": f"health worker is missing: {script}",
        }]}
    command = [sys.executable, str(script), "--source-root", str(source_root),
               "--data-root", str(data_root), "--json"]
    if skip_launch:
        command.append("--skip-launch")
    result = _run(command, cwd=source_root, check=False, timeout=HEALTH_TIMEOUT_SECONDS)
    try:
        report = json.loads(result.stdout)
        if not isinstance(report, dict):
            raise ValueError("health worker returned a non-object JSON value")
    except (ValueError, json.JSONDecodeError) as exc:
        report = {"healthy": False, "checks": [{
            "name": "health-worker",
            "ok": False,
            "detail": f"health worker returned invalid JSON: {exc}",
            "stdout": result.stdout[-4000:],
        }]}
    report["returncode"] = result.returncode
    if result.stderr:
        report["stderr"] = result.stderr[-12000:]
    report["stdout"] = result.stdout[-12000:]
    if result.returncode != 0:
        report["healthy"] = False
    return report


def _stage_candidate(reference: str, candidate_sha: str, data_root: Path) -> dict[str, Any]:
    """Validate a candidate checkout before changing the active worktree."""
    if (not isinstance(candidate_sha, str) or not re.fullmatch(r"[0-9a-f]{40}", candidate_sha)
            or reference != candidate_sha):
        raise UpdateError("candidate staging requires the immutable candidate commit SHA")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    staging_root = _owned_staging_root()
    staging = staging_root / f"{stamp}-{candidate_sha[:12]}"
    if staging.is_symlink() or staging.exists():
        raise UpdateError(f"staging directory already exists: {staging}")
    _run(["git", "worktree", "add", "--detach", str(staging), reference], timeout=180)
    try:
        if staging.is_symlink():
            raise UpdateError("candidate staging checkout is a symlink")
        try:
            staging.resolve(strict=True).relative_to(staging_root)
        except (OSError, ValueError) as exc:
            raise UpdateError("candidate staging checkout escaped the owned staging root") from exc
        diff_check = _run(["git", "diff", "--check", str(_git("rev-parse", "HEAD")), candidate_sha],
                          check=False, timeout=180)
        if diff_check.returncode:
            raise UpdateError(f"candidate diff has whitespace errors: {diff_check.stderr or diff_check.stdout}")
        if _run(["git", "rev-parse", "HEAD"], cwd=staging).stdout.strip() != candidate_sha:
            raise UpdateError("staged checkout does not match the immutable candidate commit SHA")
        health_worker = staging / "app" / "update_health.py"
        if not health_worker.is_file():
            raise UpdateError("candidate does not contain the required runtime health worker")
        compile_check = _run([sys.executable, "-m", "compileall", "-q", str(staging / "app")],
                             cwd=staging, check=False, timeout=180)
        if compile_check.returncode:
            raise UpdateError(f"candidate Python compilation failed: {compile_check.stderr or compile_check.stdout}")
        health = _run_health(staging, data_root, skip_launch=True)
        if not health.get("healthy"):
            raise UpdateError("staged candidate failed pre-activation runtime checks")
        return {"staging": str(staging), "health": health}
    finally:
        removed = _run(["git", "worktree", "remove", "--force", str(staging)], check=False, timeout=180)
        if removed.returncode and staging.exists() and not staging.is_symlink():
            # The directory is an updater-owned temporary checkout.  Never
            # remove a path outside STAGING_ROOT if Git left it behind.
            try:
                staging.resolve().relative_to(staging_root)
                shutil.rmtree(staging)
            except (OSError, ValueError):
                pass


def _rollback(snapshot: Path, prior_sha: str) -> dict[str, Any]:
    """Restore tracked source and the copied config, then re-health-check it."""
    metadata = _validate_snapshot(snapshot, prior_sha)
    tracked_changes = _git("status", "--porcelain", "--untracked-files=no", check=False)
    if tracked_changes:
        return {"ok": False,
                "detail": "tracked files changed during failure; refusing destructive rollback",
                "tracked_changes": tracked_changes}
    _run(["git", "reset", "--hard", prior_sha], timeout=180)
    head = _git("rev-parse", "HEAD")
    if head != prior_sha:
        return {"ok": False, "detail": f"rollback stopped at unexpected commit {head}"}
    config_record = (metadata.get("files") or {}).get("app/config.yaml")
    config = ROOT / "app" / "config.yaml"
    config_warning = None
    if config_record and (snapshot / str(config_record.get("snapshot"))).is_file():
        if config.is_file() and _sha256_file(config) != config_record.get("sha256"):
            config_warning = "configuration changed during the transaction and was not overwritten"
        else:
            _atomic_copy(snapshot / str(config_record["snapshot"]), config)
    elif "app/config.yaml" in (metadata.get("absent_files") or []) and config.exists():
        default_config = ROOT / "app" / "default_config.yaml"
        if default_config.is_file() and _sha256_file(config) == _sha256_file(default_config):
            config.unlink()
        else:
            config_warning = "configuration appeared during the transaction and was not removed"
    registry = ROOT / "app" / "artifact_registry.json"
    recorded = metadata.get("rights_registry_sha256")
    if recorded and (not registry.is_file() or _sha256_lf(registry) != recorded):
        config_warning = "rights registry does not match the snapshot after rollback"
    health = _run_health(ROOT, ROOT, skip_launch=False)
    ok = bool(health.get("healthy")) and not config_warning
    return {"ok": ok, "detail": config_warning or "prior source and configuration restored",
            "health": health, "head": head}


def _apply_locked() -> int:
    try:
        previous = _read_transaction()
        if previous and previous.get("phase") == "POST_UPDATE_STEPS":
            print("[update] FAIL a prior update is waiting for Pinokio post-update steps; run recovery before retrying")
            return 3
        recovery = _recover_interrupted_transaction()
        if not recovery.get("ok"):
            print(f"[update] FAIL interrupted transaction recovery is incomplete: "
                  f"{recovery.get('detail', recovery.get('status', 'unknown failure'))}")
            return 3
        report = check()
    except Exception as exc:
        print(f"[update] FAIL updater preflight could not complete: {exc}")
        return 3
    if not isinstance(report, dict):
        print("[update] FAIL updater preflight returned malformed compatibility data")
        return 3
    print(_text_report(report))
    if not report.get("available"):
        if report.get("classification") == "SAFE":
            current = report.get("current") or {}
            current_sha = current.get("sha") if isinstance(current, dict) else None
            # Pinokio reinstalls packages after this even with no new source,
            # so waiting work and local edits block it like a real update.
            blockers = list(current.get("active_work") or []) if isinstance(current, dict) else []
            if isinstance(current, dict) and current.get("dirty"):
                blockers.append("tracked files have local changes")
            if blockers:
                print("[update] FAIL nothing was changed: " + "; ".join(str(item) for item in blockers))
                return 2
            if not isinstance(current_sha, str) or not re.fullmatch(r"[0-9a-f]{40}", current_sha):
                print("[update] FAIL current source identity is unavailable; no-op post-update transaction was not created")
                return 3
            snapshot: Path | None = None
            try:
                # Pinokio still refreshes Python dependencies and rebuilds the
                # clients after `apply`. Represent an already-current source
                # as a real, snapshot-backed post-update transaction so those
                # steps and their final health gate have a valid lifecycle.
                _transaction("SNAPSHOTTING", current_sha=current_sha,
                             candidate_sha=current_sha, no_source_update=True)
                snapshot = _create_snapshot(current)
                _record_snapshot(snapshot, status="NO_SOURCE_UPDATE_POST_STEPS_PENDING")
                _transaction("POST_UPDATE_STEPS", current_sha=current_sha,
                             candidate_sha=current_sha, snapshot=str(snapshot),
                             active_sha=current_sha, no_source_update=True,
                             detail="source was current; Pinokio dependency/UI steps are pending")
            except Exception as exc:
                try:
                    _transaction("FAILED", current_sha=current_sha,
                                 candidate_sha=current_sha,
                                 snapshot=str(snapshot) if snapshot else None,
                                 no_source_update=True, failure=str(exc))
                except Exception as transaction_exc:
                    _swallowed("update_manager.py:no-op transaction failure", transaction_exc,
                               "fallback continued")
                print(f"[update] FAIL no-op post-update transaction could not be recorded: {exc}")
                return 3
            print("Source is already current; Pinokio dependency/UI steps remain pending.")
            return 0
        print("[update] FAIL no manifest-gated update candidate is available")
        return 2
    if report.get("classification") != "SAFE":
        print(f"[update] FAIL candidate is not admitted: {report.get('classification', 'UNVERIFIED')}")
        return 2
    if report.get("publisher_authentication") != "VERIFIED":
        reason = report.get("publisher_authentication_reason") or "trusted publisher signature/origin proof is missing"
        print(f"[update] FAIL publisher authentication is unverified: {reason}")
        return 2
    candidate_sha = report.get("candidate_sha")
    if not isinstance(candidate_sha, str) or not re.fullmatch(r"[0-9a-f]{40}", candidate_sha):
        print("[update] FAIL no update installed: immutable candidate SHA is unavailable")
        return 2
    reference = candidate_sha
    current = report.get("current") or {}
    prior_sha = str(current.get("sha") or "")
    snapshot: Path | None = None
    activated = False
    phase = "PREFLIGHT"
    try:
        _transaction(phase, current_sha=prior_sha, candidate_sha=candidate_sha)
        pre_health = _run_health(ROOT, ROOT, skip_launch=False)
        if not pre_health.get("healthy"):
            failure_dir = SNAPSHOT_ROOT / f"failed-preflight-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
            failure_dir.mkdir(parents=True, exist_ok=True)
            _atomic_json(failure_dir / "health.json", pre_health)
            _transaction("FAILED", failure=str(failure_dir / "health.json"),
                         reason="prior installation did not pass health validation")
            print("[update] FAIL update not installed: the prior installation is not healthy; diagnostics were captured at "
                  f"{failure_dir / 'health.json'}.")
            return 3
        phase = "SNAPSHOTTING"
        _transaction(phase, current_sha=prior_sha, candidate_sha=candidate_sha)
        snapshot = _create_snapshot(current)
        _transaction("STAGING", current_sha=prior_sha,
                     candidate_sha=candidate_sha, snapshot=str(snapshot))
        staged = _stage_candidate(candidate_sha, candidate_sha, ROOT)
        _record_snapshot(snapshot, staged_health=staged["health"])
        _transaction("ACTIVATING", current_sha=prior_sha,
                     candidate_sha=candidate_sha, snapshot=str(snapshot))
        if _git("rev-parse", "HEAD") != prior_sha or _git("status", "--porcelain", "--untracked-files=no"):
            raise UpdateError("active checkout changed while the candidate was being staged")
        _run(["git", "merge", "--ff-only", candidate_sha])
        activated = True
        if _git("rev-parse", "HEAD") != candidate_sha:
            raise UpdateError("activated checkout does not match the immutable candidate commit SHA")
        _transaction("POST_UPDATE_HEALTH", current_sha=prior_sha,
                     candidate_sha=candidate_sha, snapshot=str(snapshot))
        post_health = _run_health(ROOT, ROOT, skip_launch=False)
        _record_snapshot(snapshot, post_health=post_health,
                         status="SOURCE_HEALTHY_POST_STEPS_PENDING" if post_health.get("healthy") else "POST_UPDATE_FAILED")
        if not post_health.get("healthy"):
            raise UpdateError("post-update runtime health validation failed")
        _transaction("POST_UPDATE_STEPS", current_sha=prior_sha,
                     candidate_sha=candidate_sha, snapshot=str(snapshot),
                     active_sha=_git("rev-parse", "HEAD"),
                     detail="Pinokio dependency and UI build steps are still pending")
    except Exception as exc:
        detail = str(exc)
        rollback = None
        if snapshot is not None:
            try:
                current_head = _git("rev-parse", "HEAD", check=False)
                if activated or current_head != prior_sha:
                    _transaction("ROLLING_BACK", current_sha=prior_sha,
                                 candidate_sha=candidate_sha, snapshot=str(snapshot),
                                 failure=detail)
                    rollback = _rollback(snapshot, prior_sha)
                    _record_snapshot(snapshot, rollback=rollback,
                                    status="ROLLED_BACK" if rollback.get("ok") else "ROLLBACK_FAILED")
                    _transaction("ROLLED_BACK" if rollback.get("ok") else "ROLLBACK_FAILED",
                                 current_sha=prior_sha, candidate_sha=report.get("candidate_sha"),
                                 snapshot=str(snapshot), failure=detail)
                else:
                    _record_snapshot(snapshot, failure=detail, status="FAILED_BEFORE_ACTIVATION")
                    _transaction("FAILED", current_sha=prior_sha,
                                 candidate_sha=candidate_sha,
                                 snapshot=str(snapshot), failure=detail)
            except Exception as rollback_exc:
                _swallowed("update_manager.py:832", rollback_exc, "fallback continued")
                rollback = {"ok": False, "detail": f"rollback failed: {rollback_exc}"}
                try:
                    _record_snapshot(snapshot, rollback=rollback, status="ROLLBACK_FAILED")
                    _transaction("ROLLBACK_FAILED", current_sha=prior_sha,
                                 candidate_sha=candidate_sha, snapshot=str(snapshot),
                                 failure=detail)
                except Exception as _degrade_error:
                    _swallowed("update_manager.py:839", _degrade_error, "fallback continued")
                    pass
        else:
            try:
                _transaction("FAILED", current_sha=prior_sha,
                             candidate_sha=candidate_sha, failure=detail)
            except Exception as transaction_exc:
                _swallowed("update_manager.py:946", transaction_exc, "fallback continued")
        print(f"[update] FAIL update failed: {detail}. Diagnostics and transaction state were captured.")
        if rollback is not None:
            print(f"Rollback: {'succeeded' if rollback.get('ok') else 'FAILED'} — {rollback.get('detail')}")
        return 3
    print("Update source applied and runtime health validated; Pinokio dependency/UI steps remain pending. "
          "Publisher authenticity is UNVERIFIED; dependencies and models were not changed by the source transaction.")
    return 0


def apply() -> int:
    try:
        with _transaction_lock():
            return _apply_locked()
    except Exception as exc:
        print(f"[update] FAIL updater transaction could not start safely: {exc}")
        return 3


def post_update_mutation_started() -> int:
    """Durably fence runtime before the first Python/Node package mutation."""
    try:
        with _transaction_lock():
            state = _read_transaction()
            if state and state.get("phase") == "POST_UPDATE_MUTATION":
                print("[update] STEP_OK post_update_mutation_started", flush=True)
                return 0
            if not state or state.get("phase") != "POST_UPDATE_STEPS":
                raise UpdateError("package mutation has no pending source update transaction")
            prior_sha = state.get("current_sha")
            candidate_sha = state.get("candidate_sha")
            snapshot_value = state.get("snapshot")
            if (not isinstance(prior_sha, str) or not re.fullmatch(r"[0-9a-f]{40}", prior_sha)
                    or not isinstance(candidate_sha, str) or not re.fullmatch(r"[0-9a-f]{40}", candidate_sha)
                    or not isinstance(snapshot_value, str)):
                raise UpdateError("pending source update transaction identity is malformed")
            snapshot = Path(snapshot_value).resolve(strict=True)
            snapshot.relative_to(_owned_snapshot_root())
            _validate_snapshot(snapshot, prior_sha)
            if _git("rev-parse", "HEAD") != candidate_sha:
                raise UpdateError("active checkout moved before dependency installation")
            _transaction("POST_UPDATE_MUTATION", current_sha=prior_sha,
                         candidate_sha=candidate_sha, snapshot=str(snapshot),
                         active_sha=candidate_sha, environment_mutation_started=True,
                         detail="Pinokio package/UI mutation has started")
    except Exception as exc:
        print(f"[update] FAIL package mutation could not be safely recorded: {exc}", flush=True)
        return 3
    print("[update] STEP_OK post_update_mutation_started", flush=True)
    return 0


def _environment_recovery_result(state: dict[str, Any], result: dict[str, Any], failure: str) -> dict[str, Any]:
    """Record that source rollback cannot restore package-manager mutations."""
    if not result.get("ok"):
        return result
    snapshot_value = state.get("snapshot")
    if not isinstance(snapshot_value, str):
        return {"ok": False, "status": "RECOVERY_REQUIRED",
                "detail": "source rollback succeeded but its snapshot identity is unavailable"}
    snapshot = Path(snapshot_value).resolve(strict=True)
    snapshot.relative_to(_owned_snapshot_root())
    _record_snapshot(snapshot,
                     environment_rollback="NOT_PERFORMED",
                     environment_recovery="REINSTALL_OR_REPAIR_REQUIRED",
                     status="RECOVERY_REQUIRED")
    _transaction("RECOVERY_REQUIRED",
                 current_sha=state.get("current_sha"), candidate_sha=state.get("candidate_sha"),
                 snapshot=str(snapshot), failure=failure,
                 source_rollback="SUCCEEDED",
                 environment_rollback="NOT_PERFORMED",
                 recovery_action=("rerun the trusted Pinokio install/repair flow, confirm InstallState READY, "
                                  "then run `python update_manager.py repair-complete` to verify health and clear the fence"))
    return {"ok": False, "status": "RECOVERY_REQUIRED",
            "detail": "source rolled back; Python/Node environment changes were not rolled back; trusted install/repair is required"}


def finalize_post_update() -> int:
    """Commit the transaction only after Pinokio dependency/UI steps succeed."""
    try:
        with _transaction_lock():
            state = _read_transaction()
            if not state or state.get("phase") not in {"POST_UPDATE_STEPS", "POST_UPDATE_MUTATION"}:
                print("[update] FAIL no pending post-update transaction can be finalized")
                return 3
            prior_sha = state.get("current_sha")
            candidate_sha = state.get("candidate_sha")
            snapshot_value = state.get("snapshot")
            if (not isinstance(prior_sha, str) or not re.fullmatch(r"[0-9a-f]{40}", prior_sha)
                    or not isinstance(candidate_sha, str) or not re.fullmatch(r"[0-9a-f]{40}", candidate_sha)
                    or not isinstance(snapshot_value, str)):
                raise UpdateError("pending post-update transaction identity is malformed")
            snapshot = Path(snapshot_value).resolve(strict=True)
            snapshot.relative_to(_owned_snapshot_root())
            _validate_snapshot(snapshot, prior_sha)
            if _git("rev-parse", "HEAD") != candidate_sha:
                raise UpdateError("active checkout moved before post-update finalization")
            health = _run_health(ROOT, ROOT, skip_launch=False)
            if not health.get("healthy"):
                _record_snapshot(snapshot, final_health=health, status="POST_UPDATE_FAILED")
                _transaction("POST_UPDATE_HEALTH", current_sha=prior_sha,
                             candidate_sha=candidate_sha, snapshot=str(snapshot),
                             environment_mutation_started=bool(state.get("environment_mutation_started")),
                             failure="post-update package/UI health check failed")
                recovery = _recover_interrupted_transaction()
                if state.get("environment_mutation_started"):
                    recovery = _environment_recovery_result(
                        state, recovery, "post-update health failed after package/UI steps")
                install_failure = _mark_install_failed("post-update health validation failed")
                print(f"[update] FAIL post-update health validation failed; rollback "
                      f"{'succeeded' if recovery.get('ok') else 'FAILED'}: {recovery.get('detail', '')}"
                      f"{install_failure or ''}")
                return 3
            _record_snapshot(snapshot, final_health=health, status="HEALTHY")
            _transaction("HEALTHY", current_sha=prior_sha, candidate_sha=candidate_sha,
                         snapshot=str(snapshot), active_sha=candidate_sha)
    except Exception as exc:
        _mark_install_failed(f"post-update finalization failed: {exc}")
        print(f"[update] FAIL post-update finalization failed: {exc}; transaction state is retained for recovery")
        return 3
    print("[update] Post-update dependencies, UI builds, and runtime health validated.")
    return 0


def repair_complete(*, if_needed: bool = False) -> int:
    """Clear RECOVERY_REQUIRED only after an explicit install repair and health proof."""
    try:
        with _transaction_lock():
            state = _read_transaction()
            if if_needed and (not state or state.get("phase") != "RECOVERY_REQUIRED"):
                return 0
            if not state or state.get("phase") != "RECOVERY_REQUIRED":
                raise UpdateError("there is no RECOVERY_REQUIRED transaction to repair")
            prior_sha = state.get("current_sha")
            if (not isinstance(prior_sha, str) or not re.fullmatch(r"[0-9a-f]{40}", prior_sha)
                    or _git("rev-parse", "HEAD") != prior_sha
                    or state.get("source_rollback") != "SUCCEEDED"):
                raise UpdateError("source rollback is not verified; restore the recorded prior source before repair-complete")
            install_state = _run([sys.executable, str(ROOT / "app" / "install_state.py"), "check"],
                                 cwd=ROOT / "app", check=False, timeout=60)
            if install_state.returncode:
                raise UpdateError("InstallState is not READY; rerun the trusted install/repair flow first")
            for build_path in (ROOT / "react-ui-v2" / "dist" / "index.html",
                               ROOT / "react-ui" / "dist" / "index.html",
                               ROOT / "react-ui-v3" / "dist" / "index.html"):
                if not build_path.is_file() or build_path.stat().st_size == 0:
                    raise UpdateError(f"verified React build is missing or empty: {build_path.relative_to(ROOT)}")
            health = _run_health(ROOT, ROOT, skip_launch=False)
            if not health.get("healthy"):
                raise UpdateError("post-repair runtime/UI health did not pass; transaction remains fenced")
            snapshot_value = state.get("snapshot")
            if isinstance(snapshot_value, str):
                snapshot = Path(snapshot_value).resolve(strict=True)
                snapshot.relative_to(_owned_snapshot_root())
                _validate_snapshot(snapshot, prior_sha)
                _record_snapshot(snapshot, repair_health=health, environment_rollback="REPAIRED_AND_VERIFIED",
                                 status="HEALTHY_AFTER_REPAIR")
            _transaction("HEALTHY", current_sha=prior_sha,
                         candidate_sha=state.get("candidate_sha"), active_sha=prior_sha,
                         snapshot=snapshot_value, recovered_from="RECOVERY_REQUIRED",
                         repair_health=health, environment_rollback="REPAIRED_AND_VERIFIED")
    except Exception as exc:
        print(f"[update] FAIL repair is not verified; runtime remains fenced: {exc}", flush=True)
        return 3
    print("[update] STEP_OK recovery_repair_verified", flush=True)
    return 0


def fail_post_update(message: str, *, environment_mutated: bool = False) -> int:
    """Truthfully report a Pinokio step failure and attempt source rollback."""
    detail = (message or "unspecified Pinokio step failure").strip()
    try:
        with _transaction_lock():
            state = _read_transaction()
            if state and state.get("phase") in {"POST_UPDATE_STEPS", "POST_UPDATE_MUTATION"}:
                _transaction("POST_UPDATE_HEALTH", current_sha=state.get("current_sha"),
                             candidate_sha=state.get("candidate_sha"), snapshot=state.get("snapshot"),
                             environment_mutation_started=bool(state.get("environment_mutation_started")),
                             failure=f"Pinokio step failed: {detail}")
                result = _recover_interrupted_transaction()
                if environment_mutated or state.get("environment_mutation_started"):
                    result = _environment_recovery_result(
                        state, result, f"Pinokio step failed after package mutation: {detail}")
                install_failure = _mark_install_failed(detail)
                environment_note = (
                    "; Python/Node environment changes were not rolled back; a trusted install/repair is required"
                    if environment_mutated else "")
                print(f"[update] FAIL Pinokio step failed ({detail}); source rollback "
                      f"{'succeeded' if result.get('status') in {'ROLLED_BACK', 'RECOVERY_REQUIRED'} else 'FAILED'}: "
                      f"{result.get('detail', '')}{environment_note}{install_failure or ''}")
                return 3
            if environment_mutated:
                # A missing or unexpected transaction phase means the package
                # state cannot be paired with a proven source snapshot. Keep a
                # durable recovery marker instead of pretending the install is
                # merely failed and ready to run.
                recovery_state = {
                    key: state.get(key) for key in ("current_sha", "candidate_sha", "snapshot")
                } if isinstance(state, dict) else {}
                _transaction("RECOVERY_REQUIRED", **recovery_state,
                             failure=f"Pinokio step failed after package mutation: {detail}",
                             source_rollback="UNAVAILABLE",
                             environment_rollback="NOT_PERFORMED",
                             recovery_action="rerun a trusted install/repair flow before starting the app")
            install_failure = _mark_install_failed(detail)
            environment_note = (
                "; Python/Node environment changes were not rolled back; a trusted install/repair is required"
                if environment_mutated else "")
            print(f"[update] FAIL Pinokio step failed ({detail}); no active source snapshot was available"
                  f"{environment_note}")
            if install_failure:
                print(install_failure)
            return 3
    except Exception as exc:
        _mark_install_failed(f"Pinokio step failed ({detail}); rollback needs recovery: {exc}")
        print(f"[update] FAIL Pinokio step failed ({detail}); rollback needs recovery: {exc}")
        return 3


def _mark_install_failed(reason: str) -> str | None:
    """Keep Pinokio readiness false whenever an update sequence has failed."""
    result = _run([sys.executable, str(ROOT / "app" / "install_state.py"), "fail",
                   "--stage", "post_update", "--reason", reason],
                  cwd=ROOT / "app", check=False, timeout=30)
    if result.returncode:
        return f"; install-state failure marker could not be recorded (exit {result.returncode})"
    return None


def ensure_default_config() -> int:
    """Apply Pinokio's first-run default config copy under the transaction lock."""
    try:
        with _transaction_lock():
            state = _read_transaction()
            if not state or state.get("phase") not in {"POST_UPDATE_STEPS", "POST_UPDATE_MUTATION"}:
                raise UpdateError("default configuration copy has no pending update transaction")
            source = ROOT / "app" / "default_config.yaml"
            destination = ROOT / "app" / "config.yaml"
            if not destination.exists() and source.is_file():
                _atomic_copy(source, destination)
    except Exception as exc:
        print(f"[update] FAIL default configuration step failed: {exc}; transaction state is retained for recovery")
        return 3
    return 0


def sync_branch() -> int:
    """Explicitly refuse the legacy ungated source-update path."""
    print("[update] FAIL sync is disabled; source updates require the manifest and publisher trust gates.")
    return 2


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "apply", "sync", "recover", "finalize",
                                             "post-fail", "post-mutation-start", "repair-complete",
                                             "ensure-default-config"))
    parser.add_argument("--json", action="store_true", dest="as_json")
    parser.add_argument("--message", default="", help="short detail for a failed Pinokio post-update step")
    parser.add_argument("--environment-mutated", action="store_true",
                        help="the failed post-update step may have changed Python/Node environments")
    parser.add_argument("--if-needed", action="store_true",
                        help="repair-complete: succeed quietly when no update is waiting for a repair")
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command == "sync":
        return sync_branch()
    if args.command == "recover":
        try:
            result = recover_interrupted_transaction()
        except Exception as exc:
            print(f"[update] FAIL recovery could not complete: {exc}")
            return 3
        if not result.get("ok"):
            print(f"[update] FAIL recovery needs attention: {result.get('detail', result.get('status'))}")
            return 3
        print(f"[update] Recovery status: {result.get('status')}")
        return 0
    if args.command == "finalize":
        return finalize_post_update()
    if args.command == "post-mutation-start":
        return post_update_mutation_started()
    if args.command == "repair-complete":
        return repair_complete(if_needed=args.if_needed)
    if args.command == "post-fail":
        return fail_post_update(args.message, environment_mutated=args.environment_mutated)
    if args.command == "ensure-default-config":
        return ensure_default_config()
    report = check() if args.command == "check" else None
    if args.command == "check":
        print(json.dumps(report, indent=2, sort_keys=True) if args.as_json else _text_report(report))
        return 0 if report.get("classification") == "SAFE" else 2
    return apply()


if __name__ == "__main__":
    raise SystemExit(main())
