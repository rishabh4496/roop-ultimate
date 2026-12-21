#!/usr/bin/env python3
"""Non-destructive legacy ``.fsz`` -> ``.fsz3d`` (2D wrapper) migrator (P1E).

Defaults to ``--dry-run``. Writes only with explicit ``--apply``.
When 3D geometry is unqualified (the only mode here), emits a valid 2D
``.fsz3d`` ZIP preserving root PNGs and optional ``metadata.json`` alongside a
canonical ``manifest.json`` declaring ``geometry_tier: "none"`` and
``scope: "local-only"`` — never fabricated 3D data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import ntpath
import os
import shutil
import stat
import struct
import sys
import tempfile
import time
import unicodedata
import uuid
import zipfile
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from roop.recognition_registry import get_model_spec  # noqa: E402  (stdlib-only)
from update_lock import try_acquire_activity_lease  # noqa: E402  (stdlib-only)

MANIFEST_MEMBER = "manifest.json"
LEGACY_MANIFEST_MEMBER = "fsz3d_manifest.json"
LEGACY_METADATA_MEMBER = "metadata.json"
BACKUP_DIR_NAME = "_backup_v2"
STATE_FILE_NAME = ".fsz3d_migration_state.json"
TEMP_PREFIX = ".tmp_fsz3d_"

SCHEMA_VERSION = "roop.fsz3d/v3"
STATE_SCHEMA_VERSION = "fsz3d-migration-state/v1"
ARCHIVE_FORMAT = "roop.fsz3d"
SCOPE = "local-only"
GEOMETRY_TIER = "none"
EMBEDDING_MODEL_ID = "default"
EMBEDDING_OUTPUT_DIM = 512
MIGRATOR_ID = "scripts/migrate_facesets_to_fsz3d.py"
MIGRATOR_VERSION = "1.1.0"

CONFIG_FINGERPRINT = json.dumps(
    {
        "geometry_tier": GEOMETRY_TIER,
        "mode": "wrapper_2d",
        "artifact_hashes": [],
        "preprocess_hash": "none",
        "embedding_namespace": {
            "model_id": EMBEDDING_MODEL_ID,
            "output_dim": EMBEDDING_OUTPUT_DIM,
        },
    },
    sort_keys=True,
    separators=(",", ":"),
)

# Disk reservation overhead: 1 MiB floor + 10% of planned backup+temp bytes.
MIN_SAFETY_MARGIN_BYTES = 1024 * 1024
SAFETY_MARGIN_RATIO = 0.10
MANIFEST_OVERHEAD_BYTES = 65536
MAX_UNCOMPRESSED_ARCHIVE_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB safety cap
MAX_COMPRESSED_ARCHIVE_BYTES = 512 * 1024 * 1024
MAX_ARCHIVE_MEMBERS = 1024
MAX_MEMBER_BYTES = 64 * 1024 * 1024
MAX_MANIFEST_BYTES = 1024 * 1024
MAX_STATE_BYTES = 64 * 1024 * 1024  # about 750 bytes per faceset, never pruned
MAX_ARCHIVE_RATIO = 1000.0
MAX_CENTRAL_DIRECTORY_BYTES = 16 * 1024 * 1024
MAX_MEMBER_NAME_CHARS = 4096
MAX_MEMBER_PATH_DEPTH = 32

_TEMP_SUFFIXES = (".tmp", ".part", ".swp", ".bak", ".partial")
_REPARSE_ATTR = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _norm(path: str | Path) -> str:
    return os.path.normcase(os.path.abspath(str(path)))


def is_reparse_or_link(path: Path) -> bool:
    """Return True if *path* is a symlink, junction, or Windows reparse point."""
    try:
        if os.path.islink(path):
            return True
        if hasattr(os.path, "isjunction") and os.path.isjunction(path):
            return True
        st = os.lstat(path)
    except OSError:
        return False
    if stat.S_ISLNK(st.st_mode):
        return True
    if getattr(st, "st_file_attributes", 0) & _REPARSE_ATTR:
        return True
    return False


def is_within_root(path: Path, root_real: Path) -> bool:
    """Verify realpath of *path* stays strictly inside *root_real*."""
    cand = os.path.normcase(os.path.realpath(str(path)))
    base = os.path.normcase(str(root_real))
    return cand == base or cand.startswith(base + os.sep)


def _check_no_link_ancestors(path: Path) -> None:
    """Reject a path if any existing component is a link or non-directory parent."""
    absolute = Path(os.path.abspath(str(path)))
    chain: List[Path] = []
    current = absolute
    while True:
        chain.append(current)
        if current.parent == current:
            break
        current = current.parent
    for component in reversed(chain):
        try:
            info = os.lstat(str(component))
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise ValueError(f"Cannot inspect path component: {component}") from exc
        if is_reparse_or_link(component):
            raise ValueError(f"Refusing path through symlink/junction/reparse point: {component}")
        if component != absolute and not stat.S_ISDIR(info.st_mode):
            raise ValueError(f"Path parent is not a directory: {component}")


def _canonical_json(value: Any) -> bytes:
    """Serialize exactly as the FaceSet V3 reader does."""
    return json.dumps(
        value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def _preflight_zip_directory(path: Path) -> int:
    """Bound ZIP central-directory parsing before ``ZipFile`` allocates its table."""
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise ValueError("archive_stat_error") from exc
    if size < 22 or size > MAX_COMPRESSED_ARCHIVE_BYTES:
        raise ValueError("archive_size_limit")
    tail_size = min(size, 22 + 65535)
    with open(path, "rb") as fh:
        fh.seek(size - tail_size)
        tail = fh.read(tail_size)
    signature = b"PK\x05\x06"
    pos = tail.rfind(signature)
    if pos < 0 or pos + 22 > len(tail):
        raise ValueError("invalid_zip_directory")
    comment_size = struct.unpack_from("<H", tail, pos + 20)[0]
    if pos + 22 + comment_size != len(tail):
        raise ValueError("invalid_zip_directory")
    (_signature, disk, directory_disk, entries_on_disk, entry_count,
     directory_size, directory_offset, _comment_size) = struct.unpack_from(
        "<4s4H2LH", tail, pos
    )
    if disk or directory_disk or entries_on_disk != entry_count:
        raise ValueError("unsupported_multidisk_zip")
    if entry_count == 0xFFFF or directory_size == 0xFFFFFFFF or directory_offset == 0xFFFFFFFF:
        raise ValueError("zip64_not_supported")
    if entry_count > MAX_ARCHIVE_MEMBERS:
        raise ValueError("archive_member_count_limit")
    if directory_size > MAX_CENTRAL_DIRECTORY_BYTES:
        raise ValueError("archive_directory_size_limit")
    eocd_absolute = size - tail_size + pos
    if directory_offset > eocd_absolute or directory_size > eocd_absolute - directory_offset:
        raise ValueError("invalid_zip_directory")
    return entry_count


def _safe_zip_member(info: zipfile.ZipInfo) -> Tuple[Tuple[str, ...], bool, str]:
    """Validate a portable ZIP member path and reject links/special-file entries."""
    name = getattr(info, "orig_filename", info.filename)
    if (not isinstance(name, str) or not name or len(name) > MAX_MEMBER_NAME_CHARS
            or "\\" in name or any(ord(c) < 0x20 or ord(c) == 0x7F for c in name)):
        raise ValueError("unsafe_member_name")
    drive, _ = ntpath.splitdrive(name)
    if name.startswith("/") or drive or ":" in name:
        raise ValueError("unsafe_member_name")
    trailing_separator = name.endswith("/")
    raw_parts = name[:-1].split("/") if trailing_separator else name.split("/")
    if (not raw_parts or len(raw_parts) > MAX_MEMBER_PATH_DEPTH
            or any(part in ("", ".", "..") for part in raw_parts)):
        raise ValueError("unsafe_member_name")
    for part in raw_parts:
        if (part.endswith((".", " ")) or any(c in part for c in '<>"|?*')
                or len(part.encode("utf-16-le", errors="surrogatepass")) // 2 > 255):
            raise ValueError("unsafe_member_name")
        base = part.split(".", 1)[0].rstrip(" .").casefold()
        if (base in {"con", "prn", "aux", "nul"}
                or base in {f"com{i}" for i in range(1, 10)}
                or base in {f"lpt{i}" for i in range(1, 10)}):
            raise ValueError("unsafe_member_name")

    mode = (info.external_attr >> 16) & 0xFFFF
    mode_type = stat.S_IFMT(mode)
    dos_attributes = info.external_attr & 0xFFFF
    if (dos_attributes & (_REPARSE_ATTR | getattr(stat, "FILE_ATTRIBUTE_DEVICE", 0x40))
            or mode_type not in (0, stat.S_IFREG, stat.S_IFDIR)):
        raise ValueError("unsafe_member_type")
    declared_directory = mode_type == stat.S_IFDIR or bool(dos_attributes & 0x10)
    if (trailing_separator and mode_type == stat.S_IFREG
            or not trailing_separator and declared_directory):
        raise ValueError("unsafe_member_type")
    is_directory = trailing_separator or declared_directory
    if is_directory and info.file_size:
        raise ValueError("unsafe_member_type")
    if not is_directory and os.path.splitext(raw_parts[-1])[1].casefold() in {
        ".bat", ".cmd", ".com", ".dll", ".dylib", ".exe", ".msi", ".pif",
        ".ps1", ".py", ".pyc", ".pyo", ".scr", ".sh", ".so", ".vbs",
        ".pkl", ".pickle",
    }:
        raise ValueError("unsafe_member_type")
    if info.flag_bits & 0x1:
        raise ValueError("encrypted_member")
    if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
        raise ValueError("unsupported_compression")
    if info.file_size < 0 or info.compress_size < 0:
        raise ValueError("invalid_member_size")
    if info.file_size > MAX_MEMBER_BYTES:
        raise ValueError("member_size_limit")
    if info.file_size and info.file_size / max(info.compress_size, 1) > MAX_ARCHIVE_RATIO:
        raise ValueError("member_ratio_limit")
    key = "/".join(unicodedata.normalize("NFC", p).casefold() for p in raw_parts)
    return tuple(raw_parts), is_directory, key


def _validated_zip_infos(zf: zipfile.ZipFile, expected_count: int) -> List[zipfile.ZipInfo]:
    infos = zf.infolist()
    if len(infos) != expected_count or len(infos) > MAX_ARCHIVE_MEMBERS:
        raise ValueError("archive_member_count_mismatch")
    seen: Dict[str, str] = {}
    total_uncompressed = 0
    for info in infos:
        parts, is_directory, key = _safe_zip_member(info)
        if key in seen:
            raise ValueError(f"duplicate_or_ambiguous_member:{info.filename}")
        for depth in range(1, len(parts)):
            ancestor_key = "/".join(unicodedata.normalize("NFC", p).casefold() for p in parts[:depth])
            if seen.get(ancestor_key) == "file":
                raise ValueError(f"member_nested_under_file:{info.filename}")
        if not is_directory and any(existing.startswith(key + "/") for existing in seen):
            raise ValueError(f"member_conflicts_with_nested_path:{info.filename}")
        seen[key] = "directory" if is_directory else "file"
        total_uncompressed += info.file_size
        if total_uncompressed > MAX_UNCOMPRESSED_ARCHIVE_BYTES:
            raise ValueError("archive_uncompressed_size_limit")
    return infos


def _read_zip_member_bounded(
    zf: zipfile.ZipFile, info: zipfile.ZipInfo, *, max_bytes: int = MAX_MEMBER_BYTES
) -> bytes:
    if info.file_size < 0 or info.file_size > max_bytes:
        raise ValueError(f"member_size_limit:{info.filename}")
    chunks: List[bytes] = []
    total = 0
    with zf.open(info, "r") as fh:
        while True:
            chunk = fh.read(min(1024 * 1024, max_bytes - total + 1))
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(f"member_read_limit:{info.filename}")
            chunks.append(chunk)
    if total != info.file_size:
        raise ValueError(f"member_declared_size_mismatch:{info.filename}")
    return b"".join(chunks)


def sha256_file(path: Path) -> Tuple[str, int]:
    """Stream SHA-256 digest and byte count for a regular file."""
    h = hashlib.sha256()
    size = 0
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
            size += len(chunk)
    return h.hexdigest(), size


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def make_idempotence_key(source_sha256: str) -> str:
    payload = f"{source_sha256}|{SCHEMA_VERSION}|{SCOPE}|{CONFIG_FINGERPRINT}"
    return sha256_bytes(payload.encode("utf-8"))


def _fsync_file(fh: Any) -> None:
    fh.flush()
    os.fsync(fh.fileno())


def atomic_write_json(path: Path, data: Dict[str, Any]) -> None:
    """Atomically write JSON to *path* on the same filesystem."""
    _check_no_link_ancestors(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _check_no_link_ancestors(path)
    encoded = (json.dumps(data, indent=2, sort_keys=True) + "\n").encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent),
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(encoded)
            _fsync_file(fh)
        _check_no_link_ancestors(path)
        for delay in (0.05, 0.1, 0.2, 0.4, 0.8, None):
            try:
                os.replace(tmp_name, str(path))
                break
            except PermissionError:  # Windows: another process is reading the file right now
                if delay is None:
                    raise
                time.sleep(delay)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def validate_root_dir(raw_dir: str) -> Path:
    """Validate ``--dir`` exists, is a real directory, and is not a link/junction."""
    path = Path(raw_dir)
    _check_no_link_ancestors(path)
    if not os.path.lexists(str(path)):
        raise ValueError(f"Directory does not exist: {raw_dir}")
    if is_reparse_or_link(path):
        raise ValueError(f"Refusing symlink/junction/reparse root directory: {raw_dir}")
    if not path.is_dir():
        raise ValueError(f"Path is not a directory: {raw_dir}")
    real = Path(os.path.realpath(str(path)))
    if _norm(real) != _norm(path):
        raise ValueError(f"Root directory resolves through a link/redirect: {raw_dir} -> {real}")
    return real


def _is_hidden_or_temp(name: str) -> bool:
    low = name.lower()
    if name.startswith(".") or name.startswith("~"):
        return True
    if any(low.endswith(sfx) for sfx in _TEMP_SUFFIXES):
        return True
    if ".tmp." in low:
        return True
    return False


def _is_backup_name(name: str) -> bool:
    low = name.lower()
    return BACKUP_DIR_NAME in low or ".backup_v2" in low


def _is_safe_member_name(name: str) -> bool:
    if not isinstance(name, str) or not name:
        return False
    try:
        _safe_zip_member(zipfile.ZipInfo(name))
    except ValueError:
        return False
    return True


def _foreign_recognition_space(metadata: Dict[str, Any]) -> bool:
    """True when the archive records a recognition space other than the one the manifest claims."""
    blocks = [metadata]
    sources = metadata.get("sources")
    if isinstance(sources, list):
        blocks += [s.get("identity") for s in sources if isinstance(s, dict)]
    allowed = (None, get_model_spec(EMBEDDING_MODEL_ID).embedding_space_id)
    return any(isinstance(b, dict) and b.get("embedding_space_id") not in allowed for b in blocks)


def inspect_legacy_fsz(path: Path) -> Tuple[bool, str, Dict[str, Any]]:
    """Validate a legacy ``.fsz`` ZIP archive without modifying it."""
    try:
        _check_no_link_ancestors(path)
        if not zipfile.is_zipfile(str(path)):
            return False, "invalid_zip", {}
        expected_count = _preflight_zip_directory(path)
        with zipfile.ZipFile(str(path), "r") as zf:
            infos = zf.infolist()
            if len(infos) != expected_count:
                return False, "archive_member_count_mismatch", {}
            for info in infos:
                try:
                    _safe_zip_member(info)
                except ValueError as exc:
                    if str(exc) in {
                        "member_size_limit", "member_ratio_limit", "encrypted_member",
                        "unsupported_compression", "invalid_member_size",
                    }:
                        return False, str(exc), {}
                    return False, f"unsafe_zip_member:{info.filename}", {}
            try:
                _validated_zip_infos(zf, expected_count)
            except ValueError as exc:
                detail = str(exc)
                if detail.startswith("duplicate_or_ambiguous_member:"):
                    return False, f"duplicate_zip_member:{detail.split(':', 1)[1]}", {}
                if detail.startswith("member_nested_under_file:") or detail.startswith("member_conflicts_with_nested_path:"):
                    return False, f"conflicting_zip_path:{detail.split(':', 1)[1]}", {}
                return False, detail, {}
            root_pngs: List[str] = []
            dropped_members: List[str] = []
            has_metadata = False
            seen_names = set()
            for info in infos:
                name = info.filename
                parts, is_directory, normalized = _safe_zip_member(info)
                if is_directory:
                    continue
                if normalized in seen_names:
                    return False, f"duplicate_zip_member:{name}", {}
                seen_names.add(normalized)
                if len(parts) == 1 and normalized in {
                    MANIFEST_MEMBER.casefold(), LEGACY_MANIFEST_MEMBER.casefold()
                }:
                    return False, "reserved_manifest_collision", {}
                payload = _read_zip_member_bounded(zf, info)
                if len(parts) == 1 and name == LEGACY_METADATA_MEMBER:
                    try:
                        parsed = json.loads(payload.decode("utf-8"))
                        if not isinstance(parsed, dict):
                            return False, "invalid_metadata_json", {}
                        if _foreign_recognition_space(parsed):
                            return False, "recognition_namespace_mismatch", {}
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        return False, "invalid_metadata_json", {}
                    has_metadata = True
                elif len(parts) == 1 and name.lower().endswith(".png"):
                    root_pngs.append(name)
                else:
                    # The 2D wrapper copies only root PNGs and metadata.json; the rest stays in the backup.
                    dropped_members.append(name)
            if not root_pngs:
                return False, "no_root_png", {}
    except (OSError, ValueError, zipfile.BadZipFile, zipfile.LargeZipFile,
            RuntimeError, EOFError, zlib.error) as exc:
        return False, f"zip_error:{exc if type(exc) is ValueError else type(exc).__name__}", {}

    # The app has the last word: never convert an archive it would refuse to load.
    try:
        from roop.faceset_v2 import read_faceset_archive
    except ImportError as exc:
        raise RuntimeError(f"run this script with the app's own Python ({exc})") from exc
    try:
        read_faceset_archive(str(path))
    except (OSError, ValueError) as exc:
        return False, f"app_cannot_load:{exc}", {}

    return True, "ok", {
        "legacy_format": "v2" if has_metadata else "legacy",
        "root_pngs": sorted(root_pngs),
        "has_metadata": has_metadata,
        "uncompressed_bytes": sum(info.file_size for info in infos),
        "dropped_members": sorted(dropped_members),
    }


def inventory_directory(root_real: Path) -> Dict[str, Any]:
    """Scan *root_real* safely and classify every entry.

    Guarantees: ``discovered == len(valid) + len(invalid) + len(excluded)``.
    """
    valid: List[Dict[str, Any]] = []
    invalid: List[Dict[str, Any]] = []
    excluded: List[Dict[str, Any]] = []
    discovered = 0

    def _walk(current: Path) -> None:
        nonlocal discovered
        with os.scandir(str(current)) as it:
            entries = sorted(it, key=lambda e: e.name.lower())
        # Detect case-insensitive .fsz stem collisions within this directory.
        stem_counts: Dict[str, int] = {}
        for entry in entries:
            name = entry.name
            ep = Path(entry.path)
            if is_reparse_or_link(ep) or _is_hidden_or_temp(name) or _is_backup_name(name):
                continue
            if name.lower().endswith(".fsz"):
                stem = name[:-4].lower()
                stem_counts[stem] = stem_counts.get(stem, 0) + 1

        for entry in entries:
            name = entry.name
            ep = Path(entry.path)
            if current == root_real and name in (STATE_FILE_NAME, LOCK_FILE_NAME):
                continue  # our own files: counting them would change the totals after the first run
            rel = os.path.relpath(str(ep), str(root_real)).replace("\\", "/")

            # Reject symlink / junction / reparse escapes before touching metadata or descending.
            if is_reparse_or_link(ep) or not is_within_root(ep, root_real):
                discovered += 1
                excluded.append({"relative_path": rel, "reason": "symlink_or_reparse_escape"})
                continue

            try:
                _check_no_link_ancestors(ep)
            except ValueError:
                discovered += 1
                excluded.append({"relative_path": rel, "reason": "symlink_or_reparse_escape"})
                continue

            try:
                st = os.lstat(str(ep))
            except OSError as exc:
                discovered += 1
                invalid.append({"relative_path": rel, "reason": f"lstat_error:{type(exc).__name__}"})
                continue

            if stat.S_ISDIR(st.st_mode):
                if name.lower() == BACKUP_DIR_NAME or _is_backup_name(name):
                    discovered += 1
                    excluded.append({"relative_path": rel, "reason": "backup_dir"})
                    continue
                if name.startswith("."):
                    discovered += 1
                    excluded.append({"relative_path": rel, "reason": "hidden_dir"})
                    continue
                _walk(ep)
                continue

            discovered += 1
            if not stat.S_ISREG(st.st_mode):
                excluded.append({"relative_path": rel, "reason": "non_regular_file"})
                continue
            if _is_hidden_or_temp(name):
                excluded.append({"relative_path": rel, "reason": "hidden_or_temp"})
                continue
            if _is_backup_name(name):
                excluded.append({"relative_path": rel, "reason": "backup_file"})
                continue
            low = name.lower()
            if low.endswith(".fsz3d"):
                excluded.append({"relative_path": rel, "reason": "already_fsz3d"})
                continue
            if not low.endswith(".fsz"):
                excluded.append({"relative_path": rel, "reason": "non_fsz"})
                continue

            stem = name[:-4].lower()
            if stem_counts.get(stem, 0) > 1:
                invalid.append({"relative_path": rel, "reason": "conflicting_path"})
                continue

            try:  # first, so a locked or vanished file is not called a corrupt archive
                src_sha, src_size = sha256_file(ep)
            except OSError as exc:
                invalid.append({"relative_path": rel, "reason": f"unreadable:{type(exc).__name__}"})
                continue
            ok, reason, meta = inspect_legacy_fsz(ep)
            if not ok:
                invalid.append({"relative_path": rel, "reason": reason})
                continue
            dest_path = ep.with_suffix(".fsz3d")
            dest_rel = os.path.relpath(str(dest_path), str(root_real)).replace("\\", "/")
            valid.append({
                "path": ep,
                "relative_path": rel,
                "filename": name,
                "source_sha256": src_sha,
                "source_size_bytes": src_size,
                "idempotence_key": make_idempotence_key(src_sha),
                "dest_path": dest_path,
                "dest_relative_path": dest_rel,
                **meta,
            })

    _walk(root_real)
    assert discovered == len(valid) + len(invalid) + len(excluded)
    return {
        "discovered": discovered,
        "valid": valid,
        "invalid": invalid,
        "excluded": excluded,
    }


def load_state(state_path: Path, root_real: Path) -> Dict[str, Any]:
    """Load and validate migration state journal if present."""
    _check_no_link_ancestors(state_path)
    if not os.path.lexists(str(state_path)):
        return {
            "schema_version": STATE_SCHEMA_VERSION,
            "root_realpath": str(root_real),
            "updated_at_utc": _utc_now(),
            "entries": {},
        }
    if state_path.stat().st_size > MAX_STATE_BYTES:
        raise ValueError(f"State journal exceeds size limit: {state_path}")
    try:
        with open(state_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except ValueError as exc:
        raise ValueError(f"{state_path} is damaged ({exc}); move it away and run again") from exc
    if not isinstance(data, dict) or data.get("schema_version") != STATE_SCHEMA_VERSION:
        raise ValueError(f"Invalid state journal schema in {state_path}")
    if not isinstance(data.get("entries"), dict):
        raise ValueError(f"Invalid state journal entries in {state_path}")
    return data


def save_state(state_path: Path, state: Dict[str, Any]) -> None:
    state["updated_at_utc"] = _utc_now()
    atomic_write_json(state_path, state)


def check_disk_space(root_real: Path, sizes: List[int]) -> Dict[str, Any]:
    """Check free space covers backup + candidate temp + safety margin."""
    backup_bytes = sum(sizes)
    temp_bytes = sum(s + MANIFEST_OVERHEAD_BYTES for s in sizes)
    subtotal = backup_bytes + temp_bytes
    margin_bytes = max(MIN_SAFETY_MARGIN_BYTES, int(subtotal * SAFETY_MARGIN_RATIO)) if sizes else 0
    required_bytes = subtotal + margin_bytes
    usage = shutil.disk_usage(str(root_real))
    return {
        "free_bytes": int(usage.free),
        "total_bytes": int(usage.total),
        "backup_bytes": int(backup_bytes),
        "temp_bytes": int(temp_bytes),
        "safety_margin_bytes": int(margin_bytes),
        "required_bytes": int(required_bytes),
        "ok": int(usage.free) >= required_bytes,
    }


def _create_unique_backup(
    src_path: Path,
    backup_dir: Path,
    root_real: Path,
    rel_path: str,
    src_sha: str,
    tx_id: str,
) -> Tuple[Path, str, str]:
    """Create a unique verified backup inside ``_backup_v2/``."""
    _check_no_link_ancestors(src_path)
    _check_no_link_ancestors(backup_dir)
    if os.path.lexists(str(backup_dir)) and is_reparse_or_link(backup_dir):
        raise ValueError(f"Backup directory is a symlink/reparse point: {backup_dir}")
    backup_dir.mkdir(exist_ok=True)
    _check_no_link_ancestors(backup_dir)
    if not is_within_root(backup_dir, root_real):
        raise ValueError(f"Backup directory escapes root: {backup_dir}")

    backup_name = f"{_backup_prefix(rel_path, src_sha)}{tx_id[:8]}.fsz"
    backup_path = backup_dir / backup_name
    backup_rel = f"{BACKUP_DIR_NAME}/{backup_name}"

    # Copied and checked under a temporary name, so a kill cannot leave a partial file that looks like a backup.
    fd, tmp_name = tempfile.mkstemp(dir=str(backup_dir), prefix=TEMP_PREFIX, suffix=".part")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as dst_fh, open(src_path, "rb") as src_fh:
            shutil.copyfileobj(src_fh, dst_fh, length=1024 * 1024)
            _fsync_file(dst_fh)
        backup_sha, backup_size = sha256_file(tmp_path)
        orig_sha_after, orig_size_after = sha256_file(src_path)
        if backup_sha != src_sha or orig_sha_after != src_sha or backup_size != orig_size_after:
            raise ValueError("backup_sha256_mismatch")
        _publish_no_replace(tmp_path, backup_path)
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise
    return backup_path, backup_rel, backup_sha


def _build_fsz3d_candidate(
    item: Dict[str, Any],
    tx_id: str,
    backup_rel: str,
    backup_sha: str,
) -> Tuple[Path, Dict[str, Any]]:
    """Build candidate ``.fsz3d`` 2D wrapper on the same filesystem as destination."""
    dest_dir = item["dest_path"].parent
    _check_no_link_ancestors(dest_dir)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(dest_dir),
        prefix=TEMP_PREFIX,
        suffix=".part",
    )
    os.close(fd)
    tmp_path = Path(tmp_name)

    integrity_members: Dict[str, Dict[str, Any]] = {}
    try:
        _check_no_link_ancestors(item["path"])
        if not zipfile.is_zipfile(str(item["path"])):
            raise ValueError("source_invalid_zip_during_build")
        expected_count = _preflight_zip_directory(item["path"])
        with zipfile.ZipFile(str(item["path"]), "r") as src_zf:
            infos = _validated_zip_infos(src_zf, expected_count)
            info_by_name = {info.filename: info for info in infos}
            copy_names = list(item["root_pngs"])
            if item["has_metadata"]:
                copy_names.append(LEGACY_METADATA_MEMBER)
            with zipfile.ZipFile(str(tmp_path), "w", compression=zipfile.ZIP_DEFLATED) as dst_zf:
                for member in sorted(copy_names):
                    info = info_by_name.get(member)
                    if info is None:
                        raise ValueError(f"source_member_missing_during_build:{member}")
                    payload = _read_zip_member_bounded(src_zf, info)
                    zi = zipfile.ZipInfo(member, date_time=(1980, 1, 1, 0, 0, 0))
                    zi.compress_type = zipfile.ZIP_DEFLATED
                    zi.create_system = 0
                    zi.external_attr = 0x20
                    dst_zf.writestr(zi, payload, compresslevel=6)
                    integrity_members[member] = {
                        "size": len(payload),
                        "sha256": sha256_bytes(payload),
                    }

                manifest = {
                    "schema": ARCHIVE_FORMAT,
                    "version": 3,
                    "geometry_tier": GEOMETRY_TIER,
                    "embedding_namespace": {
                        "model_id": EMBEDDING_MODEL_ID,
                        "output_dim": EMBEDDING_OUTPUT_DIM,
                    },
                    "integrity": {"members": integrity_members},
                    "geometry_qualified": False,
                    "geometry_status": "unqualified_2d_wrapper",
                    "scope": SCOPE,
                    "idempotence_key": item["idempotence_key"],
                    "source": {
                        "filename": item["filename"],
                        "relative_path": item["relative_path"],
                        "sha256": item["source_sha256"],
                        "size_bytes": item["source_size_bytes"],
                        "legacy_format": item["legacy_format"],
                    },
                    "reference_members": sorted(item["root_pngs"]),
                    "provenance": {
                        "migrator": MIGRATOR_ID,
                        "migrator_version": MIGRATOR_VERSION,
                        "transaction_id": tx_id,
                        "created_at_utc": _utc_now(),
                        "backup_relative_path": backup_rel,
                        "backup_sha256": backup_sha,
                    },
                }
                manifest_bytes = _canonical_json(manifest)
                mzi = zipfile.ZipInfo(MANIFEST_MEMBER, date_time=(1980, 1, 1, 0, 0, 0))
                mzi.compress_type = zipfile.ZIP_DEFLATED
                mzi.create_system = 0
                mzi.external_attr = 0x20
                dst_zf.writestr(mzi, manifest_bytes, compresslevel=6)

        with open(tmp_path, "rb+") as fh:
            _fsync_file(fh)
        return tmp_path, manifest
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def verify_fsz3d_archive(
    archive_path: Path,
    expected_source_sha: Optional[str] = None,
    expected_idempotence_key: Optional[str] = None,
) -> Tuple[bool, str, Dict[str, Any]]:
    """Verify a ``.fsz3d`` 2D wrapper archive and its canonical manifest."""
    if not os.path.lexists(str(archive_path)):
        return False, "missing_output", {}
    try:
        _check_no_link_ancestors(archive_path)
        if not zipfile.is_zipfile(str(archive_path)):
            return False, "invalid_fsz3d_zip", {}
        expected_count = _preflight_zip_directory(archive_path)
        with zipfile.ZipFile(str(archive_path), "r") as zf:
            infos = _validated_zip_infos(zf, expected_count)
            names = {info.filename for info in infos}
            if MANIFEST_MEMBER not in names:
                return False, "missing_manifest", {}
            info_by_name = {info.filename: info for info in infos}
            manifest_bytes = _read_zip_member_bounded(
                zf, info_by_name[MANIFEST_MEMBER], max_bytes=MAX_MANIFEST_BYTES
            )
            manifest = json.loads(
                manifest_bytes.decode("utf-8"),
                parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f"non_finite_json:{value}")),
            )
            if not isinstance(manifest, dict):
                return False, "invalid_manifest_json", {}
            if manifest_bytes != _canonical_json(manifest):
                return False, "manifest_not_canonical_json", {}
            if manifest.get("schema") != ARCHIVE_FORMAT or manifest.get("version") != 3:
                return False, "manifest_schema_mismatch", {}
            if manifest.get("geometry_tier") != GEOMETRY_TIER:
                return False, "unexpected_geometry_claim", {}
            if manifest.get("scope") != SCOPE:
                return False, "manifest_scope_mismatch", {}
            namespace = manifest.get("embedding_namespace")
            if (not isinstance(namespace, dict)
                    or namespace.get("model_id") != EMBEDDING_MODEL_ID
                    or namespace.get("output_dim") != EMBEDDING_OUTPUT_DIM):
                return False, "manifest_embedding_namespace_mismatch", {}
            source = manifest.get("source")
            if not isinstance(source, dict) or not source.get("sha256"):
                return False, "missing_source_metadata", {}
            if expected_source_sha and source.get("sha256") != expected_source_sha:
                return False, "source_sha256_mismatch", {}
            expected_key = expected_idempotence_key or make_idempotence_key(source["sha256"])
            if manifest.get("idempotence_key") != expected_key:
                return False, "idempotence_key_mismatch", {}
            integrity = manifest.get("integrity")
            members = integrity.get("members") if isinstance(integrity, dict) else None
            if not isinstance(members, dict):
                return False, "missing_integrity_members", {}
            if not any(name.lower().endswith(".png") for name in members):
                return False, "missing_reference_png_members", {}
            if set(members) != names - {MANIFEST_MEMBER}:
                return False, "manifest_member_set_mismatch", {}
            for mname, member in members.items():
                if not isinstance(mname, str) or mname == MANIFEST_MEMBER or not _is_safe_member_name(mname):
                    return False, f"unsafe_fsz3d_member:{mname}", {}
                if not isinstance(member, dict):
                    return False, "invalid_member_entry", {}
                size = member.get("size")
                digest = member.get("sha256")
                if type(size) is not int or size < 0 or size > MAX_MEMBER_BYTES:
                    return False, f"member_size_invalid:{mname}", {}
                if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                    return False, f"member_sha256_invalid:{mname}", {}
                data = _read_zip_member_bounded(zf, info_by_name[mname])
                if len(data) != size or sha256_bytes(data) != digest:
                    return False, f"member_hash_mismatch:{mname}", {}
    except (OSError, ValueError, zipfile.BadZipFile, zipfile.LargeZipFile,
            UnicodeDecodeError, json.JSONDecodeError, RuntimeError, EOFError, zlib.error) as exc:
        return False, f"verify_error:{type(exc).__name__}", {}
    return True, "ok", manifest


def _publish_no_replace(candidate: Path, destination: Path) -> None:
    """Atomically publish a same-filesystem regular file without clobbering a target."""
    _check_no_link_ancestors(destination.parent)
    if os.path.lexists(str(destination)):
        raise FileExistsError(f"destination_exists_conflict:{destination}")
    if os.name == "nt":
        # Windows rename is atomic on one volume and fails if the destination exists.
        # os.replace would clobber it, so it is deliberately not used here.
        os.rename(str(candidate), str(destination))
        return
    # Hard-link creation is atomic and fails if another process creates the name first.
    # The candidate is on the same filesystem, then its temporary name is removed.
    os.link(str(candidate), str(destination))
    try:
        os.unlink(str(candidate))
    except OSError:
        # The destination is already committed. The caller owns cleanup of this harmless temp.
        pass


def _is_resumed_complete(
    entry: Optional[Dict[str, Any]],
    item: Dict[str, Any],
    root_real: Path,
) -> bool:
    if not entry:
        return False
    if entry.get("status") != "CONVERTED_2D":
        return False
    if entry.get("idempotence_key") != item["idempotence_key"]:
        return False
    backup_rel = entry.get("backup_path")
    if not backup_rel:
        return False
    backup_path = root_real / backup_rel
    if not os.path.lexists(str(backup_path)) or is_reparse_or_link(backup_path):
        return False
    try:
        _check_no_link_ancestors(backup_path)
    except ValueError:
        return False
    if not is_within_root(backup_path, root_real):
        return False
    backup_sha, _ = sha256_file(backup_path)
    if backup_sha != item["source_sha256"]:
        return False
    ok, _, _ = verify_fsz3d_archive(
        item["dest_path"],
        expected_source_sha=item["source_sha256"],
        expected_idempotence_key=item["idempotence_key"],
    )
    return ok


def _verify_without_source(entry: Dict[str, Any], root_real: Path) -> Tuple[bool, str, Dict[str, Any]]:
    """Verify a converted file whose original is gone; its backup is then the only copy of the source."""
    dest = root_real / str(entry.get("destination_path"))
    if not is_within_root(dest, root_real):
        return False, "journal_path_escapes_root", {}
    ok, reason, manifest = verify_fsz3d_archive(dest, entry.get("source_sha256"), entry.get("idempotence_key"))
    if not ok:
        return False, reason, {}
    if sha256_file(dest)[0] != entry.get("destination_sha256"):
        return False, "destination_sha256_mismatch", {}
    problem = _backup_problem(entry, root_real)
    return (False, problem, {}) if problem else (True, "ok_source_removed", manifest)


def _backup_problem(entry: Dict[str, Any], root_real: Path) -> str:
    """Why the backup the journal records is unusable, or an empty string if it is intact."""
    backup = root_real / str(entry.get("backup_path"))
    if not is_within_root(backup, root_real):
        return "journal_path_escapes_root"
    try:
        _check_no_link_ancestors(backup)
        return "" if sha256_file(backup)[0] == entry.get("source_sha256") else "backup_sha256_mismatch"
    except FileNotFoundError:
        return "backup_missing"
    except (OSError, ValueError) as exc:
        return f"verify_error:{type(exc).__name__}"


def _backup_prefix(rel_path: str, src_sha: str) -> str:
    return f"{rel_path[:-4].replace('/', '__')}_{src_sha[:12]}_"


def _find_backup(item: Dict[str, Any], root_real: Path) -> Optional[Tuple[Path, str, str]]:
    """An intact backup of this exact source, even if an interrupted run never recorded it."""
    backup_dir = root_real / BACKUP_DIR_NAME
    prefix = _backup_prefix(item["relative_path"], item["source_sha256"])
    try:
        _check_no_link_ancestors(backup_dir)
        for path in sorted(backup_dir.iterdir()):
            if (path.name.startswith(prefix) and path.name.endswith(".fsz") and not is_reparse_or_link(path)
                    and sha256_file(path)[0] == item["source_sha256"]):
                return path, f"{BACKUP_DIR_NAME}/{path.name}", item["source_sha256"]
    except (OSError, ValueError):
        pass
    return None


def _remove_stale_temps(directories: Iterable[Path]) -> None:
    """Delete temporary files a killed run left behind. Only call while holding the lock."""
    for directory in directories:
        if not directory.is_dir() or is_reparse_or_link(directory):
            continue
        for path in list(directory.iterdir()):
            if ((path.name.startswith(TEMP_PREFIX) and path.name.endswith(".part"))
                    or (path.name.startswith(f".{STATE_FILE_NAME}.") and path.name.endswith(".tmp"))):
                try:
                    path.unlink()
                except OSError:
                    pass


def _ratio_str(num: int, den: int) -> str:
    return f"{num}/{den}"


LOCK_FILE_NAME = ".fsz3d_migration.lock"


def run_migration(
    raw_dir: str,
    mode: str = "dry-run",
    resume: bool = False,
    report_path: Optional[str] = None,
) -> Tuple[int, Dict[str, Any]]:
    """Run the workflow; ``--apply`` holds an exclusive lock so two runs cannot interleave state."""
    if mode != "apply":
        return _run_migration(raw_dir, mode, resume, report_path)
    # The system releases this lock when the process ends, so a killed run never blocks the next one.
    lease = try_acquire_activity_lease(path=validate_root_dir(raw_dir) / LOCK_FILE_NAME)
    if lease is None:
        raise RuntimeError("another migration of this folder is still running")
    with lease:
        return _run_migration(raw_dir, mode, resume, report_path)


def _run_migration(
    raw_dir: str,
    mode: str,
    resume: bool,
    report_path: Optional[str],
) -> Tuple[int, Dict[str, Any]]:
    """Execute dry-run, apply, or verify-only workflow and return ``(exit_code, report)``."""
    root_real = validate_root_dir(raw_dir)
    state_path = root_real / STATE_FILE_NAME
    backup_dir = root_real / BACKUP_DIR_NAME

    inv = inventory_directory(root_real)
    valid_items: List[Dict[str, Any]] = inv["valid"]
    invalid_items: List[Dict[str, Any]] = inv["invalid"]
    excluded_items: List[Dict[str, Any]] = inv["excluded"]

    state = load_state(state_path, root_real) if (resume or mode in ("apply", "verify-only")) else None
    entries: Dict[str, Any] = state["entries"] if state is not None else {}

    counts: Dict[str, int] = {
        "discovered": inv["discovered"],
        "valid": len(valid_items),
        "invalid": len(invalid_items),
        "excluded": len(excluded_items),
        "planned": 0,
        "backed_up": 0,
        "converted_2d": 0,
        "skipped": 0,
        "skipped_resumed": 0,
        "failed": 0,
        "verified_ok": 0,
        "verified_failed": 0,
    }
    actions: List[Dict[str, Any]] = []
    # An apply that leaves any .fsz unconverted must not look like a clean run.
    exit_code = 1 if mode == "apply" and invalid_items else 0

    if mode == "apply":
        _remove_stale_temps({root_real, backup_dir, *(item["dest_path"].parent for item in valid_items)})

    if mode == "verify-only":
        checks = []
        for item in valid_items:
            rel = item["relative_path"]
            result = verify_fsz3d_archive(
                item["dest_path"],
                expected_source_sha=item["source_sha256"],
                expected_idempotence_key=item["idempotence_key"],
            )
            if result[0] and entries.get(rel, {}).get("status") == "CONVERTED_2D":
                problem = _backup_problem(entries[rel], root_real)
                if problem:
                    result = (False, problem, {})
            checks.append((rel, item["dest_relative_path"], result))
        # Originals may have been removed after conversion: check those outputs from the journal,
        # then any .fsz3d that neither an original nor the journal accounts for.
        seen = {_norm(dest_rel) for _, dest_rel, _ in checks}
        for rel, entry in sorted(entries.items()):
            dest_rel = str(entry.get("destination_path"))
            if entry.get("status") == "CONVERTED_2D" and _norm(dest_rel) not in seen:
                seen.add(_norm(dest_rel))
                checks.append((rel, dest_rel, _verify_without_source(entry, root_real)))
        for item in excluded_items:
            rel = item["relative_path"]
            if item["reason"] == "already_fsz3d" and _norm(rel) not in seen:
                ok, reason, manifest = verify_fsz3d_archive(root_real / rel)
                checks.append((rel, rel, (ok, "ok_no_journal_entry" if ok else reason, manifest)))
        for rel, dest_rel, (ok, reason, manifest) in checks:
            if ok:
                counts["verified_ok"] += 1
                actions.append({
                    "relative_path": rel,
                    "status": "VERIFIED_OK",
                    "reason": reason,
                    "destination_path": dest_rel,
                    "geometry_tier": manifest.get("geometry_tier"),
                })
            else:
                counts["verified_failed"] += 1
                exit_code = 1
                actions.append({
                    "relative_path": rel,
                    "status": "VERIFIED_FAILED",
                    "reason": reason,
                    "destination_path": dest_rel,
                })
        disk_check: Optional[Dict[str, Any]] = None
    else:
        to_process_sizes: List[int] = []
        plan: List[Tuple[Dict[str, Any], str, str]] = []
        for item in valid_items:
            rel = item["relative_path"]
            prior = entries.get(rel)
            if resume and _is_resumed_complete(prior, item, root_real):
                plan.append((item, "SKIPPED_RESUMED", "already_completed_same_key"))
                continue
            dest = item["dest_path"]
            if os.path.lexists(str(dest)):
                # The output verifies for this exact source: report that, not a conflict.
                if (not is_reparse_or_link(dest)
                        and verify_fsz3d_archive(
                            dest,
                            expected_source_sha=item["source_sha256"],
                            expected_idempotence_key=item["idempotence_key"],
                        )[0]):
                    prior_status = (prior or {}).get("status", "missing")
                    # Published, but an interruption or a lost journal left no record of it: write one.
                    if mode == "apply" and prior_status != "CONVERTED_2D" and _find_backup(item, root_real):
                        plan.append((item, "RECOVERED", "published_before_state_saved"))
                        continue
                    plan.append((item, "ALREADY_CONVERTED", prior_status.lower()))
                    continue
                reason ="destination_is_reparse_or_link" if is_reparse_or_link(dest) else "destination_exists_conflict"
                plan.append((item, "SKIPPED", reason))
                continue
            plan.append((item, "PLANNED", "ready"))
            to_process_sizes.append(item["source_size_bytes"])

        disk_check = check_disk_space(root_real, to_process_sizes)
        if mode == "apply" and to_process_sizes and not disk_check["ok"]:
            report = _build_report(
                root_real=root_real,
                mode=mode,
                resume=resume,
                counts=counts,
                actions=actions,
                invalid_items=invalid_items,
                excluded_items=excluded_items,
                disk_check=disk_check,
                error="insufficient_disk_space",
            )
            if report_path:
                atomic_write_json(Path(report_path), report)
            return 2, report

        for item, action_kind, reason in plan:
            rel = item["relative_path"]
            if action_kind == "SKIPPED_RESUMED":
                counts["skipped"] += 1
                counts["skipped_resumed"] += 1
                actions.append({
                    "relative_path": rel,
                    "status": "SKIPPED_RESUMED",
                    "reason": reason,
                    "idempotence_key": item["idempotence_key"],
                })
                continue
            if action_kind == "RECOVERED":
                found = _find_backup(item, root_real)
                if found is None:
                    raise RuntimeError(f"the backup of {rel} disappeared during the run")
                tx_id = entries.get(rel, {}).get("transaction_id") or uuid.uuid4().hex
                dest_sha, dest_size = sha256_file(item["dest_path"])
                counts["converted_2d"] += 1
                entries[rel] = {
                    "transaction_id": tx_id,
                    "backup_path": found[1],
                    "backup_sha256": found[2],
                    "idempotence_key": item["idempotence_key"],
                    "status": "CONVERTED_2D",
                    "reason": reason,
                    "source_sha256": item["source_sha256"],
                    "source_size_bytes": item["source_size_bytes"],
                    "destination_path": item["dest_relative_path"],
                    "destination_sha256": dest_sha,
                    "destination_size_bytes": dest_size,
                    "geometry_tier": GEOMETRY_TIER,
                    "updated_at_utc": _utc_now(),
                }
                save_state(state_path, state)
                actions.append({
                    "relative_path": rel,
                    "status": "CONVERTED_2D",
                    "reason": reason,
                    "transaction_id": tx_id,
                    "idempotence_key": item["idempotence_key"],
                    "backup_path": found[1],
                    "destination_path": item["dest_relative_path"],
                    "destination_sha256": dest_sha,
                    "geometry_tier": GEOMETRY_TIER,
                    "dropped_members": item["dropped_members"],
                    "dropped_member_count": len(item["dropped_members"]),
                })
                continue
            if action_kind == "ALREADY_CONVERTED":
                # Journal is left untouched; the report states the true outcome.
                counts["skipped"] += 1
                actions.append({
                    "relative_path": rel,
                    "status": "ALREADY_CONVERTED",
                    "reason": f"journal_entry_{reason}",
                    "idempotence_key": item["idempotence_key"],
                    "destination_path": item["dest_relative_path"],
                })
                continue
            if action_kind == "SKIPPED":
                counts["skipped"] += 1
                if mode == "apply":
                    exit_code = 1
                # An entry with a backup path is the only record of that backup; a later skip must not replace it.
                if mode == "apply" and state is not None and not entries.get(rel, {}).get("backup_path"):
                    entries[rel] = {
                        "transaction_id": uuid.uuid4().hex,
                        "idempotence_key": item["idempotence_key"],
                        "status": "SKIPPED",
                        "reason": reason,
                        "source_sha256": item["source_sha256"],
                        "source_size_bytes": item["source_size_bytes"],
                        "destination_path": item["dest_relative_path"],
                        "updated_at_utc": _utc_now(),
                    }
                    save_state(state_path, state)
                actions.append({
                    "relative_path": rel,
                    "status": "SKIPPED",
                    "reason": reason,
                    "idempotence_key": item["idempotence_key"],
                })
                continue

            if mode == "dry-run":
                counts["planned"] += 1
                actions.append({
                    "relative_path": rel,
                    "status": "PLANNED",
                    "reason": "dry_run",
                    "source_sha256": item["source_sha256"],
                    "idempotence_key": item["idempotence_key"],
                    "destination_path": item["dest_relative_path"],
                    "geometry_tier": GEOMETRY_TIER,
                    "dropped_members": item["dropped_members"],
                    "dropped_member_count": len(item["dropped_members"]),
                })
                continue

            # Explicit --apply path (non-destructive transaction).
            assert state is not None
            prior = entries.get(rel)
            reused = _find_backup(item, root_real)
            tx_id = prior["transaction_id"] if reused and prior else uuid.uuid4().hex

            if not reused:
                counts["planned"] += 1
                entries[rel] = {
                    "transaction_id": tx_id,
                    "idempotence_key": item["idempotence_key"],
                    "status": "PLANNED",
                    "reason": "starting_backup",
                    "source_sha256": item["source_sha256"],
                    "source_size_bytes": item["source_size_bytes"],
                    "destination_path": item["dest_relative_path"],
                    "updated_at_utc": _utc_now(),
                }
                save_state(state_path, state)

            tmp_candidate: Optional[Path] = None
            try:
                if reused:
                    _, backup_rel, backup_sha = reused
                else:
                    _, backup_rel, backup_sha = _create_unique_backup(
                        src_path=item["path"],
                        backup_dir=backup_dir,
                        root_real=root_real,
                        rel_path=rel,
                        src_sha=item["source_sha256"],
                        tx_id=tx_id,
                    )
                    counts["backed_up"] += 1
                    entries[rel] = {
                        "transaction_id": tx_id,
                        "idempotence_key": item["idempotence_key"],
                        "status": "BACKED_UP",
                        "reason": "backup_verified",
                        "source_sha256": item["source_sha256"],
                        "source_size_bytes": item["source_size_bytes"],
                        "backup_path": backup_rel,
                        "backup_sha256": backup_sha,
                        "destination_path": item["dest_relative_path"],
                        "updated_at_utc": _utc_now(),
                    }
                    save_state(state_path, state)

                tmp_candidate, _ = _build_fsz3d_candidate(item, tx_id, backup_rel, backup_sha)

                ok_cand, cand_reason, _ = verify_fsz3d_archive(
                    tmp_candidate,
                    expected_source_sha=item["source_sha256"],
                    expected_idempotence_key=item["idempotence_key"],
                )
                if not ok_cand:
                    raise ValueError(f"candidate_verify_failed:{cand_reason}")

                _check_no_link_ancestors(item["path"])
                if is_reparse_or_link(item["path"]) or not is_within_root(item["path"], root_real):
                    raise ValueError("source_became_reparse_or_escaped")
                orig_sha_now, orig_size_now = sha256_file(item["path"])
                if orig_sha_now != item["source_sha256"] or orig_size_now != item["source_size_bytes"]:
                    raise ValueError("source_changed_during_migration")

                _check_no_link_ancestors(item["dest_path"].parent)
                _publish_no_replace(tmp_candidate, item["dest_path"])
                tmp_candidate = None

                dest_sha, dest_size = sha256_file(item["dest_path"])
                counts["converted_2d"] += 1
                entries[rel] = {
                    "transaction_id": tx_id,
                    "idempotence_key": item["idempotence_key"],
                    "status": "CONVERTED_2D",
                    "reason": "published_2d_wrapper",
                    "source_sha256": item["source_sha256"],
                    "source_size_bytes": item["source_size_bytes"],
                    "backup_path": backup_rel,
                    "backup_sha256": backup_sha,
                    "destination_path": item["dest_relative_path"],
                    "destination_sha256": dest_sha,
                    "destination_size_bytes": dest_size,
                    "geometry_tier": GEOMETRY_TIER,
                    "updated_at_utc": _utc_now(),
                }
                save_state(state_path, state)
                actions.append({
                    "relative_path": rel,
                    "status": "CONVERTED_2D",
                    "reason": "published_2d_wrapper",
                    "transaction_id": tx_id,
                    "idempotence_key": item["idempotence_key"],
                    "backup_path": backup_rel,
                    "destination_path": item["dest_relative_path"],
                    "destination_sha256": dest_sha,
                    "geometry_tier": GEOMETRY_TIER,
                    "dropped_members": item["dropped_members"],
                    "dropped_member_count": len(item["dropped_members"]),
                })
            except Exception as exc:
                if tmp_candidate is not None:
                    try:
                        os.unlink(str(tmp_candidate))
                    except OSError:
                        pass
                counts["failed"] += 1
                exit_code = 1
                err_reason = str(exc) or type(exc).__name__
                entries[rel] = {
                    **{k: entries[rel][k] for k in ("backup_path", "backup_sha256") if k in entries[rel]},
                    "transaction_id": tx_id,
                    "idempotence_key": item["idempotence_key"],
                    "status": "FAILED",
                    "reason": err_reason,
                    "source_sha256": item["source_sha256"],
                    "source_size_bytes": item["source_size_bytes"],
                    "destination_path": item["dest_relative_path"],
                    "updated_at_utc": _utc_now(),
                }
                save_state(state_path, state)
                actions.append({
                    "relative_path": rel,
                    "status": "FAILED",
                    "reason": err_reason,
                    "transaction_id": tx_id,
                    "idempotence_key": item["idempotence_key"],
                })

    report = _build_report(
        root_real=root_real,
        mode=mode,
        resume=resume,
        counts=counts,
        actions=actions,
        invalid_items=invalid_items,
        excluded_items=excluded_items,
        disk_check=disk_check,
    )
    if report_path:
        try:
            atomic_write_json(Path(report_path), report)
        except (OSError, ValueError) as exc:
            # The work is done and recorded in the journal; say only what failed.
            report["error"] = f"report_not_written:{exc}"
            return 2, report
    return exit_code, report


def _build_report(
    *,
    root_real: Path,
    mode: str,
    resume: bool,
    counts: Dict[str, int],
    actions: List[Dict[str, Any]],
    invalid_items: List[Dict[str, Any]],
    excluded_items: List[Dict[str, Any]],
    disk_check: Optional[Dict[str, Any]],
    error: Optional[str] = None,
) -> Dict[str, Any]:
    disc = counts["discovered"]
    val = counts["valid"]
    return {
        "schema_version": SCHEMA_VERSION,
        "migrator": MIGRATOR_ID,
        "migrator_version": MIGRATOR_VERSION,
        "mode": mode,
        "resume": resume,
        "scope": SCOPE,
        "geometry_tier": GEOMETRY_TIER,
        "root_realpath": str(root_real),
        "generated_at_utc": _utc_now(),
        "error": error,
        "counts": counts,
        "invariant_ok": disc == val + counts["invalid"] + counts["excluded"],
        "denominators": {
            "valid_of_discovered": _ratio_str(val, disc),
            "invalid_of_discovered": _ratio_str(counts["invalid"], disc),
            "excluded_of_discovered": _ratio_str(counts["excluded"], disc),
            "converted_2d_of_valid": _ratio_str(counts["converted_2d"], val),
            "verified_ok_of_checked": _ratio_str(
                counts["verified_ok"], counts["verified_ok"] + counts["verified_failed"]),
        },
        "disk_check": disk_check,
        "actions": actions,
        "invalid": invalid_items,
        "excluded": excluded_items,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Non-destructive legacy .fsz -> .fsz3d (2D wrapper) migrator. Run it with the app's Python.",
        epilog=f"Originals are never changed or deleted. If you remove one yourself, restore it by copying its file "
               f"from {BACKUP_DIR_NAME} back to its old name; 'backup_path' in {STATE_FILE_NAME} says which is which.",
    )
    parser.add_argument("--dir", required=True, dest="target_dir", help="Faceset directory (realpath verified).")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--dry-run", action="store_true", help="Plan only without writing backups or outputs (default).")
    mode_group.add_argument("--apply", action="store_true", help="Explicit opt-in: back up, build 2D .fsz3d, verify, publish.")
    mode_group.add_argument("--verify-only", action="store_true", help="Verify existing .fsz3d outputs without modifying files.")
    parser.add_argument("--resume", action="store_true", help="Skip already-completed items with identical idempotence key.")
    parser.add_argument("--report", dest="report_path", default=None, help="Optional JSON report output path.")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.apply:
        mode = "apply"
    elif args.verify_only:
        mode = "verify-only"
    else:
        mode = "dry-run"
    try:
        code, report = run_migration(
            raw_dir=args.target_dir,
            mode=mode,
            resume=args.resume,
            report_path=args.report_path,
        )
    except Exception as exc:
        err = {"error": str(exc) or type(exc).__name__, "mode": mode}
        print(json.dumps(err, indent=2, sort_keys=True), file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, sort_keys=True))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
