"""Loopback-only desktop bridge for registering local media paths (Contract D).

Mount in app/api.py with:
    import routes_desktop_bridge as _routes_desktop_bridge
    app.include_router(_routes_desktop_bridge.router)

Targets: the accepted path then goes to `POST /api/target/add_path`, which reads it in place.
Sources: there is no by-path source route, so an accepted photo or faceset is handed to the
same `source_add` an upload uses (a small copy; clips are never copied).
"""
from __future__ import annotations

import contextlib
import ctypes
import hmac
import ipaddress
import os
import re
import stat
from typing import Any

from fastapi import APIRouter, Request, UploadFile
from starlette.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

import safe_paths as _safe_paths

router = APIRouter()
_source_add = None

MAX_PATHS_PER_REQUEST = 64
TOKEN_ENV = "ROOP_DESKTOP_TOKEN"
TOKEN_HEADER = "x-roop-desktop-token"
_ACCEPTED_KINDS_BY_ROLE = {
    "source": ("image", "faceset"),
    "target": ("image", "video"),
}
_WINDOWS_RESERVED = (
    {"con", "prn", "aux", "nul"}
    | {f"com{i}" for i in range(1, 10)}
    | {f"lpt{i}" for i in range(1, 10)}
)
_COLLISION_SUFFIX_RE = re.compile(r"^(.+)_\d+$")


def bind(source_add) -> None:
    """api.py hands over its /api/source/add handler, so a dropped photo takes the same checks as an upload."""
    global _source_add
    _source_add = source_add


def _ingest_sources(paths: list[str]) -> dict:
    with contextlib.ExitStack() as stack:
        uploads = [
            UploadFile(file=stack.enter_context(open(p, "rb")), filename=os.path.basename(p))
            for p in paths
        ]
        result = _source_add(uploads)
    return result if isinstance(result, dict) else {}


def _match_error_path(err_file: str, candidates: list[str]) -> int | None:
    if not err_file:
        return None
    err_norm = os.path.basename(err_file.replace("\\", "/")).lower()
    err_stem, err_ext = os.path.splitext(err_norm)
    stripped = _COLLISION_SUFFIX_RE.match(err_stem)
    base_norm = f"{stripped.group(1)}{err_ext}" if stripped else None
    for idx, path in enumerate(candidates):
        name = os.path.basename(path).lower()
        sanitized = _safe_paths.sanitize_filename(os.path.basename(path)).lower()
        if err_norm in (name, sanitized):
            return idx
    if base_norm:
        for idx, path in enumerate(candidates):
            sanitized = _safe_paths.sanitize_filename(os.path.basename(path)).lower()
            if sanitized == base_norm:
                return idx
    return None


def _is_loopback_client(request: Request) -> bool:
    client = request.client
    host = client.host if client is not None else ""
    if not host:
        return False
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        return False
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        return addr.ipv4_mapped.is_loopback
    return addr.is_loopback


def _has_device_prefix(text: str) -> bool:
    normalized = text.replace("/", "\\")
    lower = normalized.lower()
    return lower.startswith("\\\\.\\") or lower.startswith("\\\\?\\")


def _has_unc_prefix(text: str) -> bool:
    if _safe_paths.is_unc(text):
        return True
    normalized = text.replace("/", "\\").lower()
    return normalized.startswith("\\\\?\\unc\\") or normalized.startswith("\\\\.\\unc\\")


def _has_parent_traversal(text: str) -> bool:
    normalized = text.replace("\\", "/")
    return any(part == ".." for part in normalized.split("/"))


def _is_reserved_device_name(path: str) -> bool:
    stem = os.path.splitext(os.path.basename(path))[0].strip().lower()
    return stem in _WINDOWS_RESERVED


def _is_symlink_or_reparse(raw_path: str) -> bool:
    """Reject symlinks and Windows junctions/reparse points on any component."""
    if os.path.islink(raw_path):
        return True
    if os.name == "nt":
        try:
            st = os.lstat(raw_path)
            if getattr(st, "st_reparse_tag", 0):
                return True
        except OSError:
            pass
    current = os.path.abspath(raw_path)
    seen: set[str] = set()
    while current and current not in seen:
        seen.add(current)
        if os.path.islink(current):
            return True
        if os.name == "nt":
            try:
                st = os.lstat(current)
                if getattr(st, "st_reparse_tag", 0):
                    return True
            except OSError:
                pass
        parent = os.path.dirname(current)
        if parent == current:
            break
        current = parent
    return False


def _normalize_for_alias_check(path: str) -> str:
    """Expand Windows 8.3 short names (e.g. RUNNER~1 -> runneradmin) without following links."""
    abspath = os.path.abspath(path)
    if os.name != "nt" or "~" not in abspath:
        return os.path.normcase(abspath)
    try:
        get_long = ctypes.windll.kernel32.GetLongPathNameW
        buf_len = get_long(abspath, None, 0)
        if buf_len > 0:
            buf = ctypes.create_unicode_buffer(buf_len)
            written = get_long(abspath, buf, buf_len)
            if 0 < written < buf_len:
                return os.path.normcase(buf.value)
    except (AttributeError, OSError, ValueError):
        pass
    return os.path.normcase(abspath)


def _is_filesystem_root(directory: str) -> bool:
    parent = os.path.dirname(directory)
    return parent == directory


def _validate_and_register_path(raw: Any, role: str) -> tuple[str | None, str | None, str | None]:
    """Return `(accepted_path, registered_root, rejection_reason)`."""
    if not isinstance(raw, str):
        return None, None, "path must be a string"
    text = raw.strip()
    if not text:
        return None, None, "path is empty"
    if "\x00" in text:
        return None, None, "path contains a null byte"
    if _has_unc_prefix(text):
        return None, None, "network (UNC) paths are not accepted"
    if _has_device_prefix(text):
        return None, None, "device paths are not accepted"
    if _has_parent_traversal(text):
        return None, None, "path traversal ('..') is not accepted"
    if not os.path.isabs(text):
        return None, None, "path must be absolute"
    if _is_reserved_device_name(text):
        return None, None, "reserved device names are not accepted"

    if _is_symlink_or_reparse(text):
        return None, None, "symlinks and reparse points are not accepted"

    resolved = _safe_paths.canonical(text)
    if _has_unc_prefix(resolved) or _has_device_prefix(resolved):
        return None, None, "resolved path is not a local regular file"
    if _normalize_for_alias_check(text) != resolved:
        return None, None, "path resolves through a link or alias"

    try:
        st = os.stat(resolved, follow_symlinks=False)
    except OSError:
        return None, None, "file does not exist or is not accessible"
    if not stat.S_ISREG(st.st_mode):
        return None, None, "path is not a regular file"

    ext = os.path.splitext(resolved)[1].lower()
    file_kind = _safe_paths.kind_of_extension(ext)
    accepted_kinds = _ACCEPTED_KINDS_BY_ROLE[role]
    if file_kind is None or file_kind not in accepted_kinds:
        return None, None, f"unsupported file extension for {role} ({ext or 'none'})"

    if not _safe_paths.check_magic(resolved, ext):
        return None, None, "file content does not match its extension"

    if role == "source":
        return resolved, None, None

    # safe_paths.allowed_roots() ignores non-directory entries, so the parent
    # directory is the narrowest unit register_root supports; refuse drive roots.
    parent = os.path.dirname(resolved)
    if not parent or _is_filesystem_root(parent):
        return None, None, "files directly inside a drive root cannot be registered"
    _safe_paths.register_root(parent)
    return resolved, parent, None


@router.post("/api/v2/desktop/register-local-paths")
async def register_local_paths(request: Request) -> JSONResponse:
    # 1. Loopback client only (403).
    if not _is_loopback_client(request):
        return JSONResponse(status_code=403, content={"detail": "loopback client required"})

    # 2. Constant-time desktop token check (401); refuse everyone if unset.
    expected = os.environ.get(TOKEN_ENV, "")
    supplied = request.headers.get(TOKEN_HEADER, "")
    if not expected or not supplied or not hmac.compare_digest(
        supplied.encode("utf-8"), expected.encode("utf-8")
    ):
        return JSONResponse(status_code=401, content={"detail": "desktop token required"})

    try:
        payload = await request.json()
    except (ValueError, UnicodeDecodeError):
        return JSONResponse(status_code=400, content={"detail": "invalid JSON body"})

    if not isinstance(payload, dict):
        return JSONResponse(status_code=400, content={"detail": "JSON body must be an object"})

    kind = payload.get("kind")
    if kind not in _ACCEPTED_KINDS_BY_ROLE:
        return JSONResponse(
            status_code=400,
            content={"detail": "kind must be 'source' or 'target'"},
        )

    raw_paths = payload.get("paths")
    if not isinstance(raw_paths, list):
        return JSONResponse(status_code=400, content={"detail": "paths must be a list"})
    if len(raw_paths) > MAX_PATHS_PER_REQUEST:
        return JSONResponse(
            status_code=400,
            content={"detail": f"too many paths ({len(raw_paths)} > {MAX_PATHS_PER_REQUEST})"},
        )

    accepted: list[str] = []
    rejected: list[dict[str, str]] = []
    roots_registered: list[str] = []
    seen_roots: set[str] = set()
    for item in raw_paths:
        ok_path, root, reason = _validate_and_register_path(item, kind)
        if ok_path is not None:
            accepted.append(ok_path)
            if root is not None and root not in seen_roots:
                seen_roots.add(root)
                roots_registered.append(root)
        else:
            rejected.append({
                "path": item if isinstance(item, str) else "<non-string>",
                "reason": reason or "rejected",
            })

    if kind == "source" and accepted:
        if _source_add is None:
            return JSONResponse(
                status_code=503,
                content={"detail": "source intake is not bound on this server"},
            )
        result = await run_in_threadpool(_ingest_sources, accepted)
        for err in result.get("errors", []):
            if not isinstance(err, dict):
                continue
            err_file = str(err.get("file") or "")
            reason = str(err.get("message") or "rejected")
            match_idx = _match_error_path(err_file, accepted)
            if match_idx is not None:
                failed_path = accepted.pop(match_idx)
                rejected.append({"path": failed_path, "reason": reason})
            else:
                rejected.append({"path": err_file, "reason": reason})

    return JSONResponse(
        status_code=200,
        content={
            "kind": kind,
            "accepted": accepted,
            "rejected": rejected,
            "roots_registered": roots_registered,
        },
    )
