"""Model integrity manager: SHA256-verified, resumable model downloads.

WHAT IT GUARDS AGAINST. A model path is not trusted because it exists: pinned
files are rehashed before reuse, unpinned URLs are rejected, and failed repair
leaves suspect bytes outside the active filename. Partial downloads resume only
for an exact manifest entry.

WHAT IT DOES. `app/model_manifest.json` lists checked models with expected size and SHA256.
`verify_and_repair` hashes the actual bytes on each check; cached size/mtime metadata
cannot substitute for content verification:

  * downloads write to `<file>.part` and resume with an HTTP Range request;
  * a finished download is size- and hash-checked before it is renamed into
    place, so a bad transfer never becomes the model;
  * a local file that fails its hash is moved to a unique quarantine path. If
    replacement fails, the suspect bytes remain quarantined and are not loadable.

`get_status()` is the progress snapshot the React splash screen polls through
`GET /api/models/integrity` while this runs.

TLS verification is enabled by a private HTTPS opener. Redirects are rejected
before a destination request is sent; adding a CDN requires an explicit host
allowlist.
"""
from __future__ import annotations

import errno
import hashlib
import http.client
import ipaddress
import json
import ntpath
import os
import re
import socket
import ssl
import stat
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from contextlib import contextmanager
from typing import Callable, Dict, List, Optional
from urllib.parse import urlparse

from roop.degrade import swallowed as _swallowed

APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MANIFEST = os.path.join(APP_DIR, "model_manifest.json")
DEFAULT_MODELS_DIR = os.path.join(APP_DIR, "models")
_HASH_CHUNK = 4 * 1024 * 1024
_DOWNLOAD_CHUNK = 1024 * 1024
_USER_AGENT = "roop-ultimate-model-integrity/1"

ProgressFn = Callable[[int, int], None]


class DownloadError(RuntimeError):
    """A model could not be fetched, or what arrived failed verification."""


class _UnsafeModelPath(DownloadError):
    """Non-retryable link/reparse/hardlink violation on a model path."""


@dataclass(frozen=True)
class ModelEntry:
    file: str
    sha256: str
    size: int
    urls: tuple
    required: bool = True
    family: str = ""
    description: str = ""
    license: str = ""
    on_demand: bool = False     # verified when its feature loads it, not at every start


def load_manifest(path: Optional[str] = None) -> List[ModelEntry]:
    with open(path or DEFAULT_MANIFEST, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    entries = []
    for item in data.get("models", []):
        file = str(item["file"])
        _validate_relative_model_path(file)
        entries.append(ModelEntry(
            file=file,
            sha256=str(item["sha256"]).lower(),
            size=int(item["size"]),
            urls=tuple(item.get("urls") or ()),
            required=bool(item.get("required", True)),
            family=str(item.get("family", "")),
            description=str(item.get("description", "")),
            license=str(item.get("license", "")),
            on_demand=bool(item.get("on_demand", False)),
        ))
    return entries


def _validate_relative_model_path(value: str) -> str:
    """Reject manifest names that can escape the model root or name ADS paths."""
    if not isinstance(value, str) or not value or "\x00" in value:
        raise ValueError("model path must be a non-empty relative path")
    normalized = value.replace("\\", "/")
    if normalized.startswith("/") or ntpath.splitdrive(normalized)[0]:
        raise ValueError("model path must be relative")
    parts = normalized.split("/")
    if any(part in ("", ".", "..") or ":" in part for part in parts):
        raise ValueError("model path contains an unsafe component")
    return "/".join(parts)


def _is_link_or_reparse(path: str) -> bool:
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        return False
    if stat.S_ISLNK(info.st_mode):
        return True
    isjunction = getattr(os.path, "isjunction", None)
    if isjunction is not None and isjunction(path):
        return True
    return bool(getattr(info, "st_file_attributes", 0) & 0x400)


def _reject_link_components(path: str) -> None:
    absolute = os.path.abspath(path)
    drive, tail = os.path.splitdrive(absolute)
    current = drive + os.sep if drive else os.sep
    for component in tail.split(os.sep):
        if not component:
            continue
        current = os.path.join(current, component)
        if _is_link_or_reparse(current):
            raise _UnsafeModelPath("model destination contains a symlink or reparse point")


def _model_path(models_dir: str, relative: str) -> str:
    try:
        relative = _validate_relative_model_path(relative)
    except ValueError as exc:
        raise DownloadError("unsafe model-relative path") from exc
    root = os.path.realpath(os.path.abspath(models_dir))
    dest = os.path.abspath(os.path.join(root, *relative.split("/")))
    try:
        if os.path.normcase(os.path.commonpath((root, dest))) != os.path.normcase(root):
            raise ValueError("model path escapes model root")
    except ValueError as exc:
        raise DownloadError("model path escapes model root") from exc
    current = root
    for component in relative.split("/"):
        current = os.path.join(current, component)
        if _is_link_or_reparse(current):
            raise DownloadError("model path contains a symlink or reparse point")
    return dest


def lookup(filename: str, manifest: Optional[List[ModelEntry]] = None) -> Optional[ModelEntry]:
    """The manifest entry for this exact model-relative path, or None if unlisted."""
    path = os.path.normcase(os.path.normpath(str(filename).replace(chr(92), "/")))
    try:
        entries = manifest if manifest is not None else load_manifest()
    except (OSError, ValueError, KeyError) as exc:
        _swallowed("roop/model_integrity.py:lookup", exc, "treating file as unlisted")
        return None
    for entry in entries:
        relative = os.path.normcase(os.path.normpath(entry.file.replace(chr(92), "/")))
        models_suffix = os.path.normcase(os.path.join(os.sep, "models", relative))
        if path == relative or path.endswith(models_suffix):
            return entry
    return None


def require_admitted_model_file(path: str) -> str:
    """Return an exact registry path only after current bytes pass STRICT_FREE admission."""
    from roop import artifact_registry

    root = os.path.realpath(os.path.join(os.path.dirname(__file__), "..", ".."))
    raw = os.fspath(path)
    if any(part == ".." for part in raw.replace("\\", "/").split("/")):
        raise DownloadError("model path contains traversal")
    candidate = os.path.abspath(raw if os.path.isabs(raw) else os.path.join(root, raw))
    try:
        relative = os.path.relpath(candidate, root).replace("\\", "/")
    except ValueError as exc:
        raise DownloadError("model path is outside the repository") from exc
    if relative == ".." or relative.startswith("../"):
        raise DownloadError("model path is outside the repository")

    try:
        records = artifact_registry.load_registry()
        matches = [record for record in records.values()
                   if isinstance(record.get("path"), str)
                   and os.path.normcase(record["path"]) == os.path.normcase(relative)]
    except Exception as exc:
        raise DownloadError("model rights registry is unavailable") from exc
    admitted = len(matches) == 1 and artifact_registry.is_admitted_path(candidate)
    owner = None if admitted else artifact_registry.owner_local_entry_for_path(relative)
    if not admitted and owner is None:
        raise DownloadError("model path is not uniquely admitted for STRICT_FREE use")
    if owner is not None:
        size, expected = owner["size"], owner["sha256"]      # the bytes are still hashed below
    else:
        record = matches[0]
        size, expected = record.get("expected_size_bytes"), record.get("sha256")
        if (type(size) is not int or size <= 0 or record.get("size_status") != "VERIFIED"
                or not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected)
                or record.get("hash_status") != "VERIFIED"):
            raise DownloadError("model path has no verified size and SHA256")

    descriptor = None
    try:
        _reject_link_components(candidate)
        named = os.lstat(candidate)
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        if hasattr(os, "O_BINARY"):
            flags |= os.O_BINARY
        descriptor = os.open(candidate, flags)
        opened = os.fstat(descriptor)
        if (_is_link_or_reparse(candidate) or not stat.S_ISREG(opened.st_mode)
                or (named.st_dev, named.st_ino) != (opened.st_dev, opened.st_ino)
                or opened.st_size != size):
            raise DownloadError("model bytes are not a regular file of the admitted size")
        digest = hashlib.sha256()
        with os.fdopen(descriptor, "rb") as handle:
            descriptor = None
            while True:
                block = handle.read(_HASH_CHUNK)
                if not block:
                    break
                digest.update(block)
            finished = os.fstat(handle.fileno())
            after = os.lstat(candidate)
        if ((finished.st_dev, finished.st_ino, finished.st_size, finished.st_mtime_ns)
                != (opened.st_dev, opened.st_ino, size, opened.st_mtime_ns)
                or (after.st_dev, after.st_ino) != (opened.st_dev, opened.st_ino)
                or digest.hexdigest() != expected):
            raise DownloadError("model bytes changed or do not match the admitted SHA256")
    except OSError as exc:
        raise DownloadError("model file could not be safely verified") from exc
    finally:
        if descriptor is not None:
            os.close(descriptor)
    return candidate


# ── hashing ──────────────────────────────────────────────────────────────────

def sha256_file(path: str, progress: Optional[ProgressFn] = None) -> str:
    digest = hashlib.sha256()
    total = os.path.getsize(path)
    done = 0
    with open(path, "rb") as handle:
        while True:
            block = handle.read(_HASH_CHUNK)
            if not block:
                break
            digest.update(block)
            done += len(block)
            if progress is not None:
                progress(done, total)
    return digest.hexdigest()


# ── resumable download ───────────────────────────────────────────────────────

# shortcut: reject all redirects until each manifest URL has an explicit host allowlist.
class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, file_pointer, code, message, headers, new_url):
        return None


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    """HTTPS connection pinned to the addresses already checked by the caller."""

    def __init__(self, host, *, pinned_addresses, server_hostname, **kwargs):
        self._pinned_addresses = tuple(pinned_addresses)
        self._server_hostname = server_hostname
        if not self._pinned_addresses:
            raise DownloadError("model hostname has no validated address")
        super().__init__(host, **kwargs)

    def connect(self):
        if self._tunnel_host:
            raise OSError("proxy tunnels are disabled for pinned model downloads")

        errors = []
        raw = None
        for family, socktype, proto, sockaddr in self._pinned_addresses:
            candidate = None
            try:
                candidate = socket.socket(family, socktype, proto)
                if self.timeout is not socket._GLOBAL_DEFAULT_TIMEOUT:
                    candidate.settimeout(self.timeout)
                if self.source_address:
                    candidate.bind(self.source_address)
                candidate.connect(sockaddr)
                raw = candidate
                break
            except OSError as exc:
                errors.append(exc)
                if candidate is not None:
                    candidate.close()
        if raw is None:
            if errors:
                raise errors[-1]
            raise OSError("no validated model address was available")

        try:
            self.sock = self._context.wrap_socket(
                raw, server_hostname=self._server_hostname
            )
        except BaseException:
            raw.close()
            raise


class _PinnedHTTPSHandler(urllib.request.HTTPSHandler):
    def __init__(self, pinned_addresses, server_hostname):
        context = ssl.create_default_context()
        if context.verify_mode != ssl.CERT_REQUIRED or not context.check_hostname:
            raise DownloadError("model TLS certificate and hostname verification are required")
        self._pinned_addresses = tuple(pinned_addresses)
        self._server_hostname = server_hostname
        super().__init__(context=context, check_hostname=True)

    def https_open(self, req):
        parsed = urlparse(req.full_url)
        if (parsed.scheme != "https" or parsed.hostname != self._server_hostname
                or parsed.hostname is None):
            raise DownloadError("pinned model transport received a different hostname")
        return self.do_open(
            _PinnedHTTPSConnection,
            req,
            context=self._context,
            pinned_addresses=self._pinned_addresses,
            server_hostname=self._server_hostname,
        )


def _verified_opener(pinned_addresses, server_hostname):
    return urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        _NoRedirect(),
        _PinnedHTTPSHandler(pinned_addresses, server_hostname),
    )


_ARTIFACT_STATE = threading.local()


@contextmanager
def _artifact_lock(dest: str):
    """Serialize writers across threads and processes for one target path.

    Re-entrant within one thread: repair_artifact holds the lock and calls
    download_resumable, which takes it again. A second descriptor for the same
    file conflicts with the first on both Windows and POSIX, so without this a
    nested acquisition would wait on itself.
    """
    held = getattr(_ARTIFACT_STATE, "held", None)
    if held is None:
        held = _ARTIFACT_STATE.held = set()
    if dest in held:
        yield
        return
    lock_path = dest + ".lock"
    _reject_link_components(lock_path)
    flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY
    fd = os.open(lock_path, flags, 0o600)
    locked = False
    try:
        named = os.lstat(lock_path)
        opened = os.fstat(fd)
        if (_is_link_or_reparse(lock_path) or not stat.S_ISREG(opened.st_mode)
                or (named.st_dev, named.st_ino) != (opened.st_dev, opened.st_ino)
                or getattr(opened, "st_nlink", 1) != 1):
            raise DownloadError("unsafe model lock file")
        if os.name == "nt":
            import msvcrt
            if opened.st_size == 0:
                os.write(fd, b"\0")
                os.fsync(fd)
            while True:
                try:
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                    locked = True
                    break
                except OSError as exc:
                    if exc.errno not in (errno.EACCES, errno.EDEADLK):
                        raise
                    time.sleep(0.05)
        else:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_EX)
            locked = True
        held.add(dest)
        yield
    finally:
        held.discard(dest)
        if locked:
            if os.name == "nt":
                import msvcrt
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


class _InvalidResponse(DownloadError):
    """A response is malformed or exceeds its pinned envelope; discard its part."""


def _open(url: str, offset: int, timeout: float, opener):
    headers = {"User-Agent": _USER_AGENT}
    if offset > 0:
        headers["Range"] = "bytes=%d-" % offset
    request = urllib.request.Request(url, headers=headers)
    return opener(request, timeout=timeout)


def _status_of(response) -> int:
    status = getattr(response, "status", None)
    if status is None:
        status = response.getcode()
    return int(status or 200)


def _safe_file_writer(path: str, append: bool):
    """Open a regular part file without following an existing link."""
    _reject_link_components(path)
    flags = os.O_WRONLY | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
    if append:
        flags |= os.O_APPEND
    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY
    fd = os.open(path, flags, 0o600)
    try:
        opened = os.fstat(fd)
        named = os.lstat(path)
        if (_is_link_or_reparse(path) or not stat.S_ISREG(opened.st_mode)
                or (named.st_dev, named.st_ino) != (opened.st_dev, opened.st_ino)
                or getattr(opened, "st_nlink", 1) != 1):
            raise _UnsafeModelPath("unsafe partial model file")
        if not append:
            os.ftruncate(fd, 0)
        return os.fdopen(fd, "ab" if append else "wb")
    except BaseException:
        os.close(fd)
        raise


def _validate_download_metadata(url: str, expected_size: Optional[int],
                                expected_sha256: Optional[str]):
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.hostname:
        raise DownloadError("model URL must use HTTPS")
    host = parsed.hostname.rstrip(".").lower()
    if (parsed.username or parsed.password or parsed.query or parsed.fragment
            or host == "localhost" or host.endswith((".localhost", ".local"))):
        raise DownloadError("model URL contains credentials or a local endpoint")
    try:
        if not ipaddress.ip_address(host).is_global:
            raise DownloadError("model URL uses a non-public IP address")
    except ValueError:
        pass
    if (not isinstance(expected_size, int) or isinstance(expected_size, bool)
            or expected_size <= 0):
        raise DownloadError("expected size is required")
    if not isinstance(expected_sha256, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", expected_sha256):
        raise DownloadError("expected SHA256 is required and must be valid")
    return parsed


def _verify_public_resolution(parsed):
    """Return TCP addresses after rejecting mixed/private DNS answers."""
    try:
        answers = socket.getaddrinfo(parsed.hostname, parsed.port or 443,
                                     type=socket.SOCK_STREAM)
    except OSError as exc:
        raise DownloadError("model hostname could not be resolved") from exc
    if not answers:
        raise DownloadError("model hostname has no address")
    pinned = []
    for answer in answers:
        try:
            family, socktype, proto, _, sockaddr = answer
            address_text = sockaddr[0]
            address = ipaddress.ip_address(address_text.split("%", 1)[0])
        except (ValueError, IndexError, TypeError) as exc:
            raise DownloadError("model hostname resolved to an invalid address") from exc
        if not address.is_global:
            raise DownloadError("model hostname resolved to a non-public IP address")
        if (family not in (socket.AF_INET, socket.AF_INET6)
                or socktype != socket.SOCK_STREAM
                or int(sockaddr[1]) != (parsed.port or 443)
                or "%" in address_text
                or (family == socket.AF_INET6 and len(sockaddr) > 3 and sockaddr[3] != 0)):
            raise DownloadError("model hostname resolved to an unsupported TCP address")
        pinned.append((family, socktype, proto, sockaddr))
    return tuple(pinned)


def download_resumable(url: str, dest: str, *, expected_size: Optional[int] = None,
                       expected_sha256: Optional[str] = None,
                       progress: Optional[ProgressFn] = None,
                       timeout: float = 30.0, retries: int = 4,
                       backoff: float = 1.5,
                       opener=None, sleep=time.sleep) -> str:
    parsed = _validate_download_metadata(url, expected_size, expected_sha256)
    pinned_addresses = _verify_public_resolution(parsed)
    if opener is None:
        opener = _verified_opener(pinned_addresses, parsed.hostname).open
    dest = os.path.abspath(dest)
    _reject_link_components(dest)
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    _reject_link_components(dest)
    with _artifact_lock(dest):
        _reject_link_components(dest + ".part")
        if os.path.lexists(dest):
            _reject_link_components(dest)
            info = os.stat(dest, follow_symlinks=False)
            if not stat.S_ISREG(info.st_mode):
                raise DownloadError("model destination is not a regular file")
            if (info.st_size == expected_size
                    and sha256_file(dest).lower() == expected_sha256.lower()):
                return dest
        return _download_resumable_locked(
            url, dest, expected_size=expected_size, expected_sha256=expected_sha256,
            progress=progress, timeout=timeout, retries=retries, backoff=backoff,
            opener=opener, sleep=sleep)


def _download_resumable_locked(url: str, dest: str, *, expected_size: Optional[int],
                               expected_sha256: Optional[str],
                               progress: Optional[ProgressFn], timeout: float,
                               retries: int, backoff: float, opener, sleep) -> str:
    """Fetch *url* into *dest* through `<dest>.part`, resuming across failures.

    Resumes within this call (each retry continues from the bytes already on
    disk) and across calls (a `.part` left by a killed process is continued,
    not discarded).  Raises DownloadError if the transfer cannot be completed
    or the result does not match *expected_size* / *expected_sha256*; on a
    verification failure the `.part` is deleted, because resuming onto bytes
    that are already wrong can never produce the right file.
    """
    parsed = _validate_download_metadata(url, expected_size, expected_sha256)
    if opener is None:
        raise DownloadError("model transport has no pinned HTTPS opener")
    part = dest + ".part"
    _reject_link_components(part)
    last_error: Optional[BaseException] = None

    for attempt in range(retries + 1):
        _reject_link_components(part)
        if os.path.lexists(part):
            part_stat = os.lstat(part)
            if not stat.S_ISREG(part_stat.st_mode) or getattr(part_stat, "st_nlink", 1) != 1:
                raise _UnsafeModelPath("unsafe partial model file")
        have = os.path.getsize(part) if os.path.lexists(part) else 0
        if expected_size and have > expected_size:
            os.unlink(part)
            have = 0
        if expected_size and have == expected_size:
            last_error = None
            break
        try:
            with _open(url, have, timeout, opener) as response:
                final_url = response.geturl() if hasattr(response, "geturl") else url
                final = urlparse(final_url)
                if (final.scheme != "https" or final.hostname != parsed.hostname):
                    raise _InvalidResponse("unsafe redirect destination")
                status = _status_of(response)
                if status not in (200, 206):
                    raise _InvalidResponse("unexpected HTTP status")
                if have and status != 206:
                    # The server ignored the Range header: it is sending the
                    # whole file, so the partial bytes must be discarded.
                    have = 0
                content_range = response.headers.get("Content-Range")
                if status == 206:
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", content_range or "")
                    if not match:
                        raise _InvalidResponse("missing or malformed Content-Range")
                    start, end, total_size = map(int, match.groups())
                    if (start != have or end < start or total_size != expected_size
                            or end >= total_size):
                        raise _InvalidResponse("Content-Range does not match the pinned file")
                    response_size = end - start + 1
                else:
                    response_size = expected_size
                length = response.headers.get("Content-Length")
                if length is not None:
                    try:
                        declared = int(length)
                    except (TypeError, ValueError) as exc:
                        raise _InvalidResponse("invalid Content-Length") from exc
                    if declared < 0 or declared > expected_size - have:
                        raise _InvalidResponse("response exceeds pinned model size")
                    if status == 206 and declared != response_size:
                        raise _InvalidResponse("Content-Length disagrees with Content-Range")
                total = expected_size
                done = have
                with _safe_file_writer(part, bool(have)) as out:
                    while True:
                        block = response.read(_DOWNLOAD_CHUNK)
                        if not block:
                            break
                        if done + len(block) > expected_size:
                            raise _InvalidResponse("response exceeds pinned model size")
                        out.write(block)
                        done += len(block)
                        if progress is not None:
                            progress(done, total)
                    out.flush()
                    os.fsync(out.fileno())
                if total and done < total:
                    raise DownloadError("connection closed at %d of %d bytes" % (done, total))
            last_error = None
            break
        except urllib.error.HTTPError as exc:
            if exc.code == 416 and have and (not expected_size or have == expected_size):
                # Range starts at the end: the .part already holds everything.
                last_error = None
                break
            last_error = exc
            if exc.code in (300, 301, 302, 303, 305, 307, 308, 401, 403, 404, 410):
                break  # redirects and permanent errors need an explicit new URL
        except _InvalidResponse as exc:
            last_error = exc
            try:
                os.unlink(part)
            except OSError:
                pass
            break
        except urllib.error.URLError as exc:
            last_error = exc
            if isinstance(exc.reason, ssl.SSLCertVerificationError):
                break
        except _UnsafeModelPath:
            raise
        except (OSError, DownloadError, ValueError) as exc:
            last_error = exc
        if attempt < retries:
            sleep(backoff * (2 ** attempt))

    if last_error is not None:
        if isinstance(last_error, _InvalidResponse):
            detail = str(last_error)
        elif isinstance(last_error, urllib.error.HTTPError):
            detail = "HTTP %d" % last_error.code
        else:
            detail = type(last_error).__name__
        raise DownloadError("model download failed (%s)" % detail)
    if not os.path.lexists(part):
        raise DownloadError("model download produced no partial file")
    _reject_link_components(part)
    size = os.path.getsize(part)
    if size != expected_size:
        os.unlink(part)
        raise DownloadError("model size %d does not match expected %d" % (size, expected_size))
    digest = sha256_file(part)
    if digest.lower() != expected_sha256.lower():
        os.unlink(part)
        raise DownloadError("model sha256 does not match the pinned digest")
    os.replace(part, dest)
    _reject_link_components(dest)
    info = os.stat(dest, follow_symlinks=False)
    if (not stat.S_ISREG(info.st_mode) or info.st_size != expected_size
            or sha256_file(dest).lower() != expected_sha256.lower()):
        quarantine_file(dest)
        raise DownloadError("published model failed post-publish verification")
    return dest


def quarantine_file(path: str) -> str:
    """Move suspect model bytes to a unique, non-loadable sibling without replacing prior backups."""
    directory = os.path.dirname(os.path.abspath(path))
    descriptor, quarantine = tempfile.mkstemp(
        prefix=os.path.basename(path) + ".corrupt.", dir=directory)
    os.close(descriptor)
    try:
        os.replace(path, quarantine)
    except OSError:
        try:
            os.remove(quarantine)
        except OSError:
            pass
        raise
    return quarantine


def fetch_entry(entry: ModelEntry, models_dir: str,
                progress: Optional[ProgressFn] = None, **kwargs) -> str:
    """Download one manifest entry, trying its URLs in order."""
    dest = _model_path(models_dir, entry.file)
    require_admitted_entry(entry, dest)
    errors = []
    for url in entry.urls:
        try:
            return download_resumable(url, dest, expected_size=entry.size,
                                      expected_sha256=entry.sha256,
                                      progress=progress, **kwargs)
        except _UnsafeModelPath:
            raise
        except DownloadError as exc:
            errors.append(str(exc))
    raise DownloadError("; ".join(errors) or "%s has no download URL" % entry.file)


def _pinned_file_present(path: str, entry: ModelEntry) -> bool:
    if os.path.islink(path) or not os.path.isfile(path):
        return False
    return (os.path.getsize(path) == entry.size
            and sha256_file(path).lower() == entry.sha256.lower())


def repair_artifact(entry: ModelEntry, dest: str, urls: List[str], *, allow_network: bool,
                    progress: Optional[ProgressFn] = None, **kwargs) -> str:
    """Verify, quarantine and refetch one artifact as one transaction under its lock.

    Callers hash without the lock to decide that repair is needed; this re-checks
    under the lock, so a writer that published good bytes in between is kept
    rather than moved aside. Returns "ok" when the bytes verify, "disabled" when
    they do not and network acquisition is off (bad bytes moved aside), or
    "repaired" after a verified refetch. Raises DownloadError when every URL
    fails and OSError when the bad bytes cannot be moved aside.
    """
    dest = os.path.abspath(dest)
    _reject_link_components(dest)
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    with _artifact_lock(dest):
        if _pinned_file_present(dest, entry):
            return "ok"
        if allow_network:
            require_admitted_entry(entry, dest)    # refuse before anything is moved aside
        quarantine = quarantine_file(dest) if os.path.lexists(dest) else None
        if not allow_network:
            return "disabled"
        errors = []
        for url in urls:
            try:
                download_resumable(url, dest, expected_size=entry.size,
                                   expected_sha256=entry.sha256, progress=progress, **kwargs)
            except _UnsafeModelPath:
                raise
            except DownloadError as exc:
                errors.append(str(exc))
                continue
            if quarantine is not None:
                try:
                    os.remove(quarantine)
                except OSError:
                    pass  # non-loadable leftover; the verified copy is already in place
            return "repaired"
        raise DownloadError("; ".join(errors) or "%s has no download URL" % entry.file)


# ── progress state (read by GET /api/models/integrity) ───────────────────────

class IntegrityStatus:
    """Thread-safe snapshot of the running check, for the splash screen."""

    def __init__(self):
        self._lock = threading.Lock()
        self.reset()

    def reset(self):
        with getattr(self, "_lock", threading.Lock()):
            self.phase = "idle"       # idle|checking|downloading|ready|degraded
            self.message = ""
            self.files: Dict[str, dict] = {}
            self.started_at = None
            self.finished_at = None

    def begin(self, entries: List[ModelEntry]):
        with self._lock:
            self.phase = "checking"
            self.message = "Verifying models"
            self.started_at = time.time()
            self.finished_at = None
            self.files = {e.file: {"file": e.file, "family": e.family,
                                   "required": e.required, "status": "pending",
                                   "integrity_status": "pending",
                                   "admission_status": "unknown", "usable": False,
                                   "bytes_done": 0, "bytes_total": e.size,
                                   "error": ""} for e in entries}

    def update(self, name: str, **fields):
        with self._lock:
            row = self.files.setdefault(name, {"file": name})
            row.update(fields)
            if fields.get("status") == "downloading":
                self.phase = "downloading"
                self.message = "Downloading %s" % name

    def finish(self, phase: str, message: str):
        with self._lock:
            self.phase = phase
            self.message = message
            self.finished_at = time.time()

    def snapshot(self) -> dict:
        with self._lock:
            files = [dict(row) for row in self.files.values()]
            phase, message = self.phase, self.message
            started, finished = self.started_at, self.finished_at
        downloading = [f for f in files if f.get("status") == "downloading"]
        done = sum(int(f.get("bytes_done") or 0) for f in downloading)
        total = sum(int(f.get("bytes_total") or 0) for f in downloading)
        return {
            "phase": phase,
            "message": message,
            "busy": phase in ("checking", "downloading"),
            "byte_integrity_ok": bool(files) and all(
                f.get("integrity_status") == "verified" for f in files),
            "strict_free_ready": bool(files) and phase == "ready" and all(
                f.get("usable") is True and f.get("admission_status") != "owner_local" for f in files),
            "files": files,
            "download_bytes_done": done,
            "download_bytes_total": total,
            "download_percent": (100.0 * done / total) if total else None,
            "started_at": started,
            "finished_at": finished,
        }


STATUS = IntegrityStatus()


def get_status() -> dict:
    return STATUS.snapshot()


def run_asset_check(models_dir: Optional[str] = None, *, repair: bool = False) -> int:
    """`run.py --check-assets` / `--repair-assets`: JSON report on stdout, exit code.

    Exit 0 only when every manifest model is byte-verified and admitted.
    """
    verify_and_repair(models_dir, download=repair, log=lambda line: print(line, file=sys.stderr))
    report = STATUS.snapshot()
    print(json.dumps(report, indent=2))
    files = report['files']
    return 0 if files and all(row['usable'] for row in files) else 1


# ── the startup check ────────────────────────────────────────────────────────

def _throttled(name: str, key: str, status: IntegrityStatus, interval: float = 0.25):
    last = {"t": 0.0}

    def report(done: int, total: int):
        now = time.monotonic()
        if now - last["t"] < interval and done < total:
            return
        last["t"] = now
        status.update(name, **{key: done, "bytes_total": total})
    return report


def _strict_free_admitted(path: str) -> bool:
    try:
        from roop import artifact_registry
        if artifact_registry.is_admitted_path(path):
            return True
        # Bytes the owner approved for this machine (ROOP_OWNER_LOCAL_RIGHTS) are admitted only after hashing.
        return (artifact_registry.owner_local_override_file() is not None
                and bool(require_admitted_model_file(path)))
    except DownloadError:
        return False
    except Exception as exc:
        _swallowed("roop/model_integrity.py:strict-free-admission", exc,
                   "treating model as blocked")
        return False


def require_admitted_entry(entry: ModelEntry, path: str) -> dict:
    """Bind a manifest entry to one admitted registry record before use or network."""
    from roop import artifact_registry

    root = os.path.realpath(os.path.join(APP_DIR, os.pardir))
    candidate = os.path.abspath(path)
    try:
        relative = os.path.relpath(candidate, root).replace("\\", "/")
    except ValueError as exc:
        raise DownloadError("model path is outside the repository") from exc
    if relative == ".." or relative.startswith("../"):
        raise DownloadError("model path is outside the repository")

    try:
        records = artifact_registry.load_registry()
        matches = [record for record in records.values()
                   if isinstance(record.get("path"), str)
                   and os.path.normcase(record["path"]) == os.path.normcase(relative)]
        if (len(matches) != 1
                or not artifact_registry.is_admitted_path(candidate)):
            raise DownloadError("model path is not uniquely admitted for STRICT_FREE use")
    except DownloadError:
        raise
    except Exception as exc:
        raise DownloadError("model rights registry is unavailable") from exc

    record = matches[0]
    expected_size = record.get("expected_size_bytes")
    expected_sha256 = record.get("sha256")
    acquisition_urls = record.get("acquisition_urls")
    if (type(expected_size) is not int or expected_size <= 0
            or not isinstance(expected_sha256, str)
            or not re.fullmatch(r"[0-9a-f]{64}", expected_sha256)
            or type(entry.size) is not int or entry.size != expected_size
            or not isinstance(entry.sha256, str)
            or entry.sha256.lower() != expected_sha256):
        raise DownloadError("manifest size or SHA256 does not match the admitted artifact")
    if (not isinstance(acquisition_urls, list)
            or not isinstance(entry.urls, (list, tuple)) or not entry.urls
            or not all(isinstance(url, str) and url for url in entry.urls)
            or not set(entry.urls).issubset(set(acquisition_urls))):
        raise DownloadError("manifest URL is not an admitted acquisition source")
    return record


def verify_and_repair(models_dir: Optional[str] = None,
                      manifest: Optional[List[ModelEntry]] = None, *,
                      download: bool = False,
                      status: Optional[IntegrityStatus] = None,
                      log: Callable[[str], None] = print,
                      **download_kwargs) -> dict:
    """Hash every manifest model; fetch missing or corrupt entries only when requested.

    `on_demand` entries are left out unless the caller passes them: they are gigabytes no
    default render opens, and their loader hashes them itself (roop/tracking_models.py).

    Never raises for a model problem: startup policy for a missing model is
    "warn and continue" (utilities._handle_missing_model), and a model the
    user's configuration does not use must not keep the app from opening.
    The returned report -- and the splash -- say exactly what is wrong.
    """
    models_dir = models_dir or DEFAULT_MODELS_DIR
    from roop import artifact_registry
    status = status or STATUS
    entries = manifest if manifest is not None else [e for e in load_manifest() if not e.on_demand]
    if download:
        os.makedirs(models_dir, exist_ok=True)
    status.begin(entries)
    results: Dict[str, str] = {}

    for entry in entries:
        try:
            path = _model_path(models_dir, entry.file)
        except (DownloadError, ValueError) as exc:
            status.update(entry.file, status="corrupt", error=str(exc))
            results[entry.file] = "corrupt"
            continue
        admitted = _strict_free_admitted(path)
        # Approved by the owner for this PC (ROOP_OWNER_LOCAL_RIGHTS): usable, never STRICT_FREE, never downloaded.
        owner_local = admitted and not artifact_registry.is_admitted_path(path)
        admission_error = "STRICT_FREE rights admission is blocked."
        if admitted and not owner_local:
            try:
                require_admitted_entry(entry, path)
            except DownloadError as exc:
                admitted = False
                admission_error = str(exc)
        admission = "owner_local" if owner_local else "admitted" if admitted else "blocked"
        status.update(entry.file, admission_status=admission)
        if os.path.isfile(path):
            status.update(entry.file, status="verifying", bytes_done=0)
            try:
                digest = sha256_file(path, _throttled(entry.file, "bytes_done", status))
            except OSError as exc:
                digest = "unreadable: %s" % exc
            if digest == entry.sha256:
                usable = admitted
                status.update(
                    entry.file,
                    status="ok" if usable else "missing",
                    integrity_status="verified",
                    admission_status=admission,
                    usable=usable,
                    bytes_done=entry.size,
                    error="" if usable else "Bytes are verified, but " + admission_error,
                )
                results[entry.file] = "ok" if usable else "blocked"
                continue
            log("[ModelIntegrity] %s FAILED its SHA256 check (got %s, expected %s)"
                % (entry.file, digest[:16], entry.sha256[:16]))
            if not download or not admitted or owner_local:
                status.update(
                    entry.file,
                    status="corrupt",
                    integrity_status="corrupt",
                    admission_status=admission,
                    usable=False,
                    error=("sha256 mismatch" if admitted else
                           "Bytes are corrupt, and STRICT_FREE rights admission is blocked."),
                )
                results[entry.file] = "corrupt"
                continue
            try:
                status.update(entry.file, status="downloading", bytes_done=0)
                outcome = repair_artifact(
                    entry, path, entry.urls, allow_network=True,
                    progress=_throttled(entry.file, "bytes_done", status), **download_kwargs)
            except (DownloadError, OSError) as exc:
                status.update(entry.file, status="corrupt", integrity_status="corrupt",
                              admission_status=admission, usable=False, error=str(exc))
                results[entry.file] = "corrupt"
                log("[ModelIntegrity] could not replace %s (%s)" % (entry.file, exc))
                continue
            status.update(entry.file, status="ok", integrity_status="verified",
                          admission_status="admitted", usable=True,
                          bytes_done=entry.size, error="")
            if outcome == "repaired":
                results[entry.file] = "repaired"
                log("[ModelIntegrity] %s re-downloaded and verified" % entry.file)
            else:
                results[entry.file] = "ok"
                log("[ModelIntegrity] %s verified under its lock; a concurrent writer's copy was kept"
                    % entry.file)
            continue

        if not download or not admitted:
            error = ("missing" if admitted else admission_error + " Model is unavailable for use.")
            status.update(entry.file, status="missing", integrity_status="missing",
                          admission_status=admission, usable=False, error=error)
            results[entry.file] = "missing" if admitted else "blocked"
            continue
        try:
            status.update(entry.file, status="downloading", bytes_done=0)
            log("[ModelIntegrity] downloading %s (%.1f MB)" % (entry.file, entry.size / 2 ** 20))
            fetch_entry(entry, models_dir,
                        _throttled(entry.file, "bytes_done", status), **download_kwargs)
            status.update(entry.file, status="ok", integrity_status="verified",
                          admission_status="admitted", usable=True,
                          bytes_done=entry.size, error="")
            results[entry.file] = "downloaded"
        except (DownloadError, OSError) as exc:
            status.update(entry.file, status="missing", integrity_status="missing",
                          admission_status=admission, usable=False, error=str(exc))
            results[entry.file] = "missing"
            log("[ModelIntegrity] %s is missing and could not be downloaded: %s"
                % (entry.file, exc))

    bad = sorted(name for name, result in results.items()
                 if result in ("missing", "corrupt", "blocked"))
    file_rows = {row.get("file"): row for row in status.snapshot()["files"]}
    blocked = sorted(name for name in results
                     if file_rows.get(name, {}).get("admission_status") == "blocked")
    unverified = sorted(name for name, result in results.items()
                        if result in ("missing", "corrupt"))
    if not results:
        status.finish("degraded", "No model files were listed for verification")
    elif bad:
        messages = []
        if blocked:
            messages.append("STRICT_FREE admission blocked for: " + ", ".join(blocked))
        if unverified:
            messages.append("Unverified models: " + ", ".join(unverified))
        status.finish("degraded", "; ".join(messages))
    else:
        owned = sum(row.get("admission_status") == "owner_local" for row in file_rows.values())
        status.finish("ready", "All %d model files are byte-verified; %d approved by the owner for this PC only"
                      % (len(results), owned) if owned else
                      "All %d model files are byte-verified and STRICT_FREE-admitted" % len(results))
    byte_integrity_ok = bool(results) and all(
        file_rows.get(name, {}).get("integrity_status") == "verified"
        for name in results
    )
    ready = bool(results) and not bad
    return {"results": results, "ok": ready, "ready": ready,
            "byte_integrity_ok": byte_integrity_ok, "problems": bad}
