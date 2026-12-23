"""Output listing, safe file serving, and platform reveal endpoints.

These handlers form one security-sensitive boundary: they expose generated media
without publishing the application tree, and they preserve range requests and
Windows share-delete semantics for active browser players.
"""

from __future__ import annotations

import hashlib
import hmac
import mimetypes
import json
import os
import re
import subprocess
import sys
import threading
import time
from email.utils import formatdate

from fastapi import APIRouter, Body, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

import roop.globals as roop_globals
import safe_paths
from roop import utilities as util
from roop.degrade import swallowed as _swallowed


router = APIRouter()

# Bound by api.py after all route modules have been imported. Both values are
# shared objects, not copies: output state is mutated in place by the run path.
API_TEMP = None
_last_output = {"path": "", "kind": ""}
# Absolute path of the target the latest output was rendered from. Kept apart
# from _last_output because that dict is published verbatim in /api/progress;
# the client only ever gets the /api/output/source URL, never this path.
_output_source = {"path": "", "url": ""}

# Bookkeeping the render path writes into the output folder, which is not a render. The resume
# journal (roop/journal.py: journal.json, written via journal.json.tmp) was listed as an output on
# Home and in Outputs, with a Delete button that would have thrown away the resume point.
_INTERNAL_OUTPUT_FILES = frozenset({"journal.json", "journal.json.tmp"})
_INTERNAL_OUTPUT_SUFFIXES = (".tmp", ".part")
_VERIFIABLE_OUTPUT_STATUSES = frozenset({
    "VERIFIED_TRUSTED_KEY_AND_CONTENT", "VERIFIED_UNTRUSTED_KEY_CONTENT", "LEGACY_METADATA_ONLY",
})
_CONTENT_VERIFIED_STATUSES = frozenset({
    "VERIFIED_TRUSTED_KEY_AND_CONTENT", "VERIFIED_UNTRUSTED_KEY_CONTENT",
})
_MAX_PROVENANCE_BYTES = 16 << 20


def _is_internal_output(name: str) -> bool:
    low = name.lower()
    return (low in _INTERNAL_OUTPUT_FILES or low.endswith(_INTERNAL_OUTPUT_SUFFIXES)
            or low.endswith(".provenance.json"))


def publication_blocker() -> str:
    """Why a finished render could not be signed, or "". Unsigned output is refused, so ask before the render starts."""
    from roop import provenance
    if not provenance.is_provenance_enabled():
        return "output signing is turned off (enable_provenance_signer)"
    try:
        from roop import provenance_v2  # noqa: F401
    except ImportError as exc:
        return f"the Python package {exc.name} that signs outputs is not installed"
    return ""


def unverified_source(paths) -> str:
    """Why a copy of these files must not be signed, or "". Signing it would vouch for bytes nobody checked."""
    if publication_blocker():
        return ""
    for path in paths:
        status = verify_output_provenance(path).get("status")
        if status != "VERIFIED_TRUSTED_KEY_AND_CONTENT":   # the copy is signed as this PC's
            return f"{os.path.basename(path)} has no valid receipt ({status}), so a copy of it cannot be signed"
    return ""


def sign_derived(paths, swap_model: str = "none", sources=()) -> None:
    """Label and sign files made from files already on disk (export, join, edit). Unsigned, the app will not open them."""
    changed = unverified_source(sources)     # again: a source may have changed while the copy was made
    if changed:
        raise RuntimeError(changed)
    from roop import synthetic_label
    if synthetic_label.label_enabled():
        for path in paths:
            synthetic_label.label_file(path)
    if not publication_blocker():
        from api import _commit_output_provenance
        _commit_output_provenance(list(paths), {"swap_model": swap_model})


def media_facts(path: str) -> dict | None:
    """What the file on disk holds, read from its header; None when it cannot be read."""
    from roop.finalize_output import probe_container
    probe = probe_container(path)
    if not probe or not probe.get("video"):
        return None
    video, audio = probe["video"], probe.get("audio")
    return {**{key: video.get(key) for key in ("codec", "width", "height", "fps", "frames", "rotation")},
            "duration_s": video.get("duration_s") or probe.get("format_duration"),
            "audio_codec": audio.get("codec") if audio else None}


def _strict_object(pairs) -> dict:
    keys = [key for key, _ in pairs]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate field in receipt")
    return dict(pairs)


def verify_output_provenance(path: str, recover: bool = True) -> dict:
    """Check a detached receipt against this exact output file before publication."""
    receipt_path = path + ".provenance.json"
    receipt = safe_paths.confine_file(receipt_path, roots=[os.path.dirname(path)])
    if not receipt:
        recovered = _restore_transaction_receipt(path) if recover else None
        if recovered is not None and recovered.get("status") not in _CONTENT_VERIFIED_STATUSES:
            return recovered
        receipt = safe_paths.confine_file(receipt_path, roots=[os.path.dirname(path)])
        if not receipt:
            return {"status": "MISSING", "reason": "detached receipt not found"}
    try:
        with open(receipt, "rb") as fh:
            raw = fh.read(_MAX_PROVENANCE_BYTES + 1)
        if len(raw) > _MAX_PROVENANCE_BYTES:
            return {"status": "INVALID_SIGNATURE", "reason": "receipt exceeds the 16 MiB size limit"}
        doc = json.loads(raw.decode("utf-8"), object_pairs_hook=_strict_object)
    except (OSError, ValueError, UnicodeError) as exc:
        result = {"status": "INVALID_SIGNATURE", "reason": f"receipt could not be read: {exc}"}
    else:
        if isinstance(doc, dict) and doc.get("schema") == "roop.provenance.v1":
            recovered = _restore_transaction_receipt(path) if recover else None
            if recovered is not None:
                if recovered.get("status") in _CONTENT_VERIFIED_STATUSES:
                    return verify_output_provenance(path, recover=False)
                return recovered
            result = {"status": "LEGACY_METADATA_ONLY", "reason": "v1 receipt does not bind trusted final bytes"}
        else:
            try:
                from roop import provenance_v2
                private, trusted = _local_provenance_keys(provenance_v2)
                result = provenance_v2.verify_receipt(path, receipt, trusted)
                if result.get("status") in _VERIFIABLE_OUTPUT_STATUSES and isinstance(doc, dict):
                    result["manifest"] = doc.get("manifest")
                if result.get("status") in _CONTENT_VERIFIED_STATUSES:
                    manifest = doc.get("manifest") if isinstance(doc, dict) else None
                    settings = manifest.get("settings") if isinstance(manifest, dict) else None
                    transaction_id = settings.get("job_transaction_id") if isinstance(settings, dict) else None
                    if transaction_id:
                        if not isinstance(transaction_id, str) or not re.fullmatch(r"[0-9a-f]{32}", transaction_id):
                            result = {"status": "INVALID_TRANSACTION", "reason": "receipt transaction ID is malformed"}
                        else:
                            ledger_path = os.path.join(os.path.dirname(path),
                                                       f".roop-provenance-transaction-{transaction_id}.json")
                            ledger_path = safe_paths.confine_file(
                                ledger_path, roots=[os.path.dirname(path)])
                            if not ledger_path:
                                result = {"status": "INVALID_TRANSACTION", "reason": "transaction ledger is outside the output folder"}
                                return result
                            ledger = provenance_v2.verify_transaction_ledger(ledger_path, trusted)
                            record = ledger.get("record")
                            name = os.path.basename(path)
                            if (not isinstance(record, dict) or name not in record.get("output_names", [])
                                    or record.get("receipts", {}).get(name) != doc):
                                result = {"status": "INCOMPLETE_TRANSACTION",
                                          "reason": ledger.get("reason", "signed job receipt set is incomplete")}
                            elif record.get("state") == "PREPARED":
                                if private is None:
                                    result = {"status": "INCOMPLETE_TRANSACTION",
                                              "reason": "local signing key is unavailable for transaction recovery"}
                                else:
                                    with _recovery_lock:
                                        result = provenance_v2.recover_transaction_ledger(ledger_path, private)
            except (ImportError, OSError, ValueError, TypeError) as exc:
                result = {"status": "VERIFIER_UNAVAILABLE", "reason": f"v2 verifier unavailable: {exc}"}
    if result.get("status") in {"CONTENT_MISMATCH", "INVALID_SIGNATURE"}:
        recovered = _restore_transaction_receipt(path) if recover else None
        if recovered is not None and recovered.get("status") in _CONTENT_VERIFIED_STATUSES:
            return verify_output_provenance(path, recover=False)
    return dict(result)


def _provenance_response(response, status: str):
    response.headers["X-Roop-Provenance"] = status
    return response


def _refuse_unverified_output(status: str, reason: str):
    code = 503 if status == "VERIFIER_UNAVAILABLE" else 409
    return JSONResponse(status_code=code, content={
        "message": "output is not published with a valid content receipt",
        "provenance_status": status,
        "reason": reason,
    })


def _local_provenance_keys(provenance_v2):
    private = None
    key_path = provenance_v2.local_signing_key_path()
    if key_path.is_file():
        try:
            private = provenance_v2.load_or_create_local_key(key_path)
        except ValueError as exc:  # a damaged key stops signing, not checking
            print(f"[Provenance] {exc}", flush=True)
    trusted = provenance_v2.trusted_public_keys()
    if private and provenance_v2.key_id_for_public_key(provenance_v2.public_key_bytes(private)) not in trusted:
        private = None          # revoked: it finishes no interrupted signing either
    return private, trusted


_recovery_lock = threading.RLock()     # recovery writes receipts; checks run in parallel


def _restore_transaction_receipt(path: str) -> dict | None:
    """Recover a missing sidecar from a signed job record after an interrupted publish."""
    with _recovery_lock:
        return _restore_locked(path)


def _restore_locked(path: str) -> dict | None:
    try:
        from roop import provenance_v2
        private, trusted = _local_provenance_keys(provenance_v2)
        root = os.path.dirname(path)
        candidates = [safe_paths.confine_file(os.path.join(root, name), roots=[root])
                      for name in os.listdir(root)
                      if name.startswith(".roop-provenance-transaction-") and name.endswith(".json")]
        name = os.path.basename(path)
        last_failure = None
        for ledger_path in candidates:
            if not ledger_path:
                continue
            transaction = provenance_v2.verify_transaction_ledger(ledger_path, trusted)
            record = transaction.get("record")
            if not isinstance(record, dict) or name not in record.get("output_names", []):
                continue
            if record.get("state") == "PREPARED":
                if private is None:
                    last_failure = {"status": "INCOMPLETE_TRANSACTION", "reason": "local signing key is unavailable for recovery"}
                    continue
                recovered = provenance_v2.recover_transaction_ledger(ledger_path, private)
                if recovered.get("status") == "VERIFIED_TRUSTED_KEY_AND_CONTENT":
                    return recovered
                last_failure = recovered
                continue
            # Tried beside the receipt first: a check must not replace or delete the one already there.
            trial = os.path.join(root, f".{name}.trial.provenance.json")
            provenance_v2.write_receipt(record["receipts"][name], trial)
            result = provenance_v2.verify_receipt(path, trial, trusted)
            if result.get("status") != "VERIFIED_TRUSTED_KEY_AND_CONTENT":   # another key's record restores nothing
                try:
                    os.remove(trial)
                except OSError:
                    pass
                last_failure = result
                continue
            for attempt in range(20):       # Windows refuses while another check is reading the receipt
                try:
                    os.replace(trial, path + ".provenance.json")
                    break
                except PermissionError:
                    if attempt == 19:
                        raise
                    time.sleep(0.05)
            return result
        if last_failure is not None:
            return last_failure
    except (ImportError, OSError, ValueError, TypeError) as exc:
        return {"status": "VERIFIER_UNAVAILABLE", "reason": f"transaction recovery unavailable: {exc}"}
    return None


@router.get("/api/output")
def list_output():
    out = getattr(roop_globals, "output_path", None)
    items = []
    if out and os.path.isdir(out):
        for f in sorted(os.listdir(out), reverse=True):
            full = os.path.join(out, f)
            if os.path.isfile(full) and not f.startswith(".") and not _is_internal_output(f):
                confined = safe_paths.confine_file(full, roots=[out])
                if not confined:
                    continue
                kind = "video" if util.is_video(full) else ("image" if util.is_image(full) else "file")
                provenance = verify_output_provenance(confined)
                items.append({"name": f, "kind": kind, "url": f"/outputs/{f}",
                              "path": f"/outputs/{f}", "absolute_path": full,
                              "mtime": os.path.getmtime(full), "size": os.path.getsize(full),
                              "provenance_status": provenance.get("status", "MISSING"),
                              "content_verified": provenance.get("status") in _CONTENT_VERIFIED_STATUSES,
                               "publishable": provenance.get("status") == "VERIFIED_TRUSTED_KEY_AND_CONTENT"})
    return {"output_path": out, "files": items[:50]}


@router.post("/api/output/delete")
def delete_output(payload: dict = Body(...)):
    filename = payload.get("name")
    out = getattr(roop_globals, "output_path", None)
    if not isinstance(filename, str) or not filename or not out:
        return JSONResponse(status_code=400, content={"message": "invalid parameters"})
    root = safe_paths.confine(out, roots=[out])
    if not root or not os.path.isdir(root):
        return JSONResponse(status_code=400, content={"message": "invalid parameters"})
    if (filename in {".", ".."} or filename.startswith(".") or _is_internal_output(filename)
            or any(c in filename for c in ("/", "\\", "\x00"))):
        return JSONResponse(status_code=404, content={"message": "file not found"})
    try:
        # Unlike an upload, this name identifies an existing directory entry.
        # Do not sanitize it or let the filesystem resolve aliases for it.
        with os.scandir(root) as entries:
            entry = next((e for e in entries if e.name == filename and e.is_file(follow_symlinks=False)), None)
        if entry is None:
            return JSONResponse(status_code=404, content={"message": "file not found"})
        from roop.capturer import release_video
        release_video()         # the review screen may still hold it open
        os.remove(entry.path)
        sidecar = entry.path + ".provenance.json"
        if os.path.isfile(sidecar) and safe_paths.confine_file(sidecar, roots=[root]):
            os.remove(sidecar)
        latest = _last_output.get("absolute_path")
        if latest and safe_paths.canonical(latest) == os.path.normcase(entry.path):
            _last_output.clear()
            _last_output.update({"path": "", "kind": ""})
            _output_source.update({"path": "", "url": ""})
        return {"status": "success"}
    except FileNotFoundError:
        return JSONResponse(status_code=404, content={"message": "file not found"})
    except OSError as e:
        _swallowed("routes_output.py:delete_output", e, "output could not be deleted")
        return JSONResponse(status_code=500, content={"message": f"failed to delete file: {e}"})


@router.post("/api/reveal")
def reveal_output(payload: dict = Body(default={})):
    """Open the OS file manager at the output folder (optionally selecting a file)."""
    target = payload.get("path") or getattr(roop_globals, "output_path", None)
    if not target:
        return JSONResponse(status_code=404, content={"message": "no output folder"})
    # Only the app's own folders can be opened: output, facesets, uploads.
    target = safe_paths.confine(target)
    if not target:
        return JSONResponse(status_code=403, content={"message": "path is outside the allowed folders"})
    is_file = os.path.isfile(target)
    folder = os.path.dirname(target) if is_file else target
    if not os.path.isdir(folder):
        return JSONResponse(status_code=404, content={"message": "folder not found"})
    try:
        if sys.platform.startswith("win"):
            if is_file:
                subprocess.Popen(["explorer", "/select,", target])
            else:
                os.startfile(folder)  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", "-R", target] if is_file else ["open", folder])
        else:
            subprocess.Popen(["xdg-open", folder])
    except Exception as e:
        _swallowed("api.py:3662", e, "fallback continued")
        return JSONResponse(status_code=500, content={"message": str(e)})
    return {"status": "ok", "folder": folder}


def _open_shared(path: str):
    """Open *path* for reading in a way that does NOT lock it against move/delete.

    A normal open() on Windows omits FILE_SHARE_DELETE, so for the life of the
    handle the OS refuses to move/rename/delete the file ("the file is open in
    Python"). While a <video> element streams a finished output, that handle is
    alive — so the user can't move the result out of the output folder. We open
    via CreateFileW with all three share flags (READ|WRITE|DELETE) so Explorer can
    still move or delete the file even while we're streaming it. On non-Windows,
    POSIX already allows unlink/rename of open files, so a plain open() is fine.
    """
    if os.name != "nt":
        return open(path, "rb")
    import ctypes
    import msvcrt
    GENERIC_READ = 0x80000000
    FILE_SHARE_READ, FILE_SHARE_WRITE, FILE_SHARE_DELETE = 0x1, 0x2, 0x4
    OPEN_EXISTING = 3
    FILE_ATTRIBUTE_NORMAL = 0x80
    INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
    CreateFileW = ctypes.windll.kernel32.CreateFileW
    CreateFileW.restype = ctypes.c_void_p
    CreateFileW.argtypes = [ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32,
                            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
                            ctypes.c_void_p]
    handle = CreateFileW(path, GENERIC_READ,
                         FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                         None, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, None)
    if not handle or handle == INVALID_HANDLE_VALUE:
        # Fall back to a normal open rather than failing the request outright.
        return open(path, "rb")
    fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    return os.fdopen(fd, "rb")


def file_etag(size: int, mtime_ns: int) -> str:
    """The validator both ends agree on for a served file.

    Weak (W/) because the bytes are identified by size + mtime rather than
    hashed -- hashing a multi-GB render per request is not an option, and "the
    same file as before" is exactly the promise a weak tag makes.
    """
    return f'W/"{size:x}-{mtime_ns:x}"'


def file_version(path: str) -> str:
    """URL-safe identity of a file's current contents: ``<size>-<mtime_ns>``.

    The output player versions its URL with this (``?v=...``) instead of a
    timestamp. A timestamp made every remount -- every Pinokio tab switch -- a
    new URL, so the browser re-downloaded a finished render it already had,
    while a re-render at the SAME path is precisely the case a timestamp and
    this both catch. Empty string when the file cannot be stat'ed.
    """
    try:
        st = os.stat(path)
    except OSError:
        return ""
    return f"{int(st.st_size):x}-{int(st.st_mtime_ns):x}"


def parse_byte_range(header, size: int):
    """Resolve a ``Range`` header against a file of ``size`` bytes (RFC 9110 14.1.2).

    Returns
      * ``None``            -- no usable range: serve the whole file with 200.
                               (No header, another unit, or a malformed spec:
                               a server MUST ignore those, not fail the request.)
      * ``"unsatisfiable"`` -- answer 416 with ``Content-Range: bytes */size``.
      * ``(start, end)``    -- inclusive byte offsets for a 206.

    What the inline parser this replaces got wrong, each of which a media
    element can send:
      * a SUFFIX range ``bytes=-500`` means "the last 500 bytes"; it was read as
        ``0-500`` -- the first 501 bytes, labelled as the tail. That is the
        request a player makes for an MP4 whose ``moov`` atom is at the end.
      * a range starting at or past EOF was clamped onto the last byte and
        answered 206 with data nobody asked for, instead of 416.
      * ``bytes=9-3`` (end before start) was "repaired" rather than ignored.
    Multiple ranges are not served as multipart; the first is honoured, which
    is all any browser media stack asks for.
    """
    if not header:
        return None
    unit, sep, spec = str(header).strip().partition("=")
    if not sep or unit.strip().lower() != "bytes":
        return None
    first = spec.split(",", 1)[0].strip()
    start_s, dash, end_s = first.partition("-")
    if not dash:
        return None
    start_s, end_s = start_s.strip(), end_s.strip()
    try:
        if not start_s:
            if not end_s:
                return None
            n = int(end_s)
            if n < 0:
                return None
            if n == 0 or size <= 0:
                return "unsatisfiable"
            return (max(0, size - n), size - 1)
        start = int(start_s)
        end = int(end_s) if end_s else None
    except ValueError:
        return None
    if start < 0 or (end is not None and end < start):
        return None
    if start >= size:
        return "unsatisfiable"
    return (start, size - 1 if end is None else min(end, size - 1))


def _handle_is_receipt_bytes(fh, path: str, provenance: dict) -> bool:
    """True while the open handle is still the verified file.

    The path must still name the handle's inode. When the receipt is signed and
    binds a digest, the handle's bytes must also hash to it, so an in-place
    rewrite after verification is refused rather than streamed.
    shortcut: without a signed manifest digest only the inode check applies;
    production content-verified statuses always carry one.
    """
    if not os.path.samestat(os.fstat(fh.fileno()), os.stat(path)):
        return False
    manifest = provenance.get("manifest")
    if (provenance.get("status") not in _CONTENT_VERIFIED_STATUSES
            or not isinstance(manifest, dict) or "sha256" not in manifest):
        return True
    digest, size = hashlib.sha256(), 0
    fh.seek(0)
    for chunk in iter(lambda: fh.read(1024 * 1024), b""):
        digest.update(chunk)
        size += len(chunk)
    return size == manifest.get("size_bytes") and hmac.compare_digest(digest.hexdigest(), manifest["sha256"])


def _stream_verified_output(path: str, request: Request):
    """Verify the receipt and stream from ONE open handle.

    Reopening the path after verification let the file be swapped in between;
    the bytes checked here are the bytes sent. Refusals keep their old shape.
    """
    try:
        fh = _open_shared(path)
    except OSError:
        return JSONResponse(status_code=404, content={"message": "file not found"})
    try:
        provenance = verify_output_provenance(path)
        if provenance.get("status") not in _VERIFIABLE_OUTPUT_STATUSES:
            response = _refuse_unverified_output(provenance.get("status", "MISSING"), provenance.get("reason", ""))
        elif not _handle_is_receipt_bytes(fh, path, provenance):
            response = _refuse_unverified_output("CONTENT_MISMATCH", "output changed during verification")
        else:
            response = _provenance_response(_stream_file_response(path, request, handle=fh), provenance["status"])
    except BaseException:
        fh.close()
        raise
    if not isinstance(response, StreamingResponse):
        fh.close()
    return response


def _stream_file_response(ap: str, request: Request, handle=None):
    """Serve a file with HTTP 206 byte ranges, validators and a share-delete handle.

    Validators matter for the output player: its URL is versioned by the file's
    identity (``file_version``), so re-opening a player on the same render
    revalidates with ``If-None-Match`` / ``If-Range`` and is answered from a stat
    instead of a re-download.

    No hand-written CORS headers. This used to add ``Access-Control-Allow-Origin:
    *`` itself, contradicting the loopback-only policy CORSMiddleware applies to
    every other route (api_access refuses a foreign Origin before this runs, so
    the header only ever misdescribed the policy).
    """
    try:
        st = os.fstat(handle.fileno()) if handle is not None else os.stat(ap)
    except OSError:
        return JSONResponse(status_code=404, content={"message": "file not found"})
    if handle is None and not os.path.isfile(ap):
        return JSONResponse(status_code=404, content={"message": "file not found"})

    file_size = int(st.st_size)
    etag = file_etag(file_size, int(st.st_mtime_ns))
    last_modified = formatdate(st.st_mtime, usegmt=True)
    media_type = mimetypes.guess_type(ap)[0] or "application/octet-stream"
    validators = {
        "Accept-Ranges": "bytes",
        "ETag": etag,
        "Last-Modified": last_modified,
        # Revalidate rather than trust: the same name can be re-rendered. The
        # validator makes that revalidation a stat, not a transfer.
        "Cache-Control": "no-cache",
    }

    range_header = request.headers.get("range")
    # If-Range: "the range only if the file is still the one I have". On a
    # mismatch the client's partial copy is stale, so it gets the whole new
    # file rather than a slice of it spliced onto the old one.
    if_range = request.headers.get("if-range")
    if range_header and if_range and if_range.strip() not in (etag, last_modified):
        range_header = None

    if not range_header:
        inm = request.headers.get("if-none-match")
        if inm and etag in [t.strip() for t in inm.split(",")]:
            return Response(status_code=304, headers=validators)

    resolved = parse_byte_range(range_header, file_size)
    if resolved == "unsatisfiable":
        return Response(status_code=416, headers={
            **validators, "Content-Range": f"bytes */{file_size}"})

    def _iter(start: int, length: int, chunk: int = 1024 * 1024):
        remaining = length
        f = handle if handle is not None else _open_shared(ap)
        try:
            f.seek(start)
            while remaining > 0:
                data = f.read(min(chunk, remaining))
                if not data:
                    break
                remaining -= len(data)
                yield data
        finally:
            f.close()

    if resolved is not None:
        start, end = resolved
        length = end - start + 1
        headers = {**validators,
                   "Content-Range": f"bytes {start}-{end}/{file_size}",
                   "Content-Length": str(length)}
        if request.method == "HEAD":
            return Response(status_code=206, media_type=media_type, headers=headers)
        return StreamingResponse(_iter(start, length), status_code=206,
                                 media_type=media_type, headers=headers)

    headers = {**validators, "Content-Length": str(file_size)}
    if request.method == "HEAD":
        return Response(status_code=200, media_type=media_type, headers=headers)
    return StreamingResponse(_iter(0, file_size), media_type=media_type, headers=headers)


@router.api_route("/outputs/{filename:path}", methods=["GET", "HEAD"])
@router.api_route("/api/media/{filename:path}", methods=["GET", "HEAD"])
@router.api_route("/static/outputs/{filename:path}", methods=["GET", "HEAD"])
def get_output_file(filename: str, request: Request):
    """Dedicated static media endpoint serving output files with HTTP 206 Range support."""
    out_dir = getattr(roop_globals, "output_path", None)
    if not out_dir or not os.path.isdir(out_dir):
        return JSONResponse(status_code=404, content={"message": "output directory not configured"})

    full_path = safe_paths.confine_file(os.path.join(out_dir, filename), roots=[out_dir])
    if not full_path:
        return JSONResponse(status_code=404, content={"message": "file not found"})
    return _stream_verified_output(full_path, request)


@router.api_route("/api/output/source", methods=["GET", "HEAD"])
def get_output_source(request: Request):
    """The ORIGINAL target the latest output was rendered from.

    The output player's compare mode plays this beside the render. It takes no
    path on purpose: the one file it can serve is the one the server itself
    recorded when the render finished (``_output_source``), so it cannot be
    pointed anywhere else. That file is the target the user loaded -- the same
    one /api/target/preview already decodes frames from -- and may live outside
    the output roots, which is why it cannot go through /api/file.
    404 when there is no source, the source has moved, or a versioned URL
    no longer belongs to the latest output.
    """
    source = _output_source.copy()
    src = source["path"]
    version = request.query_params.get("v")
    if version is not None and source["url"] != f"/api/output/source?v={version}":
        return JSONResponse(status_code=404, content={"message": "this output's original is no longer available"})
    if not src or not os.path.isfile(src):
        return JSONResponse(status_code=404, content={"message": "no source for the latest output"})
    return _stream_file_response(src, request)


@router.api_route("/api/file", methods=["GET", "HEAD"])
def get_file(path: str, request: Request):
    """Serve an output/temp file by path with HTTP 206 Range support."""
    out_dir = getattr(roop_globals, "output_path", "") or ""
    clean_path = path or ""

    # Map web-accessible URLs or relative output filenames to output_path
    for prefix in ("/outputs/", "outputs/", "/api/media/", "api/media/"):
        if clean_path.startswith(prefix):
            clean_path = clean_path[len(prefix):]
            break

    # Relative names are output files; absolute paths must resolve (symlinks
    # followed) into the output folder, the faceset library, the upload folder
    # or a Pinokio drop folder. Anything else -- another folder, another drive,
    # a UNC share, a symlink out of a root -- is 403.
    if out_dir and os.path.isdir(out_dir) and not os.path.isabs(clean_path):
        cand = safe_paths.confine_file(os.path.join(out_dir, clean_path), roots=[out_dir])
        if cand:
            return _stream_verified_output(cand, request)
    ap = safe_paths.confine_file(clean_path)
    if not ap:
        return JSONResponse(status_code=403, content={"message": "forbidden"})
    # Absolute paths are accepted for a few local compatibility callers. Once
    # one resolves inside output_path it must cross the same receipt gate.
    output_file = (safe_paths.confine_file(ap, roots=[out_dir])
                   if out_dir and os.path.isdir(out_dir) else None)
    if output_file:
        return _stream_verified_output(output_file, request)
    return _stream_file_response(ap, request)

