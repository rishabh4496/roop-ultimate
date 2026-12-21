"""Named faceset library: save, load, rename, delete, import and thumbnails.

Split out of api.py; handler bodies are unchanged, only the decorator moved
from @app to @router. Registered via app.include_router() in api.py, safe
because every /api route is a literal path with no path parameters, so
declaration order cannot change which handler matches.
"""
from roop.degrade import swallowed as _swallowed

from fastapi import APIRouter, Body
import subprocess
import sys
import threading
import traceback
import os
import secrets
import stat

import cv2
import numpy as np

import roop.globals as roop_globals
import ui.globals as ui_globals
from roop import utilities as util
from roop.face_util import extract_face_images
from fastapi import File, UploadFile
from fastapi.responses import JSONResponse
import api_state as state
from api_media import _bgr_to_jpg_dataurl
from source_gallery import (_frontality, _ingest_faceset,
                            _shrink_for_thumb, _source_faces_payload)
from roop.faceset_v2 import read_faceset_archive, write_faceset_v2
from roop.safe_archive import open_validated_zip, read_member_bounded


router = APIRouter()

# ── Injected by api.py at import time ────────────────────────────────────
# Never rebound in api.py, only read or mutated in place, so binding the same
# object here keeps one shared value instead of two that drift apart.
API_TEMP = None
_FSZ_PUBLISH_LOCK = threading.Lock()

MAX_FACESET_UPLOAD_BYTES = 512 * 1024 * 1024
MAX_THUMB_SIDECAR_BYTES = 8 * 1024 * 1024


def _faceset_library_dir() -> str:
    p = ""
    if roop_globals.CFG:
        p = getattr(roop_globals.CFG, "faceset_library_path", "") or ""
    if not p:
        p = os.path.join(os.getcwd(), "facesets")
    p = os.path.abspath(os.path.expanduser(p))
    try:
        os.makedirs(p, exist_ok=True)
    except Exception:
        traceback.print_exc()
    return p

def _imread_unicode(path):
    # cv2.imread mangles non-ASCII paths on Windows (the library may live under a
    # unicode OneDrive/Dropbox path), so decode from raw bytes instead.
    try:
        data = np.fromfile(path, dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception as _degrade_error:
        _swallowed("routes_faceset.py:60", _degrade_error, "fallback continued")
        return None

def _imwrite_unicode(path, img) -> bool:
    ext = os.path.splitext(path)[1] or ".png"
    try:
        ok, buf = cv2.imencode(ext, img)
        if not ok:
            return False
        buf.tofile(path)
        return True
    except Exception:
        traceback.print_exc()
        return False

def _slugify_faceset_name(name: str) -> str:
    name = (name or "").strip()
    # A cast face loaded from the library is named after its file ("raunak.fsz"); saved back under
    # that name it became "raunak.fsz.fsz". The extension is added by the caller, never kept here.
    if name.lower().endswith((".fsz", ".fsz3d")):
        name = name[:-4] if name.lower().endswith(".fsz") else name[:-6]
    # Keep it a safe, cross-platform filename stem.
    keep = "".join(c for c in name if c.isalnum() or c in " ._-()").strip(" .")
    return keep or "faceset"

def _unique_fsz_path(name: str, ext: str = ".fsz") -> str:
    lib = _faceset_library_dir()
    stem = _slugify_faceset_name(name)
    path = os.path.join(lib, f"{stem}{ext}")
    n = 1
    while os.path.lexists(path):
        path = os.path.join(lib, f"{stem} ({n}){ext}")
        n += 1
    return path


def _temporary_fsz_path(name: str) -> str:
    stem = _slugify_faceset_name(name)
    return os.path.join(
        _faceset_library_dir(),
        f".{stem}.{os.getpid()}.{threading.get_ident()}.{secrets.token_hex(8)}.part",
    )


def _library_thumb_dataurl(fsz_path: str) -> str:
    from roop.model_integrity import _reject_link_components

    thumb_path = os.path.splitext(fsz_path)[0] + ".png"
    try:
        _reject_link_components(thumb_path)
        st = os.lstat(thumb_path)
    except (OSError, RuntimeError):
        return ""
    if (
        not stat.S_ISREG(st.st_mode)
        or (getattr(st, "st_file_attributes", 0) & 0x400)
        or st.st_size <= 0
        or st.st_size > MAX_THUMB_SIDECAR_BYTES
    ):
        return ""
    try:
        flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
        with os.fdopen(os.open(thumb_path, flags), "rb") as fh:
            fst = os.fstat(fh.fileno())
            if (
                not stat.S_ISREG(fst.st_mode)
                or (getattr(fst, "st_file_attributes", 0) & 0x400)
                or (fst.st_dev, fst.st_ino) != (st.st_dev, st.st_ino)
                or fst.st_size <= 0
                or fst.st_size > MAX_THUMB_SIDECAR_BYTES
            ):
                return ""
            raw = fh.read(MAX_THUMB_SIDECAR_BYTES + 1)
        if not raw or len(raw) > MAX_THUMB_SIDECAR_BYTES:
            return ""
        img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    except Exception as _degrade_error:
        _swallowed("routes_faceset.py:thumb", _degrade_error, "fallback continued")
        return ""
    return _bgr_to_jpg_dataurl(img)

def _root_png_infos(zf) -> list:
    return [
        info for info in zf.infolist()
        if not info.is_dir()
        and "/" not in info.filename
        and "\\" not in info.filename
        and info.filename.lower().endswith(".png")
    ]

def _faceset_face_count(fsz_path: str) -> int:
    try:
        with open_validated_zip(fsz_path) as zf:
            return len(_root_png_infos(zf))
    except Exception as _degrade_error:
        _swallowed("routes_faceset.py:102", _degrade_error, "fallback continued")
        return 0

def _library_entries() -> list:
    lib = _faceset_library_dir()
    entries = []
    try:
        names = os.listdir(lib)
    except Exception as _degrade_error:
        _swallowed("routes_faceset.py:110", _degrade_error, "fallback continued")
        names = []
    for fn in names:
        if not fn.lower().endswith((".fsz", ".fsz3d")):
            continue
        fsz_path = os.path.join(lib, fn)
        try:
            st = os.stat(fsz_path)
        except Exception as _degrade_error:
            _swallowed("routes_faceset.py:118", _degrade_error, "fallback continued")
            continue
        entries.append({
            "filename": fn,
            "name": os.path.splitext(fn)[0],
            "path": fsz_path,
            "size": st.st_size,
            "mtime": st.st_mtime,
            "faces": _faceset_face_count(fsz_path),
            "thumb": _library_thumb_dataurl(fsz_path),
        })
    entries.sort(key=lambda e: e["name"].lower())
    return entries

def _faceset_library_payload(extra=None) -> dict:
    payload = {"entries": _library_entries(), "dir": _faceset_library_dir()}
    if extra:
        payload.update(extra)
    return payload

def _frontal_crop_from_images(images):
    """Return the most frontal face crop (BGR) across a list of BGR images, so
    a multi-angle faceset shows a front-facing thumbnail instead of a profile."""
    best = None
    best_score = None
    # Unique temp name: concurrent calls (e.g. rebuild while a save runs) must
    # not clobber each other's scratch file.
    tmp = os.path.join(API_TEMP, f"_libthumb_{os.getpid()}_{threading.get_ident()}.png")
    os.makedirs(API_TEMP, exist_ok=True)
    # Cap the scan — a frontal face is found quickly and we only need a preview.
    for img in list(images)[:15]:
        if img is None:
            continue
        if best_score is not None and best_score < 0.05:
            break  # already have a near-perfect frontal crop
        _imwrite_unicode(tmp, img)
        try:
            for fd in extract_face_images(tmp, (False, 0), 0.5):
                face, crop = fd[0], fd[1]
                kps = getattr(face, "kps", None)
                if kps is None and isinstance(face, dict):
                    kps = face.get("kps")
                score = _frontality(kps) if kps is not None else 999.0
                if best_score is None or score < best_score:
                    best_score, best = score, crop
        except Exception as _degrade_error:
            _swallowed("routes_faceset.py:163", _degrade_error, "fallback continued")
            pass
    try:
        os.remove(tmp)
    except Exception as _degrade_error:
        _swallowed("routes_faceset.py:167", _degrade_error, "fallback continued")
        pass
    return best

def _write_library_thumb(fsz_path: str, images=None):
    """Write the `<name>.png` thumbnail sidecar, choosing the most frontal face.
    `images` (BGR) is used when known; otherwise the .fsz PNGs are read back."""
    try:
        if images is None:
            images = []
            with open_validated_zip(fsz_path) as zf:
                for info in sorted(_root_png_infos(zf), key=lambda i: i.filename):
                    raw = read_member_bounded(zf, info)
                    img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
                    if img is not None:
                        images.append(img)
        if not images:
            return
        thumb = _frontal_crop_from_images(images)
        if thumb is None:
            thumb = images[0]  # fall back to the raw first image
        path = os.path.splitext(fsz_path)[0] + ".png"
        tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.{secrets.token_hex(4)}.part"
        from roop.model_integrity import _reject_link_components

        _reject_link_components(path)
        if os.path.lexists(path) and not stat.S_ISREG(os.lstat(path).st_mode):
            return
        _reject_link_components(tmp)
        ok, encoded = cv2.imencode(".png", _shrink_for_thumb(thumb))
        if not ok:
            return
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        if hasattr(os, "O_BINARY"):
            flags |= os.O_BINARY
        fd = os.open(tmp, flags, 0o600)
        try:
            with os.fdopen(fd, "wb") as output:
                output.write(encoded.tobytes())
            _reject_link_components(tmp)
            _reject_link_components(path)
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
    except Exception:
        traceback.print_exc()


def _publish_fsz_no_replace(tmp: str, name: str, ext: str = ".fsz") -> str:
    """Publish a validated upload without replacing a concurrent import."""
    from roop.model_integrity import _reject_link_components

    with _FSZ_PUBLISH_LOCK:
        while True:
            dest = _unique_fsz_path(name, ext)
            _reject_link_components(dest)
            try:
                os.link(tmp, dest)
            except FileExistsError:
                continue
            except OSError:
                if os.name != "nt":
                    raise
                try:
                    os.rename(tmp, dest)  # Windows rename fails if another writer claimed dest.
                except FileExistsError:
                    continue
                return dest
            os.remove(tmp)
            return dest

def _faceset_member_images(idx: int):
    """BGR images to store in the .fsz for source faceset `idx`.

    Prefer the full reference frames (facesets loaded from .fsz keep these), so
    embeddings re-average identically on reload; fall back to the cropped thumb
    for facesets that came from a single image upload.
    """
    imgs = []
    if 0 <= idx < len(roop_globals.INPUT_FACESETS):
        fs = roop_globals.INPUT_FACESETS[idx]
        for rimg in getattr(fs, "ref_images", None) or []:
            if rimg is not None:
                imgs.append(rimg)
    if not imgs and 0 <= idx < len(ui_globals.ui_input_thumbs):
        rgb = ui_globals.ui_input_thumbs[idx]
        if rgb is not None:
            imgs.append(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return imgs

@router.get("/api/faceset/library")
def faceset_library_list():
    return _faceset_library_payload()

@router.post("/api/faceset/library/save")
def faceset_library_save(payload: dict = Body(...)):
    idx = payload.get("index", None)
    idx = state.selected_input_face_index if idx is None else int(idx)
    if not (0 <= idx < len(roop_globals.INPUT_FACESETS)):
        return JSONResponse(status_code=400, content={"message": "no source faceset selected"})

    imgs = _faceset_member_images(idx)
    if not imgs:
        return JSONResponse(status_code=400, content={"message": "nothing to save for this faceset"})

    name = payload.get("name", "")
    tmp = _temporary_fsz_path(name)
    try:
        # V2 keeps the root PNG members used by legacy loaders and adds a
        # deterministic metadata/index member. The currently loaded FaceSet is
        # passed so all detector-derived geometry and embeddings are cached at
        # creation time rather than recomputed during video processing.
        from roop.model_integrity import _reject_link_components

        _reject_link_components(tmp)
        write_faceset_v2(tmp, roop_globals.INPUT_FACESETS[idx], imgs,
                         source_name=payload.get("name", ""))
        fsz_path = _publish_fsz_no_replace(tmp, name)
        tmp = None
    except ValueError as exc:
        return JSONResponse(status_code=400, content={"message": str(exc)})
    except Exception:
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"message": "failed to build FaceSet V2"})
    finally:
        if tmp and os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass

    # Thumbnail sidecar: pick the most frontal face in the set (fall back to the
    # source panel's crop) so the preview is never a side profile.
    _write_library_thumb(fsz_path, images=imgs)

    return _faceset_library_payload({"saved": os.path.splitext(os.path.basename(fsz_path))[0]})

@router.post("/api/faceset/library/load")
def faceset_library_load(payload: dict = Body(...)):
    fn = os.path.basename(str(payload.get("filename", "")))
    path = os.path.join(_faceset_library_dir(), fn)
    if not (fn.lower().endswith((".fsz", ".fsz3d")) and os.path.exists(path)):
        return JSONResponse(status_code=404, content={"message": "faceset not found"})
    try:
        _ingest_faceset(path)
    except ValueError as exc:
        # Corrupt archive, checksum mismatch, or no detectable face: the
        # reason is the message; nothing was added to the gallery.
        return JSONResponse(status_code=422, content={
            "error": "invalid_faceset", "message": str(exc), "filename": fn})
    except Exception:
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"message": "failed to load faceset"})
    return _source_faces_payload()

@router.post("/api/faceset/library/rename")
def faceset_library_rename(payload: dict = Body(...)):
    fn = os.path.basename(str(payload.get("filename", "")))
    lib = _faceset_library_dir()
    old = os.path.join(lib, fn)
    if not (fn.lower().endswith((".fsz", ".fsz3d")) and os.path.exists(old)):
        return JSONResponse(status_code=404, content={"message": "faceset not found"})
    # Renaming to the current name must be a no-op — _unique_fsz_path would see
    # the file itself and "dedupe" it into "<name> (1).fsz".
    if _slugify_faceset_name(payload.get("name", "")) == os.path.splitext(fn)[0]:
        return _faceset_library_payload()
    new = _unique_fsz_path(payload.get("name", ""), os.path.splitext(fn)[1])
    try:
        os.replace(old, new)
        old_thumb = os.path.splitext(old)[0] + ".png"
        if os.path.exists(old_thumb):
            os.replace(old_thumb, os.path.splitext(new)[0] + ".png")
    except Exception:
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"message": "rename failed"})
    return _faceset_library_payload()

@router.post("/api/faceset/library/delete")
def faceset_library_delete(payload: dict = Body(...)):
    fn = os.path.basename(str(payload.get("filename", "")))
    lib = _faceset_library_dir()
    path = os.path.join(lib, fn)
    if fn.lower().endswith((".fsz", ".fsz3d")) and os.path.exists(path):
        try:
            os.remove(path)
            thumb = os.path.splitext(path)[0] + ".png"
            if os.path.exists(thumb):
                os.remove(thumb)
        except Exception:
            traceback.print_exc()
    return _faceset_library_payload()

@router.post("/api/faceset/library/import")
def faceset_library_import(file: UploadFile = File(...)):
    from roop.model_integrity import _reject_link_components

    base = os.path.basename(file.filename or "")
    if not base.lower().endswith((".fsz", ".fsz3d")):
        return JSONResponse(status_code=400, content={"message": "expected a .fsz or .fsz3d file"})
    stem, ext = os.path.splitext(base)
    dest = _unique_fsz_path(stem, ext)
    tmp = f"{dest}.{os.getpid()}.{threading.get_ident()}.{secrets.token_hex(4)}.part"
    created = False
    try:
        try:
            _reject_link_components(dest)
            _reject_link_components(tmp)
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
            if hasattr(os, "O_BINARY"):
                flags |= os.O_BINARY
            read_size = max(1, min(4 * 1024 * 1024, MAX_FACESET_UPLOAD_BYTES + 1))
            fd = os.open(tmp, flags, 0o600)
            created = True
            total = 0
            with os.fdopen(fd, "wb") as buf:
                while True:
                    chunk = file.file.read(read_size)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > MAX_FACESET_UPLOAD_BYTES:
                        raise OverflowError(f"faceset file exceeds {MAX_FACESET_UPLOAD_BYTES} bytes")
                    buf.write(chunk)
        except (OverflowError, RuntimeError) as exc:
            return JSONResponse(status_code=400, content={"message": str(exc)})
        try:
            # Accept legacy PNG-only archives, but reject malformed V2 metadata or
            # a corrupt ZIP before exposing the file in the library listing.
            read_faceset_archive(tmp)
            with open_validated_zip(tmp) as zf:
                references = _root_png_infos(zf)
                if not any(
                    cv2.imdecode(
                        np.frombuffer(read_member_bounded(zf, info), dtype=np.uint8),
                        cv2.IMREAD_COLOR,
                    ) is not None
                    for info in references
                ):
                    raise ValueError("FaceSet contains no valid root PNG references")
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"message": str(exc)})
        try:
            dest = _publish_fsz_no_replace(tmp, stem, ext)
            created = False
        except RuntimeError as exc:
            return JSONResponse(status_code=400, content={"message": str(exc)})
    finally:
        if created and os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
    _write_library_thumb(dest)
    return _faceset_library_payload({"imported": os.path.splitext(os.path.basename(dest))[0]})

@router.post("/api/faceset/library/rebuild_thumbs")
def faceset_library_rebuild_thumbs(payload: dict = Body(default=None)):
    """Regenerate the frontal-face thumbnail sidecars from each .fsz's contents.
    Use this to refresh facesets saved before frontal-thumbnail selection existed,
    or any whose preview looks like a side profile. Optionally pass {"filename"}
    to rebuild just one; otherwise rebuilds every faceset in the library."""
    lib = _faceset_library_dir()
    only = os.path.basename(str((payload or {}).get("filename", ""))) if payload else ""
    rebuilt = 0
    for fn in os.listdir(lib) if os.path.isdir(lib) else []:
        if not fn.lower().endswith((".fsz", ".fsz3d")):
            continue
        if only and fn != only:
            continue
        _write_library_thumb(os.path.join(lib, fn))
        rebuilt += 1
    return _faceset_library_payload({"rebuilt": rebuilt})

@router.post("/api/faceset/library/open")
def faceset_library_open():
    d = _faceset_library_dir()
    try:
        if sys.platform.startswith("win"):
            os.startfile(d)  # Windows-only API; branch is platform-guarded
        elif sys.platform == "darwin":
            subprocess.Popen(["open", d])
        else:
            subprocess.Popen(["xdg-open", d])
    except Exception:
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"message": "could not open folder"})
    return {"dir": d}
