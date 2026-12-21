"""DeepFaceLab `.dfm` import / listing, and on-disk status of the helper models React UI 2.0 shows.
Registered via app.include_router() in api.py."""
from __future__ import annotations

import json
import os
import shutil

from fastapi import APIRouter, File, UploadFile
from fastapi.responses import JSONResponse

import safe_paths
from roop.degrade import swallowed
from roop.processors.frame import dfm_swapper
from roop.strict_session import create_strictly_accelerated_session

router = APIRouter(prefix="/api/models")

MAX_DFM_BYTES = 2 * 1024 * 1024 * 1024

#: id -> (title, files under models/, the files without which the feature cannot run)
HELPERS = {
    "liveportrait": ("LivePortrait expression", [
        "liveportrait/appearance_feature_extractor.onnx", "liveportrait/motion_extractor.onnx",
        "liveportrait/warping_spade.onnx", "liveportrait/stitching.onnx", "liveportrait/stitching_eye.onnx",
        "liveportrait/stitching_lip.onnx", "liveportrait/landmark.onnx",
    ], 4),
    "xseg": ("XSeg occlusion mask", ["xseg.onnx"], 1),
    "bisenet": ("BiSeNet face parser", ["resnet18.onnx"], 1),
}


def models_dir() -> str:
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")


def _dfm_entry(key: str) -> dict:
    path = dfm_swapper.dfm_path(key, models_dir())
    return {"key": key, "name": key[len(dfm_swapper.DFM_PREFIX):], "bytes": os.path.getsize(path),
            "sidecar": os.path.isfile(path + ".json")}


@router.get("/dfm")
def dfm_list():
    return {"folder": dfm_swapper.dfm_dir(models_dir()),
            "models": [_dfm_entry(k) for k in dfm_swapper.discover(models_dir())]}


def _inspect(path: str):
    """Open the graph on the CPU and read its interface; ValueError when it is not a usable DFM."""
    if not dfm_swapper.rights_qualified():
        raise PermissionError("DFM inspection blocked: exact artifact rights are not qualified")
    from roop.model_integrity import require_admitted_model_file

    admitted_path = require_admitted_model_file(path)
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.log_severity_level = 3
    try:
        session = create_strictly_accelerated_session(
            admitted_path, sess_options=options, providers=["CPUExecutionProvider"], tag="dfm-import",
        )
    except Exception as exc:
        swallowed("routes_dfm:load", exc, "the upload is refused")
        raise ValueError("not an ONNX graph this runtime can load") from None
    return dfm_swapper.inspect(session.get_inputs(), session.get_outputs())


def _write_upload_bounded(src, dest_path: str, max_bytes: int, chunk_size: int = 4 * 1024 * 1024, on_create=None) -> int:
    from roop.model_integrity import _reject_link_components

    _reject_link_components(dest_path)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY
    fd = os.open(dest_path, flags, 0o600)
    if on_create is not None:
        on_create()
    total = 0
    with os.fdopen(fd, "wb") as out:
        while True:
            chunk = src.read(chunk_size)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise OverflowError(f"the file is larger than {max_bytes} bytes")
            out.write(chunk)
    return total


@router.post("/dfm/import")
def dfm_import(file: UploadFile = File(...)):
    name = safe_paths.sanitize_filename(file.filename, default="model.dfm")
    stem, ext = os.path.splitext(name)
    if ext.lower() != ".dfm" or not stem:
        return JSONResponse(status_code=400, content={"message": "choose a DeepFaceLab .dfm file"})
    if not dfm_swapper.rights_qualified():
        return JSONResponse(status_code=403, content={"message": "DFM import blocked: exact artifact rights are not qualified"})
    folder = dfm_swapper.dfm_dir(models_dir())
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, stem + ".dfm")
    if os.path.exists(path):
        return JSONResponse(status_code=409, content={"message": f"a DFM named {stem!r} is already installed"})
    part = path + ".part"
    created_part = False

    def _mark_created() -> None:
        nonlocal created_part
        created_part = True

    try:
        try:
            _write_upload_bounded(file.file, part, MAX_DFM_BYTES, on_create=_mark_created)
        except OverflowError as exc:
            return JSONResponse(status_code=400, content={"message": str(exc)})
        try:
            signature = _inspect(part)
        except (PermissionError, RuntimeError) as exc:
            return JSONResponse(status_code=403, content={"message": f"{name}: {exc}"})
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"message": f"{name}: {exc}"})
        os.replace(part, path)
    finally:
        if created_part and os.path.exists(part):
            os.remove(part)
    return {**_dfm_entry(dfm_swapper.DFM_PREFIX + stem), "size": signature.size}


@router.get("/helpers")
def helper_status():
    """Which helper models are on disk (with the manifest's note where it has one)."""
    notes = {}
    try:
        manifest = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_manifest.json")
        with open(manifest, encoding="utf-8") as fh:
            notes = {m["file"]: m.get("description", "") for m in json.load(fh).get("models", [])}
    except (OSError, ValueError) as exc:
        swallowed("routes_dfm:manifest", exc, "the helper cards carry no description")
    out = []
    for helper_id, (title, files, required) in HELPERS.items():
        rows = []
        for index, rel in enumerate(files):
            path = os.path.join(models_dir(), *rel.split("/"))
            present = os.path.isfile(path)
            rows.append({"file": rel, "present": present, "required": index < required,
                         "bytes": os.path.getsize(path) if present else 0})
        out.append({"id": helper_id, "title": title, "note": notes.get(files[0], ""),
                    "ready": all(r["present"] for r in rows if r["required"]), "files": rows})
    return {"helpers": out}
