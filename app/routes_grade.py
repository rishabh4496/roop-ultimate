"""3D LUT files for the colour grade: upload, list. Registered via app.include_router() in api.py."""
from __future__ import annotations

import filecmp
import os
import shutil

from fastapi import APIRouter, File, UploadFile
from fastapi.responses import JSONResponse

import safe_paths
from roop import color_grade

router = APIRouter()

MAX_CUBE_BYTES = 64 * 1024 * 1024


def _entry(path: str) -> dict:
    return {"path": os.path.abspath(path), "name": os.path.basename(path)}


@router.get("/api/lut/list")
def lut_list():
    """The uploaded LUTs, newest first. A browser never learns an absolute path from a file picker,
    so the only usable `lut_path` is one this engine stored itself."""
    if not os.path.isdir(color_grade.LUT_DIR):
        return {"luts": []}
    paths = [os.path.join(color_grade.LUT_DIR, n) for n in os.listdir(color_grade.LUT_DIR)
             if n.lower().endswith(".cube") and not n.startswith(".")]
    paths.sort(key=os.path.getmtime, reverse=True)
    return {"luts": [_entry(p) for p in paths]}


@router.post("/api/lut/upload")
def lut_upload(file: UploadFile = File(...)):
    name = safe_paths.sanitize_filename(file.filename, default="grade.cube")
    stem, ext = os.path.splitext(name)
    if ext.lower() != ".cube":
        return JSONResponse(status_code=400, content={"message": "only .cube 3D LUT files are accepted"})
    os.makedirs(color_grade.LUT_DIR, exist_ok=True)
    if (file.size or 0) > MAX_CUBE_BYTES:
        return JSONResponse(status_code=400, content={"message": "LUT file is larger than 64 MB"})
    path = os.path.join(color_grade.LUT_DIR, f"{stem}.cube")
    part = path + ".part"
    try:
        with open(part, "wb") as out:
            shutil.copyfileobj(file.file, out, 1024 * 1024)
        try:
            cube = color_grade.parse_cube(part)
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"message": f"{name}: {exc}"})
        # A saved grade points at its LUT by path, so a different LUT with the same name gets its own file.
        n = 2
        while os.path.exists(path) and not filecmp.cmp(part, path, shallow=False):
            path = os.path.join(color_grade.LUT_DIR, f"{stem}-{n}.cube")
            n += 1
        os.replace(part, path)
    finally:
        if os.path.exists(part):
            os.remove(part)
    return {**_entry(path), "size": cube["size"]}
