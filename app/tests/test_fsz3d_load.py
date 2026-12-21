"""A `.fsz3d` (V3) loads like a `.fsz`: the faceset loader, the source gallery and the library routes.

Archives are real ZIPs built here. A V3 holds the root PNG references, the V2 metadata.json when the
source had one, and a canonical manifest.json that declares every other member's sha256.
"""
import hashlib
import io
import json
import os
import sys
import zipfile
from unittest import mock

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from roop import faceset_manager as fm
from roop import faceset_v2 as fv2


def load_tests(loader, standard_tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())


def _png(value):
    return cv2.imencode(".png", np.full((32, 32, 3), value, np.uint8))[1].tobytes()


def _legacy_pngs(values):
    return {f"{i}.png": _png(v) for i, v in enumerate(values)}


def _detector(frame):
    value = float(frame[0, 0, 0]) + 1.0
    return [{"embedding": np.full(512, value, np.float32), "bbox": np.array([0, 0, 10, 10], np.float32),
             "kps": np.zeros((5, 2), np.float32)}]


def _write_fsz3d(path, members, *, metadata=None):
    files = dict(members)
    if metadata is not None:
        files[fv2.METADATA_MEMBER] = json.dumps(metadata).encode("utf-8")
    manifest = {
        "schema": fv2.FORMAT_NAME_V3, "version": fv2.FORMAT_VERSION_V3, "geometry_tier": "none", "scope": "local-only",
        "embedding_namespace": {"model_id": "default", "output_dim": 512},
        "integrity": {"members": {n: {"size": len(d), "sha256": hashlib.sha256(d).hexdigest()}
                                  for n, d in files.items()}},
    }
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(fv2.MANIFEST_V3_MEMBER, fv2._canonical_json(manifest))
        for name, data in files.items():
            zf.writestr(name, data)
    return str(path)


def _write_legacy(path, members):
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    return str(path)


def _v2_pngs_and_metadata(tmp_path, values):
    """Real V2 metadata from the repo's own migration (the same source a library .fsz gets)."""
    src = _write_legacy(tmp_path / "src.fsz", _legacy_pngs(values))
    out = str(tmp_path / "v2.fsz")
    fv2.migrate_legacy_fsz(src, out)
    with zipfile.ZipFile(out) as zf:
        pngs = {n: zf.read(n) for n in zf.namelist() if n.endswith(".png")}
        metadata = json.loads(zf.read(fv2.METADATA_MEMBER))
    return pngs, metadata


def _ingest(path):
    """_ingest_faceset with the detector and thumbnail stubbed; returns the FaceSet it built."""
    source_gallery = pytest.importorskip("source_gallery")

    class _Face:
        kps = np.zeros((5, 2), np.float32)
        bbox = np.array([0, 0, 10, 10], np.float32)
        embedding = np.full(512, 1.0, np.float32)

    def fake_extract(filename, *_args, **_kwargs):
        return [(_Face(), np.zeros((4, 4, 3), np.uint8))]

    with mock.patch.object(source_gallery, "get_image_frame", return_value=np.zeros((4, 4, 3), np.uint8)), \
            mock.patch.object(source_gallery, "extract_face_images", side_effect=fake_extract) as extract, \
            mock.patch.object(source_gallery, "_mask_offsets_from_cfg", return_value=None), \
            mock.patch.object(source_gallery, "_sources_append"), \
            mock.patch.object(source_gallery.util, "convert_to_gradio", return_value=None):
        face_set = source_gallery._ingest_faceset(path)
    return face_set, extract


def test_v3_without_metadata_loads_its_root_pngs_only(tmp_path):
    archive = _write_fsz3d(tmp_path / "plain.fsz3d", _legacy_pngs((10, 20)))

    loaded = fm.load_and_validate_faceset(archive, "default", detector=_detector)

    assert loaded.format == "legacy"
    assert [e.member for e in loaded.entries] == ["0.png", "1.png"]
    assert fm.describe_faceset(archive)["reference_members"] == ["0.png", "1.png"]

    assert [n for n, _ in fv2.read_faceset_reference_images(archive)] == ["0.png", "1.png"]   # 3D baker

    face_set, extract = _ingest(archive)
    assert len(face_set.faces) == 2
    assert sorted(os.path.basename(c.args[0]) for c in extract.call_args_list) == ["0.png", "1.png"]


def test_v3_with_metadata_loads_as_v2(tmp_path):
    pngs, metadata = _v2_pngs_and_metadata(tmp_path, (10, 20))
    archive = _write_fsz3d(tmp_path / "meta.fsz3d", pngs, metadata=metadata)

    assert fv2.read_faceset_metadata(archive)["schema"] == fv2.FORMAT_NAME

    loaded = fm.load_and_validate_faceset(archive, "default", detector=_detector)
    assert loaded.format == "v2"
    assert fm.describe_faceset(archive)["format"] == "v2"

    face_set, _ = _ingest(archive)
    assert len(face_set.faces) == len(metadata["sources"])


def test_tampered_fsz3d_is_rejected_by_every_loader(tmp_path):
    archive = _write_fsz3d(tmp_path / "bad.fsz3d", _legacy_pngs((10, 20)))
    with zipfile.ZipFile(archive) as zf:
        members = {n: zf.read(n) for n in zf.namelist()}
    members["1.png"] = _png(99)                       # bytes changed, manifest still declares the old sha256
    _write_legacy(archive, members)

    with pytest.raises(ValueError, match="sha256 mismatch"):
        fm.load_and_validate_faceset(archive, "default", detector=_detector)
    with pytest.raises(ValueError, match="sha256 mismatch"):
        _ingest(archive)
    with pytest.raises(ValueError, match="sha256 mismatch"):
        fv2.read_faceset_reference_images(archive)


@pytest.fixture
def library(tmp_path, monkeypatch):
    routes_faceset = pytest.importorskip("routes_faceset")
    lib = tmp_path / "library"
    lib.mkdir()
    monkeypatch.setattr(routes_faceset, "_faceset_library_dir", lambda: str(lib))
    monkeypatch.setattr(routes_faceset, "_write_library_thumb", lambda *a, **k: None)
    return routes_faceset, lib


def test_library_lists_fsz3d_with_its_face_count(library):
    routes, lib = library
    _write_fsz3d(lib / "trio.fsz3d", _legacy_pngs((1, 2, 3)))
    _write_legacy(lib / "pair.fsz", _legacy_pngs((4, 5)))

    by_file = {e["filename"]: e for e in routes._library_entries()}

    assert by_file["trio.fsz3d"]["faces"] == 3
    assert by_file["trio.fsz3d"]["name"] == "trio"
    assert by_file["pair.fsz"]["faces"] == 2


def test_rename_keeps_the_file_extension(library):
    routes, lib = library
    _write_fsz3d(lib / "old.fsz3d", _legacy_pngs((1, 2)))
    _write_legacy(lib / "legacy.fsz", _legacy_pngs((3, 4)))

    routes.faceset_library_rename({"filename": "old.fsz3d", "name": "new"})
    assert (lib / "new.fsz3d").exists() and not (lib / "old.fsz3d").exists()
    assert not (lib / "new.fsz").exists()

    routes.faceset_library_rename({"filename": "legacy.fsz", "name": "renamed.fsz"})
    assert (lib / "renamed.fsz").exists() and not (lib / "renamed.fsz3d").exists()


def test_import_keeps_the_fsz3d_extension(library, tmp_path):
    from fastapi import UploadFile

    routes, lib = library
    src = _write_fsz3d(tmp_path / "incoming.fsz3d", _legacy_pngs((1, 2)))
    with open(src, "rb") as fh:
        upload = UploadFile(file=io.BytesIO(fh.read()), filename="incoming.fsz3d")

    result = routes.faceset_library_import(file=upload)

    assert (lib / "incoming.fsz3d").exists() and not (lib / "incoming.fsz").exists()
    assert result["imported"] == "incoming"


def test_safe_paths_accepts_fsz3d_as_a_faceset():
    safe_paths = pytest.importorskip("safe_paths")
    assert safe_paths.kind_of_extension(".fsz3d") == "faceset"
    assert safe_paths.kind_of_extension(".fsz") == "faceset"
