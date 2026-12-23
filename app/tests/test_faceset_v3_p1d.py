"""Focused P1D tests for M01 weighted_unit_mean, V3 .fsz3d contract, and safe temp isolation."""

import hashlib
import json
import math
import os
import sys
import zipfile
from unittest import mock

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from roop import faceset_v2 as fv2


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _png(value: int) -> bytes:
    import cv2
    return cv2.imencode(".png", np.full((32, 32, 3), value, np.uint8))[1].tobytes()


def _make_v3_manifest(members, *, model_id="default", output_dim=512, geometry_tier="none", extra=None):
    manifest = {
        "schema": fv2.FORMAT_NAME_V3,
        "version": fv2.FORMAT_VERSION_V3,
        "geometry_tier": geometry_tier,
        "scope": "local-only",
        "embedding_namespace": {"model_id": model_id, "output_dim": output_dim},
        "integrity": {
            "members": {
                name: {"size": len(data), "sha256": _sha256(data)}
                for name, data in members.items()
            }
        },
    }
    if extra:
        manifest.update(extra)
    return manifest


def _write_v3(path, manifest_bytes: bytes, members: dict, *, duplicate_entry=None, add_dir=None):
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(fv2.MANIFEST_V3_MEMBER, manifest_bytes)
        for name, data in members.items():
            zf.writestr(name, data)
        if duplicate_entry is not None:
            zf.writestr(duplicate_entry[0], duplicate_entry[1])
        if add_dir is not None:
            zf.writestr(add_dir, b"")
    return path


def test_weighted_unit_mean_matches_m01_and_rejects_invalid_inputs():
    vec, n_eff = fv2.weighted_unit_mean([[1.0, 0.0], [0.0, 1.0]], [1.0, 1.0])
    assert vec.dtype == np.float64
    np.testing.assert_allclose(vec, [2 ** -0.5, 2 ** -0.5], atol=1e-12)
    assert n_eff == pytest.approx(2.0)

    hi, _ = fv2.weighted_unit_mean([[1.0, 0.0], [0.0, 1.0]], [1e300, 1e300])
    lo, _ = fv2.weighted_unit_mean([[1.0, 0.0], [0.0, 1.0]], [1e-300, 1e-300])
    np.testing.assert_allclose(hi, lo, atol=1e-12)

    _, conc = fv2.weighted_unit_mean([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]], [8.0, 1.0, 1.0])
    assert conc == pytest.approx(100.0 / 66.0)

    for vectors, weights in [
        ([[1.0, 0.0], [-1.0, 0.0]], [1.0, 1.0]),  # antipodal cancellation
        ([[1.0, 0.0]], [0.0]),                    # zero-sum weights
        ([[1.0, 0.0]], [-1.0]),                   # negative weight
        ([[math.nan, 0.0]], [1.0]),               # non-finite vector
        ([[1.0, 0.0]], [math.inf]),               # non-finite weight
        ([[3.0, 4.0]], [1.0]),                    # non-unit vector
        ([[1.0, 0.0]], [1.0, 1.0]),               # shape mismatch
        ([], []),                                 # empty
    ]:
        with pytest.raises(ValueError):
            fv2.weighted_unit_mean(vectors, weights)


def test_v3_manifest_roundtrip_canonical_json_and_unknown_optional_field(tmp_path):
    members = {"0.png": b"\x89PNG\r\n\x1a\nface-bytes"}
    manifest = _make_v3_manifest(
        members,
        extra={"optional_note": "keep-me", "default_embedding": [1.0] + [0.0] * 511},
    )
    archive = _write_v3(tmp_path / "valid.fsz3d", fv2._canonical_json(manifest), members)

    loaded = fv2.read_faceset_v3_archive(
        str(archive), expected_namespace={"model_id": "default", "output_dim": 512}
    )
    assert loaded["schema"] == "roop.fsz3d"
    assert loaded["version"] == 3
    assert loaded["geometry_tier"] == "none"
    assert loaded["optional_note"] == "keep-me"
    # Unified reader also recognizes V3 archives.
    assert fv2.read_faceset_archive(str(archive))["schema"] == "roop.fsz3d"


def test_v3_rejects_noncanonical_json_nan_and_bad_namespace(tmp_path):
    members = {"0.png": b"png"}
    manifest = _make_v3_manifest(members)

    pretty = json.dumps(manifest, indent=2).encode("utf-8")
    p_pretty = _write_v3(tmp_path / "pretty.fsz3d", pretty, members)
    with pytest.raises(ValueError, match="canonical JSON"):
        fv2.read_faceset_v3_archive(str(p_pretty))

    nan_bytes = fv2._canonical_json(manifest).replace(b'"none"', b"NaN")
    p_nan = _write_v3(tmp_path / "nan.fsz3d", nan_bytes, members)
    with pytest.raises(ValueError, match="non-finite"):
        fv2.read_faceset_v3_archive(str(p_nan))

    valid_path = _write_v3(tmp_path / "ns.fsz3d", fv2._canonical_json(manifest), members)
    with pytest.raises(ValueError, match="model_id mismatch"):
        fv2.read_faceset_v3_archive(
            str(valid_path), expected_namespace={"model_id": "adaface", "output_dim": 512}
        )
    with pytest.raises(ValueError, match="output_dim mismatch"):
        fv2.read_faceset_v3_archive(
            str(valid_path), expected_namespace={"model_id": "default", "output_dim": 128}
        )

    bad_dim = _make_v3_manifest(members, extra={"default_embedding": [1.0] * 128})
    with pytest.raises(ValueError, match="dimension"):
        fv2.validate_v3_manifest(bad_dim)

    with pytest.raises(ValueError, match="geometry_tier"):
        fv2.validate_v3_manifest(_make_v3_manifest(members, geometry_tier="unsupported"))

    bad_ver = _make_v3_manifest(members)
    bad_ver["version"] = True
    with pytest.raises(ValueError, match="version"):
        fv2.validate_v3_manifest(bad_ver)


def test_v3_rejects_missing_extra_duplicate_size_and_hash_mismatches(tmp_path):
    members = {"0.png": b"alpha"}
    manifest = _make_v3_manifest(members)

    missing = _write_v3(tmp_path / "missing.fsz3d", fv2._canonical_json(manifest), {})
    with pytest.raises(ValueError, match="missing member"):
        fv2.read_faceset_v3_archive(str(missing))

    extra = _write_v3(tmp_path / "extra.fsz3d", fv2._canonical_json(manifest), {"0.png": b"alpha", "1.png": b"beta"})
    with pytest.raises(ValueError, match="undeclared member"):
        fv2.read_faceset_v3_archive(str(extra))

    dup = _write_v3(tmp_path / "dup.fsz3d", fv2._canonical_json(manifest), members, duplicate_entry=("0.png", b"alpha"))
    with pytest.raises(ValueError, match="duplicate"):
        fv2.read_faceset_v3_archive(str(dup))

    has_dir = _write_v3(tmp_path / "dir.fsz3d", fv2._canonical_json(manifest), members, add_dir="views/")
    with pytest.raises(ValueError, match="directory"):
        fv2.read_faceset_v3_archive(str(has_dir))

    bad_size = _make_v3_manifest(members)
    bad_size["integrity"]["members"]["0.png"]["size"] = 999
    p_size = _write_v3(tmp_path / "size.fsz3d", fv2._canonical_json(bad_size), members)
    with pytest.raises(ValueError, match="size mismatch"):
        fv2.read_faceset_v3_archive(str(p_size))

    bad_hash = _make_v3_manifest(members)
    bad_hash["integrity"]["members"]["0.png"]["sha256"] = "0" * 64
    p_hash = _write_v3(tmp_path / "hash.fsz3d", fv2._canonical_json(bad_hash), members)
    with pytest.raises(ValueError, match="sha256 mismatch"):
        fv2.read_faceset_v3_archive(str(p_hash))

    upper_hash = _make_v3_manifest(members)
    upper_hash["integrity"]["members"]["0.png"]["sha256"] = _sha256(b"alpha").upper()
    with pytest.raises(ValueError, match="sha256 is invalid"):
        fv2.validate_v3_manifest(upper_hash)


def test_source_gallery_ingest_uses_isolated_temp_dir_and_cleans_up(tmp_path):
    source_gallery = pytest.importorskip("source_gallery")
    temp_root = tmp_path / "tmp"
    temp_root.mkdir()
    shared = temp_root / "faceset"
    shared.mkdir()
    sentinel = shared / "sentinel.txt"
    sentinel.write_text("do-not-delete", encoding="utf-8")

    fsz = tmp_path / "empty.fsz"
    with zipfile.ZipFile(fsz, "w") as zf:
        zf.writestr("readme.txt", b"no pngs")

    seen_targets = []

    def fake_unzip(src, dst):
        seen_targets.append(dst)
        assert os.path.isdir(dst)
        assert os.path.abspath(dst) != os.path.abspath(shared)

    with mock.patch.dict(os.environ, {"TEMP": str(temp_root)}), \
            mock.patch.object(source_gallery.util, "unzip", side_effect=fake_unzip):
        with pytest.raises(ValueError, match="no PNG"):
            source_gallery._ingest_faceset(str(fsz))

    assert len(seen_targets) == 1
    assert not os.path.exists(seen_targets[0])
    assert sentinel.read_text(encoding="utf-8") == "do-not-delete"


def test_v2_loaders_load_a_v3_archive_as_its_legacy_references(tmp_path):
    from roop import faceset_manager

    members = {"0.png": _png(10), "1.png": _png(20)}
    archive = _write_v3(tmp_path / "ref.fsz3d",
                        fv2._canonical_json(_make_v3_manifest(members)), members)

    def detector(frame):
        return [{"embedding": np.arange(1, 513, dtype=np.float32),
                 "bbox": np.array([0, 0, 10, 10], np.float32), "kps": np.zeros((5, 2), np.float32)}]

    loaded = faceset_manager.load_and_validate_faceset(str(archive), "default", detector=detector)
    assert loaded.format == "legacy"
    assert [e.member for e in loaded.entries] == ["0.png", "1.png"]
    assert faceset_manager.describe_faceset(str(archive))["reference_members"] == ["0.png", "1.png"]


def test_v2_metadata_with_non_finite_json_is_rejected(tmp_path):
    path = tmp_path / "nan.fsz"
    metadata = ('{"schema": "roop.fsz", "version": 2, "sources": [], '
                '"index": {"scores": [NaN]}}')
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(fv2.METADATA_MEMBER, metadata)
    with pytest.raises(ValueError, match="non-finite"):
        fv2.read_faceset_archive(str(path))


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())


def test_v3_without_a_local_only_scope_is_rejected():
    for scope in (None, "public"):
        manifest = _make_v3_manifest({"0.png": b"x"})
        manifest.pop("scope") if scope is None else manifest.update(scope=scope)
        with pytest.raises(ValueError, match="scope"):
            fv2.validate_v3_manifest(manifest)


def test_slerp_rejects_antipodal_vectors():
    a = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    with pytest.raises(ValueError, match="antipodal"):
        fv2.slerp_vectors(a, -a, 0.5)


def test_pose_match_skips_entries_with_no_recorded_pose():
    bank = {"sources": [
        {"identity": {"normalized_embedding": [0, 1, 0, 0]}, "geometry": {}},
        {"identity": {"normalized_embedding": [1, 0, 0, 0]}, "geometry": {"yaw": 2.0, "pitch": 0.0}},
    ]}
    assert fv2.get_pose_matched_embedding(bank, 0.0, 0.0, device="cpu").tolist() == [1, 0, 0, 0]


@pytest.mark.parametrize("space, stored, used", [
    (None, [0.0, 1.0, 0.0, 0.0], True),
    ("default", [0.0, 1.0, 0.0, 0.0], True),
    ("adaface", [0.0, 1.0, 0.0, 0.0], False),
    (None, [0.0, 1.0], False),
])
def test_stored_vectors_are_used_only_in_the_swap_space(space, stored, used):
    from roop.FaceSet import FaceSet
    from roop.recognition_registry import get_model_spec
    faces = FaceSet()
    faces.faces = [{"embedding": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)}]
    faces.attach_v2_metadata({
        "embedding_space_id": get_model_spec(space).embedding_space_id if space else None,
        "sources": [{"identity": {}, "geometry": {}}],
        "default_embedding": stored,
        "mean_embedding": stored,
        "pose_bins": {"center_center": {"embedding": stored}},
    })
    expected = stored if used else [1.0, 0.0, 0.0, 0.0]
    assert faces.pose_bin_embedding((0.0, 0.0)).tolist() == expected
    assert faces.default_embedding.tolist() == expected


def test_a_foreign_archive_never_supplies_vectors_even_after_an_earlier_attach():
    from roop.FaceSet import FaceSet
    from roop.recognition_registry import get_model_spec
    faces = FaceSet()
    faces.faces = [{"embedding": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)}]
    source = {"identity": {"normalized_embedding": [0, 1, 0, 0]}, "geometry": {"yaw": 0.0, "pitch": 0.0}}
    faces.attach_v2_metadata({"sources": [source], "default_embedding": [0, 1, 0, 0]})
    assert faces.default_embedding.tolist() == [0, 1, 0, 0]
    faces.attach_v2_metadata({"embedding_space_id": get_model_spec("adaface").embedding_space_id,
                              "sources": [source], "default_embedding": [0, 1, 0, 0]})
    assert faces.default_embedding.tolist() == [1, 0, 0, 0]
    assert faces.get_pose_matched_embedding(0.0, 0.0, device="cpu").tolist() == [1, 0, 0, 0]


def test_pose_match_uses_detected_faces_when_the_archive_has_poses_but_no_vectors():
    from roop.FaceSet import FaceSet
    faces = FaceSet()
    faces.faces = [{"embedding": np.eye(4, dtype=np.float32)[i]} for i in (0, 1)]
    faces.attach_v2_metadata({"sources": [{"geometry": {"yaw": y, "pitch": 0.0}} for y in (0.0, 30.0)]})
    assert faces.get_pose_matched_embedding(30.0, 0.0, device="cpu").tolist() == [0, 1, 0, 0]
