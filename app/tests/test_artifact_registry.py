"""Strict validation of the versioned rights overlay and its admission decisions."""
import copy
import json
import os
import sys
from pathlib import Path

import pytest

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, APP)
from roop import artifact_registry


REGISTRY_PATH = os.path.join(APP, "artifact_registry.json")


def read_registry():
    with open(REGISTRY_PATH, encoding="utf-8") as stream:
        return json.load(stream)


def strict_record(registry):
    record = copy.deepcopy(next(row for row in registry["artifacts"] if row["id"] == "user-dfm"))
    record["id"] = "test-dfm"
    record["aliases"] = ["test-dfm-alias"]
    record.update({
        "publisher_revision": "test-revision",
        "path": "app/models/dfm/authorized.dfm",
        "retrieval_date": "2027-01-10",
        "license_review_date": "2027-01-10",
        "rights_evidence_status": "CURRENT",
        "test_platform": {"os": "test-os", "architecture": "x64",
                          "hardware": "synthetic", "runtime": "unit-test", "result": "PASS"},
        "code_license_text_locator": "test/LICENSE",
        "code_license_text_sha256": "b" * 64,
        "checkpoint_license_text_locator": "test/CHECKPOINT-LICENSE",
        "checkpoint_license_text_sha256": "c" * 64,
        "expected_size_bytes": 42,
        "size_status": "VERIFIED",
        "sha256": "a" * 64,
        "hash_status": "VERIFIED",
        "checkpoint_grant": {"expression": "Apache-2.0 exact grant", "evidence": ["grant.txt"]},
        "training_data": {"provenance": "documented", "conditions": "documented"},
        "unresolved_dependencies": [],
        "permissions": {key: "allowed" for key in
                         ("personal_use", "commercial_use", "redistribution", "modification")},
        "cost_access": {"fee": "zero", "account_or_credentials": "not required",
                        "anonymous_public_access": "yes"},
        "notices": ["retain notice"],
        "platform_qualification": "qualified",
        "test_qualification": "PASS",
        "requested_mode": "STRICT_FREE",
        "disposition": "STRICT_FREE",
        "evidence": ["grant.txt", "qualification.txt"],
    })
    return record


def test_checked_in_registry_is_valid_and_unknown_dfm_is_not_admitted():
    records = artifact_registry.load_registry()
    assert len(records) == len(read_registry()["artifacts"])
    assert not artifact_registry.is_admitted("user-dfm")
    assert not artifact_registry.is_admitted("not-listed")
    assert all(not item["acquisition_urls"] for item in records.values())


def test_keep_checkpoint_registry_path_matches_sidecar_destination():
    from sidecar_keep import setup_sidecar

    record = artifact_registry.load_registry()["keep-b76feb75"]
    repository_root = Path(APP).parent.resolve()
    registered_path = (repository_root / record["path"]).resolve()
    expected_path = (Path(setup_sidecar.WEIGHTS) / "KEEP-b76feb75.pth").resolve()
    assert registered_path == expected_path


def test_registry_rejects_fake_digest_and_missing_rights_fields():
    registry = read_registry()
    registry["artifacts"][0]["sha256"] = "not-a-digest"
    with pytest.raises(artifact_registry.RegistryError, match="sha256"):
        artifact_registry.validate_registry(registry)

    registry = read_registry()
    del registry["artifacts"][0]["checkpoint_grant"]
    with pytest.raises(artifact_registry.RegistryError, match="checkpoint_grant"):
        artifact_registry.validate_registry(registry)




@pytest.mark.parametrize("revision", [None, ""])
def test_registry_requires_publisher_revision(revision):
    registry = read_registry()
    record = registry["artifacts"][0]
    if revision is None:
        del record["publisher_revision"]
    else:
        record["publisher_revision"] = revision
    with pytest.raises(artifact_registry.RegistryError, match="publisher_revision"):
        artifact_registry.validate_registry(registry)


def test_registry_rejects_verified_size_or_hash_without_value():
    registry = read_registry()
    registry["artifacts"][0]["expected_size_bytes"] = None
    registry["artifacts"][0]["size_status"] = "VERIFIED"
    with pytest.raises(artifact_registry.RegistryError, match="size_status"):
        artifact_registry.validate_registry(registry)

    registry = read_registry()
    registry["artifacts"][0]["sha256"] = None
    registry["artifacts"][0]["hash_status"] = "VERIFIED"
    with pytest.raises(artifact_registry.RegistryError, match="hash_status"):
        artifact_registry.validate_registry(registry)


@pytest.mark.parametrize("revision", ["UNVERIFIED", "main branch"])
def test_strict_admission_rejects_unpinned_publisher_revision(revision):
    registry = read_registry()
    target = strict_record(registry)
    target["publisher_revision"] = revision
    registry["artifacts"] = [row for row in registry["artifacts"] if row["id"] != "user-dfm"]
    registry["artifacts"].append(target)
    assert not artifact_registry.is_admitted("test-dfm", registry_data=registry)


def test_registry_rejects_duplicate_aliases_dangling_dependencies_and_cycles():
    registry = read_registry()
    registry["artifacts"][1]["aliases"].append(registry["artifacts"][0]["aliases"][0])
    with pytest.raises(artifact_registry.RegistryError, match="alias"):
        artifact_registry.validate_registry(registry)

    registry = read_registry()
    registry["artifacts"][0]["dependency_ids"].append("not-listed")
    with pytest.raises(artifact_registry.RegistryError, match="dependency"):
        artifact_registry.validate_registry(registry)

    registry = read_registry()
    by_id = {row["id"]: row for row in registry["artifacts"]}
    by_id["retinaface-r50"]["dependency_ids"].append("gpen-bfr-512")
    by_id["gpen-bfr-512"]["dependency_ids"].append("retinaface-r50")
    with pytest.raises(artifact_registry.RegistryError, match="cycle"):
        artifact_registry.validate_registry(registry)


def test_strict_admission_requires_exact_rights_hash_and_qualified_dependency_closure():
    registry = read_registry()
    target = strict_record(registry)
    registry["artifacts"] = [row for row in registry["artifacts"] if row["id"] != "user-dfm"]
    registry["artifacts"].append(target)
    assert artifact_registry.is_admitted("test-dfm", registry_data=registry)

    target["checkpoint_grant"]["expression"] = "Non-commercial use only"
    assert not artifact_registry.is_admitted("test-dfm", registry_data=registry)

    target["checkpoint_grant"]["expression"] = "Apache-2.0 exact grant"
    target["dependency_ids"] = ["inswapper-128"]
    assert not artifact_registry.is_admitted("test-dfm", registry_data=registry)


def test_dynamic_class_and_candidate_cannot_be_strictly_admitted():
    registry = read_registry()
    dynamic = next(row for row in registry["artifacts"] if row["id"] == "user-dfm")
    dynamic["disposition"] = "STRICT_FREE"
    dynamic["expected_size_bytes"] = 42
    dynamic["size_status"] = "VERIFIED"
    dynamic["sha256"] = "a" * 64
    dynamic["hash_status"] = "VERIFIED"
    assert not artifact_registry.is_admitted("user-dfm", registry_data=registry)
    assert not artifact_registry.is_admitted("yunet-candidate")


def test_path_admission_uses_exact_canonical_path_and_rights():
    registry = read_registry()
    target = strict_record(registry)
    registry["artifacts"] = [row for row in registry["artifacts"] if row["id"] != "user-dfm"]
    registry["artifacts"].append(target)
    root = os.path.dirname(APP)

    admitted_path = os.path.join(root, "app", "models", "dfm", "authorized.dfm")
    assert artifact_registry.is_admitted_path(admitted_path, registry_data=registry)
    assert not artifact_registry.is_admitted_path(admitted_path + ".bak", registry_data=registry)
    assert not artifact_registry.is_admitted_path(
        os.path.join(root, "external", "authorized.dfm"), registry_data=registry)

    blocked_path = os.path.join(root, "app", "models", "inswapper_128.onnx")
    assert not artifact_registry.is_admitted_path(blocked_path)


def test_registry_rejects_duplicate_paths_and_inconsistent_digest_sizes():
    registry = read_registry()
    original = next(row for row in registry["artifacts"] if row["id"] == "inswapper-128")
    duplicate = copy.deepcopy(original)
    duplicate["id"] = "duplicate-path"
    duplicate["aliases"] = ["duplicate-path-alias"]
    registry["artifacts"].append(duplicate)
    with pytest.raises(artifact_registry.RegistryError, match="path"):
        artifact_registry.validate_registry(registry)

    registry = read_registry()
    original = next(row for row in registry["artifacts"] if row["id"] == "inswapper-128")
    duplicate = copy.deepcopy(original)
    duplicate["id"] = "duplicate-content"
    duplicate["path"] = "app/models/duplicate.onnx"
    duplicate["aliases"] = ["duplicate-content-alias"]
    duplicate["expected_size_bytes"] += 1
    registry["artifacts"].append(duplicate)
    with pytest.raises(artifact_registry.RegistryError, match="digest.*size"):
        artifact_registry.validate_registry(registry)


def test_strict_free_requires_license_digests_retrieval_dates_and_platform_pass():
    registry = read_registry()
    target = strict_record(registry)
    registry["artifacts"] = [row for row in registry["artifacts"] if row["id"] != "user-dfm"]
    target["code_license_text_sha256"] = None
    registry["artifacts"].append(target)
    with pytest.raises(artifact_registry.RegistryError, match="STRICT_FREE"):
        artifact_registry.validate_registry(registry)


def test_stale_or_revoked_rights_evidence_cannot_be_strict_free():
    for status in ("STALE", "REVOKED"):
        registry = read_registry()
        target = strict_record(registry)
        registry["artifacts"] = [row for row in registry["artifacts"] if row["id"] != "user-dfm"]
        target["rights_evidence_status"] = status
        registry["artifacts"].append(target)
        with pytest.raises(artifact_registry.RegistryError, match="STRICT_FREE"):
            artifact_registry.validate_registry(registry)


def test_unqualified_records_cannot_carry_acquisition_urls():
    registry = read_registry()
    target = next(row for row in registry["artifacts"] if row["id"] == "inswapper-128")
    target["acquisition_urls"] = ["https://example.invalid/model.onnx"]
    with pytest.raises(artifact_registry.RegistryError, match="acquisition URLs"):
        artifact_registry.validate_registry(registry)


def test_registry_rejects_invalid_retrieval_dates_and_text_digests():
    registry = read_registry()
    registry["artifacts"][0]["retrieval_date"] = "2027-02-30"
    with pytest.raises(artifact_registry.RegistryError, match="calendar date"):
        artifact_registry.validate_registry(registry)

    registry = read_registry()
    registry["artifacts"][0]["checkpoint_license_text_sha256"] = "bad"
    with pytest.raises(artifact_registry.RegistryError, match="checkpoint_license_text_sha256"):
        artifact_registry.validate_registry(registry)


def test_duplicate_content_does_not_transfer_rights():
    registry = read_registry()
    first = strict_record(registry)
    second = copy.deepcopy(first)
    second["id"] = "restricted-same-content"
    second["path"] = "app/models/dfm/restricted.dfm"
    second["aliases"] = ["restricted-same-content-alias"]
    second["checkpoint_grant"]["expression"] = "Non-commercial use only"
    second["disposition"] = "BLOCKED_INCOMPATIBLE"
    registry["artifacts"] = [row for row in registry["artifacts"] if row["id"] != "user-dfm"]
    registry["artifacts"].extend((first, second))

    assert first["sha256"] == second["sha256"]
    artifact_registry.validate_registry(registry)
    assert artifact_registry.is_admitted("test-dfm", registry_data=registry)
    assert not artifact_registry.is_admitted("restricted-same-content", registry_data=registry)


def test_face_engine_checkpoint_aliases_use_exact_artifacts():
    records = artifact_registry.load_registry()
    assert "zoo:alphaface_256" not in records["alpha-256"]["aliases"]
    assert records["face-engine-alphaface-256"]["path"] == ".cache/models/alphaface_256.onnx"
    assert "zoo:gpen_bfr_512" not in records["gpen-bfr-512"]["aliases"]
    assert records["face-engine-gpen-bfr-512"]["path"] == ".cache/models/gpen_bfr_512.onnx"
    assert records["face-engine-gpen-bfr-512"]["sha256"] == (
        "d5f066b9068a8b74217f9712e28e875a6144629b108a6f7355acbdb3a2832c54")
    assert not artifact_registry.is_admitted("face-engine-alphaface-256")
    assert not artifact_registry.is_admitted("face-engine-gpen-bfr-512")


def test_every_face_engine_zoo_key_maps_to_a_rights_record():
    from face_engine.models.zoo import MODEL_ZOO

    records = artifact_registry.load_registry()
    aliases = {alias for record in records.values() for alias in record["aliases"]}
    assert {f"zoo:{name}" for name in MODEL_ZOO} <= aliases
    assert records["hyperswap-1a-256"]["expected_size_bytes"] == MODEL_ZOO["hyperswap_1a_256"].size
    assert records["restoreformer-pp"]["expected_size_bytes"] == MODEL_ZOO["restoreformer_plus_plus"].size
    assert records["restoreformer-pp"]["sha256"] == MODEL_ZOO["restoreformer_plus_plus"].sha256
    assert records["restoreformer-pp"]["hash_status"] != "VERIFIED"


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
