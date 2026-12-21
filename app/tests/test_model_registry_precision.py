"""The two model registries must agree, and a declared precision must be the real one.

The app has two places that describe a model: `app/model_manifest.json` (what the
startup integrity check hashes) and `face_engine.models.zoo` (what the engine can
fetch, with inputs and licence). Precision lives in a third,
`roop.precision_policy.PRECISION_OVERRIDES`. Nothing tied them together, so a
precision written in the zoo would have been decoration that no code read -- this
project's recurring failure of something looking wired while not running.

`default_precision` in the zoo is a DECLARATION of what the policy does. These
tests are the only thing that reads it, and they fail when the declaration and
the policy disagree, which is what keeps it honest.
"""
import copy
import ast
import json
import os
import sys
from pathlib import Path

import pytest

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(APP)
for _p in (APP, ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

pytest.importorskip("pydantic")
from face_engine.core.registry import PRECISIONS, ModelSpec, ModelTask  # noqa: E402
from face_engine.models.zoo import MODEL_ZOO  # noqa: E402
from roop import artifact_registry, precision_policy  # noqa: E402

# The models the Stage 1 plan names, by zoo name. realswap is a composition of
# hyperswap_256 + hififace_256, not a file, so it is represented by those two.
REQUIRED = (
    "inswapper_128", "hyperswap_1a_256", "hififace_256", "arcface_w600k_r50",
    "xseg", "sam2_hiera_tiny", "2d106det", "1k3d68", "codeformer_fp16",
    "gpen_bfr_512", "restoreformer_plus_plus",
)


def _stem(spec):
    return os.path.splitext(spec.filename)[0].lower()


def test_required_models_are_registered_and_pinned():
    for name in REQUIRED:
        spec = MODEL_ZOO.get(name)
        assert spec is not None, f"{name} is not in the model zoo"
        assert spec.sha256, f"{name} has no sha256"
        assert spec.size, f"{name} has no size"
        assert spec.license != "unknown", f"{name} has no licence"
        if spec.filename.endswith(".onnx"):
            assert spec.inputs, f"{name} declares no input shapes"


@pytest.mark.parametrize("stem,expected", [
    ("xseg", "fp32"), ("2d106det", "fp32"), ("1k3d68", "fp32"),
])
def test_fp32_models_match_the_precision_policy(stem, expected):
    """Every zoo entry whose file the policy forces to FP32 declares FP32, and back."""
    assert precision_policy.PRECISION_OVERRIDES.get(stem) == expected
    specs = [s for s in MODEL_ZOO.values() if _stem(s) == stem]
    assert specs, f"no zoo entry for {stem}"
    for spec in specs:
        assert spec.default_precision == expected, (
            f"{spec.name} declares {spec.default_precision!r} but "
            f"PRECISION_OVERRIDES[{stem!r}] is {expected!r}")


def test_declared_fp32_is_always_a_policy_override():
    """A zoo entry may not claim FP32 unless the policy actually forces it."""
    for spec in MODEL_ZOO.values():
        if spec.default_precision == "fp32":
            assert precision_policy.PRECISION_OVERRIDES.get(_stem(spec)) == "fp32", (
                f"{spec.name} declares fp32 but PRECISION_OVERRIDES does not force "
                f"{_stem(spec)!r}; either add the override (and measure it) or drop the claim")


@pytest.mark.parametrize("name", ["codeformer_fp16", "gpen_bfr_512"])
def test_enhancers_without_an_override_are_declared_half_precision(name):
    """These follow the global trt_precision. If someone adds an FP32 override for
    one of them, this fails until the zoo is updated to say so."""
    spec = MODEL_ZOO[name]
    assert _stem(spec) not in precision_policy.PRECISION_OVERRIDES, (
        f"{name} now has a precision override; update its default_precision")
    assert spec.default_precision == "fp16"


def test_precision_values_are_known_to_the_policy():
    assert set(PRECISIONS) <= set(precision_policy.PRECISIONS)
    with pytest.raises(ValueError):
        ModelSpec(name="x", task=ModelTask.DETECTION, filename="x.onnx", default_precision="int3")


def test_zoo_and_app_manifest_agree_on_shared_files():
    """Same file name => same bytes. Two registries disagreeing on a digest means
    one of them verifies a file the other would reject."""
    with open(os.path.join(APP, "model_manifest.json"), encoding="utf-8") as f:
        manifest = json.load(f)["models"]
    by_file = {os.path.basename(m["file"]).lower(): m for m in manifest}
    checked = 0
    for spec in MODEL_ZOO.values():
        m = by_file.get(spec.filename.lower())
        if m is None:
            continue
        checked += 1
        assert spec.sha256 == m["sha256"], f"{spec.name}: zoo and manifest sha256 differ"
        assert spec.size == m["size"], f"{spec.name}: zoo and manifest size differ"
    assert checked >= 4, "expected inswapper, retinaface, xseg and codeformer.fp16 to be shared"


def test_every_face_engine_zoo_name_has_a_rights_registry_alias():
    aliases = {alias for row in artifact_registry.load_registry().values() for alias in row["aliases"]}
    assert all(f"zoo:{spec.name}" in aliases for spec in MODEL_ZOO.values())


def _strict_rights_fixture():
    with open(os.path.join(APP, "artifact_registry.json"), encoding="utf-8") as stream:
        data = json.load(stream)
    record = copy.deepcopy(next(item for item in data["artifacts"] if item["id"] == "user-dfm"))
    record.update({
        "id": "p1a-test-rights-fixture",
        "aliases": ["test:p1a-rights-fixture"],
        "publisher_revision": "p1a-test-revision-1",
        "path": "app/models/test-only/p1a-rights-fixture.onnx",
        "expected_size_bytes": 1,
        "size_status": "VERIFIED",
        "sha256": "a" * 64,
        "hash_status": "VERIFIED",
        "checkpoint_grant": {"expression": "MIT", "evidence": ["synthetic fixture"]},
        "training_data": {"provenance": "documented", "conditions": "documented"},
        "dependency_ids": [],
        "unresolved_dependencies": [],
        "permissions": {key: "allowed" for key in
                         ("personal_use", "commercial_use", "redistribution", "modification")},
        "cost_access": {"fee": "zero", "account_or_credentials": "not required",
                        "anonymous_public_access": "yes"},
        "notices": ["retain notice"],
        "platform_qualification": "qualified for synthetic test platforms",
        "test_qualification": "PASS",
        "requested_mode": "STRICT_FREE",
        "disposition": "STRICT_FREE",
        "evidence": ["synthetic fixture"],
        "retrieval_date": "2026-12-20",
        "license_review_date": "2026-12-20",
        "rights_evidence_status": "CURRENT",
        "test_platform": {"os": "test-os", "architecture": "x64", "hardware": "synthetic",
                          "runtime": "unit-test", "result": "PASS"},
        "code_license_text_locator": "synthetic test fixture",
        "code_license_text_sha256": "b" * 64,
        "checkpoint_license_text_locator": "synthetic test fixture",
        "checkpoint_license_text_sha256": "c" * 64,
    })
    data["artifacts"] = [item for item in data["artifacts"] if item["id"] != "user-dfm"] + [record]
    return data, record


def test_p1a_strict_admission_rejects_restricted_paid_and_unsupported_records_without_mutation():
    changes = (
        lambda row: row["checkpoint_grant"].update(expression="Non-commercial use only"),
        lambda row: row["cost_access"].update(fee="paid", account_or_credentials="required"),
        lambda row: row.update(platform_qualification="unsupported platform"),
        lambda row: row.update(platform_qualification="not supported on this platform"),
    )
    for change in changes:
        data, record = _strict_rights_fixture()
        baseline = copy.deepcopy(data)
        assert artifact_registry.is_admitted(record["id"], registry_data=data)
        assert not artifact_registry.is_admitted("test:p1a-rights-fixture", registry_data=data)
        assert not artifact_registry.is_admitted("recognizer:default")
        assert data == baseline
        change(record)
        rejected = copy.deepcopy(data)
        assert not artifact_registry.is_admitted(record["id"], registry_data=data)
        assert data == rejected


def test_all_generic_clip_checkpoint_routes_are_inventory_blocked():
    source = ast.parse(Path(APP, "clip", "clip.py").read_text(encoding="utf-8"))
    assignment = next(
        node for node in source.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "_MODELS" for target in node.targets)
    )
    routes = ast.literal_eval(assignment.value)
    records = [row for row in artifact_registry.load_registry().values() if row["role"].startswith("CLIP ")]
    by_url = {url: row for row in records for url in row["provenance_urls"]}
    assert len(by_url) == len(routes)
    for name, url in routes.items():
        record = by_url[url]
        assert record["sha256"] == url.rstrip("/").split("/")[-2], name
        assert record["disposition"] == "BLOCKED_UNKNOWN", name
        assert record["acquisition_urls"] == [], name


def test_tensor_rt_builder_download_targets_are_inventory_blocked():
    source = ast.parse(Path(ROOT, "tools", "build_trt_engines.py").read_text(encoding="utf-8"))
    routes = {}
    for node in source.body:
        if not isinstance(node, ast.AnnAssign) or not isinstance(node.target, ast.Name):
            continue
        if node.target.id not in {"MODEL_REGISTRY", "NATIVE_MODEL_REGISTRY"}:
            continue
        for key, value in zip(node.value.keys, node.value.values):
            if key is None:  # NATIVE_MODEL_REGISTRY inherits MODEL_REGISTRY.
                continue
            routes[ast.literal_eval(key)] = ast.literal_eval(value)

    records = artifact_registry.load_registry()
    for filename, config in routes.items():
        record = next(row for row in records.values() if row["path"] == f"models/{filename}")
        urls = {config["url"], *config.get("fallback_urls", ())}
        assert urls <= set(record["provenance_urls"]), filename
        assert record["disposition"] == "BLOCKED_UNKNOWN", filename
        assert record["acquisition_urls"] == [], filename


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
