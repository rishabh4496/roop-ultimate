import importlib.util
import base64
import hashlib
import json
import sys
import tempfile
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("gen_sbom", _ROOT / "tools" / "gen_sbom.py")
gen_sbom = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen_sbom)

REQS = """\
# comment
numpy==1.26.4
Pillow_X>=10.0  ; python_version >= "3.8"
requests[socks]==2.31.0  # inline
-e ./local
"""
LOCK = {
    "lockfileVersion": 3,
    "packages": {
        "": {"name": "root"},
        "node_modules/react": {
            "version": "18.2.0",
            "integrity": "sha512-" + base64.b64encode(hashlib.sha512(b"react-18.2.0").digest()).decode("ascii"),
        },
        "node_modules/@scope/pkg": {"version": "1.0.0", "dev": True},
    },
}


def _write(d: Path):
    req = d / "requirements.txt"
    req.write_text(REQS, encoding="utf-8")
    lock = d / "package-lock.json"
    lock.write_text(json.dumps(LOCK), encoding="utf-8")
    return req, lock


def test_output_is_deterministic_and_cyclonedx():
    with tempfile.TemporaryDirectory() as d:
        req, lock = _write(Path(d))
        a = gen_sbom.build_sbom([str(req)], [str(lock)])
        b = gen_sbom.build_sbom([str(req)], [str(lock)])
        assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
        assert a["bomFormat"] == "CycloneDX" and a["specVersion"] == "1.5"
        assert "timestamp" not in json.dumps(a)
        assert {p["name"] for p in a["metadata"]["properties"]} >= {
            "roop:source-file", "roop:source-sha256", "roop:inventory-scope"}


def test_pins_versions_and_declares_unpinned():
    with tempfile.TemporaryDirectory() as d:
        req, lock = _write(Path(d))
        comps = {c["name"]: c for c in gen_sbom.build_sbom([str(req)], [str(lock)])["components"]}
        assert comps["numpy"]["purl"] == "pkg:pypi/numpy@1.26.4"
        assert comps["requests"]["purl"] == "pkg:pypi/requests@2.31.0"
        unpinned = comps["pillow-x"]
        assert unpinned["version"] is None and unpinned["purl"] == "pkg:pypi/pillow-x"
        assert unpinned["properties"] == [{"name": "roop:declared-spec", "value": '>=10.0'}]


def test_npm_scoped_purl_and_dev_flag():
    with tempfile.TemporaryDirectory() as d:
        req, lock = _write(Path(d))
        comps = {c["name"]: c for c in gen_sbom.build_sbom([str(req)], [str(lock)])["components"]}
        assert comps["react"]["purl"] == "pkg:npm/react@18.2.0"
        assert comps["react"]["hashes"] == [{
            "alg": "SHA-512", "content": hashlib.sha512(b"react-18.2.0").hexdigest()}]
        assert comps["@scope/pkg"]["purl"] == "pkg:npm/%40scope/pkg@1.0.0"
        assert comps["@scope/pkg"]["properties"] == [{"name": "npm:dev", "value": "true"}]


def test_model_rights_are_a_separate_bom_and_registry_hash_is_declared_not_verified():
    with tempfile.TemporaryDirectory() as d:
        registry = Path(d) / "artifact_registry.json"
        registry.write_text(json.dumps({"artifacts": [{
            "id": "model-a", "role": "test model", "path": "models/a.onnx",
            "sha256": "a" * 64, "hash_status": "source-declared; not independently verified",
            "disposition": "BLOCKED_UNKNOWN",
            "code_license": {"expression": "UNVERIFIED exact artifact terms"},
            "checkpoint_grant": {"expression": "UNVERIFIED"},
            "training_data": {"provenance": "UNVERIFIED"},
            "permissions": {"commercial_use": "UNVERIFIED"},
            "unresolved_dependencies": ["closure not proven"],
        }]}), encoding="utf-8")
        bom = gen_sbom.build_model_bom([str(registry)])
        component = bom["components"][0]
        properties = {prop["name"]: prop["value"] for prop in component["properties"]}
        assert bom["specVersion"] == "1.5"
        assert component["type"] == "machine-learning-model"
        assert "hashes" not in component
        assert properties["roop:registry-declared-sha256"] == "a" * 64
        assert properties["roop:hash-status"].startswith("source-declared")
        assert properties["roop:rights-disposition"] == "BLOCKED_UNKNOWN"
        assert properties["roop:permission:commercial_use"] == "UNVERIFIED"
        assert str(registry.parent) not in json.dumps(bom)


def test_model_bom_cli_writes_separate_software_and_rights_documents():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        req, lock = _write(root)
        registry = root / "registry.json"
        registry.write_text(json.dumps({"artifacts": [{"id": "m", "role": "model"}]}), encoding="utf-8")
        software, model = root / "software.cdx.json", root / "models.cdx.json"
        assert gen_sbom.main([
            "--requirements", str(req), "--lock", str(lock),
            "--model-registry", str(registry), "--ml-output", str(model),
            "--output", str(software),
        ]) == 0
        assert json.loads(software.read_text(encoding="utf-8"))["components"]
        assert json.loads(model.read_text(encoding="utf-8"))["components"][0]["type"] == "machine-learning-model"


def test_rejects_malformed_npm_integrity_digest():
    try:
        gen_sbom._npm_hashes("sha512-not-valid-base64!")
    except ValueError:
        return
    raise AssertionError("accepted malformed npm integrity digest")


def test_rejects_unsupported_lockfile():
    with tempfile.TemporaryDirectory() as d:
        req, _ = _write(Path(d))
        old = Path(d) / "old.json"
        old.write_text(json.dumps({"lockfileVersion": 1, "dependencies": {}}), encoding="utf-8")
        try:
            gen_sbom.build_sbom([str(req)], [str(old)])
        except ValueError:
            return
        raise AssertionError("accepted lockfileVersion 1")


def test_rejects_malformed_npm_packages_map():
    with tempfile.TemporaryDirectory() as d:
        req, _ = _write(Path(d))
        malformed = Path(d) / "malformed.json"
        malformed.write_text(json.dumps({"lockfileVersion": 3, "packages": ["not-a-map"]}), encoding="utf-8")
        try:
            gen_sbom.build_sbom([str(req)], [str(malformed)])
        except ValueError:
            return
        raise AssertionError("accepted malformed npm packages map")


def test_main_writes_file_with_lf_newline():
    with tempfile.TemporaryDirectory() as d:
        req, lock = _write(Path(d))
        out = Path(d) / "sbom.json"
        assert gen_sbom.main(["--requirements", str(req), "--lock", str(lock), "-o", str(out)]) == 0
        raw = out.read_bytes()
        assert b"\r\n" not in raw and raw.endswith(b"\n")


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
