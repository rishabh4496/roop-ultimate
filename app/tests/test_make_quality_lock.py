import hashlib
import importlib.util
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "make_quality_lock", REPO_ROOT / "scripts/verification/make_quality_lock.py")
make_quality_lock = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(make_quality_lock)


def test_missing_contract_files_are_reported_not_raised(tmp_path):
    lock = make_quality_lock.build_lock(tmp_path)

    assert lock["status"] == "UNVERIFIED"
    assert lock["missing_files"] == sorted(make_quality_lock.CONTRACT_FILES)
    assert set(lock["contract_sha256"].values()) == {"missing"}


def test_digests_are_deterministic_and_sha256(tmp_path):
    for rel in make_quality_lock.CONTRACT_FILES:
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"contract\n")

    first = make_quality_lock.build_lock(tmp_path)
    second = make_quality_lock.build_lock(tmp_path)

    assert first == second
    assert first["status"] == "PASS_WITH_LIMITS"
    assert first["missing_files"] == []
    assert first["contract_sha256"]["app/roop/applied_face.py"] == hashlib.sha256(b"contract\n").hexdigest()


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
