import hashlib
import json

import pytest

from app.roop.job_contract import (
    JobContractError,
    RequestConflict,
    build_command,
    request_fingerprint,
    validate_expected_revision,
)


def payload(**changes):
    value = {
        "project_id": "project-1",
        "media_id": "media-sha256:abc",
        "selection_revision": 4,
        "generation": 2,
        "request_id": "request-1",
        "config": {"quality": "high", "enabled": True},
    }
    value.update(changes)
    if "config_digest" not in changes:
        encoded = json.dumps(value["config"], sort_keys=True, separators=(",", ":"), allow_nan=False)
        value["config_digest"] = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
    return value


def test_builds_immutable_envelope_and_stable_normalized_fingerprint():
    command = build_command(payload())
    assert command.fingerprint == request_fingerprint(build_command(payload(config={"enabled": True, "quality": "high"})))
    with pytest.raises((AttributeError, TypeError)):
        command.project_id = "other"


@pytest.mark.parametrize("field", ["project_id", "media_id", "request_id"])
def test_rejects_missing_or_blank_identifiers(field):
    value = payload()
    value[field] = "  "
    with pytest.raises(JobContractError):
        build_command(value)


@pytest.mark.parametrize("field,value", [
    ("selection_revision", -1), ("selection_revision", True),
    ("generation", -1), ("generation", 1.2),
    ("config_digest", "not-a-digest"), ("config", [1, 2]),
])
def test_rejects_malformed_contract_fields(field, value):
    with pytest.raises(JobContractError):
        build_command(payload(**{field: value}))


def test_generation_zero_is_valid_initial_generation():
    assert build_command(payload(generation=0)).generation == 0


def test_rejects_config_digest_for_different_normalized_config():
    with pytest.raises(JobContractError, match="does not match"):
        build_command(payload(config_digest="b" * 64))


def test_identifiers_with_surrounding_whitespace_are_rejected():
    with pytest.raises(JobContractError, match="surrounding whitespace"):
        build_command(payload(project_id=" project-1 "))


def test_rejects_stale_expected_revision():
    with pytest.raises(JobContractError, match="stale"):
        validate_expected_revision(build_command(payload()), expected_revision=3)


def test_same_request_id_and_payload_is_retry_but_changed_payload_conflicts():
    first = build_command(payload())
    retry = build_command(payload(config={"enabled": True, "quality": "high"}))
    assert first.request_id == retry.request_id
    assert first.fingerprint == retry.fingerprint
    changed = build_command(payload(config={"quality": "low"}))
    with pytest.raises(RequestConflict):
        first.assert_same_request(changed)


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
