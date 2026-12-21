"""Production project-consent scope and persistence checks for P7A."""

import copy
import re
import sys
from pathlib import Path
from unittest.mock import patch

_ROOT = Path(__file__).resolve().parents[2]
for _path in (_ROOT, _ROOT / "app"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import api
from roop import consent_record


def _project():
    return {
        "id": "project-1",
        "inputs": {
            "target": {"target_media_id": "target-1", "sha256": "a" * 64},
            "sources": [{"source_id": r"C:\media\source.png#face-0", "sha256": "b" * 64}],
            "target_context": {
                "target_person_ids": ["person-1"],
                "target_person_source_mapping": {"person-1": r"C:\media\source.png#face-0"},
            },
        },
        "settings": {"payload": {"processing_selection": {
            "target_person_ids": ["person-1"],
            "target_person_source_mapping": {"person-1": r"C:\media\source.png#face-0"},
            "selection_state": {"selection_mode": "all"},
        }}},
    }


def test_project_scope_uses_opaque_source_key_and_exact_content_digest():
    scopes, reason = api._project_consent_scopes(_project())
    assert reason == ""
    assert len(scopes) == 1
    scope = scopes[0]
    assert scope["subject_id"] == "person-1"
    assert scope["target_id"] == "target-1"
    source_key = scope["source_mapping"]["person-1"]
    assert re.fullmatch(r"[0-9a-f]{32}", source_key)
    assert r"C:\media" not in str(scope)
    assert scope["input_sha256"] == consent_record.input_set_sha256(
        target_sha256="a" * 64, source_sha256_by_id={source_key: "b" * 64})


def test_project_attestation_is_persisted_and_mismatch_or_revocation_refuses():
    record = _project()
    saved = []

    def load(_project_id):
        return copy.deepcopy(saved[-1] if saved else record)

    def save(value):
        saved.append(copy.deepcopy(value))
        return value

    with patch.object(api._project_checkpoint, "load", side_effect=load), \
            patch.object(api._project_checkpoint, "save", side_effect=save):
        assert api._authorize_project_consent(
            "project-1", {"consent_attested": True}, "render") == (True, "ok")
        persisted = saved[-1]
        assert len(persisted["consent_records"]) == 1
        assert persisted["consent_records"][0]["operations"] == ["render", "resume"]
        assert api._authorize_project_consent("project-1", {}, "render") == (True, "ok")
        assert api._authorize_project_consent(
            "project-1", {"consent_attested": True}, "render") == (True, "ok")
        assert len(saved[-1]["consent_records"]) == 1

        assert api._authorize_project_consent(
            "project-1", {"consent_attested": True}, "export") == (True, "ok")
        export_grant = saved[-1]["consent_records"][-1]
        assert export_grant["operations"] == ["export"]
        assert len(saved[-1]["consent_records"]) == 2

        revoked = consent_record.revoke(
            saved[-1]["consent_records"][0], "2026-01-01T00:00:00+00:00")
        persisted["consent_records"] = [revoked, export_grant]
        saved.append(persisted)
        allowed, reason = api._authorize_project_consent("project-1", {}, "resume")
        assert allowed is False
        assert "revoked" in reason


def test_project_without_exact_source_mapping_is_not_authorized():
    record = _project()
    record["inputs"]["target_context"]["target_person_source_mapping"] = {}
    record["settings"]["payload"]["processing_selection"]["target_person_source_mapping"] = {}
    scopes, reason = api._project_consent_scopes(record)
    assert scopes == []
    assert "approved source mapping" in reason


def test_api_render_refuses_without_explicit_attestation_before_creating_project():
    with patch.object(api, "_configuration_ready", return_value=True), \
            patch.object(api, "_terms_refusal", return_value=None), \
            patch.object(api, "_create_processing_project") as create_project:
        response = api.trigger_swap({})
    assert response.status_code == 403
    assert response.body and b"consent_required" in response.body
    create_project.assert_not_called()


def test_paused_render_resume_forwards_fresh_attestation_to_scope_gate():
    prior_project = api._active_project_id
    try:
        api._active_project_id = "project-1"
        with patch.object(api, "_terms_refusal", return_value=None), \
                patch.object(api._project_checkpoint, "finalize_inputs", return_value=[]), \
                patch.object(api, "_authorize_project_consent", return_value=(True, "ok")) as gate, \
                patch.object(api._procmgr_runtime.pause_controller, "resume", return_value={"requested": False}):
            result = api.resume_swap({"consent_attested": True})
        assert result["status"] == "resumed"
        gate.assert_called_once_with("project-1", {"consent_attested": True}, "resume")
    finally:
        api._active_project_id = prior_project


def test_existing_project_start_keeps_the_preflight_render_operation():
    with patch.object(api, "_terms_refusal", return_value=None), \
            patch.object(api, "_authorize_project_consent", return_value=(True, "ok")) as authorize, \
            patch("routes_autotune.is_running", return_value=False), \
            patch.object(api, "_benchmark_state", {"running": False}), \
            patch.object(api, "_progress", {"processing": False}), \
            patch.object(api._procmgr_runtime.pause_controller, "start"), \
            patch.object(api, "_normalize_mouth_custody", return_value=None), \
            patch.object(api.threading, "Thread") as worker:
        try:
            response = api._start_existing_project(
                "project-1", {"_consent_operation": "render"})
        finally:
            if worker.call_args:
                lease = worker.call_args.kwargs.get("kwargs", {}).get("runtime_lease")
                if lease is not None:
                    lease.release()
    assert response["status"] == "started"
    authorize.assert_called_once_with("project-1", {}, "render")
    worker.return_value.start.assert_called_once_with()


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
