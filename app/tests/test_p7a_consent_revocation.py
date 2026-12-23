"""Project consent status, revocation and resume-route coverage for P7A."""

import json
import os
import sys
import tempfile
from types import SimpleNamespace, ModuleType
from unittest import mock

from fastapi import FastAPI
from fastapi.testclient import TestClient

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if APP not in sys.path:
    sys.path.insert(0, APP)

import project_checkpoint as checkpoints  # noqa: E402
import routes_projects  # noqa: E402
import routes_queue  # noqa: E402


def _consent(record_id, subject="person-1", revoked_at=None):
    return {
        "record_id": record_id,
        "project_id": "project-1",
        "subject_id": subject,
        "target_ids": ["target-1"],
        "source_mapping": {subject: "a" * 32},
        "input_sha256": "b" * 64,
        "operations": ["render", "resume"],
        "terms_version": "terms-1",
        "granted_at": "2026-01-01T00:00:00+00:00",
        "expires_at": "2027-01-01T00:00:00+00:00",
        "revoked_at": revoked_at,
    }


class TestConsentRouteTests:
    def setup_method(self):
        self.app = FastAPI()
        self.app.include_router(routes_projects.router)
        self.client = TestClient(self.app)

    def teardown_method(self):
        self.client.close()

    def test_missing_project_status_returns_404(self, monkeypatch):
        monkeypatch.setattr(checkpoints, "load", mock.Mock(side_effect=FileNotFoundError))
        response = self.client.get("/api/projects/missing/consent")
        assert response.status_code == 404

    def test_status_returns_only_public_fields(self, monkeypatch):
        record = {"consent_records": [_consent("record-1")]}
        monkeypatch.setattr(checkpoints, "load", mock.Mock(return_value=record))
        response = self.client.get("/api/projects/project-1/consent")
        assert response.status_code == 200
        body = response.json()
        assert body["consent_records"][0]["record_id"] == "record-1"
        serialized = json.dumps(body)
        assert "source_mapping" not in serialized
        assert "input_sha256" not in serialized
        assert "aaaaaaaa" not in serialized
        assert "bbbbbbbb" not in serialized

        monkeypatch.setattr(routes_projects, "_api", lambda: SimpleNamespace(
            _progress={"processing": False}, roop_globals=SimpleNamespace(CFG=None)))
        monkeypatch.setattr(routes_projects, "_validated", lambda _record: [])
        detail = self.client.get("/api/projects/project-1")
        assert detail.status_code == 200
        assert "consent_records" not in detail.json()["record"]

    def test_revoke_one_is_idempotent(self, monkeypatch):
        record = {"id": "project-1", "consent_records": [
            _consent("record-1"), _consent("record-2", subject="person-2") ]}
        saved = []

        def save(value):
            saved.append(value.copy())
            record.update(value)
            return value

        monkeypatch.setattr(checkpoints, "load", lambda _project_id: record)
        monkeypatch.setattr(checkpoints, "save", save)
        monkeypatch.setattr(routes_projects, "_api", lambda: SimpleNamespace(
            _active_project_id="", _progress={"processing": False}))

        first = self.client.post("/api/projects/project-1/consent/revoke", json={"record_id": "record-1"})
        revoked_at = record["consent_records"][0]["revoked_at"]
        second = self.client.post("/api/projects/project-1/consent/revoke", json={"record_id": "record-1"})

        assert first.status_code == second.status_code == 200
        assert record["consent_records"][0]["revoked_at"] == revoked_at
        assert record["consent_records"][1]["revoked_at"] is None
        assert len(saved) == 2

    def test_revoke_all_stops_active_project(self, monkeypatch):
        record = {"id": "project-1", "consent_records": [
            _consent("record-1"), _consent("record-2", subject="person-2") ]}
        stop = mock.Mock()
        monkeypatch.setattr(checkpoints, "load", lambda _project_id: record)
        monkeypatch.setattr(checkpoints, "save", lambda value: value)
        monkeypatch.setattr(routes_projects, "_api", lambda: SimpleNamespace(
            _active_project_id="project-1", _progress={"processing": True}, stop_swap=stop))

        response = self.client.post("/api/projects/project-1/consent/revoke", json={})

        assert response.status_code == 200
        assert all(item["revoked_at"] for item in record["consent_records"])
        stop.assert_called_once_with()

    def test_revocation_disables_later_queued_job_and_prevents_regrant(self, monkeypatch):
        record = {"id": "project-1", "consent_records": [_consent("record-1")]}
        completed = {
            "id": "earlier", "state": "COMPLETED", "project_id": "project-1",
            "payload": {"consent_attested": True}, "progress": {}, "outputs": [],
        }
        later = {
            "id": "later", "state": "QUEUED", "project_id": "project-1",
            "payload": {"consent_attested": True, "keep": "value"},
            "progress": {}, "outputs": [], "cancel_requested": False,
            "recoverable": False, "error": "", "started": 0.0, "finished": 0.0,
        }
        monkeypatch.setattr(checkpoints, "load", lambda _project_id: record)
        monkeypatch.setattr(checkpoints, "save", lambda value: value)
        monkeypatch.setattr(routes_projects, "_api", lambda: SimpleNamespace(
            _active_project_id="", _progress={"processing": False}))
        monkeypatch.setattr(routes_queue, "_queue", {
            "jobs": [completed, later], "running": True, "paused": False, "current": "earlier"})
        monkeypatch.setattr(routes_queue, "_fresh_attested_job_ids", {"later"})
        monkeypatch.setattr(routes_queue, "_save", mock.Mock())
        monkeypatch.setattr(routes_queue, "_terms_refusal", lambda: None)
        worker = mock.Mock()
        monkeypatch.setattr(routes_queue, "_run_swap", worker)

        response = self.client.post("/api/projects/project-1/consent/revoke", json={})

        assert response.status_code == 200
        assert response.json()["disabled_queue_jobs"] == 1
        assert record["consent_records"][0]["revoked_at"]
        assert "consent_attested" not in completed["payload"]
        assert later["state"] == "FAILED"
        assert later["consent_revoked"] is True
        assert "consent_attested" not in later["payload"]
        assert "later" not in routes_queue._fresh_attested_job_ids

        status, error = routes_queue._run_one(later)
        assert status == "FAILED"
        assert "revoked" in error
        worker.assert_not_called()
        assert len(record["consent_records"]) == 1

    def test_project_resume_refuses_before_recovery_when_scope_is_invalid(self, monkeypatch):
        record = {"id": "project-1", "state": "RECOVERABLE", "checkpoint": {"segments": []},
                  "output": {"directory": "out"}, "settings": {"payload": {}}}
        recover = mock.Mock(return_value=record)
        load_runtime = mock.Mock()
        api = SimpleNamespace(
            _terms_refusal=lambda: None,
            _authorize_project_consent=lambda *_args: (False, "consent revoked"),
            _active_project_id="", _progress={"processing": False},
        )
        monkeypatch.setattr(routes_projects, "_api", lambda: api)
        monkeypatch.setattr(checkpoints, "load", lambda _project_id: record)
        monkeypatch.setattr(checkpoints, "finalize_inputs", lambda _project_id: [])
        monkeypatch.setattr(routes_projects, "_recover_stale", recover)
        monkeypatch.setattr(routes_projects, "_load_into_runtime", load_runtime)

        response = self.client.post("/api/projects/project-1/resume", json={})

        assert response.status_code == 403
        assert "consent_required" in response.json()
        recover.assert_not_called()
        load_runtime.assert_not_called()

    def test_existing_consent_resume_does_not_create_a_new_attestation(self, monkeypatch):
        record = {"id": "project-1", "state": "RECOVERABLE", "checkpoint": {"segments": []},
                  "output": {"directory": "out"}, "settings": {"payload": {}}}
        def start_existing(_project_id, _payload, runtime_lease=None):
            if runtime_lease is not None:
                runtime_lease.release()
            return {"status": "started"}

        start = mock.Mock(side_effect=start_existing)
        api = SimpleNamespace(
            _terms_refusal=lambda: None,
            _authorize_project_consent=lambda _pid, payload, operation: (
                (True, "ok") if not payload.get("consent_attested") and operation == "resume"
                else (False, "unexpected new grant")),
            _active_project_id="", _progress={"processing": False},
            _start_existing_project=start,
        )
        journal = ModuleType("roop.journal")
        journal.verify_and_recover_segments = mock.Mock(return_value=([], 0, []))
        monkeypatch.setitem(sys.modules, "roop.journal", journal)
        monkeypatch.setattr(routes_projects, "_api", lambda: api)
        monkeypatch.setattr(checkpoints, "load", lambda _project_id: record)
        monkeypatch.setattr(checkpoints, "finalize_inputs", lambda _project_id: [])
        monkeypatch.setattr(routes_projects, "_recover_stale", lambda value: value)
        monkeypatch.setattr(routes_projects, "_validated", lambda _record: [])
        monkeypatch.setattr(routes_projects, "_load_into_runtime", mock.Mock())

        response = self.client.post("/api/projects/project-1/resume", json={})

        assert response.status_code == 200
        started_payload = start.call_args.args[1]
        assert started_payload["_consent_operation"] == "resume"
        assert "consent_attested" not in started_payload

    def test_resume_revalidates_without_reusing_the_route_attestation(self, monkeypatch):
        record = {"id": "project-1", "state": "RECOVERABLE", "checkpoint": {"segments": []},
                  "output": {"directory": "out"}, "settings": {"payload": {}}}
        authorization = mock.Mock(side_effect=[(True, "ok"), (False, "consent revoked")])
        api = SimpleNamespace(
            _terms_refusal=lambda: None,
            _authorize_project_consent=authorization,
            _active_project_id="", _progress={"processing": False},
        )

        def start_existing(project_id, payload, runtime_lease=None):
            try:
                allowed, reason = api._authorize_project_consent(project_id, payload, "resume")
                if not allowed:
                    return routes_projects.JSONResponse(status_code=403, content={
                        "message": "project-specific authorization required: " + reason,
                        "consent_required": True})
                return {"status": "started"}
            finally:
                if runtime_lease is not None:
                    runtime_lease.release()

        start = mock.Mock(side_effect=start_existing)
        api._start_existing_project = start
        journal = ModuleType("roop.journal")
        journal.verify_and_recover_segments = mock.Mock(return_value=([], 0, []))
        monkeypatch.setitem(sys.modules, "roop.journal", journal)
        monkeypatch.setattr(routes_projects, "_api", lambda: api)
        monkeypatch.setattr(checkpoints, "load", lambda _project_id: record)
        monkeypatch.setattr(checkpoints, "finalize_inputs", lambda _project_id: [])
        monkeypatch.setattr(routes_projects, "_recover_stale", lambda value: value)
        monkeypatch.setattr(routes_projects, "_validated", lambda _record: [])
        monkeypatch.setattr(routes_projects, "_load_into_runtime", mock.Mock())

        response = self.client.post(
            "/api/projects/project-1/resume", json={"consent_attested": True})

        assert response.status_code == 403
        started_payload = start.call_args.args[1]
        assert started_payload["_consent_operation"] == "resume"
        assert "consent_attested" not in started_payload
        assert authorization.call_args_list == [
            mock.call("project-1", {"consent_attested": True}, "resume"),
            mock.call("project-1", {"_consent_operation": "resume"}, "resume"),
        ]

    def test_queue_resume_revalidates_without_forwarding_route_attestation(self, monkeypatch):
        record = {"id": "project-1", "job_id": "job-1", "state": "RECOVERABLE",
                  "checkpoint": {"segments": []}, "output": {"directory": "out"},
                  "settings": {"payload": {}}}
        authorization = mock.Mock(return_value=(True, "ok"))
        api = SimpleNamespace(
            _terms_refusal=lambda: None,
            _authorize_project_consent=authorization,
            _active_project_id="", _progress={"processing": False},
        )
        queue = ModuleType("routes_queue")
        queue.resume_project_job = mock.Mock(return_value={"status": "resumed"})
        journal = ModuleType("roop.journal")
        journal.verify_and_recover_segments = mock.Mock(return_value=([], 0, []))
        monkeypatch.setitem(sys.modules, "routes_queue", queue)
        monkeypatch.setitem(sys.modules, "roop.journal", journal)
        monkeypatch.setattr(routes_projects, "_api", lambda: api)
        monkeypatch.setattr(checkpoints, "load", lambda _project_id: record)
        monkeypatch.setattr(checkpoints, "finalize_inputs", lambda _project_id: [])
        monkeypatch.setattr(routes_projects, "_recover_stale", lambda value: value)
        monkeypatch.setattr(routes_projects, "_validated", lambda _record: [])
        monkeypatch.setattr(routes_projects, "_load_into_runtime", mock.Mock())

        response = self.client.post(
            "/api/projects/project-1/resume", json={"consent_attested": True})

        assert response.status_code == 200
        queue.resume_project_job.assert_called_once_with(
            "project-1", consent_attested=False)
        authorization.assert_called_once_with(
            "project-1", {"consent_attested": True}, "resume")

    def test_revocation_after_worker_check_cannot_restart_pipeline(self, monkeypatch):
        # roop.core performs an ONNX provider preflight at import time. Keep
        # this route regression CPU-only and deterministic before importing API
        # or core; the real core cancellation function is still exercised.
        import roop.ort_support as ort_support
        monkeypatch.setattr(ort_support, "available_providers", lambda: [])
        import roop.gpu_preflight as gpu_preflight
        monkeypatch.setattr(gpu_preflight, "get_preflight_result", lambda **_kwargs: {
            "onnxruntime_importable": True,
            "onnxruntime_version": "test",
            "onnxruntime_path": "",
            "available_providers": ["CPUExecutionProvider"],
            "cuda_available": False,
            "tensorrt_available": False,
            "tensorrt_session_usable": False,
            "active_provider": "CPUExecutionProvider",
            "failure_stage": None,
            "failure_reason": None,
        })
        import settings as settings_module
        monkeypatch.setattr(settings_module, "detect_hardware", lambda: {
            "gpu": "", "architecture": "", "compute_capability": "",
            "vram_gb": 0.0, "vram_tier": "", "driver": "", "cuda": "",
            "tensorrt": "", "onnxruntime": "", "ram_gb": 0.0,
        })
        import api
        import roop.globals as globals_
        import roop.core as core
        from settings import Settings

        record = {"id": "project-1", "state": "PROCESSING",
                  "inputs": {"frame_start": 0, "frame_end": 1},
                  "checkpoint": {"segments": []}, "consent_records": [_consent("record-1")]}
        globals_before = dict(vars(globals_))
        progress_before = dict(api._progress)
        logs_before = list(api._log_lines)
        log_state_before = dict(api._log_state)
        stats_before = dict(api._run_stats)
        active_project_before = api._active_project_id
        stop_before = api._stop_requested["flag"]
        authorize = mock.Mock(return_value=(True, "ok"))
        route_events = []

        def update_state(_project_id, state, error=""):
            record["state"] = state
            record["error"] = error
            return record

        class StageCache:
            def __init__(self, *_args, **_kwargs):
                pass

        real_batch_process = core.batch_process
        process_manager = mock.Mock()

        def revoke_at_batch_dispatch(output_method, files, use_new_method, *,
                                     preserve_processing_state=False, **kwargs):
            route_events.append("batch-dispatch")
            response = routes_projects.project_consent_revoke("project-1", {})
            assert response["revoked_record_ids"] == ["record-1"]
            route_events.append("revoked")
            return real_batch_process(
                output_method, files, use_new_method,
                preserve_processing_state=preserve_processing_state, **kwargs)

        monkeypatch.setattr(checkpoints, "load", lambda _project_id: record)
        monkeypatch.setattr(checkpoints, "save", lambda value: value)
        monkeypatch.setattr(checkpoints, "finalize_inputs", lambda _project_id: [])
        monkeypatch.setattr(checkpoints, "bind_plan", lambda _project_id: ("", []))
        monkeypatch.setattr(checkpoints, "update_state", update_state)
        monkeypatch.setattr(checkpoints, "update_runtime", lambda *_args, **_kwargs: None)
        monkeypatch.setattr(api, "_terms_refusal", lambda: None)
        monkeypatch.setattr(api, "_authorize_project_consent", authorize)
        monkeypatch.setattr(api, "_set_processing_project_state", lambda *_args, **_kwargs: None)
        monkeypatch.setattr(api, "_target_index_for_ref", lambda *_args, **_kwargs: (0, "target-1"))
        monkeypatch.setattr(api, "_activate_target_media", lambda **_kwargs: None)
        monkeypatch.setattr(api, "_update_mask_offsets_from_payload", lambda _payload: None)
        monkeypatch.setattr(api._routes_identity, "apply_identity_blend_from_payload", lambda _payload: None)
        monkeypatch.setattr(api, "_log_normalized_selection", lambda *_args, **_kwargs: None)
        monkeypatch.setattr(api, "_clear_output_folder", lambda *_args, **_kwargs: None)
        monkeypatch.setattr(api, "_snapshot_output_mtimes", lambda: {})
        monkeypatch.setattr(api, "_outputs_since", lambda *_args, **_kwargs: [])
        monkeypatch.setattr(api, "_record_run_history", lambda *_args, **_kwargs: None)
        monkeypatch.setattr(api, "_record_last_output", lambda *_args, **_kwargs: None)
        monkeypatch.setattr(api, "mapped_facesets", lambda *_args, **_kwargs: [])
        monkeypatch.setattr(api._stage_checkpoint, "ProjectStageCache", StageCache)
        monkeypatch.setattr(core, "process_mgr", process_manager)
        monkeypatch.setattr(core, "batch_process", revoke_at_batch_dispatch)
        monkeypatch.setattr(core, "check_render_gpu_headroom", lambda *_args, **_kwargs: None)
        monkeypatch.setattr(core, "release_resources", lambda: None)
        monkeypatch.setattr(core, "limit_resources", lambda: None)
        monkeypatch.setattr(core, "get_processing_plugins", lambda *_args, **_kwargs: [])
        monkeypatch.setattr("ui.main.prepare_environment", lambda: None)

        try:
            with tempfile.TemporaryDirectory() as directory:
                globals_.CFG = Settings(os.path.join(directory, "config.yaml"))
                api._progress.update({"processing": True, "stop_requested": False,
                                      "paused": False, "pause_requested": False,
                                      "error": "", "desc": "Starting…"})
                api._stop_requested["flag"] = False
                api._active_project_id = ""
                monkeypatch.setattr(api, "list_files_process", [
                    SimpleNamespace(filename="source.png", startframe=0, endframe=1)])
                payload = {
                    "_project_id": "project-1",
                    "consent_attested": True,
                    "upscale_after_swap": False,
                    "interp_after_swap": "off",
                    "normalized_request": {
                        "swap_mode": "all", "source_index": 0,
                        "source_index_mapping": [], "selection_state": {},
                        "processing_selection": {},
                    },
                }
                api._run_swap(payload, output_directory=directory)

                assert route_events == ["batch-dispatch", "revoked"]
                authorize.assert_called_once()
                assert record["consent_records"][0]["revoked_at"]
                assert api._stop_requested["flag"] is True
                assert globals_.processing is False
                assert api._progress["desc"] == "Stopped"
                process_manager.initialize.assert_called_once()
                process_manager.run_batch.assert_not_called()
        finally:
            for name in [name for name in vars(globals_) if name not in globals_before]:
                delattr(globals_, name)
            for name, value in globals_before.items():
                setattr(globals_, name, value)
            api._progress.clear()
            api._progress.update(progress_before)
            api._log_lines.clear()
            api._log_lines.extend(logs_before)
            api._log_state.clear()
            api._log_state.update(log_state_before)
            api._run_stats.clear()
            api._run_stats.update(stats_before)
            api._active_project_id = active_project_before
            api._stop_requested["flag"] = stop_before
