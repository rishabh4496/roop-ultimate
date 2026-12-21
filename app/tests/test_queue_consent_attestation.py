import copy
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

from fastapi import FastAPI
from fastapi.testclient import TestClient

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, APP)

import routes_queue as q  # noqa: E402


class QueueConsentAttestationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="queue_consent_")
        self.old_queue_file = q.QUEUE_FILE
        self.old_threading = q.threading
        self.old_terms = q._terms_refusal
        self.old_benchmark = q._benchmark_running
        self.old_validate_project = q._validate_project
        self.old_resume_project_job = q.resume_project_job
        self.old_progress = q._progress
        self.old_runner = q._runner
        self.old_generation = q._generation
        self.old_queue = q._queue
        self.old_fresh_attested_job_ids = q._fresh_attested_job_ids
        q.QUEUE_FILE = os.path.join(self.tmp.name, "queue.json")
        q._terms_refusal = lambda: None
        q._benchmark_running = lambda: False
        q._progress = {"processing": False, "progress": 0.0}
        q._runner = None
        q._generation = 0
        q._queue = {"jobs": [], "running": False, "paused": False, "current": None}
        q._fresh_attested_job_ids = set()
        app = FastAPI()
        app.include_router(q.router)
        self.client = TestClient(app)

    def tearDown(self):
        q._queue = self.old_queue
        q._fresh_attested_job_ids = self.old_fresh_attested_job_ids
        q._runner = self.old_runner
        q._generation = self.old_generation
        q._progress = self.old_progress
        q._benchmark_running = self.old_benchmark
        q._validate_project = self.old_validate_project
        q.resume_project_job = self.old_resume_project_job
        q._terms_refusal = self.old_terms
        q.threading = self.old_threading
        q.QUEUE_FILE = self.old_queue_file
        self.client.close()
        self.tmp.cleanup()

    @staticmethod
    def _job(job_id, state="QUEUED", payload=None):
        return {
            "id": job_id,
            "state": state,
            "target_name": f"{job_id}.mp4",
            "payload": dict(payload or {}),
            "progress": q._empty_progress(),
            "outputs": [],
            "cancel_requested": False,
            "recoverable": state == "RECOVERABLE",
            "error": "",
            "started": 0.0,
            "finished": 0.0,
        }

    def test_missing_or_false_attestation_refuses_without_mutating_queue(self):
        for body in ({}, {"consent_attested": False}):
            with self.subTest(body=body):
                q._queue["jobs"] = [self._job("queued", payload={"keep": "value"})]
                before = [dict(job, payload=dict(job["payload"])) for job in q._queue["jobs"]]
                generation = q._generation
                with mock.patch.object(q, "_save") as save:
                    response = self.client.post("/api/queue/start", json=body)
                self.assertEqual(response.status_code, 403)
                self.assertTrue(response.json()["consent_required"])
                self.assertEqual(q._queue["jobs"], before)
                self.assertFalse(q._queue["running"])
                self.assertEqual(q._generation, generation)
                save.assert_not_called()

    def test_attestation_tracks_only_runnable_jobs_without_persisting_the_bit(self):
        q._queue["jobs"] = [
            self._job("queued", payload={"keep": "one"}),
            self._job("recoverable", state="RECOVERABLE", payload={"keep": "two"}),
            self._job("finished", state="COMPLETED", payload={"keep": "three"}),
        ]
        started = []

        class ThreadStub:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

            def start(self):
                started.append(self.kwargs)

        q.threading = SimpleNamespace(Thread=ThreadStub)
        response = self.client.post("/api/queue/start", json={"consent_attested": True})

        self.assertEqual(response.status_code, 200)
        self.assertTrue(q._queue["running"])
        self.assertEqual(len(started), 1)
        self.assertNotIn("consent_attested", q._queue["jobs"][0]["payload"])
        self.assertNotIn("consent_attested", q._queue["jobs"][1]["payload"])
        self.assertNotIn("consent_attested", q._queue["jobs"][2]["payload"])
        self.assertEqual(q._fresh_attested_job_ids, {"queued", "recoverable"})
        self.assertEqual(q._queue["jobs"][0]["payload"]["keep"], "one")

    def test_revoked_queue_job_is_disabled_and_needs_a_fresh_start_attestation(self):
        job = self._job("project-job", payload={"consent_attested": True, "keep": "value"})
        job["project_id"] = "project-1"
        q._queue["jobs"] = [job]
        q._fresh_attested_job_ids.add(job["id"])

        self.assertEqual(q.revoke_project_jobs("project-1"), 1)

        self.assertEqual(job["state"], "FAILED")
        self.assertTrue(job["consent_revoked"])
        self.assertNotIn("consent_attested", job["payload"])
        self.assertNotIn(job["id"], q._fresh_attested_job_ids)
        with mock.patch.object(q, "_save") as save:
            response = self.client.post("/api/queue/start", json={})
        self.assertEqual(response.status_code, 403)
        self.assertTrue(response.json()["consent_required"])
        self.assertTrue(job["consent_revoked"])
        save.assert_not_called()

        started = []

        class ThreadStub:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

            def start(self):
                started.append(self.kwargs)

        q.threading = SimpleNamespace(Thread=ThreadStub)
        response = self.client.post("/api/queue/start", json={"consent_attested": True})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(job["state"], "QUEUED")
        self.assertNotIn("consent_revoked", job)
        self.assertIn(job["id"], q._fresh_attested_job_ids)
        self.assertNotIn("consent_attested", job["payload"])
        self.assertEqual(len(started), 1)

    def test_queue_restore_discards_persisted_attestation_bit(self):
        job = self._job("old", state="RECOVERABLE", payload={"consent_attested": True})
        normalized = q._normalize_loaded_job(job)
        self.assertNotIn("consent_attested", normalized["payload"])

    def test_segment_rerender_start_requires_attestation_before_requeue(self):
        job = self._job("slice", state="COMPLETED")
        job["segment"] = {"group": "G1", "index": 1, "count": 2}
        q._queue["jobs"] = [job]
        before = [dict(job, payload=dict(job["payload"]))]
        with mock.patch.object(q, "_save") as save:
            response = self.client.post(
                "/api/queue/segments/rerender", json={"id": "slice", "start": True})
        self.assertEqual(response.status_code, 403)
        self.assertTrue(response.json()["consent_required"])
        self.assertEqual(q._queue["jobs"], before)
        save.assert_not_called()

    def test_recovered_project_resume_refuses_before_project_validation(self):
        job = self._job("recovered", state="RECOVERABLE")
        job["project_id"] = "project-1"
        q._queue["jobs"] = [job]
        before = [dict(job, payload=dict(job["payload"]))]
        validate = mock.Mock()
        q._validate_project = validate
        with mock.patch.object(q, "_save") as save:
            response = self.client.post("/api/queue/resume", json={"id": "recovered"})
        self.assertEqual(response.status_code, 403)
        self.assertTrue(response.json()["consent_required"])
        validate.assert_not_called()
        self.assertEqual(q._queue["jobs"], before)
        save.assert_not_called()

    @staticmethod
    def _project_record():
        source_id = "source-1"
        return {
            "id": "project-1",
            "inputs": {
                "target": {"target_media_id": "target-1", "sha256": "a" * 64},
                "sources": [{"source_id": source_id, "sha256": "b" * 64}],
                "target_context": {"target_person_source_mapping": {"person-1": source_id}},
            },
            "settings": {"payload": {"processing_selection": {
                "target_person_ids": ["person-1"],
                "target_person_source_mapping": {"person-1": source_id},
            }}},
        }

    def _project_queue_job(self):
        job = self._job("recovered", state="RECOVERABLE")
        job["project_id"] = "project-1"
        q._queue["jobs"] = [job]
        q._validate_project = None
        q.resume_project_job = mock.Mock(return_value={"started": True})

    def test_recovered_project_accepts_an_existing_valid_record_without_new_checkbox(self):
        import api
        persisted = {"record": self._project_record()}

        def load(_project_id):
            return copy.deepcopy(persisted["record"])

        def save(record):
            persisted["record"] = copy.deepcopy(record)
            return record

        with mock.patch.object(api._project_checkpoint, "load", side_effect=load), \
                mock.patch.object(api._project_checkpoint, "save", side_effect=save):
            self.assertEqual(api._authorize_project_consent(
                "project-1", {"consent_attested": True}, "render"), (True, "ok"))
            self._project_queue_job()
            response = q.queue_resume({"id": "recovered"})

        self.assertEqual(response, {"started": True})
        q.resume_project_job.assert_called_once_with(
            "project-1", consent_attested=False, consent_checked=True)

    def test_missing_and_revoked_records_refuse_but_explicit_reattestation_grants(self):
        from datetime import datetime, timezone
        import api
        from roop import consent_record

        persisted = {"record": self._project_record()}

        def load(_project_id):
            return copy.deepcopy(persisted["record"])

        def save(record):
            persisted["record"] = copy.deepcopy(record)
            return record

        with mock.patch.object(api._project_checkpoint, "load", side_effect=load), \
                mock.patch.object(api._project_checkpoint, "save", side_effect=save):
            self._project_queue_job()
            before = copy.deepcopy(q._queue)
            response = q.queue_resume({"id": "recovered"})
            self.assertEqual(response.status_code, 403)
            self.assertEqual(q._queue, before)
            q.resume_project_job.assert_not_called()

            response = q.queue_resume({"id": "recovered", "consent_attested": True})
            self.assertEqual(response, {"started": True})
            self.assertEqual(len(persisted["record"]["consent_records"]), 1)
            revoked = consent_record.revoke(
                persisted["record"]["consent_records"][0], datetime.now(timezone.utc).isoformat())
            persisted["record"]["consent_records"] = [revoked]
            q.resume_project_job.reset_mock()
            before = copy.deepcopy(q._queue)

            response = q.queue_resume({"id": "recovered"})
            self.assertEqual(response.status_code, 403)
            self.assertEqual(q._queue, before)
            q.resume_project_job.assert_not_called()

            response = q.queue_resume({"id": "recovered", "consent_attested": True})
            self.assertEqual(response, {"started": True})
            self.assertEqual(len(persisted["record"]["consent_records"]), 2)
            self.assertIsNone(persisted["record"]["consent_records"][-1]["revoked_at"])

    def test_orphan_recovered_queue_job_still_requires_explicit_attestation(self):
        job = self._job("orphan", state="RECOVERABLE")
        q._queue["jobs"] = [job]
        before = copy.deepcopy(q._queue)
        response = q.queue_resume({"id": "orphan"})
        self.assertEqual(response.status_code, 403)
        self.assertEqual(q._queue, before)

    def test_existing_project_record_dispatches_as_resume_without_regranting(self):
        project_job = self._job("recovered", state="RECOVERABLE",
                                payload={"consent_attested": True, "swap_model": "test"})
        project_job["project_id"] = "project-1"
        q._queue["jobs"] = [project_job]
        checkpoint = SimpleNamespace(
            PROJECTS_DIR=self.tmp.name,
            load=mock.Mock(return_value={"checkpoint": {"segments": []},
                                         "output": {"directory": self.tmp.name}}),
            save=mock.Mock())
        journal = SimpleNamespace(
            verify_and_recover_segments=mock.Mock(return_value=([], [], False)))
        start = mock.Mock(return_value={"started": True})
        with mock.patch.dict(sys.modules, {
            "project_checkpoint": checkpoint,
            "roop.journal": journal,
        }), mock.patch.object(q, "_start_queue", start):
            result = q.resume_project_job("project-1", consent_checked=True)

        self.assertEqual(result, {"started": True})
        checkpoint.save.assert_not_called()
        self.assertEqual(project_job["state"], "QUEUED")
        self.assertTrue(project_job["resume_pending"])
        self.assertTrue(project_job["payload"]["consent_attested"],
                        "stale flag is cleared only at dispatch")
        start.assert_called_once_with(consent_attested=False, consent_checked=True)


if __name__ == "__main__":
    unittest.main()
