import copy
from contextlib import contextmanager, ExitStack
import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "app") not in sys.path:
    sys.path.insert(0, str(ROOT / "app"))

from update_lock import (UpdateLockError, acquire_update_lease,
                         runtime_lease_guard, try_acquire_runtime_lease)


class UpdateActivityLeaseTests(unittest.TestCase):
    def test_job_admission_after_update_preflight_is_fenced(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            update_lease = acquire_update_lease(root)
            try:
                # This is the same point used by job start after the updater has
                # completed preflight and owns the activation lease.
                self.assertIsNone(try_acquire_runtime_lease(root))
            finally:
                update_lease.release()
            runtime_lease = try_acquire_runtime_lease(root)
            self.assertIsNotNone(runtime_lease)
            runtime_lease.release()

    def test_active_runtime_lease_blocks_source_activation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runtime_lease = try_acquire_runtime_lease(root)
            self.assertIsNotNone(runtime_lease)
            try:
                with self.assertRaises(UpdateLockError):
                    acquire_update_lease(root)
            finally:
                runtime_lease.release()

    def test_pending_post_update_transaction_blocks_new_jobs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / ".update-transaction.json").write_text(
                json.dumps({"schema_version": 1, "phase": "POST_UPDATE_STEPS",
                            "updated_at": "2026-12-21T00:00:00+00:00"}),
                encoding="utf-8")
            self.assertIsNone(try_acquire_runtime_lease(root))

    def test_unknown_or_malformed_transaction_fails_closed_for_jobs(self):
        cases = (
            {"schema_version": 999, "phase": "HEALTHY", "updated_at": "2026-12-21T00:00:00Z"},
            {"schema_version": 1, "phase": "FUTURE_PHASE", "updated_at": "2026-12-21T00:00:00Z"},
            {"schema_version": 1, "phase": "HEALTHY"},
            {"schema_version": True, "phase": "HEALTHY", "updated_at": "2026-12-21T00:00:00Z"},
        )
        for state in cases:
            with self.subTest(state=state), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / ".update-transaction.json").write_text(json.dumps(state), encoding="utf-8")
                self.assertIsNone(try_acquire_runtime_lease(root))

    def test_post_mutation_recovery_phase_blocks_runtime(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / ".update-transaction.json").write_text(
                json.dumps({"schema_version": 1, "phase": "POST_UPDATE_MUTATION",
                            "updated_at": "2026-12-21T00:00:00+00:00",
                            "environment_mutation_started": True}),
                encoding="utf-8")
            self.assertIsNone(try_acquire_runtime_lease(root))

    def test_legacy_generator_is_refused_before_first_side_effect(self):
        import update_lock
        effects = []

        @runtime_lease_guard
        def legacy_start():
            effects.append("clear output")
            yield "started"

        with mock.patch.object(update_lock, "try_acquire_runtime_lease", return_value=None):
            with self.assertRaises(UpdateLockError):
                next(legacy_start())
        self.assertEqual(effects, [])

    def test_legacy_generator_holds_lease_until_completion(self):
        import update_lock
        lease = mock.Mock()
        blocked = []

        @runtime_lease_guard
        def legacy_start():
            blocked.append("running")
            yield "started"
            blocked.append("complete")

        with mock.patch.object(update_lock, "try_acquire_runtime_lease", return_value=lease):
            iterator = legacy_start()
            self.assertEqual(next(iterator), "started")
            lease.release.assert_not_called()
            with self.assertRaises(StopIteration):
                next(iterator)
        self.assertEqual(blocked, ["running", "complete"])
        lease.release.assert_called_once_with()

    def test_project_render_update_first_refuses_before_checkpoint_or_runtime_init(self):
        import update_lock
        from roop import project_render

        with mock.patch.object(update_lock, "try_acquire_runtime_lease", return_value=None), \
                mock.patch.object(project_render.project_io, "load_project") as load_project, \
                mock.patch.object(project_render, "_ensure_checkpoint") as checkpoint:
            result = project_render.render_project("does-not-exist.roop", cfg=object())
        self.assertEqual(result, 2)
        load_project.assert_not_called()
        checkpoint.assert_not_called()

    def test_project_resume_update_first_refuses_before_checkpoint_recovery(self):
        import update_lock
        import routes_projects

        api = SimpleNamespace(_terms_refusal=lambda: None, _progress={"processing": False},
                              _active_project_id="")
        record = {"id": "project-1", "state": "RECOVERABLE"}
        with mock.patch.object(routes_projects, "_api", return_value=api), \
                mock.patch.object(routes_projects.checkpoints, "load", return_value=record), \
                mock.patch.object(routes_projects.checkpoints, "finalize_inputs") as finalize, \
                mock.patch.object(update_lock, "try_acquire_runtime_lease", return_value=None), \
                mock.patch.object(routes_projects, "_load_into_runtime") as load_runtime:
            response = routes_projects.project_resume("project-1", {})
        self.assertEqual(response.status_code, 409)
        finalize.assert_not_called()
        load_runtime.assert_not_called()

    def test_project_render_holds_lease_through_worker_completion(self):
        import update_lock
        from roop import project_render

        lease = mock.Mock()
        lease.release.side_effect = [None, None]
        with mock.patch.object(update_lock, "try_acquire_runtime_lease", return_value=lease), \
                mock.patch.object(project_render, "_render_project_with_lease", return_value=0) as render:
            self.assertEqual(project_render.render_project("project.roop", cfg=object()), 0)
        self.assertIs(render.call_args.kwargs["runtime_lease"], lease)
        lease.release.assert_called_once_with()

    def test_autotune_is_refused_before_session_when_update_has_admission(self):
        import update_lock
        import routes_autotune as autotune

        entry = SimpleNamespace(filename="target.mp4", startframe=0, endframe=100)
        api = SimpleNamespace(_available_video_codecs=lambda: [], _terms_refusal=lambda: None)
        with mock.patch.object(autotune, "is_running", return_value=False), \
                mock.patch.object(autotune, "_progress", {"processing": False}), \
                mock.patch.object(autotune, "_run_swap", mock.Mock()), \
                mock.patch.object(autotune, "_last_payload", {"target": "target.mp4"}), \
                mock.patch.object(autotune, "_last_project", "p1"), \
                mock.patch.object(autotune, "_target_entry", return_value=(entry, None)), \
                mock.patch.object(autotune, "_available_frames", return_value=900), \
                mock.patch.object(autotune, "_admitted_providers", return_value=(["cuda"], [])), \
                mock.patch.object(autotune, "_current_arm", return_value=("cuda", 1)), \
                mock.patch.object(autotune, "_render_threads", return_value=4), \
                mock.patch.object(autotune, "_api", return_value=api), \
                mock.patch.object(update_lock, "try_acquire_runtime_lease", return_value=None), \
                mock.patch.object(autotune._tune, "AutoTuneSession") as session:
            response = autotune.autotune_start({})
        self.assertEqual(response.status_code, 409)
        session.assert_not_called()

    def test_autotune_holds_lease_until_worker_finishes_all_arms(self):
        import update_lock
        import routes_autotune as autotune

        entry = SimpleNamespace(filename="target.mp4", startframe=0, endframe=100)
        api = SimpleNamespace(_available_video_codecs=lambda: [], _terms_refusal=lambda: None)
        lease = mock.Mock()
        session = SimpleNamespace(run=lambda: {"status": "finished"})
        captured = {}

        class ThreadStub:
            def __init__(self, *, target, name, daemon):
                captured["target"] = target

            def start(self):
                captured["started"] = True

        with mock.patch.object(autotune, "is_running", return_value=False), \
                mock.patch.object(autotune, "_progress", {"processing": False}), \
                mock.patch.object(autotune, "_run_swap", mock.Mock()), \
                mock.patch.object(autotune, "_last_payload", {"target": "target.mp4"}), \
                mock.patch.object(autotune, "_last_project", "p1"), \
                mock.patch.object(autotune, "_target_entry", return_value=(entry, None)), \
                mock.patch.object(autotune, "_available_frames", return_value=900), \
                mock.patch.object(autotune, "_admitted_providers", return_value=(["cuda"], [])), \
                mock.patch.object(autotune, "_current_arm", return_value=("cuda", 1)), \
                mock.patch.object(autotune, "_render_threads", return_value=4), \
                mock.patch.object(autotune, "_api", return_value=api), \
                mock.patch.object(autotune, "_session", None), \
                mock.patch.object(autotune, "_session_thread", None), \
                mock.patch.object(update_lock, "try_acquire_runtime_lease", return_value=lease), \
                mock.patch.object(autotune._tune, "AutoTuneSession", return_value=session), \
                mock.patch.object(autotune._tune, "save_result"), \
                mock.patch.object(autotune.threading, "Thread", ThreadStub), \
                mock.patch.object(autotune.shutil, "rmtree"):
            response = autotune.autotune_start({})
            self.assertEqual(response["status"], "started")
            lease.release.assert_not_called()
            captured["target"]()
        self.assertTrue(captured["started"])
        lease.release.assert_called_once_with()

    def test_settings_benchmark_is_refused_before_worker_when_update_has_admission(self):
        import api
        import update_lock

        fake_torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True))
        with mock.patch.dict(sys.modules, {"torch": fake_torch}), \
                mock.patch.object(api, "_progress", {"processing": False}), \
                mock.patch.object(update_lock, "try_acquire_runtime_lease", return_value=None), \
                mock.patch.object(api.threading, "Thread") as thread:
            response = api.benchmark_threads({})
        self.assertEqual(response.status_code, 409)
        thread.assert_not_called()

    def test_settings_benchmark_holds_lease_for_worker_lifetime(self):
        import api
        import update_lock
        from roop import bench

        lease = mock.Mock()
        captured = {}

        class ThreadStub:
            def __init__(self, *, target, args, daemon):
                captured["target"] = target
                captured["args"] = args

            def start(self):
                captured["started"] = True

        state = {"running": False, "logs": []}
        fake_torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True))
        with mock.patch.dict(sys.modules, {"torch": fake_torch}), \
                mock.patch.object(api, "_progress", {"processing": False}), \
                mock.patch.object(api, "_benchmark_state", state), \
                mock.patch.object(api, "_benchmark_started_at", [0.0]), \
                mock.patch.object(update_lock, "try_acquire_runtime_lease", return_value=lease), \
                mock.patch.object(api.threading, "Thread", ThreadStub), \
                mock.patch.object(bench, "run_benchmark", return_value={"status": "complete"}):
            response = api.benchmark_threads({})
            self.assertEqual(response["status"], "started")
            self.assertIs(captured["args"][2], lease)
            lease.release.assert_not_called()
            captured["target"](*captured["args"])
        self.assertTrue(captured["started"])
        lease.release.assert_called_once_with()

    def test_unreadable_update_transaction_fails_closed_for_jobs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / ".update-transaction.json").write_text("not-json", encoding="utf-8")
            self.assertIsNone(try_acquire_runtime_lease(root))

    def test_direct_render_update_first_refuses_before_project_checkpoint(self):
        import api
        import update_lock

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.mp4"
            output = root / "output.mp4"
            source.write_bytes(b"source-before")
            output.write_bytes(b"output-before")
            update_lease = acquire_update_lease(root)
            old_inputs = list(api.roop_globals.INPUT_FACESETS)
            try:
                patches = self._api_preflight_patches(api)
                with mock.patch.object(update_lock, "try_acquire_runtime_lease",
                                      side_effect=lambda: try_acquire_runtime_lease(root)), \
                        patches, \
                        mock.patch.object(api, "_create_processing_project") as create_project:
                    response = api.trigger_swap({"consent_attested": True})
                self.assertEqual(response.status_code, 409)
                self.assertIn("update transaction is active", response.body.decode("utf-8"))
                create_project.assert_not_called()
                self.assertEqual(source.read_bytes(), b"source-before")
                self.assertEqual(output.read_bytes(), b"output-before")
            finally:
                api.roop_globals.INPUT_FACESETS[:] = old_inputs
                update_lease.release()

    def test_direct_render_holds_lease_through_start_and_cleans_project_on_refusal(self):
        import api
        import update_lock

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.mp4"
            output = root / "output.mp4"
            source.write_bytes(b"source-before")
            output.write_bytes(b"output-before")
            old_inputs = list(api.roop_globals.INPUT_FACESETS)
            start_entered = threading.Event()
            allow_return = threading.Event()
            observed = {}
            states = []
            start_response = api.JSONResponse(status_code=409, content={"message": "busy"})
            real_try = update_lock.try_acquire_runtime_lease

            def start(project_id, payload, *, runtime_lease):
                observed["lease"] = runtime_lease
                with self.assertRaises(UpdateLockError):
                    acquire_update_lease(root)
                start_entered.set()
                self.assertTrue(allow_return.wait(5.0))
                return start_response

            try:
                patches = self._api_preflight_patches(api)
                with mock.patch.object(update_lock, "try_acquire_runtime_lease",
                                      side_effect=lambda: real_try(root)), \
                        patches, \
                        mock.patch.object(api, "_create_processing_project", return_value={"id": "project-1"}) as create_project, \
                        mock.patch.object(api, "_start_existing_project", side_effect=start), \
                        mock.patch.object(api, "_set_processing_project_state") as set_state:
                    worker = threading.Thread(
                        target=lambda: observed.setdefault("response", api.trigger_swap({"consent_attested": True})))
                    worker.start()
                    self.assertTrue(start_entered.wait(5.0))
                    self.assertIsNotNone(observed.get("lease"))
                    allow_return.set()
                    worker.join(5.0)
                    self.assertFalse(worker.is_alive())
                    self.assertIs(observed["response"], start_response)
                    create_project.assert_called_once()
                    set_state.assert_called_once_with(
                        "project-1", "INTERRUPTED",
                        "render worker did not start after project checkpoint creation")
                    probe = real_try(root)
                    self.assertIsNotNone(probe, "render refusal leaked the runtime lease")
                    probe.release()
                self.assertEqual(source.read_bytes(), b"source-before")
                self.assertEqual(output.read_bytes(), b"output-before")
            finally:
                allow_return.set()
                api.roop_globals.INPUT_FACESETS[:] = old_inputs

    def test_queue_update_first_keeps_job_queued_and_does_not_run(self):
        import routes_queue as queue

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.mp4"
            output = root / "output.mp4"
            source.write_bytes(b"source-before")
            output.write_bytes(b"output-before")
            update_lease = acquire_update_lease(root)
            snapshot = self._queue_state(queue)
            try:
                self._prepare_one_queue_job(queue, Path(directory) / "queue.json")
                queue._try_runtime_lease = lambda: try_acquire_runtime_lease(root)
                run = mock.Mock()
                queue._run_swap = run
                generation = queue._generation
                queue._loop(generation)
                job = queue._queue["jobs"][0]
                self.assertEqual(queue._state(job), "QUEUED")
                self.assertIn("update transaction is active", job["error"])
                self.assertFalse(queue._queue["running"])
                self.assertIsNone(queue._queue["current"])
                run.assert_not_called()
                self.assertEqual(source.read_bytes(), b"source-before")
                self.assertEqual(output.read_bytes(), b"output-before")
            finally:
                update_lease.release()
                self._restore_queue_state(queue, snapshot)

    def test_queue_render_first_fences_update_until_job_status_is_written(self):
        import routes_queue as queue

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.mp4"
            output = root / "output.mp4"
            source.write_bytes(b"source-before")
            output.write_bytes(b"output-before")
            snapshot = self._queue_state(queue)
            real_try = try_acquire_runtime_lease
            saw_block = threading.Event()

            def fake_run(payload, *, runtime_lease, release_runtime_lease=True):
                with self.assertRaises(UpdateLockError):
                    acquire_update_lease(root)
                saw_block.set()
                import roop.globals as globals_module
                globals_module.processing = False
                queue._progress.update({"processing": False, "progress": 1.0, "error": ""})
                return {"status": "completed"}

            try:
                self._prepare_one_queue_job(queue, Path(directory) / "queue.json")
                queue.list_files_process = [SimpleNamespace(filename=str(source), media_id="")]
                queue._try_runtime_lease = lambda: real_try(root)
                queue._run_swap = fake_run
                queue._selection_invalidation = None
                queue._project_source_list = None
                queue._create_project = None
                queue._validate_project = None
                queue._project_consent_refusal = None
                queue._activate_target = None
                generation = queue._generation
                with mock.patch.object(queue, "_outputs_since", None):      # this render makes no file to look for
                    queue._loop(generation)
                self.assertTrue(saw_block.is_set())
                self.assertEqual(queue._state(queue._queue["jobs"][0]), "COMPLETED")
                self.assertIsNone(queue._queue["current"])
                updater = acquire_update_lease(root)
                updater.release()
                self.assertEqual(source.read_bytes(), b"source-before")
                self.assertEqual(output.read_bytes(), b"output-before")
            finally:
                self._restore_queue_state(queue, snapshot)

    @contextmanager
    def _api_preflight_patches(self, api):
        replacements = {
            "_configuration_ready": mock.Mock(return_value=True),
            "_terms_refusal": mock.Mock(return_value=None),
            "_normalize_mouth_custody": mock.Mock(return_value=None),
            "_activate_target_from_payload": mock.Mock(return_value=(0, "media-1", None)),
            "_save_target_mapping_from_payload": mock.Mock(return_value=None),
            "_canonical_processing_request": mock.Mock(return_value={
                "swap_mode": "face", "selection_state": {}}),
            "_selection_diagnostic_for_mode": mock.Mock(return_value=None),
            "_unavailable_target_entries": mock.Mock(return_value=[]),
            "list_files_process": [SimpleNamespace(filename="input.mp4")],
            "_progress": {"processing": False},
            "_benchmark_state": {"running": False},
        }
        with ExitStack() as stack:
            for name, replacement in replacements.items():
                stack.enter_context(mock.patch.object(api, name, replacement))
            stack.enter_context(mock.patch.object(api.roop_globals, "INPUT_FACESETS", [object()]))
            yield replacements

    @staticmethod
    def _queue_state(queue):
        return {
            "queue_file": queue.QUEUE_FILE,
            "queue": copy.deepcopy(queue._queue),
            "generation": queue._generation,
            "runner": queue._runner,
            "progress": queue._progress,
            "terms": queue._terms_refusal,
            "bench": queue._benchmark_running,
            "lease": queue._try_runtime_lease,
            "run_swap": queue._run_swap,
            "entries": queue.list_files_process,
            "selection_invalidation": queue._selection_invalidation,
            "project_source_list": queue._project_source_list,
            "create_project": queue._create_project,
            "validate_project": queue._validate_project,
            "project_consent_refusal": queue._project_consent_refusal,
            "activate_target": queue._activate_target,
        }

    @staticmethod
    def _prepare_one_queue_job(queue, queue_file):
        queue.QUEUE_FILE = str(queue_file)
        queue._queue.clear()
        queue._queue.update({
            "jobs": [queue._normalize_job({"target_name": "input.mp4", "payload": {}})],
            "running": True, "paused": False, "current": None})
        queue._generation += 1
        queue._runner = None
        queue._progress = {"processing": False, "progress": 0.0, "error": "", "paused": False}
        queue._terms_refusal = lambda: None
        queue._benchmark_running = lambda: False
        queue._save()

    @staticmethod
    def _restore_queue_state(queue, snapshot):
        queue.QUEUE_FILE = snapshot["queue_file"]
        queue._queue.clear()
        queue._queue.update(snapshot["queue"])
        queue._generation = snapshot["generation"]
        queue._runner = snapshot["runner"]
        queue._progress = snapshot["progress"]
        queue._terms_refusal = snapshot["terms"]
        queue._benchmark_running = snapshot["bench"]
        queue._try_runtime_lease = snapshot["lease"]
        queue._run_swap = snapshot["run_swap"]
        queue.list_files_process = snapshot["entries"]
        queue._selection_invalidation = snapshot["selection_invalidation"]
        queue._project_source_list = snapshot["project_source_list"]
        queue._create_project = snapshot["create_project"]
        queue._validate_project = snapshot["validate_project"]
        queue._project_consent_refusal = snapshot["project_consent_refusal"]
        queue._activate_target = snapshot["activate_target"]


if __name__ == "__main__":
    unittest.main()
