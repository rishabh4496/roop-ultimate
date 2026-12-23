import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.dirname(HERE)
if APP not in sys.path:
    sys.path.insert(0, APP)

import project_checkpoint
from roop import nle_interchange, project_io, project_render


def _test_project_scopes(_record):
    return ([{"subject_id": "person-1", "target_id": "target-1",
             "source_mapping": {"person-1": "source-1"},
             "input_sha256": "a" * 64}], "")


class ProjectIoTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="roop_project_io_")
        self.root = Path(self.tmp.name)
        self.source = self.root / "source.png"
        self.target = self.root / "target.mp4"
        self.source.write_bytes(b"source")
        self.target.write_bytes(b"target")
        self.project = self.root / "session.roop"

    def tearDown(self):
        self.tmp.cleanup()

    def document(self):
        source = project_io.media_reference(
            str(self.source), str(self.project), kind="source", asset_id="src-1")
        source["source_id"] = "src-1"
        target = project_io.media_reference(
            str(self.target), str(self.project), kind="target", asset_id="tgt-1")
        target["target_media_id"] = "tgt-1"
        return {
            "format": project_io.PROJECT_FORMAT,
            "project_version": project_io.PROJECT_VERSION,
            "id": "session-1",
            "name": "Timeline",
            "media": {
                "sources": [source],
                "target": target,
            },
            "face_bank": {
                "embeddings": [{"data": {"embedding": [0.1, 0.2]}, "group": 0}],
                "clusters": [{"id": "person-1", "members": [0]}],
                "target_to_source": {"person-1": "src-1"},
            },
            "automation": {
                "keyframes": [{"frame": 0, "fidelity": 0.6}],
                "fidelity_ramps": [{"in": 0, "out": 30, "from": 0.4, "to": 0.8}],
                "mask_parameters": [{"frame": 10, "face_mask_blend": 12}],
                "in_out": {"in": 0, "out": 90},
            },
            "timeline": {
                "frame_start": 0,
                "frame_end": 90,
                "fps": 30,
                "scene_cuts": [30, 60],
                "face_segments": [{
                    "face_id": "person-1", "in": 12, "out": 42, "track": 1,
                    "alpha_asset": project_io.media_reference(str(self.source), str(self.project), kind="alpha")
                }],
            },
            "settings": {"selected_enhancer": "UltraMax"},
            "render": {"directory": str(self.root / "renders")},
        }

    def test_round_trip_preserves_portable_relative_reference(self):
        project_io.save_project(str(self.project), self.document())
        loaded = project_io.load_project(str(self.project))
        target = loaded["media"]["target"]
        self.assertEqual(project_io.resolve_media(target, str(self.project)), str(self.target))
        self.assertTrue(Path(project_io.journal_path(str(self.project))).is_file())
        self.assertEqual(loaded["face_bank"]["target_to_source"]["person-1"], "src-1")

    def test_journal_recovers_newer_snapshot(self):
        project_io.save_project(str(self.project), self.document(), journal=False)
        updated = self.document()
        updated["timeline"]["markers"] = [{"frame": 24, "name": "hero"}]
        # Deliberately append a journal snapshot without rewriting the main file.
        project_io.append_journal(str(self.project), {"op": "snapshot", "updated_at": 9999999999, "project": updated})
        recovered = project_io.load_project(str(self.project))
        self.assertEqual(recovered["timeline"]["markers"][0]["name"], "hero")

    def test_journal_recovery_ignores_snapshot_for_another_project(self):
        base = self.document()
        project_io.save_project(str(self.project), base, journal=False)
        foreign = dict(base)
        foreign["id"] = "another-project"
        foreign["timeline"] = {"markers": [{"frame": 24, "name": "foreign"}]}
        project_io.append_journal(str(self.project), {
            "op": "snapshot", "updated_at": 9999999999, "project": foreign})
        before = self.project.read_bytes()

        recovered = project_io.load_project(str(self.project))

        self.assertEqual(recovered["id"], "session-1")
        self.assertNotIn("markers", recovered["timeline"])
        self.assertEqual(self.project.read_bytes(), before)

    def test_autosave_controller_writes_on_demand(self):
        value = self.document()
        controller = project_io.AutosaveController(str(self.project), lambda: value, interval=60)
        controller.start()
        controller.save_now()
        controller.stop(save=False)
        self.assertEqual(project_io.load_project(str(self.project), recover=False)["name"], "Timeline")

    def test_output_override_accepts_a_filename(self):
        project_id = "output-override-test"
        record = {"id": project_id, "output": {}}
        requested = self.root / "renders" / "output.mov"
        try:
            project_render._apply_output_override(record, str(requested))
            self.assertEqual(record["output"]["directory"], str(requested.parent))
            self.assertEqual(record["output"]["filename"], "output.mov")
        finally:
            try:
                os.remove(project_checkpoint.project_path(project_id))
            except FileNotFoundError:
                pass

    def test_cli_resume_arguments_are_forwarded_to_core_as_project_render(self):
        argv = ["run.py", "--resume", "job-1", "--execution-provider", "cpu",
                "--consent-attested"]
        self.assertEqual(project_render.core_argv_for_resume(argv, "project-1"), [
            "run.py", "--execution-provider", "cpu", "--consent-attested",
            "--project", "project-1", "--render", "--resume-project"])

    def test_project_cli_resume_preserves_resume_scope_operation(self):
        from types import SimpleNamespace
        from unittest import mock

        args_project = "project-1"
        args = SimpleNamespace(
            project=args_project, export_fcpxml=None, export_edl=None,
            scene_detect=False, render=True, output=None, consent_attested=False,
            resume_project=True)
        with mock.patch.object(project_checkpoint, "load", return_value={"id": "project-1"}), \
                mock.patch.object(project_render, "render_project", return_value=0) as render:
            self.assertEqual(project_render.run_project_cli(args, object()), 0)
        render.assert_called_once_with(
            "project-1", output=None, cfg=mock.ANY,
            consent_attested=False, operation="resume")

    def test_render_project_reaches_the_worker(self):
        """`--project --render` died on its first statement after the loader:
        `import roop.globals as globals_` was followed by `globals.output_path`,
        i.e. the builtin `globals()` function, so no headless render ever started."""
        import types
        from unittest import mock
        import roop.globals as globals_
        import roop.startup_state_machine  # noqa: F401  (patch.dict below would unload a first import)

        started, events = [], []
        fake_api = types.SimpleNamespace(
            _progress={"processing": False, "error": ""},
            _terms_refusal=lambda: None,
            _project_consent_scopes=_test_project_scopes,
            _authorize_project_consent=lambda pid, payload, operation: (
                events.append(("consent", pid, bool(payload.get("consent_attested")), operation))
                or (True, "ok")),
            _start_existing_project=lambda pid, payload, *, output_directory, runtime_lease=None: (
                started.append((pid, payload, output_directory)) or {"status": "started"}))
        fake_routes = types.SimpleNamespace(
            _load_into_runtime=lambda record: events.append("load"))
        machine = types.SimpleNamespace(
            execute_phase=lambda phase, fn, *args: events.append(("phase", phase.value, args)))
        cfg = object()
        document = self.document()
        document.update(id="headless-1", settings={"swap_model": "hyperswap"},
                        render={"directory": str(self.root / "out"), "filename": "clip.mp4"})
        record = project_render._checkpoint_from_project(document, str(self.project), cfg)
        record["settings"]["payload"]["consent_attested"] = True
        payload = {k: v for k, v in record["settings"]["payload"].items() if k != "consent_attested"}
        self.project.write_text(json.dumps(document), encoding="utf-8")
        saved = (getattr(globals_, "output_path", None),
                 getattr(globals_, "_project_output_file", None))
        try:
            with mock.patch.dict(sys.modules, {"api": fake_api, "routes_projects": fake_routes}), \
                    mock.patch("roop.startup_state_machine.get_startup_state_machine",
                               return_value=machine), \
                    mock.patch("roop.journal.verify_and_recover_segments",
                               side_effect=lambda *_a, **_k: (
                                   events.append("recover") or ([], [], []))), \
                    mock.patch.object(project_checkpoint, "finalize_inputs",
                                      side_effect=lambda *_a: events.append("finalize") or []), \
                    mock.patch.object(project_checkpoint, "load", return_value=record), \
                    mock.patch.object(project_render, "_ensure_checkpoint", return_value=record):
                code = project_render.render_project(str(self.project), cfg=cfg)
            self.assertEqual(code, 0)
            fake_api._stop_requested = {"flag": True}
            with mock.patch.dict(sys.modules, {"api": fake_api, "routes_projects": fake_routes}), \
                    mock.patch("roop.startup_state_machine.get_startup_state_machine", return_value=machine), \
                    mock.patch("roop.journal.verify_and_recover_segments", return_value=([], [], [])), \
                    mock.patch.object(project_checkpoint, "finalize_inputs", return_value=[]), \
                    mock.patch.object(project_checkpoint, "load", return_value=record), \
                    mock.patch.object(project_render, "_ensure_checkpoint", return_value=record):
                kept = list(events), list(started)
                self.assertEqual(project_render.render_project(str(self.project), cfg=cfg), 1,
                                 "a stopped render is not a finished one")
                events[:], started[:] = kept
            # The provider phase the UI runs (ui/main.py) must run here too, with the
            # config, and BEFORE the project loads: otherwise the render stays on the
            # module default (CUDA, fp32) and silently writes original frames.
            self.assertEqual(events, [
                "finalize", ("consent", "headless-1", False, "render"), "finalize", "recover",
                ("phase", "MODEL_RUNTIME_INIT", (cfg,)), "finalize",
                ("consent", "headless-1", False, "render"), "load"])
            self.assertEqual(started, [("headless-1", {**payload, "_consent_operation": "render"},
                str(self.root / "out"))])
            self.assertEqual(globals_.output_path, str(self.root / "out"))
            self.assertEqual(globals_._project_output_file, "clip.mp4")
        finally:
            globals_.output_path, globals_._project_output_file = saved

    def test_render_refusal_does_not_recover_or_rewrite_project_journal(self):
        import contextlib
        import io
        import types
        from unittest import mock

        document = self.document()
        project_io.save_project(str(self.project), document, journal=False)
        changed = self.document()
        changed["timeline"]["markers"] = [{"frame": 24, "name": "journal"}]
        project_io.append_journal(str(self.project), {
            "op": "snapshot", "updated_at": 9999999999, "project": changed})
        before = self.project.read_bytes()
        record = project_render._checkpoint_from_project(document, str(self.project), object())
        authorize = mock.Mock(return_value=(False, "consent required"))
        fake_api = types.SimpleNamespace(
            _terms_refusal=lambda: None,
            _project_consent_scopes=_test_project_scopes,
            _authorize_project_consent=authorize)
        routes = types.SimpleNamespace(_load_into_runtime=mock.Mock())
        with mock.patch.dict(sys.modules, {"api": fake_api, "routes_projects": routes}), \
                mock.patch.object(project_render, "_ensure_checkpoint", return_value=record), \
                mock.patch.object(project_checkpoint, "finalize_inputs", return_value=[]), \
                mock.patch.object(project_checkpoint, "load", return_value=record), \
                mock.patch.object(project_io, "recover_project") as recover, \
                mock.patch("roop.journal.verify_and_recover_segments") as segment_recover, \
                contextlib.redirect_stderr(io.StringIO()):
            code = project_render.render_project(
                str(self.project), cfg=object(), consent_attested=True)

        self.assertEqual(code, 2)
        authorize.assert_called_once()
        recover.assert_not_called()
        segment_recover.assert_not_called()
        routes._load_into_runtime.assert_not_called()
        self.assertEqual(self.project.read_bytes(), before)

    def test_render_rejects_reused_id_with_changed_target_before_consent(self):
        import contextlib
        import io
        import types
        from unittest import mock
        import api as real_api

        original = self.document()
        project_io.save_project(str(self.project), original, journal=False)
        changed = self.document()
        changed["media"]["target"] = project_io.media_reference(
            str(self.source), str(self.project), kind="target", asset_id="tgt-1")
        changed["media"]["target"]["target_media_id"] = "tgt-1"
        self.project.write_text(json.dumps(changed), encoding="utf-8")
        record = project_render._checkpoint_from_project(original, str(self.project), object())
        authorize = mock.Mock(return_value=(True, "ok"))
        fake_api = types.SimpleNamespace(
            _terms_refusal=lambda: None,
            _project_consent_scopes=real_api._project_consent_scopes,
            _authorize_project_consent=authorize)
        routes = types.SimpleNamespace(_load_into_runtime=mock.Mock())
        with mock.patch.dict(sys.modules, {"api": fake_api, "routes_projects": routes}), \
                mock.patch.object(project_render, "_ensure_checkpoint", return_value=record), \
                mock.patch.object(project_checkpoint, "finalize_inputs", return_value=[]), \
                mock.patch.object(project_checkpoint, "load", return_value=record), \
                mock.patch.object(project_io, "recover_project") as recover, \
                mock.patch("roop.journal.verify_and_recover_segments") as segment_recover, \
                contextlib.redirect_stderr(io.StringIO()):
            code = project_render.render_project(str(self.project), cfg=object())

        self.assertEqual(code, 2)
        authorize.assert_not_called()
        recover.assert_not_called()
        segment_recover.assert_not_called()
        routes._load_into_runtime.assert_not_called()

    def test_render_rejects_changed_journal_scope_without_persisting_recovery(self):
        import contextlib
        import io
        import types
        from unittest import mock
        import api as real_api

        original = self.document()
        project_io.save_project(str(self.project), original, journal=False)
        changed = self.document()
        changed["media"]["target"] = project_io.media_reference(
            str(self.source), str(self.project), kind="target", asset_id="tgt-1")
        changed["media"]["target"]["target_media_id"] = "tgt-1"
        project_io.append_journal(str(self.project), {
            "op": "snapshot", "updated_at": 9999999999, "project": changed})
        before = self.project.read_bytes()
        record = project_render._checkpoint_from_project(original, str(self.project), object())
        authorize = mock.Mock(return_value=(True, "ok"))
        fake_api = types.SimpleNamespace(
            _terms_refusal=lambda: None,
            _project_consent_scopes=real_api._project_consent_scopes,
            _authorize_project_consent=authorize)
        routes = types.SimpleNamespace(_load_into_runtime=mock.Mock())
        with mock.patch.dict(sys.modules, {"api": fake_api, "routes_projects": routes}), \
                mock.patch.object(project_render, "_ensure_checkpoint", return_value=record), \
                mock.patch.object(project_checkpoint, "finalize_inputs", return_value=[]), \
                mock.patch.object(project_checkpoint, "load", return_value=record), \
                mock.patch("roop.journal.verify_and_recover_segments") as segment_recover, \
                contextlib.redirect_stderr(io.StringIO()):
            code = project_render.render_project(
                str(self.project), cfg=object(), consent_attested=True)

        self.assertEqual(code, 2)
        authorize.assert_called_once_with("session-1", {"consent_attested": True}, "render")
        segment_recover.assert_not_called()
        routes._load_into_runtime.assert_not_called()
        self.assertEqual(self.project.read_bytes(), before)

    def test_resume_by_checkpoint_id_authorizes_then_reaches_worker(self):
        import types
        from unittest import mock
        import roop.globals as globals_

        events = []
        record = {"id": "resume-1", "checkpoint": {"segments": []},
                  "output": {"directory": str(self.root / "out")},
                  "settings": {"payload": {}}}
        fake_api = types.SimpleNamespace(
            _progress={"processing": False, "error": ""},
            _terms_refusal=lambda: None,
            _project_consent_scopes=_test_project_scopes,
            _authorize_project_consent=lambda pid, payload, operation: (
                events.append(("consent", pid, operation)) or (True, "ok")),
            _start_existing_project=lambda pid, payload, *, output_directory, runtime_lease=None: (
                events.append(("start", pid, payload, output_directory))
                or {"status": "started"}))
        routes = types.SimpleNamespace(_load_into_runtime=lambda value: events.append(("load", value["id"])))
        machine = types.SimpleNamespace(execute_phase=lambda *_args: events.append("runtime"))
        import roop.startup_state_machine as startup_state_machine
        saved_output = getattr(globals_, "output_path", None)
        saved_name = getattr(globals_, "_project_output_file", None)
        try:
            with mock.patch.dict(sys.modules, {"api": fake_api, "routes_projects": routes}), \
                    mock.patch.object(project_checkpoint, "load", return_value=record), \
                    mock.patch.object(project_checkpoint, "finalize_inputs", return_value=[]), \
                    mock.patch("roop.journal.verify_and_recover_segments",
                               return_value=([], [], [])), \
                    mock.patch.object(startup_state_machine, "get_startup_state_machine",
                                      return_value=machine), \
                    mock.patch.object(project_io, "load_project") as load_project:
                code = project_render.render_project("resume-1", cfg=object(), operation="resume")
            self.assertEqual(code, 0)
            self.assertEqual([item for item in events if isinstance(item, tuple)
                              and item[0] == "consent"],
                             [("consent", "resume-1", "resume")] * 2)
            self.assertIn(("load", "resume-1"), events)
            self.assertEqual(events[-1], ("start", "resume-1", {"_consent_operation": "resume"},
                                          str(self.root / "out")))
            load_project.assert_not_called()
        finally:
            globals_.output_path = saved_output
            globals_._project_output_file = saved_name

    def test_render_project_refuses_scope_before_recovery_or_media_loading(self):
        import contextlib
        import io
        import types
        from unittest import mock

        authorize = mock.Mock(return_value=(False, "consent revoked"))
        fake_api = types.SimpleNamespace(
            _terms_refusal=lambda: None,
            _project_consent_scopes=_test_project_scopes,
            _authorize_project_consent=authorize)
        record = {"id": "session-1", "checkpoint": {"segments": []}, "output": {}}
        routes = types.SimpleNamespace(_load_into_runtime=mock.Mock())
        self.project.write_text(json.dumps(self.document()), encoding="utf-8")
        cfg = object()
        with mock.patch.dict(sys.modules, {"api": fake_api, "routes_projects": routes}), \
                mock.patch.object(project_render, "_ensure_checkpoint", return_value=record), \
                mock.patch.object(project_checkpoint, "finalize_inputs", return_value=[]), \
                mock.patch.object(project_checkpoint, "load", return_value=record), \
                mock.patch("roop.journal.verify_and_recover_segments") as recover, \
                mock.patch("roop.startup_state_machine.get_startup_state_machine") as machine, \
                contextlib.redirect_stderr(io.StringIO()):
            code = project_render.render_project(str(self.project), cfg=cfg,
                                                 operation="resume")
        self.assertEqual(code, 2)
        authorize.assert_called_once_with("session-1", {}, "resume")
        recover.assert_not_called()
        machine.assert_not_called()
        routes._load_into_runtime.assert_not_called()

    def test_render_project_rechecks_inputs_after_runtime_init_before_media_load(self):
        import contextlib
        import io
        import types
        from unittest import mock

        authorize = mock.Mock(return_value=(True, "ok"))
        fake_api = types.SimpleNamespace(
            _terms_refusal=lambda: None, _project_consent_scopes=_test_project_scopes,
            _authorize_project_consent=authorize)
        record = project_render._checkpoint_from_project(self.document(), str(self.project), object())
        events = []
        routes = types.SimpleNamespace(_load_into_runtime=mock.Mock())
        self.project.write_text(json.dumps(self.document()), encoding="utf-8")
        machine = types.SimpleNamespace(
            execute_phase=lambda phase, fn, *args: events.append("runtime"))
        import roop.startup_state_machine as startup_state_machine
        with mock.patch.dict(sys.modules, {"api": fake_api, "routes_projects": routes}), \
                mock.patch.object(project_render, "_ensure_checkpoint", return_value=record), \
                mock.patch.object(project_checkpoint, "finalize_inputs",
                                  side_effect=[[], [], ["target content changed after runtime init"]]), \
                mock.patch.object(project_checkpoint, "load", return_value=record), \
                mock.patch("roop.journal.verify_and_recover_segments", return_value=([], [], [])), \
                mock.patch.object(startup_state_machine, "get_startup_state_machine",
                                  return_value=machine), \
                contextlib.redirect_stderr(io.StringIO()):
            code = project_render.render_project(str(self.project), cfg=object())
        self.assertEqual(code, 2)
        self.assertEqual(events, ["runtime"])
        authorize.assert_called_once_with("session-1", {}, "render")
        routes._load_into_runtime.assert_not_called()

    def test_render_project_refuses_changed_media_before_consent_or_loader(self):
        import contextlib
        import io
        import types
        from unittest import mock

        authorize = mock.Mock(return_value=(True, "ok"))
        fake_api = types.SimpleNamespace(
            _terms_refusal=lambda: None, _project_consent_scopes=_test_project_scopes,
            _authorize_project_consent=authorize)
        record = {"id": "session-1", "checkpoint": {"segments": []}, "output": {}}
        routes = types.SimpleNamespace(_load_into_runtime=mock.Mock())
        self.project.write_text(json.dumps(self.document()), encoding="utf-8")
        with mock.patch.dict(sys.modules, {"api": fake_api, "routes_projects": routes}), \
                mock.patch.object(project_render, "_ensure_checkpoint", return_value=record), \
                mock.patch.object(project_checkpoint, "finalize_inputs",
                                  return_value=["target content changed"]), \
                mock.patch.object(project_checkpoint, "load") as load, \
                mock.patch("roop.journal.verify_and_recover_segments") as recover, \
                mock.patch("roop.startup_state_machine.get_startup_state_machine") as machine, \
                contextlib.redirect_stderr(io.StringIO()):
            code = project_render.render_project(
                str(self.project), cfg=object(), consent_attested=True)
        self.assertEqual(code, 2)
        load.assert_not_called()
        authorize.assert_not_called()
        recover.assert_not_called()
        machine.assert_not_called()
        routes._load_into_runtime.assert_not_called()

    def test_export_project_refuses_scope_before_scene_decode_or_export(self):
        import types
        from unittest import mock

        fake_api = types.SimpleNamespace(
            _terms_refusal=lambda: None,
            _project_consent_scopes=_test_project_scopes,
            _authorize_project_consent=lambda *_args: (False, "no consent record"))
        self.project.write_text(json.dumps(self.document()), encoding="utf-8")
        with mock.patch.dict(sys.modules, {"api": fake_api}), \
                mock.patch.object(project_render, "_ensure_checkpoint",
                                  return_value={"id": "session-1"}), \
                mock.patch.object(project_checkpoint, "finalize_inputs", return_value=[]), \
                mock.patch.object(project_checkpoint, "load", return_value={"id": "session-1"}), \
                mock.patch.object(nle_interchange, "detect_scene_cuts") as detect, \
                mock.patch.object(nle_interchange, "export_fcpxml") as export:
            with self.assertRaisesRegex(PermissionError, "no consent record"):
                project_render.export_project(
                    str(self.project), fcpxml=str(self.root / "out.fcpxml"),
                    detect_cuts=True, cfg=object())
        detect.assert_not_called()
        export.assert_not_called()

    def test_export_project_rejects_reused_id_with_changed_target_before_scene_decode(self):
        import types
        from unittest import mock
        import api as real_api

        original = self.document()
        self.project.write_text(json.dumps(original), encoding="utf-8")
        record = project_render._checkpoint_from_project(original, str(self.project), object())
        changed = self.document()
        changed["media"]["target"] = project_io.media_reference(
            str(self.source), str(self.project), kind="target", asset_id="tgt-1")
        changed["media"]["target"]["target_media_id"] = "tgt-1"
        self.project.write_text(json.dumps(changed), encoding="utf-8")
        fake_api = types.SimpleNamespace(
            _terms_refusal=lambda: None,
            _authorize_project_consent=mock.Mock(return_value=(True, "ok")),
            _project_consent_scopes=real_api._project_consent_scopes)
        with mock.patch.dict(sys.modules, {"api": fake_api}), \
                mock.patch.object(project_render, "_ensure_checkpoint", return_value=record), \
                mock.patch.object(project_checkpoint, "finalize_inputs", return_value=[]), \
                mock.patch.object(project_checkpoint, "load", return_value=record), \
                mock.patch.object(nle_interchange, "detect_scene_cuts") as detect, \
                mock.patch.object(nle_interchange, "export_fcpxml") as export:
            with self.assertRaisesRegex(PermissionError, "do not match"):
                project_render.export_project(
                    str(self.project), fcpxml=str(self.root / "out.fcpxml"),
                    detect_cuts=True, cfg=object())
        fake_api._authorize_project_consent.assert_not_called()
        detect.assert_not_called()
        export.assert_not_called()

    def test_render_project_refuses_terms_before_project_recovery_or_runtime_work(self):
        import contextlib
        import io
        import types
        from unittest import mock
        import roop.globals as globals_

        refusal = object()
        gate = mock.Mock(return_value=refusal)
        fake_api = types.SimpleNamespace(_terms_refusal=gate)
        saved = (getattr(globals_, "output_path", None),
                 getattr(globals_, "_project_output_file", None))
        cfg = object()
        try:
            with mock.patch.dict(sys.modules, {"api": fake_api}):
                with mock.patch.object(project_io, "load_project") as load_project, \
                        mock.patch.object(project_render, "_ensure_checkpoint") as checkpoint, \
                        mock.patch("roop.startup_state_machine.get_startup_state_machine") as machine, \
                        contextlib.redirect_stderr(io.StringIO()):
                    code = project_render.render_project(str(self.project), cfg=cfg)

            self.assertEqual(code, 2)
            gate.assert_called_once_with()
            load_project.assert_not_called()
            checkpoint.assert_not_called()
            machine.assert_not_called()
            self.assertEqual(getattr(globals_, "output_path", None), saved[0])
            self.assertEqual(getattr(globals_, "_project_output_file", None), saved[1])
        finally:
            globals_.output_path, globals_._project_output_file = saved


class NleInterchangeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="roop_nle_")
        self.root = Path(self.tmp.name)
        self.project = self.root / "session.roop"
        self.project.write_text("{}", encoding="utf-8")
        self.alpha = self.root / "face_rgba.mov"
        self.alpha.write_bytes(b"alpha")
        self.document = {
            "format": project_io.PROJECT_FORMAT,
            "project_version": 1,
            "name": "NLE Test",
            "media": {"target": project_io.media_reference(str(self.root / "target.mp4"), str(self.project), kind="target")},
            "timeline": {
                "frame_start": 0, "frame_end": 90, "fps": 30,
                "scene_cuts": [30, 60],
                "face_segments": [{"face_id": "A", "in": 10, "out": 40, "track": 1, "alpha_asset": str(self.alpha)}],
            },
        }
        (self.root / "target.mp4").write_bytes(b"target")

    def tearDown(self):
        self.tmp.cleanup()

    def test_fcpxml_contains_markers_and_face_lane(self):
        out = self.root / "timeline.fcpxml"
        nle_interchange.export_fcpxml(self.document, str(self.project), str(out))
        text = out.read_text(encoding="utf-8")
        self.assertIn("Scene Cut", text)
        self.assertIn("Face A", text)
        self.assertIn("alpha=straight", text)
        self.assertIn('lane="1"', text)

    def test_resolve_edl_emits_master_and_face_track(self):
        out = self.root / "timeline.edl"
        generated = nle_interchange.export_resolve_edl(self.document, str(self.project), str(out))
        self.assertEqual(len(generated), 2)
        self.assertIn("SCENE CUT", out.read_text(encoding="utf-8"))
        face_edl = Path(generated[1]).read_text(encoding="utf-8")
        self.assertIn("ALPHA: STRAIGHT", face_edl)
        self.assertIn("PRORES 4444", face_edl)


if __name__ == "__main__":
    unittest.main()
