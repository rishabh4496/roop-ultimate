"""P6A: one plan for the UI and headless runs, and no old result, file or edit used under a new one."""
import copy
import json
import os
import sys
import types
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

APP = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if APP not in sys.path:
    sys.path.insert(0, APP)

import project_checkpoint as checkpoints  # noqa: E402
from roop import nle_interchange, project_io, project_render, runtime_calib  # noqa: E402

CFG = types.SimpleNamespace(provider="cuda", trt_precision="fp16", hardware={}, swap_model="inswapper",
                            selected_enhancer="None", mask_engine="None")


@pytest.fixture
def studio(tmp_path, monkeypatch):
    """A record as a UI render writes it, with every file it names in tmp_path."""
    monkeypatch.setattr(checkpoints, "PROJECTS_DIR", str(tmp_path / "projects"))
    source, target, audio = tmp_path / "face.png", tmp_path / "clip.mp4", tmp_path / "voice.wav"
    source.write_bytes(b"source"), target.write_bytes(b"target"), audio.write_bytes(b"audio")
    face = checkpoints.file_identity(str(source))
    face["source_id"] = "src-1"
    clip = checkpoints.file_identity(str(target))
    clip["target_media_id"] = "tgt-1"
    record = checkpoints.new_project(
        job_id=None, name="clip", sources=[face], target=clip, frame_start=10, frame_end=90, cfg=CFG,
        payload={"swap_model": "inswapper", "blend_ratio": 0.8, "request_id": "r1",
                 "override_audio_path": str(audio)},
        output={"directory": str(tmp_path / "out"), "format": "mp4", "codec": "libx264", "quality": 14},
        target_faces=[{"data": {"bbox": [1.0, 2.0, 3.0, 4.0]}, "group": 0, "thumbnail": "data:x"}],
        target_context={"target_person_source_mapping": {"p1": "src-1"}, "face_mapping": [0],
                        "target_person_ids": ["p1"], "target_selected_source_id": "src-1",
                        "selected_target_person_id": "p1"})
    path = str(tmp_path / "projects" / f"{record['id']}.roop")
    return types.SimpleNamespace(record=checkpoints.load(record["id"]), path=path, root=tmp_path,
                                 source=source, target=target, audio=audio)


def _headless(studio, document=None):
    document = document or project_io.from_checkpoint(studio.record, studio.path)
    return project_render._checkpoint_from_project(json.loads(json.dumps(document)), studio.path, CFG)


# -- the plan --------------------------------------------------------------------------------------------

def test_headless_and_ui_resolve_the_same_plan(studio):
    ui, headless = checkpoints.render_plan(studio.record), checkpoints.render_plan(_headless(studio))
    assert checkpoints.plan_changes(ui, headless) == []
    assert ui.plan_hash == headless.plan_hash


def test_headless_restores_the_whole_selection(studio):
    ours, theirs = (r["inputs"]["target_context"] for r in (studio.record, _headless(studio)))
    assert {k: theirs.get(k) for k in ours if k != "clusters"} == {k: v for k, v in ours.items() if k != "clusters"}


@pytest.mark.parametrize("change, part", [
    (lambda r: r["settings"]["payload"].update(blend_ratio=0.5), "settings"),
    (lambda r: r["settings"]["payload"].update(swap_model="hyperswap_1a_256"), "settings"),
    (lambda r: r["inputs"]["sources"][0].update(sha256="b" * 64), "sources"),
    (lambda r: r["inputs"]["target"].update(sha256="b" * 64), "target"),
    (lambda r: r["inputs"].update(frame_end=80), "timeline"),
    (lambda r: r["inputs"]["target_context"].update(target_person_source_mapping={"p1": "src-2"}), "target_mapping"),
    (lambda r: r["runtime"].update(provider="tensorrt"), "provider"),
    (lambda r: r["output"].update(codec="libx265"), "output"),
])
def test_everything_that_changes_the_picture_changes_the_plan(studio, change, part):
    before = checkpoints.render_plan(studio.record)
    edited = copy.deepcopy(studio.record)
    change(edited)
    after = checkpoints.render_plan(edited)
    assert after.plan_hash != before.plan_hash
    assert part in checkpoints.plan_changes(before, after)


def test_changed_audio_bytes_change_the_plan(studio):
    before = checkpoints.render_plan(studio.record)
    studio.audio.write_bytes(b"another voice")
    assert checkpoints.render_plan(studio.record).plan_hash != before.plan_hash


def test_changed_lut_bytes_change_the_plan(studio):
    lut = studio.root / "look.cube"
    lut.write_bytes(b"warm")
    studio.record["settings"]["payload"]["lut_path"] = str(lut)
    before = checkpoints.render_plan(studio.record)
    lut.write_bytes(b"cold")
    assert checkpoints.plan_changes(before, checkpoints.render_plan(studio.record)) == ["settings"]


def test_bookkeeping_does_not_change_the_plan(studio):
    before = checkpoints.render_plan(studio.record).plan_hash
    edited = copy.deepcopy(studio.record)
    edited["settings"]["payload"].update(request_id="r2", selection_version=9, max_threads=3, selected_theme="x")
    edited["output"]["directory"] = "elsewhere"
    edited["inputs"]["target_faces"][0]["thumbnail"] = "data:y"
    edited["timeline"] = {"markers": [3], "scene_cuts": [5]}
    assert checkpoints.render_plan(edited).plan_hash == before


def test_a_plan_needs_finished_digests(studio):
    studio.record["inputs"]["target"].update(sha256="", sha256_pending=True)
    with pytest.raises(ValueError):
        checkpoints.render_plan(studio.record)


def test_a_plan_is_a_copy(studio):
    plan = checkpoints.render_plan(studio.record)
    studio.record["settings"]["payload"]["blend_ratio"] = 0.1
    assert plan.settings["blend_ratio"] == 0.8


# -- finished parts belong to one plan -------------------------------------------------------------------

def _writer(studio, signature):
    from roop.segment_writer import SegmentedVideoWriter
    return SegmentedVideoWriter(str(studio.root / "clip__temp.mp4"), (64, 64), 25, codec="libx264", crf=20,
                                source_video=str(studio.target), frame_start=0, frame_end=200, signature=signature)


def test_parts_of_an_interrupted_render_are_not_joined_to_another_faces(studio, monkeypatch):
    """Two jobs, one clip, two faces: the second must not keep the first one's frames."""
    import roop.globals
    from roop import procmgr_batch
    monkeypatch.setenv("ROOP_RESUME_CHUNK", "50")
    other = copy.deepcopy(studio.record)
    other["inputs"]["sources"][0]["sha256"] = "b" * 64
    monkeypatch.setattr(roop.globals, "_run_signature",
                        runtime_calib.signature_from_payload(studio.record["settings"]["payload"]), raising=False)

    def signature_of(record):
        monkeypatch.setattr(roop.globals, "_render_plan_hash", checkpoints.render_plan(record).plan_hash, raising=False)
        return procmgr_batch._resume_signature()

    writer = _writer(studio, signature_of(studio.record))
    for _ in range(60):
        writer.write_frame(np.full((64, 64, 3), 200, np.uint8))
    writer.abort()
    assert _writer(studio, signature_of(studio.record)).resume_frames == 50     # the same render goes on
    assert _writer(studio, signature_of(other)).resume_frames == 0


def test_the_time_estimate_signature_cannot_tell_two_faces_apart():
    one, two = ({"swap_model": "inswapper", "source_mapping_ids": [name]} for name in ("a", "b"))
    assert runtime_calib.signature_from_payload(one) == runtime_calib.signature_from_payload(two)


def test_the_renderer_matches_finished_parts_on_the_plan(studio, monkeypatch):
    import roop.globals
    from roop import procmgr_batch
    monkeypatch.setattr(roop.globals, "_run_signature", "same estimate", raising=False)
    monkeypatch.setattr(roop.globals, "_render_plan_hash", "plan-a", raising=False)
    first = procmgr_batch._resume_signature()
    monkeypatch.setattr(roop.globals, "_render_plan_hash", "plan-b", raising=False)
    assert procmgr_batch._resume_signature() != first
    monkeypatch.setattr(roop.globals, "_render_plan_hash", "", raising=False)
    assert procmgr_batch._resume_signature() == "same estimate"       # a run with no project, as before


def test_a_project_changed_after_its_finished_parts_is_refused(studio):
    first, reasons = checkpoints.bind_plan(studio.record["id"])
    assert first and not reasons
    record = checkpoints.load(studio.record["id"])
    record["checkpoint"]["segments"] = [{"file": "a.mp4", "frames": 5}]
    checkpoints.save(record)
    assert checkpoints.bind_plan(record["id"]) == (first, [])
    record["settings"]["payload"]["blend_ratio"] = 0.2
    checkpoints.save(record)
    digest, reasons = checkpoints.bind_plan(record["id"])
    assert not digest and "settings" in reasons[0]


def test_a_render_begun_before_plans_existed_still_resumes(studio):
    record = checkpoints.load(studio.record["id"])
    record["checkpoint"]["segments"] = [{"file": "a.mp4", "frames": 5}]
    checkpoints.save(record)
    assert checkpoints.bind_plan(record["id"]) == ("", [])


# -- headless uses the file it was given -----------------------------------------------------------------

def _render(studio, document, monkeypatch, operation="render"):
    """`--project FILE --render` up to the worker; returns (exit code, the record that was loaded)."""
    import api
    loaded = []
    fake = types.SimpleNamespace(
        _progress={"processing": False, "error": ""}, _terms_refusal=lambda: None,
        _project_consent_scopes=api._project_consent_scopes,
        _authorize_project_consent=lambda *_a: (True, "ok"),
        _start_existing_project=lambda *_a, **_k: {"status": "started"})
    monkeypatch.setitem(sys.modules, "api", fake)
    monkeypatch.setitem(sys.modules, "routes_projects", types.SimpleNamespace(_load_into_runtime=loaded.append))
    import roop.globals
    monkeypatch.setattr(roop.globals, "output_path", None, raising=False)
    monkeypatch.setattr(roop.globals, "_project_output_file", None, raising=False)
    Path(studio.path).write_text(json.dumps(document), encoding="utf-8")
    with mock.patch("roop.startup_state_machine.get_startup_state_machine",
                    return_value=types.SimpleNamespace(execute_phase=lambda *_a: None)):
        code = project_render.render_project(studio.path, cfg=CFG, operation=operation)
    return code, (loaded[0] if loaded else None)


def _with_finished_part(studio):
    checkpoints.bind_plan(studio.record["id"])
    record = checkpoints.load(studio.record["id"])
    record["checkpoint"].update(segments=[{"file": "old.mp4", "frames": 5}], next_frame=15)
    record["consent_records"] = [{"record_id": "kept"}]
    checkpoints.save(record)
    studio.record = record


def test_editing_the_file_changes_what_headless_renders(studio, monkeypatch):
    _with_finished_part(studio)
    document = project_io.from_checkpoint(studio.record, studio.path)
    document["settings"]["blend_ratio"] = 0.3
    code, record = _render(studio, document, monkeypatch)
    assert code == 0
    assert record["settings"]["payload"]["blend_ratio"] == 0.3
    assert record["checkpoint"]["segments"] == []
    assert record["consent_records"] == [{"record_id": "kept"}]


def test_a_choice_removed_from_the_file_does_not_come_back(studio, monkeypatch):
    _with_finished_part(studio)
    document = project_io.from_checkpoint(studio.record, studio.path)
    del document["face_bank"]["selection"]["target_selected_source_id"]
    code, record = _render(studio, document, monkeypatch)
    assert code == 0 and "target_selected_source_id" not in record["inputs"]["target_context"]


def test_an_unchanged_file_keeps_its_finished_parts(studio, monkeypatch):
    _with_finished_part(studio)
    document = project_io.from_checkpoint(studio.record, studio.path)
    with mock.patch("roop.journal.verify_and_recover_segments", side_effect=lambda _d, s, **_k: (s, 5, [])):
        code, record = _render(studio, document, monkeypatch)
        assert code == 0 and record["checkpoint"]["segments"]
        del document["face_bank"]["selection"]                       # a file written before it was saved there
        code, record = _render(studio, document, monkeypatch)
        assert code == 0 and record["checkpoint"]["segments"]


def test_a_resume_of_an_edited_file_is_refused(studio, monkeypatch, capsys):
    _with_finished_part(studio)
    document = project_io.from_checkpoint(studio.record, studio.path)
    document["timeline"]["frame_end"] = 50
    assert _render(studio, document, monkeypatch, operation="resume")[0] == 2
    assert "timeline" in capsys.readouterr().err


def test_a_file_from_another_machine_does_not_bring_its_progress(studio):
    _with_finished_part(studio)
    document = project_io.from_checkpoint(studio.record, studio.path)
    assert _headless(studio, document)["checkpoint"]["segments"]              # same plan: progress is kept
    document["settings"]["blend_ratio"] = 0.3
    assert _headless(studio, document)["checkpoint"]["segments"] == []


# -- the file on disk ------------------------------------------------------------------------------------

def _document(studio, **extra):
    return {**project_io.from_checkpoint(studio.record, studio.path), **extra}


def test_a_hand_edit_is_not_undone_by_the_journal(studio):
    project_io.save_project(studio.path, _document(studio))
    edited = json.loads(Path(studio.path).read_text(encoding="utf-8"))
    edited["name"] = "edited"
    Path(studio.path).write_text(json.dumps(edited), encoding="utf-8")
    assert project_io.load_project(studio.path)["name"] == "edited"


def test_autosave_does_not_overwrite_a_newer_save(studio):
    project_io.save_project(studio.path, _document(studio))
    autosave = project_io.AutosaveController(studio.path, lambda: _document(studio, name="autosave"))
    autosave.save_now()
    autosave.save_now()                                   # its own saves are not "newer" to itself
    project_io.save_project(studio.path, _document(studio, name="mine"))
    with pytest.raises(project_io.StaleProjectError):
        autosave.save_now()
    assert project_io.load_project(studio.path)["name"] == "mine"


def test_autosave_does_not_overwrite_a_hand_edit(studio):
    """An editor does not count the revision up."""
    project_io.save_project(studio.path, _document(studio))
    autosave = project_io.AutosaveController(studio.path, lambda: _document(studio, name="autosave"))
    autosave.save_now()
    edited = json.loads(Path(studio.path).read_text(encoding="utf-8"))
    Path(studio.path).write_text(json.dumps({**edited, "name": "by hand"}), encoding="utf-8")
    with pytest.raises(project_io.StaleProjectError):
        autosave.save_now()
    assert project_io.load_project(studio.path)["name"] == "by hand"


def test_a_save_after_a_torn_journal_line_is_still_recoverable(studio):
    project_io.save_project(studio.path, _document(studio, name="first"))
    with open(project_io.journal_path(studio.path), "a", encoding="utf-8") as fh:
        fh.write('{"op":"snapshot","proj')
    project_io.save_project(studio.path, _document(studio, name="after"))
    Path(studio.path).write_text("{", encoding="utf-8")
    assert project_io.load_project(studio.path)["name"] == "after"


def test_a_save_from_an_old_revision_is_refused(studio):
    first = project_io.save_project(studio.path, _document(studio))
    project_io.save_project(studio.path, first, base_revision=first["revision"])
    with pytest.raises(project_io.StaleProjectError):
        project_io.save_project(studio.path, first, base_revision=first["revision"])


def test_the_journal_stays_bounded(studio):
    for index in range(3 * project_io.JOURNAL_SNAPSHOTS):
        project_io.save_project(studio.path, _document(studio, name=str(index)))
    lines = Path(project_io.journal_path(studio.path)).read_text(encoding="utf-8").splitlines()
    assert len(lines) <= 2 * project_io.JOURNAL_SNAPSHOTS
    assert json.loads(lines[-1])["project"]["name"] == str(3 * project_io.JOURNAL_SNAPSHOTS - 1)


def test_a_damaged_file_comes_back_from_the_last_good_snapshot(studio):
    project_io.save_project(studio.path, _document(studio, name="good"))
    project_io.save_project(studio.path, _document(studio, name="tampered"))
    journal = Path(project_io.journal_path(studio.path))
    text = journal.read_text(encoding="utf-8")
    journal.write_text(text.replace('"name":"tampered"', '"name":"tampereD"') + '{"op":"snap', encoding="utf-8")
    Path(studio.path).write_text('{"format": "roop-se', encoding="utf-8")
    assert project_io.load_project(studio.path)["name"] == "good"
    assert json.loads(Path(studio.path).read_text(encoding="utf-8"))["name"] == "good"


def test_unknown_keys_survive_and_unknown_requirements_are_refused(studio):
    project_io.save_project(studio.path, _document(studio, from_the_future={"x": 1}))
    assert project_io.load_project(studio.path)["from_the_future"] == {"x": 1}
    project_io.save_project(studio.path, _document(studio, requires=["holograms"]))
    with pytest.raises(ValueError, match="holograms"):
        project_io.load_project(studio.path)


def test_saving_does_not_read_the_clip_again(studio, monkeypatch):
    read = []
    monkeypatch.setattr(project_io, "sha256_file", lambda path: read.append(path) or "c" * 64)
    document = project_io.from_checkpoint(studio.record, studio.path)
    assert str(studio.target) not in read and str(studio.source) not in read
    assert document["media"]["target"]["sha256"] == studio.record["inputs"]["target"]["sha256"]
    studio.record["inputs"]["target"].update(sha256="", sha256_pending=True)
    assert "sha256" not in project_io.from_checkpoint(studio.record, studio.path)["media"]["target"]


# -- media that moved ------------------------------------------------------------------------------------

def test_a_stale_relative_path_does_not_pick_up_another_clip(tmp_path):
    (tmp_path / "a").mkdir(), (tmp_path / "b" / "deep").mkdir(parents=True)
    mine, other = tmp_path / "a" / "clip.mp4", tmp_path / "b" / "clip.mp4"
    mine.write_bytes(b"mine"), other.write_bytes(b"other")
    old = {"absolute_path": str(mine), "relative_path": os.path.join("..", "clip.mp4"), "name": "clip.mp4"}
    assert project_io.resolve_media(old, str(tmp_path / "b" / "deep" / "p.roop")) == str(mine)
    mine.unlink()
    with pytest.raises(project_io.MediaMismatchError):
        project_io.resolve_media(old, str(tmp_path / "b" / "deep" / "p.roop"))


def test_relink_accepts_only_the_same_bytes(studio):
    project_io.save_project(studio.path, _document(studio))
    moved, wrong = studio.root / "moved.mp4", studio.root / "wrong.mp4"
    studio.target.rename(moved)
    wrong.write_bytes(b"something else")
    with pytest.raises(project_io.MediaMismatchError):
        project_io.relink_media(studio.path, [str(wrong)])
    assert project_io.relink_media(studio.path, [str(moved)]) == ["clip.mp4"]
    assert project_io.resolve_media(project_io.load_project(studio.path)["media"]["target"], studio.path) == str(moved)


def test_a_relinked_clip_reaches_the_render(studio, monkeypatch):
    _with_finished_part(studio)
    project_io.save_project(studio.path, _document(studio))
    moved = studio.root / "moved.mp4"
    studio.target.rename(moved)
    project_io.relink_media(studio.path, [str(moved)])
    code, record = _render(studio, json.loads(Path(studio.path).read_text(encoding="utf-8")), monkeypatch)
    assert code == 0 and record["inputs"]["target"]["path"] == str(moved)


def test_the_audio_track_travels_with_the_project(studio):
    document = _document(studio)
    moved = studio.root / "elsewhere"
    moved.mkdir()
    for name in ("face.png", "clip.mp4", "voice.wav"):
        (studio.root / name).rename(moved / name)
    (moved / "projects").mkdir()
    payload = project_io.to_checkpoint_payload(document, str(moved / "projects" / "p.roop"))
    assert payload["settings"]["override_audio_path"] == str(moved / "voice.wav")


# -- the command line ------------------------------------------------------------------------------------

def test_a_broken_project_is_an_answer_not_a_traceback(studio, capsys):
    Path(studio.path).write_text("{", encoding="utf-8")
    args = types.SimpleNamespace(project=studio.path, relink=None, export_fcpxml=None, export_edl=None,
                                 scene_detect=False, render=True, output=None)
    with mock.patch.dict(sys.modules, {"api": types.SimpleNamespace(_terms_refusal=lambda: None)}):
        assert project_render.run_project_cli(args, CFG) == 2
    assert "project refused" in capsys.readouterr().err


# -- timeline export -------------------------------------------------------------------------------------

@pytest.mark.parametrize("fps, frame", [(23.976, "1001/24000s"), (29.97, "1001/30000s"), (59.94, "1001/60000s"),
                                        (25, "1/25s"), (30, "1/30s"), (12.5, "2/25s")])
def test_frame_time_uses_the_exact_rate(fps, frame):
    assert nle_interchange._frame_time(1, fps) == frame


def test_export_takes_the_rate_and_size_from_the_clip(studio):
    document = _document(studio)
    probe = {"video": {"fps": 25.0, "width": 1280, "height": 720, "frames": 400}, "audio": None}
    with mock.patch("roop.finalize_output.probe_container", return_value=probe):
        described = nle_interchange.with_media_facts(document, str(studio.target))
    out = studio.root / "x.fcpxml"
    nle_interchange.export_fcpxml(described, studio.path, str(out))
    text = out.read_text(encoding="utf-8")
    assert 'frameDuration="1/25s"' in text and 'width="1280" height="720"' in text
    assert 'duration="400/25s"' in text and 'hasAudio="0"' in text
    with mock.patch("roop.finalize_output.probe_container", return_value=None), pytest.raises(ValueError):
        nle_interchange.with_media_facts(document, str(studio.target))


def test_export_names_what_a_timeline_cannot_carry(studio):
    document = _document(studio)
    assert nle_interchange.not_carried(document) == []
    document["automation"].update(curves={"blend_ratio": [[1, 0.5]]}, scene_overrides=[{"start": 1}])
    assert nle_interchange.not_carried(document) == ["curves", "scene_overrides"]


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
