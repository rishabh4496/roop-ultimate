"""React UI v2 payloads at the real FastAPI boundary, with disposable local media."""

import base64
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from insightface.app.common import Face

import api
import project_checkpoint
import routes_queue
import source_gallery
from roop import core, segment_output
from roop.FaceSet import FaceSet
from roop.ProcessEntry import ProcessEntry
from roop import project_io
from roop.faceset_v2 import write_faceset_v2
from roop.ffmpeg_path import ffmpeg_binary
from settings import Settings
from app.tests.test_faceset_v2 import _face, _image
from app.tests import test_queue_segments as queue_fixtures
from app.tests.test_segment_output import _frames, _has_audio, _make_clip


UI = Path(__file__).resolve().parents[1] / "react-ui-v2"


@pytest.fixture(scope="module")
def ui_payloads():
    if not shutil.which("node") or not (UI / "node_modules/vite/bin/vite.js").is_file():
        pytest.skip("React UI v2 contract payloads require Node and npm ci in react-ui-v2")
    export = subprocess.run(
        ["node", ".render-check/run-module.mjs", "export-api-contract.mjs"],
        cwd=UI, encoding="utf-8", capture_output=True, timeout=45,
    )
    assert export.returncode == 0, export.stderr
    return json.loads(export.stdout)


@pytest.fixture
def client(tmp_path, monkeypatch):
    g = api.roop_globals
    with patch.dict(vars(g)), patch.dict(vars(api.state)), patch.dict(os.environ):
        g.CFG = Settings(str(tmp_path / "settings.yaml"))
        g.INPUT_FACESETS = []
        g.TARGET_FACES = []
        g.TARGET_FACE_GROUP = []
        g.TARGET_FACE_PERSON_IDS = []
        g.TARGET_REFERENCE_FACE_IDS = []
        g.TARGET_FACE_NAMES = {}
        monkeypatch.setattr(api.ui_globals, "ui_input_thumbs", [])
        monkeypatch.setattr(api.ui_globals, "ui_target_thumbs", [])
        monkeypatch.setattr(api, "_target_contexts", api.TargetMediaContextStore())
        monkeypatch.setattr(api, "list_files_process", [])
        monkeypatch.setattr(api, "_progress", {"processing": False})
        monkeypatch.setattr(api, "HISTORY_FILE", str(tmp_path / "history.json"))
        monkeypatch.setattr(project_checkpoint, "PROJECTS_DIR", str(tmp_path / "projects"))
        monkeypatch.setenv("TEMP", str(tmp_path))
        with TestClient(api.app) as http:
            yield http


def body(response):
    assert response.status_code == 200, response.text
    return response.json()


def test_defaults_and_every_builtin_preset_persist(client, ui_payloads):
    schema = json.loads((UI.parent / "app/settings.schema.json").read_text(encoding="utf-8"))
    # Settings Reset All writes the server's defaults for every configurable UI key.
    machine = body(client.get("/api/settings/defaults"))
    settings_defaults = {key: machine[key] for key in schema["ui_order"]}
    # Studio's shared fallback also has two per-clip audio paths, exercised by
    # the History/Project test rather than by the machine settings endpoint.
    studio = dict(ui_payloads["studioDefaults"])
    assert studio.pop("override_audio_path") is None
    assert studio.pop("lipsync_audio_path") is None
    patches = [("Settings defaults", settings_defaults), ("Studio defaults", studio), *ui_payloads["presets"]]
    assert len(settings_defaults) > 80 and len(studio) > 100
    assert len(ui_payloads["presets"]) >= 11
    for name, settings in patches:
        assert body(client.post("/api/settings", json=settings)) == {"status": "success"}, name
        echo = body(client.get("/api/settings"))
        assert {key: echo[key] for key in settings} == settings, name
        reloaded = Settings(api.roop_globals.CFG.config_file)
        assert {key: getattr(reloaded, key) for key in settings} == settings, name


@pytest.mark.parametrize("position", ["beginning", "after_first_restorer", "after_second_restorer"])
def test_history_and_project_reload_markers_facesets_and_restorers(
    position, client, ui_payloads, tmp_path, monkeypatch,
):
    clip = tmp_path / "clip.mp4"
    _make_clip(str(clip), 30)
    g = api.roop_globals
    g.output_path = str(tmp_path / "output")
    archive_faces = [_face(70, pose=(0, yaw, 0)) for yaw in (-50, 0, 50)]
    for name in ("bank-a", "bank-b"):
        path = tmp_path / f"{name}.fsz"
        faceset = FaceSet()
        faceset.faces = archive_faces
        write_faceset_v2(path, faceset, [_image(i) for i in range(3)], min_quality=0.0)
        faceset._source_path = str(path)
        faceset._source_id = name
        g.INPUT_FACESETS.append(faceset)
        api.ui_globals.ui_input_thumbs.append(_image(0))

    # Keep archive extraction, pose-bank attachment and stable IDs real.
    # Supply a detector result for each synthetic image without loading a model.
    detected = Face(**archive_faces[0])
    monkeypatch.setattr(source_gallery, "extract_face_images",
                        lambda _path, _opts: [(detected, _image(0))])
    expression = {
        "expression_restorer": True, "expression_pipeline_position": position,
        "expression_eyes_factor": 0.65, "expression_brows_factor": 0.2,
        "expression_lips_factor": 0.55, "expression_neutral_factor": 0.35,
        "expression_relative_eyes": True, "expression_relative_brows": True,
        "expression_relative_lips": True, "expression_retarget_eyes": True,
        "expression_normalize_eyes": True, "expression_eyes_threshold": 0.22,
        "expression_max_open_ratio": 1.4, "expression_smooth_keypoints": True,
        "restorer_2": "GFPGAN", "enhancer": "GPEN 256",
    }
    payload = {**ui_payloads["checkpoint"], **expression, "lipsync_audio_path": "dialogue.wav",
               "max_face_distance": 0.6, "face_distance": 0.6, "track_hold_distance": 0.7}
    pairs = {"tp_person_a": "bank-b", "tp_person_b": "bank-a"}
    assert payload["target_person_source_mapping"] == pairs
    api._record_run_history(payload, ["out.mp4"], target=str(clip))
    entry, = body(client.get("/api/history"))["entries"]
    assert entry["target"] == clip.name
    for key in (*(k for k in expression if k != "enhancer"), "clip_timeline",
                "target_person_source_mapping", "override_audio_path", "lipsync_audio_path"):
        assert entry["settings"][key] == payload[key]
    # The render reads the request names; History stores them as settings, so
    # no client can merge a stale alias back into its next payload.
    assert entry["settings"]["selected_enhancer"] == payload["enhancer"]
    assert entry["settings"]["max_face_distance"] == payload["face_distance"]
    assert not set(api._HISTORY_ALIASES) & set(entry["settings"])

    target_entry = ProcessEntry(str(clip), start=0, end=30, fps=10, media_id=payload["target_media_id"])
    api.list_files_process.append(target_entry)
    from roop.recognition_registry import get_model_spec
    space_id = get_model_spec("default").embedding_space_id  # a saved target vector must name its ArcFace contract
    g.TARGET_FACES[:] = [Face(**face, embedding_space_id=space_id) for face in archive_faces[:2]]
    g.TARGET_FACE_GROUP[:] = [0, 1]
    g.TARGET_FACE_PERSON_IDS[:] = list(pairs)
    api.state.active_target_person_source_mapping = {"tp_person_a": "bank-a"}
    monkeypatch.setattr(api, "_project_autosave", None)
    try:
        record = api._create_processing_project({**payload, "target_index": 0})
    finally:
        if api._project_autosave is not None:
            api._project_autosave.stop(save=False)
    portable = project_io.load_project(record["project_file"])
    assert portable["timeline"]["markers"] == [11, 21]
    project_checkpoint.update_state(record["id"], "COMPLETED")
    path = f"/api/projects/{record['id']}"
    saved = body(client.get(path))["record"]
    assert saved["runtime"]["models"]["enhancer"] == "GPEN 256"
    assert saved["runtime"]["models"]["restorer_2"] == "GFPGAN"
    assert saved["settings"]["payload"]["target_person_source_mapping"] == pairs
    api.roop_globals.CFG.max_face_distance = 0.9
    loaded = body(client.post(f"{path}/load"))
    assert loaded["clip_fx"]["markers"] == [11, 21]
    assert loaded["clip_fx"]["curves"] == payload["clip_timeline"]["curves"]
    assert loaded["clip_fx"]["audio"]["override_audio_path"] == "dub.wav"
    assert loaded["clip_fx"]["audio"]["lipsync_audio_path"] == "dialogue.wav"
    assert loaded["clip_fx"]["audio"]["audio_offset_ms"] == 0
    assert loaded["state"]["target_person_source_mapping"] == pairs
    assert [fs._source_id for fs in api.roop_globals.INPUT_FACESETS] == ["bank-a", "bank-b"]
    assert all(len(fs.face_poses) == 3 for fs in api.roop_globals.INPUT_FACESETS)
    restored = body(client.get("/api/settings"))
    assert restored["selected_enhancer"] == expression.pop("enhancer")
    assert {key: restored[key] for key in expression} == expression
    assert (restored["max_face_distance"], restored["track_hold_distance"]) == (0.6, 0.7)


def test_batch_http_keeps_all_ui_segments_and_joins_audio(client, ui_payloads):
    runner = queue_fixtures.SplitThroughTheRunner()
    with patch.dict(vars(routes_queue), {"_queue": dict(routes_queue._queue),
                                         "_cancel_requested": set()}):
        runner.setUp()
        try:
            runner.entries[0].media_id = "media-contract"
            jobs = [{**job, "payload": {**job["payload"], "consent_attested": True}}
                    for job in ui_payloads["jobs"]]
            assert [(job["frame_start"], job["frame_end"]) for job in jobs] == [(1, 10), (11, 20), (21, 30)]
            assert all(job["payload"]["consent_attested"] is True for job in jobs)
            body(client.post("/api/queue/add_batch", json={"jobs": jobs}))
            body(client.post("/api/queue/start", json={"consent_attested": True}))
            routes_queue._runner.join(60)
            assert not routes_queue._runner.is_alive(), "queue did not drain"
            group, = body(client.get("/api/queue/segments"))["groups"]
            assert group["completed"] == group["present"] == group["count"] == 3
            result = group["joined"]["result"]
            assert result["verify"]["ok"]
            assert result["source_audio"] and result["audio"] == "copy"
            directory = Path(segment_output.segments_dir(runner.out, group["group"]))
            assert sorted(p.name for p in directory.glob("*.mp4")) == [
                "seg_0001_1_10.mp4", "seg_0002_11_20.mp4", "seg_0003_21_30.mp4",
            ]
            assert [_frames(p) for p in sorted(directory.glob("*.mp4"))] == [10, 10, 10]
            assert all(_has_audio(p) for p in directory.glob("*.mp4"))
            joined = Path(runner.out) / "clip_joined.mp4"
            assert _frames(joined) == 30
            audio_hashes = [
                subprocess.check_output([ffmpeg_binary(), "-v", "error", "-i", path,
                                         "-map", "0:a:0", "-c:a", "copy", "-f", "hash", "-"],
                                        timeout=20)
                for path in (runner.src, joined)
            ]
            assert audio_hashes[0] == audio_hashes[1]
        finally:
            runner.tearDown()
            shutil.rmtree(runner.out, ignore_errors=True)
            shutil.rmtree(runner._tmp, ignore_errors=True)


@pytest.mark.parametrize("hybrid", [True, False])
def test_preview_serves_mask_overlay_and_tracker_pose(client, tmp_path, monkeypatch, hybrid):
    image = np.full((96, 96, 3), 120, dtype=np.uint8)
    target = tmp_path / "image.png"
    assert cv2.imwrite(str(target), image)
    api.list_files_process.append(SimpleNamespace(filename=str(target)))
    g = api.roop_globals
    face = Face(bbox=np.array([15, 18, 82, 91]),
                kps=np.array([[29, 42], [65, 42], [48, 56], [34, 71], [63, 71]], dtype=float),
                embedding=np.array([1, 0], dtype=float), _track_id=7)
    source = tmp_path / "source.png"
    assert cv2.imwrite(str(source), np.full((32, 32, 3), 80, dtype=np.uint8))
    source_set = FaceSet()
    source_set._source_path = str(source)
    source_set._source_id = "source-1"
    g.INPUT_FACESETS = [source_set]
    g.TARGET_FACES = [face]
    g.TARGET_FACE_GROUP = [0]
    g.TARGET_FACE_PERSON_IDS = ["person-1"]
    g.TARGET_REFERENCE_FACE_IDS = []
    monkeypatch.setattr(api, "_terms_refusal", lambda: None)
    monkeypatch.setattr(api, "_activate_target_from_payload", lambda *_a, **_kw: (0, "diagnostic", None))
    monkeypatch.setattr(api, "_faces_in_target_selection_order", lambda _frame: [face])
    monkeypatch.setattr(core, "get_processing_plugins", lambda *_a, **_kw: [])
    one = np.ones((256, 256), dtype=np.float32)
    bundle = SimpleNamespace(boundary=one, final_alpha=one, xseg=one, semantic=one)

    def swap(frame, _options, **_kwargs):
        sink = g.preview_diagnostics
        if sink is not None:
            sink.record(source_index=0, target_face=face, source_embedding=face.embedding,
                        matrix=np.float32([[4, 0, -60], [0, 4, -72]]),
                        bundle=bundle if hybrid else None)
        return frame

    monkeypatch.setattr(core, "live_swap", swap)
    request = {
        "fake_preview": True,
        "detection": "All faces",
        "target_person_ids": ["person-1"],
        "target_person_source_mapping": {"person-1": "source-1"},
        "source_mapping_ids": ["source-1"],
        "selection_state": {"selection_mode": "all"},
    }
    authorization = body(client.post(
        "/api/preview/authorize", json={**request, "consent_attested": True}))
    preview_request = {**request, "preview_consent_id": authorization["preview_consent_id"]}
    try:
        assert body(client.post("/api/preview", json=preview_request))["preview_diagnostics"] is None
        diag = body(client.post("/api/preview", json={
            **preview_request, "diagnostics": True}))['preview_diagnostics']
    finally:
        client.post("/api/preview/consent/revoke", json={
            "preview_consent_id": authorization["preview_consent_id"]})
    row, = diag["faces"]
    assert row["track_id"] == 7 and row["lock"] == "UNGATED"
    assert len(row["pose"]) == 3 and all(math.isfinite(value) for value in row["pose"])
    assert len(row["kps_used"]) == len(row["kps_raw"]) == 5
    assert row["layers"] is hybrid
    if hybrid:
        png = base64.b64decode(diag["mask_overlay"].split(",", 1)[1])
        overlay = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED)
        assert overlay.shape == (96, 96, 4)
        assert overlay[32, 32, 1] > 0 and overlay[32, 32, 3] > 0
        assert overlay[0, 0, 3] == 0
    else:
        assert diag["mask_overlay"] is None
    assert getattr(g, "preview_diagnostics", None) is None
