"""P7A route-bound preview authorization records and revocation."""

import os
import sys
from types import ModuleType, SimpleNamespace
from datetime import datetime, timedelta, timezone
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
for _path in (_ROOT, _ROOT / "app"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import api
import routes_identity
import routes_identity_lab
import routes_projects
import routes_queue
from roop import consent_record
from unittest.mock import patch


def _processing_request(target="target-1", source="source-1"):
    return {
        "target_media_id": target,
        "target_person_ids": ["person-1"],
        "selection_state": {"selection_mode": "all"},
        "swap_mode": "all",
        "target_person_source_mapping": {"person-1": source},
        "source_mapping_ids": [source],
        "processing_selection": {},
    }


def _session(token, target_path, source_path, *, target_id="target-1", source_id="source-1"):
    target = api._project_checkpoint.file_identity(str(target_path))
    source = api._project_checkpoint.file_identity(str(source_path))
    source_key = api._consent_source_key(source_id)
    digest = consent_record.input_set_sha256(
        target_sha256=target["sha256"], source_sha256_by_id={source_key: source["sha256"]})
    now = datetime.now(timezone.utc)
    project_id = "preview-" + token[:48]
    record = consent_record.create_record(
        project_id=project_id, subject_id="person-1", target_ids=[target_id],
        source_mapping={"person-1": source_key}, input_sha256=digest,
        operations=["preview"], terms_version=api._intended_use.terms_version(),
        granted_at=now.isoformat(), expires_at=(now + timedelta(minutes=30)).isoformat())
    stats = {}
    digests = {}
    for path, identity in ((str(target_path), target), (str(source_path), source)):
        stats[path] = (identity["size"], identity["mtime_ns"])
        digests[path] = identity["sha256"]
    return {
        "project_id": project_id,
        "binding": {"target_id": target_id, "mapping": {"person-1": source_id}},
        "scopes": [{"record": record, "subject_id": "person-1", "target_id": target_id,
                    "source_mapping": {"person-1": source_key}, "input_sha256": digest}],
        "file_stats": stats,
        "file_digests": digests,
        "preview_output_digests": [],
    }


def test_preview_token_binds_scope_and_refuses_missing_mismatched_or_revoked(tmp_path):
    target = tmp_path / "target.png"
    source = tmp_path / "source.png"
    target.write_bytes(b"target input")
    source.write_bytes(b"source input")
    token = "a" * 64
    previous = api._preview_consent_sessions.get(token)
    api._preview_consent_sessions[token] = _session(token, target, source)
    try:
        assert api._check_preview_consent(None, _processing_request())[0] is False
        assert api._check_preview_consent(token, _processing_request()) == (True, "ok")
        allowed, reason = api._check_preview_consent(token, _processing_request(target="target-2"))
        assert allowed is False and "changed" in reason
        assert api._revoke_preview_consent(token) is True
        allowed, reason = api._check_preview_consent(token, _processing_request())
        assert allowed is False and "revoked" in reason
    finally:
        api._preview_consent_sessions.pop(token, None)
        if previous is not None:
            api._preview_consent_sessions[token] = previous


def test_preview_token_refuses_input_replacement_after_authorization(tmp_path):
    target = tmp_path / "target.png"
    source = tmp_path / "source.png"
    target.write_bytes(b"target input")
    source.write_bytes(b"source input")
    token = "b" * 64
    previous = api._preview_consent_sessions.get(token)
    api._preview_consent_sessions[token] = _session(token, target, source)
    try:
        source.write_bytes(b"replacement input with changed size")
        allowed, reason = api._check_preview_consent(token, _processing_request())
        assert allowed is False and "changed" in reason
    finally:
        api._preview_consent_sessions.pop(token, None)
        if previous is not None:
            api._preview_consent_sessions[token] = previous


def test_preview_token_refuses_same_size_rewrite_with_restored_mtime(tmp_path):
    target = tmp_path / "target.png"
    source = tmp_path / "source.png"
    target.write_bytes(b"target input")
    source.write_bytes(b"source input")
    token = "c" * 64
    previous = api._preview_consent_sessions.get(token)
    api._preview_consent_sessions[token] = _session(token, target, source)
    try:
        before = source.stat()
        source.write_bytes(b"other source")
        assert source.stat().st_size == before.st_size
        os.utime(source, ns=(before.st_atime_ns, before.st_mtime_ns))
        assert source.stat().st_mtime_ns == before.st_mtime_ns
        allowed, reason = api._check_preview_consent(token, _processing_request())
        assert allowed is False and "changed" in reason
    finally:
        api._preview_consent_sessions.pop(token, None)
        if previous is not None:
            api._preview_consent_sessions[token] = previous


def test_preview_upscale_only_accepts_output_registered_by_same_grant(tmp_path):
    target = tmp_path / "target.png"
    source = tmp_path / "source.png"
    target.write_bytes(b"target input")
    source.write_bytes(b"source input")
    token = "d" * 64
    previous = api._preview_consent_sessions.get(token)
    api._preview_consent_sessions[token] = _session(token, target, source)
    try:
        image = "data:image/png;base64,AA=="
        assert api._check_preview_consent(
            token, preview_image=image, verify_inputs=False)[0] is False
        assert api._remember_preview_output(token, image) is True
        assert api._check_preview_consent(
            token, preview_image=image, verify_inputs=False) == (True, "ok")
        assert api._check_preview_consent(
            token, preview_image=image + "altered", verify_inputs=False)[0] is False
    finally:
        api._preview_consent_sessions.pop(token, None)
        if previous is not None:
            api._preview_consent_sessions[token] = previous


def test_preview_upscale_refuses_unrelated_image_even_with_valid_preview_token(tmp_path):
    target = tmp_path / "target.png"
    source = tmp_path / "source.png"
    target.write_bytes(b"target input")
    source.write_bytes(b"source input")
    token = "e" * 64
    previous = api._preview_consent_sessions.get(token)
    api._preview_consent_sessions[token] = _session(token, target, source)
    try:
        with patch.object(api, "_configuration_ready", return_value=True), \
                patch.object(api, "_terms_refusal", return_value=None), \
                patch.object(api, "_dataurl_to_bgr") as decode:
            result = api.preview_upscale({
                "preview_consent_id": token, "image": "data:image/png;base64,AA=="})
        assert result.status_code == 403
        decode.assert_not_called()
    finally:
        api._preview_consent_sessions.pop(token, None)
        if previous is not None:
            api._preview_consent_sessions[token] = previous


def test_project_consent_revocation_invalidates_only_matching_preview_scopes(tmp_path, monkeypatch):
    target = tmp_path / "target.png"
    source = tmp_path / "source.png"
    target.write_bytes(b"target input")
    source.write_bytes(b"source input")
    matching_token = "f" * 64
    unrelated_token = "g" * 64
    previous = {token: api._preview_consent_sessions.get(token)
                for token in (matching_token, unrelated_token)}
    matching = _session(matching_token, target, source)
    unrelated = _session(unrelated_token, target, source, source_id="source-2")
    api._preview_consent_sessions[matching_token] = matching
    api._preview_consent_sessions[unrelated_token] = unrelated
    consent = dict(matching["scopes"][0]["record"], project_id="project-1",
                   operations=["render", "resume"])
    project = {"id": "project-1", "consent_records": [consent]}
    api_stub = SimpleNamespace(
        _active_project_id="", _progress={"processing": False},
        _revoke_preview_consents_for_project_records=api._revoke_preview_consents_for_project_records)
    monkeypatch.setattr(routes_projects.checkpoints, "load", lambda _project_id: project)
    monkeypatch.setattr(routes_projects.checkpoints, "save", lambda value: value)
    monkeypatch.setattr(routes_projects, "_api", lambda: api_stub)
    monkeypatch.setattr(routes_queue, "revoke_project_jobs", lambda _project_id: 0)
    try:
        response = routes_projects.project_consent_revoke("project-1", {})

        assert response["revoked_record_ids"] == [consent["record_id"]]
        assert matching["revoked_at"]
        assert api._check_preview_consent(matching_token, _processing_request())[0] is False
        assert api._check_preview_consent(
            unrelated_token, _processing_request(source="source-2")) == (True, "ok")
    finally:
        for token, saved in previous.items():
            api._preview_consent_sessions.pop(token, None)
            if saved is not None:
                api._preview_consent_sessions[token] = saved


def test_preview_upscale_rechecks_consent_after_processing():
    output = api.np.zeros((8, 8, 3), dtype=api.np.uint8)
    fake_ui_main = ModuleType("ui.main")
    fake_ui_main.prepare_environment = lambda: None
    processor = SimpleNamespace(Run=lambda _image: output, Release=lambda: None)

    def run_upscale(subtype):
        with patch.object(api, "_configuration_ready", return_value=True), \
                patch.object(api, "_terms_refusal", return_value=None), \
                patch.object(api, "_check_preview_consent", side_effect=[
                    (True, "ok"), (False, "preview authorization revoked")]) as check_consent, \
                patch.object(api, "_dataurl_to_bgr", return_value=output), \
                patch.object(api, "_classical_spec", side_effect=lambda value: (
                    ("lanczos", 2) if value == "lanczos" else None)), \
                patch.object(api, "_classical_image_apply", return_value=output), \
                patch.object(api, "_bgr_to_dataurl") as encode, \
                patch.object(api, "_FRAME_UPSCALERS", {"test-upscale"}), \
                patch.object(api, "_make_frame_processor", return_value=processor), \
                patch.dict(sys.modules, {"ui.main": fake_ui_main}):
            result = api.preview_upscale({
                "preview_consent_id": "h" * 64,
                "image": "data:image/png;base64,AA==",
                "subtype": subtype,
            })
        assert result.status_code == 403
        assert check_consent.call_count == 2
        encode.assert_called_once_with(output)

    run_upscale("lanczos")
    run_upscale("test-upscale")


def test_preview_early_response_gate_rejects_revoked_grant():
    with patch.object(api, "_check_preview_consent",
                      return_value=(False, "preview authorization was revoked")) as check:
        response = api._preview_consent_error("i" * 64, _processing_request())
    assert response.status_code == 403
    assert response.body
    check.assert_called_once_with("i" * 64, _processing_request())


def test_preview_sweep_no_face_response_rechecks_revocation():
    frame = api.np.zeros((16, 16, 3), dtype=api.np.uint8)
    processing_request = _processing_request()
    with patch.object(api, "_configuration_ready", return_value=True), \
            patch.object(api, "_terms_refusal", return_value=None), \
            patch.object(api, "_render_active", return_value=False), \
            patch.object(api, "_check_preview_consent", side_effect=[
                (True, "ok"), (True, "ok"), (False, "preview authorization was revoked")]) as check, \
            patch.object(api, "_activate_target_from_payload", return_value=(0, "target-1", None)), \
            patch.object(api, "_canonical_processing_request", return_value=processing_request), \
            patch.object(api, "_update_mask_offsets_from_payload"), \
            patch.object(api._routes_identity, "apply_identity_blend_from_payload"), \
            patch.object(api, "list_files_process", [SimpleNamespace(filename="target.png")]), \
            patch.object(api, "get_image_frame", return_value=frame), \
            patch.object(api, "_faces_in_target_selection_order", return_value=[]), \
            patch.object(api, "_bgr_to_preview_dataurl", return_value="data:image/png;base64,AA=="):
        response = api.preview_sweep({"index": 0, "preview_consent_id": "j" * 64})
    assert response.status_code == 403
    assert check.call_count == 3


def test_preview_diagnostic_and_no_source_responses_recheck_revocation():
    frame = api.np.zeros((16, 16, 3), dtype=api.np.uint8)
    processing_request = dict(_processing_request(), request_id="preview-request",
                              source_index_mapping={"person-1": "source-1"}, source_index=0)
    for diagnostic, input_facesets in (("target_required", [object()]), (None, [])):
        cfg = SimpleNamespace(
            default_det_size=False, face_detector_size="640x640",
            face_detector_threshold=0.5, face_detector_nms=0.4,
            max_face_distance=0.6, no_face_action="None", max_threads=1)
        with patch.object(api, "_configuration_ready", return_value=True), \
                patch.object(api, "_terms_refusal", return_value=None), \
                patch.object(api, "_render_active", return_value=False), \
                patch.object(api, "_check_preview_consent", side_effect=[
                    (True, "ok"), (True, "ok"), (False, "preview authorization was revoked")]) as check, \
                patch.object(api, "_activate_target_from_payload", return_value=(0, "target-1", None)), \
                patch.object(api, "_normalize_mouth_custody", return_value=None), \
                patch.object(api, "_canonical_processing_request", return_value=processing_request), \
                patch.object(api, "_update_mask_offsets_from_payload"), \
                patch.object(api._routes_identity, "apply_identity_blend_from_payload"), \
                patch.object(api, "_save_target_mapping_from_payload"), \
                patch.object(api, "_selection_response_fields", return_value={"preview_signature": "sig"}), \
                patch.object(api, "_log_normalized_selection"), \
                patch.object(api, "_selection_diagnostic_for_mode", return_value=diagnostic), \
                patch.object(api, "list_files_process", [SimpleNamespace(filename="target.png")]), \
                patch.object(api, "get_image_frame", return_value=frame), \
                patch.object(api, "_faces_in_target_selection_order", return_value=[]), \
                patch.object(api, "_bgr_to_preview_dataurl") as encode, \
                patch.object(api.roop_globals, "INPUT_FACESETS", input_facesets), \
                patch.object(api.roop_globals, "CFG", cfg):
            response = api.preview({
                "index": 0, "fake_preview": True, "preview_consent_id": "k" * 64})
        assert response.status_code == 403
        assert check.call_count == 3
        encode.assert_called_once()


def test_preview_solo_detect_and_mask_responses_recheck_revocation():
    from contextlib import ExitStack
    import roop.face_util as face_util
    from roop import roto_polygons

    frame = api.np.zeros((16, 16, 3), dtype=api.np.uint8)
    face = {"bbox": api.np.array([2, 2, 14, 14]),
            "kps": api.np.array([[4, 5], [12, 5], [8, 8], [5, 12], [11, 12]])}
    processing_request = dict(_processing_request(), request_id="preview-request",
                              source_index_mapping={"person-1": "source-1"}, source_index=0)
    mask = SimpleNamespace(type="mask", Run=lambda _image: api.np.ones((8, 8), dtype=api.np.float32))
    fake_core = ModuleType("roop.core")
    def fail_live_swap(*_args, **_kwargs):
        raise RuntimeError("simulated preview failure")

    fake_core.live_swap = fail_live_swap
    fake_core.get_processing_plugins = lambda *_args, **_kwargs: [mask]

    class FakeOptions:
        def __init__(self, *_args, **_kwargs):
            self.processors = []

    fake_options = ModuleType("roop.ProcessOptions")
    fake_options.ProcessOptions = FakeOptions
    cfg = SimpleNamespace(
        default_det_size=False, face_detector_size="640x640",
        face_detector_threshold=0.5, face_detector_nms=0.4,
        max_face_distance=0.6, no_face_action="None", max_threads=1)
    for stage in ("detect", "mask", None):
        with ExitStack() as stack:
            contexts = [
                patch.object(api, "_configuration_ready", return_value=True),
                patch.object(api, "_terms_refusal", return_value=None),
                patch.object(api, "_render_active", return_value=False),
                patch.object(api, "_check_preview_consent", side_effect=[
                    (True, "ok"), (True, "ok"), (False, "preview authorization was revoked")]),
                patch.object(api, "_activate_target_from_payload", return_value=(0, "target-1", None)),
                patch.object(api, "_normalize_mouth_custody", return_value=None),
                patch.object(api, "_canonical_processing_request", return_value=processing_request),
                patch.object(api, "mapped_facesets", return_value=[object()]),
                patch.object(api, "_update_mask_offsets_from_payload"),
                patch.object(api._routes_identity, "apply_identity_blend_from_payload"),
                patch.object(api, "_save_target_mapping_from_payload"),
                patch.object(api, "_selection_response_fields", return_value={"preview_signature": "sig"}),
                patch.object(api, "_log_normalized_selection"),
                patch.object(api, "_selection_diagnostic_for_mode", return_value=None),
                patch.object(api, "list_files_process", [SimpleNamespace(filename="target.png")]),
                patch.object(api, "get_image_frame", return_value=frame),
                patch.object(api, "_faces_in_target_selection_order", return_value=[face]),
                patch.object(api, "_preview_person_ids", return_value=[0]),
                patch.object(api, "_bgr_to_preview_dataurl"),
                patch.object(api.roop_globals, "INPUT_FACESETS", [object()]),
                patch.object(api.roop_globals, "CFG", cfg),
                patch.object(roto_polygons, "face_anchors", return_value=None),
                patch.object(face_util, "align_crop", return_value=(
                    frame, api.np.array([[1, 0, 0], [0, 1, 0]], dtype=api.np.float32))),
                patch.dict(sys.modules, {"roop.core": fake_core, "roop.ProcessOptions": fake_options}),
            ]
            check = stack.enter_context(contexts[3])
            encode = stack.enter_context(contexts[18])
            for index, context in enumerate(contexts):
                if index not in (3, 18):
                    stack.enter_context(context)
            response = api.preview({
                "index": 0, "fake_preview": True, "solo_stage": stage,
                "preview_consent_id": "l" * 64})
        assert response.status_code == 403
        assert check.call_count == 3
        if stage is None:
            encode.assert_not_called()
        else:
            encode.assert_called_once()


def test_preview_grant_hashes_exact_target_and_mapped_source(tmp_path):
    target = tmp_path / "target.png"
    source = tmp_path / "source.png"
    target.write_bytes(b"target input")
    source.write_bytes(b"source input")
    with patch.object(api, "_project_sources", return_value=[{
            "source_id": "source-1", "path": str(source)}]):
        granted, reason = api._create_preview_consent_session(
            _processing_request(), str(target))
    assert reason == ""
    token = granted["preview_consent_id"]
    try:
        assert len(token) == 64
        assert api._check_preview_consent(token, _processing_request()) == (True, "ok")
        image = "data:image/png;base64,BB=="
        assert api._remember_preview_output(token, image) is True
        assert api._check_preview_consent(
            token, preview_image=image, verify_inputs=False) == (True, "ok")
        assert api._revoke_preview_consent(token) is True
        assert api._check_preview_consent(token, _processing_request())[0] is False
    finally:
        api._preview_consent_sessions.pop(token, None)


def test_swapped_preview_sweep_and_upscale_refuse_before_processing():
    with patch.object(api, "_configuration_ready", return_value=True), \
            patch.object(api, "_terms_refusal", return_value=None), \
            patch.object(api, "_render_active", return_value=False), \
            patch.object(api, "_activate_target_from_payload") as activate, \
            patch.object(api, "_dataurl_to_bgr") as decode:
        preview = api.preview({"fake_preview": True})
        sweep = api.preview_sweep({})
        upscale = api.preview_upscale({"image": "data:image/png;base64,AA=="})
    assert preview.status_code == 403 and sweep.status_code == 403
    assert upscale.status_code == 403
    activate.assert_not_called()
    decode.assert_not_called()


def test_face_manager_morph_mutations_require_explicit_attestation():
    with patch.object(api, "_terms_refusal", return_value=None), \
            patch.object(routes_identity_lab, "_prepared") as prepare:
        saved = routes_identity_lab.morph_save({})
        preview = routes_identity_lab.morph_preview({})
    assert saved.status_code == 403 and preview.status_code == 403
    prepare.assert_not_called()


def test_identity_blend_export_requires_explicit_attestation():
    with patch.object(api, "_terms_refusal", return_value=None), \
            patch.object(routes_identity, "_body_recipe") as recipe:
        result = routes_identity.identity_export_fsz({})
    assert result.status_code == 403
    recipe.assert_not_called()


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
