"""Fail-closed Stage 7 orchestration contract; no synthetic asset is qualified."""

from dataclasses import replace

import numpy as np
import pytest

from roop.engine3d.checkpoint import CheckpointIdentity, deterministic_rng_seed
from roop.engine3d.capabilities import CapabilityRegistry
from roop.engine3d.contracts import Calibration, Diagnostics, IdentityState, RenderBuffers, TrackState
from roop.engine3d.fixtures import create_synthetic_head_fixture
from roop.engine3d.pipeline_3dmm import Pipeline3DMM, PipelineComponents, PipelineContext
from roop.engine3d.pose_solver import PoseFrame


def _calibration(*, quality="calibrated"):
    return Calibration(
        image_size=(4, 3), K=np.asarray(((10., 0., 2.), (0., 10., 1.5), (0., 0., 1.))),
        distortion=None, crop_transform=np.eye(3), rectified=True, shot_id="shot",
        metric_quality=quality,
    )


def _identity(asset, *, role, identity_id):
    uv = np.full((2, 2, 3), 0.5, dtype=np.float32)
    mask = np.ones((2, 2), dtype=np.float32)
    return IdentityState(
        beta=np.zeros(asset.S.shape[1], dtype=np.float32), neutral_vertices=asset.T_bar.copy(),
        uv_albedo=uv, observed_mask=mask, coverage=mask, reliability=mask,
        asset_hash=asset.provenance.asset_hash, cache_key=f"cache-{identity_id}",
        identity_id=identity_id, identity_role=role,
    )


def _track(track_id="target-track", *, frame_id=1, pts=1.0):
    return PoseFrame(track_id=track_id, frame_id=frame_id, pts=pts, image_size=(4, 3))


def _checkpoint_identity(source, target, *, track_id="target-track", frame_id=1, pts=1.0):
    return CheckpointIdentity(
        project_hash="project-hash", input_hash="input-hash", shot_id="shot", track_id=track_id,
        pts=pts, frame_index=frame_id, config_hash="config-hash", schema_hash="schema-hash",
        model_hash=target.asset_hash, calibration_hash="calibration-hash",
        source_identity_hash="source-hash", target_identity_hash="target-hash",
        source_cache_key=source.cache_key, target_cache_key=target.cache_key, rig_hash="rig-hash",
    )


def _components(asset, target):
    return PipelineComponents(
        asset=asset, target_identity=target, capabilities=CapabilityRegistry(), provider="CPU",
        pose_solver=None, temporal=None, morphology=None, skinning=None, rasterizer=None,
        relighter=None, oral=None, eyes=None, flow=None, optics=None, blender=None,
        protected_composite=None, checkpoint=None,
    )


def _frame():
    return np.linspace(0.0, 1.0, 36, dtype=np.float32).reshape(3, 4, 3)


def _assert_exact_passthrough(result, frame):
    buffers, diagnostics = result
    np.testing.assert_array_equal(buffers.linear_rgb, frame.astype(np.float32))
    assert np.all(buffers.alpha == 0.0)
    assert np.all(buffers.face_id == -1)
    assert diagnostics.coverage == 0.0
    assert diagnostics.reason


def test_default_off_returns_exact_plate_without_constructing_components():
    asset = create_synthetic_head_fixture()
    source = _identity(asset, role="source", identity_id="source-A")
    frame = _frame()
    result = Pipeline3DMM().render(frame, source, _track(), _calibration())
    _assert_exact_passthrough(result, frame)
    assert result[1].status == "unavailable"
    assert result[1].reason == "3DMM pipeline policy is disabled"


@pytest.mark.parametrize("requested", (False, True))
def test_bridge_setting_reports_its_fallback_and_never_activates(monkeypatch, capsys, requested):
    from types import SimpleNamespace

    import roop.core as core
    import roop.globals
    from roop.engine3d.capabilities import bridge_capability

    assert bridge_capability(requested).active is False

    class Admitted(Exception):
        pass

    def stop(*_args):
        raise Admitted

    monkeypatch.setattr(roop.globals, "CFG", SimpleNamespace(engine3d_bridge_enabled=requested, provider="cpu"))
    monkeypatch.setattr(roop.globals, "is_preview", False)
    monkeypatch.setattr(core, "release_resources", lambda: None)
    monkeypatch.setattr(core, "limit_resources", lambda: None)
    monkeypatch.setattr(core, "check_render_gpu_headroom", stop)
    with pytest.raises(Admitted):  # the job carries on to the normal 2D path either way
        core.batch_process_regular(None, [], "None", "", False, None, False, 1, None)
    output = capsys.readouterr().out
    assert ("[Engine3D] bridge v1 requested but not used: no qualified head asset" in output) is requested


def test_missing_components_and_disabled_policy_are_fail_closed():
    asset = create_synthetic_head_fixture()
    source = _identity(asset, role="source", identity_id="source-A")
    frame = _frame()
    pipeline = Pipeline3DMM()
    _assert_exact_passthrough(
        pipeline.render(frame, source, _track(), _calibration(), context=PipelineContext(enabled=True)), frame
    )

    components = _components(asset, _identity(asset, role="target", identity_id="target-A"))
    _assert_exact_passthrough(
        pipeline.render(frame, source, _track(), _calibration(), components=components), frame
    )


def test_invalid_track_prior_and_uncalibrated_camera_preserve_original_plate():
    asset = create_synthetic_head_fixture()
    source = _identity(asset, role="source", identity_id="source-A")
    frame = _frame()
    pipeline = Pipeline3DMM()
    context = PipelineContext(enabled=True, prior=TrackState(
        track_id="different-track", frame_id=0, PTS=0.0, Q=np.eye(3), t=np.zeros(3),
        pivot_H=np.zeros(3), beta_tgt=np.zeros(asset.S.shape[1]), jaw=0.0, psi=np.zeros(asset.E.shape[1]),
        gaze=np.zeros(0), light=np.zeros(0), covariance=np.eye(6), visibility=np.ones(1),
        confidence=1.0, status="ok",
    ))
    result = pipeline.render(frame, source, _track(), _calibration(), context=context)
    _assert_exact_passthrough(result, frame)
    assert "prior track" in result[1].reason

    invalid_camera = pipeline.render(
        frame, source, _track(), _calibration(quality="assumed"), context=PipelineContext(enabled=True)
    )
    _assert_exact_passthrough(invalid_camera, frame)
    assert "metrically qualified" in invalid_camera[1].reason


def test_source_target_identity_confusion_and_missing_observed_support_fail_closed():
    asset = create_synthetic_head_fixture()
    frame = _frame()
    pipeline = Pipeline3DMM()
    same_identity = _identity(asset, role="source", identity_id="same")
    same_target = _identity(asset, role="target", identity_id="same")
    result = pipeline.render(
        frame, same_identity, _track(), _calibration(), components=_components(asset, same_target),
        context=PipelineContext(enabled=True, foreground_opacity=np.zeros((3, 4), dtype=np.float32)),
    )
    _assert_exact_passthrough(result, frame)
    assert "distinct" in result[1].reason


def test_nonfinite_foreground_support_fails_closed():
    asset = create_synthetic_head_fixture()
    source = _identity(asset, role="source", identity_id="source-A")
    target = _identity(asset, role="target", identity_id="target-A")
    frame = _frame()
    components = _components(asset, target)
    mask = np.zeros((3, 4), dtype=np.float32)
    mask[1, 2] = np.nan
    result = Pipeline3DMM().render(
        frame, source, _track(), _calibration(), components=components,
        context=PipelineContext(enabled=True, foreground_opacity=mask),
    )
    _assert_exact_passthrough(result, frame)
    assert result[1].reason == "foreground protection mask is invalid"


def test_integer_code_rgb_is_rejected_before_linear_pipeline():
    asset = create_synthetic_head_fixture()
    source = _identity(asset, role="source", identity_id="source-A")
    with pytest.raises(ValueError, match="FP32-or-better linear RGB"):
        Pipeline3DMM().render(np.zeros((3, 4, 3), dtype=np.uint8), source, _track(), _calibration())


def test_policy_enabled_requires_a_real_bool():
    asset = create_synthetic_head_fixture()
    source = _identity(asset, role="source", identity_id="source-A")
    result = Pipeline3DMM().render(
        _frame(), source, _track(), _calibration(),
        context=PipelineContext(enabled=1),
    )
    _assert_exact_passthrough(result, _frame())
    assert result[1].reason == "pipeline policy enabled value must be bool"


def test_nonfinite_plate_is_rejected_not_silently_rewritten():
    asset = create_synthetic_head_fixture()
    source = _identity(asset, role="source", identity_id="source-A")
    bad_frame = _frame().astype(np.float32)
    bad_frame[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="frame_rgb must be finite"):
        Pipeline3DMM().render(bad_frame, source, _track(), _calibration())


def test_injected_stage_order_with_test_only_mock_qualification(monkeypatch):
    """Orchestration contract only: mocked qualification must never qualify production assets."""
    from roop.engine3d import pipeline_3dmm as pipeline_module

    asset = create_synthetic_head_fixture()
    source = _identity(asset, role="source", identity_id="source-A")
    target = _identity(asset, role="target", identity_id="target-A")
    frame = _frame()
    events = []
    rng_seeds = []

    def buffers():
        height, width = frame.shape[:2]
        return RenderBuffers(
            linear_rgb=frame.copy(), alpha=np.ones((height, width), dtype=np.float32),
            camera_depth=np.ones((height, width), dtype=np.float32),
            face_id=np.zeros((height, width), dtype=np.int32),
            uv=np.zeros((height, width, 2), dtype=np.float32),
            normal=np.zeros((height, width, 3), dtype=np.float32),
            barycentric=np.zeros((height, width, 3), dtype=np.float32),
            surface_confidence=np.ones((height, width), dtype=np.float32),
        )

    def diag():
        return Diagnostics("valid", None, {}, None, None, {}, "mock-cpu", {})

    target_state = TrackState(
        track_id="target-track", frame_id=1, PTS=1.0, Q=np.eye(3), t=np.zeros(3),
        pivot_H=np.zeros(3), beta_tgt=target.beta.copy(), jaw=0.0,
        psi=np.zeros(asset.E.shape[1]), gaze=np.zeros(0), light=np.zeros(0),
        covariance=np.eye(6), visibility=np.ones(1), confidence=1.0, status="valid",
    )

    class Fake:
        def __init__(self, name):
            self.name = name
            self.invalid = False
            self.last_history = None
            self.last_previous = None

        def mark(self):
            events.append(self.name)

        def solve(self, *_args):
            self.mark()
            return target_state, diag()

        def filter(self, history, current, *, cut=False, expression_closure=False):
            self.mark()
            self.last_history = tuple(history)
            return current

        def refine(self, _asset, identity, _track):
            self.mark()
            return identity.neutral_vertices

        def deform(self, _asset, _identity, _track, vertices):
            self.mark()
            return vertices

        def render(self, *_args):
            self.mark()
            return None if self.invalid else buffers()

        def apply(self, *args, **kwargs):
            self.mark()
            if self.name == "flow":
                self.last_previous = args[2]
            if self.name == "optics":
                rng_seeds.append(kwargs["rng_seed"])
            if self.name == "relight":
                return args[0], diag()
            if self.name == "flow":
                return np.zeros_like(frame)
            if self.name == "eyes":
                return args[1]
            return args[0]

        def blend(self, _frame, candidate, _source, _detail, _track):
            self.mark()
            return candidate

        def composite(self, _frame, candidate, _foreground):
            self.mark()
            return candidate

        def checkpoint(self, *_args):
            self.mark()

    monkeypatch.setattr(pipeline_module, "_qualified", lambda *_args: (True, None))
    component_stages = {name: Fake(name) for name in (
        "pose", "temporal", "morphology", "lbs", "raster", "relight", "oral",
        "eyes", "flow", "optics", "blend", "composite", "checkpoint",
    )}
    components = PipelineComponents(
        asset=asset, target_identity=target, capabilities=CapabilityRegistry(), provider="mock-cpu",
        pose_solver=component_stages["pose"], temporal=component_stages["temporal"],
        morphology=component_stages["morphology"], skinning=component_stages["lbs"],
        rasterizer=component_stages["raster"], relighter=component_stages["relight"],
        oral=component_stages["oral"], eyes=component_stages["eyes"], flow=component_stages["flow"],
        optics=component_stages["optics"], blender=component_stages["blend"],
        protected_composite=component_stages["composite"], checkpoint=component_stages["checkpoint"],
    )
    missing_identity = Pipeline3DMM().render(
        frame, source, _track(), _calibration(), components=components,
        context=PipelineContext(enabled=True, foreground_opacity=np.zeros((3, 4), dtype=np.float32)),
    )
    _assert_exact_passthrough(missing_identity, frame)
    assert "identity-bound checkpoint data is missing" in missing_identity[1].reason
    assert events == []
    result = Pipeline3DMM().render(
        frame, source, _track(), _calibration(), components=components,
        context=PipelineContext(
            enabled=True, foreground_opacity=np.zeros((3, 4), dtype=np.float32),
            checkpoint_identity=_checkpoint_identity(source, target),
        ),
    )
    assert result[1].status == "ok"
    checkpoint_identity = _checkpoint_identity(source, target)
    assert rng_seeds == [deterministic_rng_seed(checkpoint_identity)]
    assert rng_seeds[0] != deterministic_rng_seed(replace(checkpoint_identity, frame_index=2))
    assert events == [
        "pose", "temporal", "morphology", "lbs", "raster", "relight", "oral",
        "eyes", "flow", "optics", "blend", "composite", "checkpoint",
    ]

    events.clear()
    component_stages["raster"].invalid = True
    rejected = Pipeline3DMM().render(
        frame, source, _track(), _calibration(), components=components,
        context=PipelineContext(
            enabled=True, foreground_opacity=np.zeros((3, 4), dtype=np.float32),
            checkpoint_identity=_checkpoint_identity(source, target),
        ),
    )
    _assert_exact_passthrough(rejected, frame)
    assert rejected[1].reason == "rasterizer produced invalid render buffers"
    assert events == ["pose", "temporal", "morphology", "lbs", "raster"]

    # A stage that crashes, or scribbles on the plate or its protection mask, leaves both untouched.
    component_stages["raster"].invalid = False
    foreground = np.zeros((3, 4), dtype=np.float32)
    foreground_before, frame_before = foreground.copy(), frame.copy()

    def crash(*_args):
        raise RuntimeError("missing dependency")

    def scribble(plate, *_args):
        plate[...] = 0.0

    def unprotect(_plate, _candidate, protection):
        protection[...] = 1.0

    def repaint_source(_buffers, identity, *_args):
        identity.uv_albedo[...] = 0.0

    for stage, method, fault in (("pose", "solve", crash), ("blend", "blend", scribble),
                                 ("composite", "composite", unprotect), ("relight", "apply", repaint_source)):
        monkeypatch.setattr(component_stages[stage], method, fault)
        failed = Pipeline3DMM().render(
            frame, source, _track(), _calibration(), components=components,
            context=PipelineContext(
                enabled=True, foreground_opacity=foreground,
                checkpoint_identity=_checkpoint_identity(source, target),
            ),
        )
        _assert_exact_passthrough(failed, frame_before)
        assert "3DMM pipeline failed" in failed[1].reason
        monkeypatch.undo()
        monkeypatch.setattr(pipeline_module, "_qualified", lambda *_args: (True, None))
        np.testing.assert_array_equal(frame, frame_before)
        np.testing.assert_array_equal(foreground, foreground_before)
        assert np.all(source.uv_albedo == 0.5)

    malformed = Pipeline3DMM().render(
        frame, source, _track(), _calibration(), components=components,
        context=PipelineContext(enabled=True, history=None, foreground_opacity=foreground),
    )
    _assert_exact_passthrough(malformed, frame)

    # Protected pixels keep the plate's own precision even when a stage returns FP32.
    plate = np.full((3, 4, 3), 0.1, dtype=np.float64)
    protected = Pipeline3DMM().render(
        plate, source, _track(), _calibration(), components=components,
        context=PipelineContext(
            enabled=True, foreground_opacity=np.ones((3, 4), dtype=np.float32),
            checkpoint_identity=_checkpoint_identity(source, target),
        ),
    )
    assert protected[1].status == "ok"
    np.testing.assert_array_equal(protected[0].linear_rgb, plate)

    events.clear()
    out_of_order = (
        replace(target_state, frame_id=0, PTS=0.8),
        replace(target_state, frame_id=1, PTS=0.7),
    )
    history_failure = Pipeline3DMM().render(
        frame, source, _track(frame_id=3, pts=1.0), _calibration(), components=components,
        context=PipelineContext(
            enabled=True, history=out_of_order, foreground_opacity=np.zeros((3, 4), dtype=np.float32),
            checkpoint_identity=_checkpoint_identity(source, target, frame_id=3, pts=1.0),
        ),
    )
    _assert_exact_passthrough(history_failure, frame)
    assert "strictly increasing" in history_failure[1].reason
    assert events == []

    future = (replace(target_state, frame_id=3, PTS=0.9),)
    future_failure = Pipeline3DMM().render(
        frame, source, _track(frame_id=3, pts=1.0), _calibration(), components=components,
        context=PipelineContext(
            enabled=True, history=future, foreground_opacity=np.zeros((3, 4), dtype=np.float32),
            checkpoint_identity=_checkpoint_identity(source, target, frame_id=3, pts=1.0),
        ),
    )
    _assert_exact_passthrough(future_failure, frame)
    assert "future or current-frame" in future_failure[1].reason
    assert events == []

    foreign = (replace(target_state, track_id="other-track", frame_id=9, PTS=9.0),)
    component_stages["raster"].invalid = False
    events.clear()
    filtered = Pipeline3DMM().render(
        frame, source, _track(), _calibration(), components=components,
        context=PipelineContext(
            enabled=True, history=foreign, foreground_opacity=np.zeros((3, 4), dtype=np.float32),
            checkpoint_identity=_checkpoint_identity(source, target),
        ),
    )
    assert filtered[1].status == "ok"
    assert component_stages["temporal"].last_history == ()
    assert component_stages["flow"].last_previous is None
    assert events[-1] == "checkpoint"

    mismatch = Pipeline3DMM().render(
        frame, source, _track(frame_id=2), _calibration(), components=components,
        context=PipelineContext(
            enabled=True, foreground_opacity=np.zeros((3, 4), dtype=np.float32),
            checkpoint_identity=_checkpoint_identity(source, target, frame_id=1),
        ),
    )
    _assert_exact_passthrough(mismatch, frame)
    assert "frame index" in mismatch[1].reason


def test_synthetic_asset_never_passes_policy_gate_even_with_injected_stages():
    asset = create_synthetic_head_fixture()
    source = _identity(asset, role="source", identity_id="source-A")
    target = _identity(asset, role="target", identity_id="target-A")
    components = _components(asset, target)
    result = Pipeline3DMM().render(
        _frame(), source, _track(), _calibration(), components=components,
        context=PipelineContext(enabled=True, foreground_opacity=np.zeros((3, 4), dtype=np.float32)),
    )
    _assert_exact_passthrough(result, _frame())
    assert "synthetic" in result[1].reason


def _write_record(tmp_path, data, name=None):
    import hashlib
    import json
    import uuid

    path = tmp_path / (name or f"record-{uuid.uuid4().hex}.json")
    path.write_text(json.dumps(data), encoding="utf-8")
    return str(path), hashlib.sha256(path.read_bytes()).hexdigest()


def test_verified_record_hashes_and_parses_the_same_bytes(tmp_path, monkeypatch):
    import builtins
    import io
    import json
    import os
    from roop.engine3d import pipeline_3dmm as pipeline_module

    original = {"verifier": "unit-test reviewer", "marker": "hashed"}
    replacement = {"verifier": "unit-test reviewer", "marker": "replacement"}
    path, digest = _write_record(tmp_path, original)
    replacement_bytes = json.dumps(replacement).encode("utf-8")
    real_open = builtins.open
    replaced = False

    def replace_after_first_read(file, mode="r", *args, **kwargs):
        nonlocal replaced
        if os.fspath(file) == path and mode in ("rb", "r") and not replaced:
            payload = None
            if mode == "rb":
                with real_open(file, "rb") as handle:
                    payload = handle.read()
            with real_open(file, "wb") as handle:
                handle.write(replacement_bytes)
            replaced = True
            if payload is not None:
                return io.BytesIO(payload)
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", replace_after_first_read)
    record, reason = pipeline_module._verified_record(path, digest)

    assert reason is None
    assert record == original
    assert replaced is True


def _with_rights_record(asset, tmp_path, **overrides):
    data = {"asset_hash": asset.provenance.asset_hash, "license_id": asset.provenance.license_id,
            "rights_status": asset.provenance.rights_status, "model_units": asset.model_units,
            "verifier": "unit-test reviewer"}
    data.update(overrides)
    path, digest = _write_record(tmp_path, data)
    return replace(asset, provenance=replace(asset.provenance, rights_record=path, rights_record_sha256=digest))


def test_qualification_refuses_unrecorded_rights_and_non_metric_units(tmp_path):
    from roop.engine3d import pipeline_3dmm as pipeline_module

    base = create_synthetic_head_fixture()
    source = _identity(base, role="source", identity_id="source-A")
    real = replace(base, provenance=replace(base.provenance, synthetic=False, license_id=None))
    target = _identity(real, role="target", identity_id="target-A")
    ok, reason = pipeline_module._qualified(_components(real, target), source)
    assert ok is False and "rights/licence" in reason

    licensed = replace(real, provenance=replace(real.provenance, license_id="test-licence"),
                       model_units="arbitrary")
    licensed = _with_rights_record(licensed, tmp_path)
    ok, reason = pipeline_module._qualified(_components(licensed, target), source)
    assert ok is False and "model_units" in reason


def test_free_text_rights_strings_and_bad_records_never_qualify(tmp_path):
    from roop.engine3d import pipeline_3dmm as pipeline_module

    base = create_synthetic_head_fixture()
    source = _identity(base, role="source", identity_id="source-A")
    forged = replace(base, model_units="m", provenance=replace(
        base.provenance, synthetic=False, license_id="forged-licence", rights_status="forged"))
    target = _identity(forged, role="target", identity_id="target-A")
    components = _components(forged, target)
    calibration = _calibration()

    ok, reason = pipeline_module._qualified(components, source, calibration)
    assert ok is False and "rights/licence record" in reason

    valid = _with_rights_record(forged, tmp_path)
    wrong_digest = replace(valid, provenance=replace(valid.provenance, rights_record_sha256="0" * 64))
    ok, reason = pipeline_module._qualified(_components(wrong_digest, target), source, calibration)
    assert ok is False and "digest" in reason

    other_asset = _with_rights_record(forged, tmp_path, asset_hash="someone-else-asset")
    ok, reason = pipeline_module._qualified(_components(other_asset, target), source, calibration)
    assert ok is False and "does not match" in reason

    unnamed = _with_rights_record(forged, tmp_path, verifier="  ")
    ok, reason = pipeline_module._qualified(_components(unnamed, target), source, calibration)
    assert ok is False and "verifier" in reason

    not_a_name = _with_rights_record(forged, tmp_path, verifier=True)
    ok, reason = pipeline_module._qualified(_components(not_a_name, target), source, calibration)
    assert ok is False and "verifier" in reason

    path = tmp_path / "nested.json"
    path.write_bytes(b"[" * 200_000 + b"]" * 200_000)
    digest = __import__("hashlib").sha256(path.read_bytes()).hexdigest()
    assert pipeline_module._verified_record(str(path), digest) == (None, "record is not valid JSON")

    # A verifiable record clears the rights stage; later stages (no target metadata) still refuse this fixture.
    ok, reason = pipeline_module._qualified(_components(valid, target), source, calibration)
    assert ok is False and "rights" not in (reason or "")


def test_calibration_metric_flag_alone_never_qualifies(tmp_path):
    from roop.engine3d import pipeline_3dmm as pipeline_module

    calibration = _calibration()
    assert "missing" in pipeline_module._calibration_evidence_reason(None)
    assert "does not verify" in pipeline_module._calibration_evidence_reason(calibration)  # flag alone

    path, digest = _write_record(tmp_path, {"shot_id": "shot", "image_size": [4, 3],
                                            "K": calibration.K.tolist(), "rectified": True, "distortion": None,
                                            "verifier": "unit-test reviewer"})
    evidenced = replace(calibration, evidence=path, evidence_sha256=digest)
    assert pipeline_module._calibration_evidence_reason(evidenced) is None
    assert "does not verify" in pipeline_module._calibration_evidence_reason(
        replace(calibration, evidence=path, evidence_sha256="0" * 64))
    assert "does not match" in pipeline_module._calibration_evidence_reason(replace(evidenced, shot_id="other"))

    # The record measured lens distortion; claiming a rectified or differently distorted shot must not pass.
    lens = [-0.2, 0.03, 0.0, 0.0, 0.0]
    path, digest = _write_record(tmp_path, {"shot_id": "shot", "image_size": [4, 3], "K": calibration.K.tolist(),
                                            "rectified": False, "distortion": lens, "verifier": "unit-test reviewer"})
    measured = replace(calibration, rectified=False, distortion=np.asarray(lens),
                       distortion_model="brown_conrady_5", evidence=path, evidence_sha256=digest)
    assert pipeline_module._calibration_evidence_reason(measured) is None
    for wrong in (replace(evidenced, evidence=path, evidence_sha256=digest), replace(measured, rectified=True),
                  replace(measured, distortion=np.zeros(5))):
        assert "does not match" in pipeline_module._calibration_evidence_reason(wrong)


def test_malformed_calibration_image_size_fails_closed(tmp_path):
    from roop.engine3d import pipeline_3dmm as pipeline_module

    calibration = _calibration()
    path, digest = _write_record(tmp_path, {"shot_id": "shot", "image_size": 4,
                                            "K": calibration.K.tolist(), "rectified": True, "distortion": None,
                                            "verifier": "unit-test reviewer"})
    evidenced = replace(calibration, evidence=path, evidence_sha256=digest)
    assert "does not match" in pipeline_module._calibration_evidence_reason(evidenced)


def test_malformed_calibration_matrix_fails_closed(tmp_path):
    from roop.engine3d import pipeline_3dmm as pipeline_module

    calibration = _calibration()
    matrix = calibration.K.tolist()
    oversized = [matrix, matrix]
    path, digest = _write_record(tmp_path, {"shot_id": "shot", "image_size": [4, 3],
                                            "K": oversized, "rectified": True, "distortion": None,
                                            "verifier": "unit-test reviewer"})
    evidenced = replace(calibration, evidence=path, evidence_sha256=digest)
    assert "does not match" in pipeline_module._calibration_evidence_reason(evidenced)

    matrix[0][0] = 10**400
    path, digest = _write_record(tmp_path, {"shot_id": "shot", "image_size": [4, 3],
                                            "K": matrix, "rectified": True, "distortion": None,
                                            "verifier": "unit-test reviewer"})
    evidenced = replace(calibration, evidence=path, evidence_sha256=digest)
    assert "does not match" in pipeline_module._calibration_evidence_reason(evidenced)


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
