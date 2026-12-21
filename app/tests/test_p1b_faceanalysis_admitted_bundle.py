"""P1B positive-path wiring for an admitted local buffalo_l bundle."""
import hashlib
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parent
sys.path.insert(0, str(APP))

from roop import artifact_registry, face_util, model_integrity, recognition_registry  # noqa: E402


def _synthetic_admitted_record(path, data):
    """Mechanical test evidence only; it does not qualify a real model's rights."""
    return {
        "id": "test-" + Path(path).stem,
        "role": "model test fixture",
        "publisher_revision": "fixture-revision-1",
        "path": path,
        "expected_size_bytes": len(data),
        "size_status": "VERIFIED",
        "sha256": hashlib.sha256(data).hexdigest(),
        "hash_status": "VERIFIED",
        "disposition": "STRICT_FREE",
        "unresolved_dependencies": [],
        "dependency_ids": [],
        "evidence": ["synthetic test fixture"],
        "notices": ["synthetic test fixture"],
        "code_license": {"expression": "MIT", "evidence": ["synthetic test fixture"]},
        "checkpoint_grant": {"expression": "MIT", "evidence": ["synthetic test fixture"]},
        "training_data": {"provenance": "synthetic fixture", "conditions": "synthetic fixture"},
        "retrieval_date": "2027-01-10",
        "license_review_date": "2027-01-10",
        "rights_evidence_status": "CURRENT",
        "code_license_text_locator": "synthetic test fixture",
        "code_license_text_sha256": "b" * 64,
        "checkpoint_license_text_locator": "synthetic test fixture",
        "checkpoint_license_text_sha256": "c" * 64,
        "test_platform": {"os": "test", "architecture": "x64", "hardware": "synthetic",
                          "runtime": "pytest", "result": "PASS"},
        "permissions": {name: "allowed" for name in
                        ("personal_use", "commercial_use", "redistribution", "modification")},
        "cost_access": {"fee": "zero", "account_or_credentials": "not required",
                        "anonymous_public_access": "yes"},
        "platform_qualification": "synthetic unit fixture",
        "test_qualification": "synthetic unit fixture",
    }


def test_buffalo_bundle_admits_each_local_file_before_faceanalysis_constructs():
    default_spec = recognition_registry.get_model_spec("default")
    with tempfile.TemporaryDirectory(dir=APP) as directory:
        root = Path(directory)
        bundle = root / "models" / "buffalo_l"
        bundle.mkdir(parents=True)
        files = {"det_10g.onnx": b"synthetic detector bytes",
                 "w600k_r50.onnx": b"synthetic recognition bytes"}
        records = {}
        for name, data in files.items():
            model_file = bundle / name
            model_file.write_bytes(data)
            relative = model_file.relative_to(ROOT).as_posix()
            records["test-" + model_file.stem] = _synthetic_admitted_record(relative, data)

        analyzer = SimpleNamespace(models={}, det_model=object(), prepare=mock.Mock())
        admission = mock.Mock(wraps=model_integrity.require_admitted_model_file)

        def build(constructor, providers, **_kwargs):
            return constructor(providers), providers

        with (mock.patch.object(face_util, "resolve_relative_path", return_value=str(root)),
              mock.patch.object(artifact_registry, "load_registry", return_value=records),
              mock.patch.object(model_integrity, "require_admitted_model_file", admission),
              # The synthetic placeholder is not w600k model bytes. Mock only
              # the SHA result to exercise the positive wiring from admission
              # through the spec-bound marker; this is not model qualification.
              mock.patch.object(recognition_registry, "compute_file_sha256",
                                return_value=default_spec.sha256),
              mock.patch.object(face_util, "_face_analysis_providers", return_value=["CPUExecutionProvider"]),
              mock.patch.object(face_util, "providers_for",
                                return_value=(["CPUExecutionProvider"], "fp32")),
              mock.patch.object(face_util, "get_onnx_session_options", return_value=object()),
              mock.patch.object(face_util, "build_session_with_fallback", side_effect=build),
              mock.patch.object(face_util.insightface.app, "FaceAnalysis", return_value=analyzer) as construct,
              mock.patch.object(face_util, "bind_instance_nms"),
              mock.patch.object(face_util, "_guard_aux_models"),
              mock.patch.object(face_util, "_offload_aux_models"),
              mock.patch.object(face_util, "_graph_bundle_models"),
              mock.patch.object(face_util, "_probe_analyser"),
              mock.patch("roop.trt_health.guard_session", side_effect=lambda session: session)):
            result = face_util._build_face_analyser()

        assert result is analyzer
        assert analyzer._roop_admitted_embedding_space_id == default_spec.embedding_space_id
        assert {Path(call.args[0]).name for call in admission.call_args_list} == set(files)
        assert admission.call_count == len(files)
        assert construct.call_count == 1
        construct.assert_called_once_with(
            name="buffalo_l", root=str(root), providers=["CPUExecutionProvider"],
            allowed_modules=face_util.roop.globals.g_desired_face_analysis,
            sess_options=mock.ANY,
        )
        analyzer.prepare.assert_called_once()


def test_buffalo_bundle_stops_before_faceanalysis_when_recognizer_is_not_admitted():
    with tempfile.TemporaryDirectory(dir=APP) as directory:
        root = Path(directory)
        bundle = root / "models" / "buffalo_l"
        bundle.mkdir(parents=True)
        detector = bundle / "det_10g.onnx"
        recognizer = bundle / "w600k_r50.onnx"
        detector.write_bytes(b"synthetic detector bytes")
        recognizer.write_bytes(b"synthetic recognition bytes")
        calls = []

        def admit(path):
            calls.append(Path(path).name)
            if Path(path).name == recognizer.name:
                raise model_integrity.DownloadError("synthetic recognizer denial")
            return str(path)

        def build(constructor, providers, **_kwargs):
            return constructor(providers), providers

        with (mock.patch.object(face_util, "resolve_relative_path", return_value=str(root)),
              mock.patch.object(model_integrity, "require_admitted_model_file", side_effect=admit),
              mock.patch.object(face_util, "_face_analysis_providers", return_value=["CPUExecutionProvider"]),
              mock.patch.object(face_util, "providers_for",
                                return_value=(["CPUExecutionProvider"], "fp32")),
              mock.patch.object(face_util, "build_session_with_fallback", side_effect=build),
              mock.patch.object(face_util.insightface.app, "FaceAnalysis") as construct):
            try:
                face_util._build_face_analyser()
            except model_integrity.DownloadError as exc:
                assert "synthetic recognizer denial" in str(exc)
            else:
                raise AssertionError("unadmitted recognizer must block FaceAnalysis construction")

        assert calls == [detector.name, recognizer.name]
        construct.assert_not_called()


def test_faceanalysis_model_router_uses_the_admitted_path():
    from insightface.model_zoo import model_zoo

    model_path = "G:/models/original.onnx"
    admitted_path = "G:/models/content-addressed.onnx"
    session = object()
    chains = {}
    with (mock.patch.object(model_integrity, "require_admitted_model_file",
                            return_value=admitted_path) as admit,
          mock.patch.object(face_util, "bundle_member_providers", return_value=None),
          mock.patch.object(model_zoo, "get_model", return_value=session) as build):
        with face_util._per_model_precision(chains):
            assert model_zoo.get_model(model_path, providers=["CPUExecutionProvider"]) is session

    admit.assert_called_once_with(model_path)
    build.assert_called_once_with(admitted_path, providers=["CPUExecutionProvider"])
    assert list(chains.values()) == [["CPUExecutionProvider"]]


def test_faceanalysis_model_router_does_not_call_original_when_admission_fails():
    from insightface.model_zoo import model_zoo

    model_path = "G:/models/unadmitted.onnx"
    chains = {}
    with (mock.patch.object(model_integrity, "require_admitted_model_file",
                            side_effect=model_integrity.DownloadError("synthetic model denial")) as admit,
          mock.patch.object(model_zoo, "get_model", return_value=object()) as original):
        with face_util._per_model_precision(chains):
            try:
                model_zoo.get_model(model_path, providers=["CPUExecutionProvider"])
            except model_integrity.DownloadError as exc:
                assert "synthetic model denial" in str(exc)
            else:
                raise AssertionError("unadmitted model must be denied by the router")

    admit.assert_called_once_with(model_path)
    original.assert_not_called()
    assert chains == {}



def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
