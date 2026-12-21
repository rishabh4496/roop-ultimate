"""P1B admission checks for legacy frame and ONNX swapper load entrypoints."""

import hashlib
import tempfile
from pathlib import Path
from unittest import mock

import pytest

from roop import artifact_registry, model_integrity
from roop.processors.frame import face_swapper, onnx_swappers

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parent


@pytest.fixture
def existing_model(tmp_path):
    path = tmp_path / "unadmitted.onnx"
    path.write_bytes(b"synthetic model")
    return path


@pytest.mark.parametrize(
    "loader,session_attr",
    [
        (face_swapper.get_face_swapper, "FACE_SWAPPER"),
        (face_swapper.get_face_occluder, "FACE_OCCLUDER"),
    ],
)
def test_existing_legacy_model_is_denied_before_session(loader, session_attr,
                                                        existing_model, monkeypatch):
    monkeypatch.setattr(face_swapper, session_attr, None)
    monkeypatch.setattr(face_swapper, "_find_model_file", lambda _name: str(existing_model))
    error = model_integrity.DownloadError("model path is not uniquely admitted")
    with (mock.patch.object(model_integrity, "require_admitted_model_file",
                            side_effect=error) as admit,
          mock.patch("roop.strict_session.create_strictly_accelerated_session") as build):
        with pytest.raises(model_integrity.DownloadError, match="not uniquely admitted"):
            loader()
    admit.assert_called_once_with(str(existing_model))
    build.assert_not_called()


def test_admitted_legacy_swapper_uses_canonical_path_for_session(existing_model, monkeypatch):
    canonical_path = str(existing_model.with_name("canonical-inswapper.onnx"))
    session = object()
    monkeypatch.setattr(face_swapper, "FACE_SWAPPER", None)
    monkeypatch.setattr(face_swapper, "FACE_SWAPPER_IO", None)
    monkeypatch.setattr(face_swapper, "CudaOrtIOBinding", None, raising=False)
    monkeypatch.setattr(face_swapper, "_find_model_file", lambda _name: str(existing_model))
    with (mock.patch.object(model_integrity, "require_admitted_model_file",
                            return_value=canonical_path) as admit,
          mock.patch("roop.strict_session.create_strictly_accelerated_session",
                     return_value=session) as build):
        assert face_swapper.get_face_swapper() is session
    admit.assert_called_once_with(str(existing_model))
    assert build.call_args.args[0] == canonical_path


def test_onnx_swapper_denies_unregistered_model_before_inspection_or_session(existing_model):
    with (mock.patch.object(model_integrity, "require_admitted_model_file",
                            side_effect=model_integrity.DownloadError("blocked")) as admit,
          mock.patch.object(onnx_swappers, "inspect_onnx_topology") as inspect,
          mock.patch("onnxruntime.InferenceSession") as build):
        with pytest.raises(model_integrity.DownloadError, match="blocked"):
            onnx_swappers.HyperSwapSwapper().initialize_session(str(existing_model), "cpu")
    admit.assert_called_once_with(str(existing_model))
    inspect.assert_not_called()
    build.assert_not_called()


def test_missing_required_legacy_swapper_does_not_return_as_a_success(monkeypatch, tmp_path):
    missing = tmp_path / "missing-inswapper.onnx"
    monkeypatch.setattr(face_swapper, "FACE_SWAPPER", None)
    monkeypatch.setattr(face_swapper, "_find_model_file", lambda _name: str(missing))
    with (mock.patch.object(face_swapper, "conditional_download"),
          mock.patch.object(model_integrity, "require_admitted_model_file") as admit):
        with pytest.raises(FileNotFoundError, match="face swapper model is unavailable"):
            face_swapper.get_face_swapper()
    admit.assert_not_called()


def test_converter_is_admitted_before_primary_session_build(tmp_path):
    model = tmp_path / "model.onnx"
    converter = tmp_path / "converter.onnx"
    model.write_bytes(b"model")
    converter.write_bytes(b"converter")
    blocked = model_integrity.DownloadError("converter blocked")
    with (mock.patch.object(model_integrity, "require_admitted_model_file",
                            side_effect=[str(model), blocked]) as admit,
          mock.patch.object(onnx_swappers, "inspect_onnx_topology") as inspect,
          mock.patch("onnxruntime.InferenceSession") as build,
          mock.patch("roop.strict_session.create_strictly_accelerated_session") as strict_build):
        with pytest.raises(model_integrity.DownloadError, match="converter blocked"):
            onnx_swappers.HiFiFaceSwapper().initialize_session(
                str(model), "cpu", converter_path=str(converter))
    assert admit.call_args_list == [mock.call(str(model)), mock.call(str(converter))]
    inspect.assert_not_called()
    build.assert_not_called()
    strict_build.assert_not_called()


def test_optional_hififace_mask_is_admitted_before_primary_session_build(existing_model):
    with (mock.patch.object(model_integrity, "require_admitted_model_file",
                            side_effect=model_integrity.DownloadError("mask blocked")) as admit,
          mock.patch.object(onnx_swappers.OnnxSpecSwapper, "initialize_session") as base,
          mock.patch("onnxruntime.InferenceSession") as build):
        with pytest.raises(model_integrity.DownloadError, match="mask blocked"):
            onnx_swappers.HiFiFaceSwapper().initialize_session(
                "unused-main-model.onnx", "cpu", parser_path=str(existing_model))
    admit.assert_called_once_with(str(existing_model))
    base.assert_not_called()
    build.assert_not_called()


def test_tampered_model_bytes_are_rejected_by_shared_admission():
    original = b"good"
    with tempfile.TemporaryDirectory(dir=APP) as directory:
        existing_model = Path(directory) / "tampered.onnx"
        existing_model.write_bytes(b"evil")
        relative = existing_model.resolve().relative_to(ROOT).as_posix()
        record = {
            "path": relative,
            "expected_size_bytes": len(original),
            "sha256": hashlib.sha256(original).hexdigest(),
            "size_status": "VERIFIED",
            "hash_status": "VERIFIED",
        }
        with (mock.patch.object(artifact_registry, "load_registry", return_value={"fixture": record}),
              mock.patch.object(artifact_registry, "is_admitted_path", return_value=True),
              mock.patch.object(onnx_swappers, "inspect_onnx_topology") as inspect,
              mock.patch("onnxruntime.InferenceSession") as build):
            with pytest.raises(model_integrity.DownloadError, match="do not match"):
                onnx_swappers.HyperSwapSwapper().initialize_session(str(existing_model), "cpu")
    inspect.assert_not_called()
    build.assert_not_called()


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
