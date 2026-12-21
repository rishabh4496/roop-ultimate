"""P1B admission checks for public TensorRT model loaders."""

import hashlib
import importlib
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parent
sys.path.insert(0, str(APP))

from roop import artifact_registry, model_integrity  # noqa: E402


def _admitted_fixture(monkeypatch, path, expected):
    record = {
        "path": Path(path).relative_to(ROOT).as_posix(),
        "expected_size_bytes": len(expected),
        "sha256": hashlib.sha256(expected).hexdigest(),
        "size_status": "VERIFIED",
        "hash_status": "VERIFIED",
    }
    monkeypatch.setattr(artifact_registry, "load_registry", lambda: {"fixture": record})
    monkeypatch.setattr(artifact_registry, "is_admitted_path", lambda _path: True)


def _gpen_loader(path):
    module = importlib.import_module("roop.processors.face_enhancer")
    enhancer = object.__new__(module.GPENEnhancer)
    enhancer.model_path = str(path)
    enhancer.engine = None
    return module, enhancer.initialize


def test_gpen_denies_before_tensorrt_session(monkeypatch, tmp_path):
    path = tmp_path / "gpen.onnx"
    path.write_bytes(b"unregistered")
    module, initialize = _gpen_loader(path)
    with mock.patch.object(
        model_integrity, "require_admitted_model_file",
        side_effect=model_integrity.DownloadError("blocked"),
    ), mock.patch.object(module, "TensorRTInferenceSession") as build:
        with pytest.raises(model_integrity.DownloadError, match="blocked"):
            initialize()
    build.assert_not_called()


def test_gpen_rehashes_existing_file_before_tensorrt_session(monkeypatch):
    with tempfile.TemporaryDirectory(dir=APP) as directory:
        path = Path(directory) / "fixture.onnx"
        expected = b"admitted model"
        path.write_bytes(expected)
        _admitted_fixture(monkeypatch, path, expected)
        path.write_bytes(b"rejected model")  # same length; the digest must be checked
        module, initialize = _gpen_loader(path)
        with mock.patch.object(module, "TensorRTInferenceSession") as build:
            with pytest.raises(model_integrity.DownloadError, match="SHA256"):
                initialize()
        build.assert_not_called()


def test_tensorrt_swapper_denies_before_conversion_or_session():
    module = importlib.import_module("roop.processors.face_swapper")
    with mock.patch.object(
        model_integrity, "require_admitted_model_file",
        side_effect=model_integrity.DownloadError("blocked"),
    ), mock.patch.object(module, "_dynamic_model_copy") as convert, \
         mock.patch.object(module, "TensorRTInferenceSession") as build:
        with pytest.raises(model_integrity.DownloadError, match="blocked"):
            module.TensorRTFaceSwapper("unregistered.onnx")
    convert.assert_not_called()
    build.assert_not_called()


def test_tensorrt_swapper_rehashes_model_before_conversion_or_session(monkeypatch):
    module = importlib.import_module("roop.processors.face_swapper")
    with tempfile.TemporaryDirectory(dir=APP) as directory:
        path = Path(directory) / "fixture.onnx"
        expected = b"admitted swap model"
        path.write_bytes(expected)
        _admitted_fixture(monkeypatch, path, expected)
        path.write_bytes(b"modified swap model")  # same length; the digest must be checked
        with mock.patch.object(module, "_dynamic_model_copy") as convert, \
             mock.patch.object(module, "TensorRTInferenceSession") as build:
            with pytest.raises(model_integrity.DownloadError, match="SHA256"):
                module.TensorRTFaceSwapper(str(path))
        convert.assert_not_called()
        build.assert_not_called()


def test_tensorrt_swapper_does_not_reuse_untrusted_stage3_cache(monkeypatch):
    module = importlib.import_module("roop.processors.face_swapper")
    with tempfile.TemporaryDirectory(dir=APP) as directory:
        path = Path(directory) / "fixture.onnx"
        expected = b"admitted swap model"
        path.write_bytes(expected)
        _admitted_fixture(monkeypatch, path, expected)
        old_cache = path.parent / ".stage3" / "fixture.batch.onnx"
        old_cache.parent.mkdir()
        old_cache.write_bytes(b"untrusted cached graph")

        generated = b"fresh graph from admitted model"
        fake_onnx = SimpleNamespace(
            load=mock.Mock(return_value=SimpleNamespace(
                graph=SimpleNamespace(input=[], output=[], initializer=[], node=[])
            )),
            save=mock.Mock(side_effect=lambda _model, destination: Path(destination).write_bytes(generated)),
        )
        inference = SimpleNamespace(
            io_binding=lambda: object(),
            get_inputs=lambda: [
                SimpleNamespace(name="target", shape=[None, 3, 128, 128]),
                SimpleNamespace(name="source", shape=[None, 512]),
            ],
            get_outputs=lambda: [SimpleNamespace(name="output")],
        )
        engine = SimpleNamespace(get_session=lambda: inference)
        monkeypatch.setitem(sys.modules, "onnx", fake_onnx)
        monkeypatch.setattr(module, "_static_batch", lambda _path: True)
        monkeypatch.setattr(
            module, "torch",
            SimpleNamespace(device=lambda value: value,
                            cuda=SimpleNamespace(is_available=lambda: True)),
        )
        monkeypatch.setenv("ROOP_TRT_RELAX_STATIC_BATCH", "1")

        with mock.patch.object(module, "TensorRTInferenceSession", return_value=engine) as build:
            swapper = module.TensorRTFaceSwapper(str(path))
        opened_path = Path(build.call_args.kwargs["model_path"])
        assert opened_path == Path(swapper.model_path)
        assert opened_path != old_cache
        assert opened_path.read_bytes() == generated
        assert old_cache.read_bytes() == b"untrusted cached graph"
        fake_onnx.load.assert_called_once_with(str(path), load_external_data=False)

        swapper.close()
        assert not opened_path.exists()
        assert old_cache.read_bytes() == b"untrusted cached graph"


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
