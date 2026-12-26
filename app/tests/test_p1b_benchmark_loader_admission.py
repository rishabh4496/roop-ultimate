"""P1B tests for direct benchmark and diagnostic ONNX session builders."""

from types import SimpleNamespace
from unittest import mock

from roop import bench, model_integrity, optimized_processor


def _deny(path):
    raise RuntimeError("model path is not uniquely admitted for STRICT_FREE use")


def test_pipeline_benchmark_rejects_unadmitted_model_before_ort(monkeypatch):
    stage = SimpleNamespace(path="unadmitted.onnx", providers=["CPUExecutionProvider"], batch_relax=False)
    session = mock.Mock()
    monkeypatch.setattr(bench.onnxruntime, "InferenceSession", session)
    monkeypatch.setattr(model_integrity, "require_admitted_model_file", _deny)

    try:
        bench._build_session(stage)
    except RuntimeError as exc:
        assert "not uniquely admitted" in str(exc)
    else:
        raise AssertionError("unadmitted pipeline benchmark model was accepted")

    session.assert_not_called()


def test_diagnostic_session_builder_rejects_unadmitted_model_before_ort(monkeypatch):
    session = mock.Mock()
    fake_ort = SimpleNamespace(
        SessionOptions=mock.Mock(return_value=object()),
        GraphOptimizationLevel=SimpleNamespace(ORT_ENABLE_ALL=1),
        InferenceSession=session,
    )
    monkeypatch.setattr(optimized_processor, "ort", fake_ort)
    monkeypatch.setattr(model_integrity, "require_admitted_model_file", _deny)

    try:
        optimized_processor.create_onnx_session("unadmitted.onnx", ["CPUExecutionProvider"])
    except RuntimeError as exc:
        assert "not uniquely admitted" in str(exc)
    else:
        raise AssertionError("unadmitted diagnostic model was accepted")

    session.assert_not_called()


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
