"""P1B tests for direct benchmark and diagnostic ONNX session builders."""

from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from roop import bench, inference_optimizer, model_integrity, optimized_processor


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


def test_inference_optimizer_rejects_unadmitted_model_before_ort(tmp_path, monkeypatch):
    model_path = tmp_path / "model.onnx"
    model_path.write_bytes(b"synthetic model")
    session = mock.Mock()
    fake_ort = SimpleNamespace(
        SessionOptions=lambda: SimpleNamespace(graph_optimization_level=None),
        GraphOptimizationLevel=SimpleNamespace(ORT_ENABLE_ALL=1),
        InferenceSession=session,
    )
    monkeypatch.setattr(inference_optimizer, "ort", fake_ort)
    monkeypatch.setattr(model_integrity, "require_admitted_model_file", _deny)
    metadata = inference_optimizer.ModelAuditMetadata(
        name="model.onnx",
        category=inference_optimizer.ModelCategory.SWAPPER,
        path=Path(model_path),
        file_size_bytes=model_path.stat().st_size,
        sha256="0" * 64,
        input_names=["input"],
        output_names=["output"],
        input_shapes={"input": (1, 1)},
        is_static=True,
        has_dynamic_batch=False,
        has_dynamic_spatial=False,
        is_small_model=True,
    )
    benchmarker = object.__new__(inference_optimizer.InferenceRuntimeBenchmarker)
    benchmarker.device_id = 0
    benchmarker.warmup_runs = 1
    benchmarker.measured_runs = 1

    result = benchmarker.benchmark_mode(metadata, inference_optimizer.ExecutionMode.CPU)

    assert not result.success
    assert "not uniquely admitted" in result.error
    session.assert_not_called()


def test_inference_optimizer_rejects_unadmitted_model_before_audit_or_ort(tmp_path, monkeypatch):
    model_path = tmp_path / "model.onnx"
    model_path.write_bytes(b"synthetic model")
    audit = mock.Mock()
    session = mock.Mock()
    monkeypatch.setattr(inference_optimizer, "audit_model_onnx", audit)
    monkeypatch.setattr(
        inference_optimizer,
        "ort",
        SimpleNamespace(InferenceSession=session),
    )
    monkeypatch.setattr(model_integrity, "require_admitted_model_file", _deny)
    benchmarker = object.__new__(inference_optimizer.InferenceRuntimeBenchmarker)

    try:
        benchmarker.audit_and_benchmark(model_path)
    except RuntimeError as exc:
        assert "not uniquely admitted" in str(exc)
    else:
        raise AssertionError("unadmitted diagnostic model was accepted")

    audit.assert_not_called()
    session.assert_not_called()


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
