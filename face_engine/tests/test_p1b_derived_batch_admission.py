"""P1B admission tests for process-local ONNX derivatives."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper

from face_engine.core.config import EngineConfig, Provider
from face_engine.core.execution import ExecutionEngine, ExecutionError
from face_engine.core.registry import ModelRegistry, ModelSpec, ModelTask
from face_engine.utils import onnx_batch


def _write_identity_model(path: Path) -> bytes:
    graph = helper.make_graph(
        [helper.make_node("Identity", ["input"], ["output"])], "batch-admission-test",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 1])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 1])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(path))
    return path.read_bytes()


def _engine(models_dir: Path, path: Path, payload: bytes,
            monkeypatch: pytest.MonkeyPatch) -> ExecutionEngine:
    spec = ModelSpec(
        name="synthetic_identity", task=ModelTask.DETECTION,
        filename=path.name, sha256=hashlib.sha256(payload).hexdigest(), size=len(payload),
    )
    monkeypatch.setattr(ModelRegistry, "_strict_free_admission",
                        staticmethod(lambda _spec: (True, "explicit test-only synthetic grant")))
    engine = ExecutionEngine(EngineConfig(
        models_dir=models_dir, providers=[Provider.CPU], register_gpu_dlls=False))
    engine._admission_registry = ModelRegistry(models_dir, [spec])
    return engine


def test_batch_derivative_runs_only_with_process_held_source_and_byte_provenance(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "models" / "identity.onnx"
    payload = _write_identity_model(source)
    legacy = source.with_name("identity.batch.onnx")
    legacy.write_bytes(b"owner file that must remain untouched")
    legacy_sidecar = legacy.with_suffix(legacy.suffix + ".derived.json")
    legacy_sidecar.write_text('{"source":"identity.onnx","ok":true}', encoding="utf-8")
    monkeypatch.setattr(onnx_batch, "_admitted_source", lambda path: Path(path).resolve())

    derived = onnx_batch.batched_model(source)
    assert derived is not None
    assert derived != legacy
    assert legacy.read_bytes() == b"owner file that must remain untouched"
    assert legacy_sidecar.exists()

    handle = _engine(source.parent, source, payload, monkeypatch).get_session(
        derived, providers=[Provider.CPU])
    values = np.array([[2.0], [-3.0], [4.5]], dtype=np.float32)
    np.testing.assert_array_equal(handle.run({"input": values})[0], values)


def test_named_spatial_derivative_uses_the_same_admission_path(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "models" / "identity.onnx"
    payload = _write_identity_model(source)
    monkeypatch.setattr(onnx_batch, "_admitted_source", lambda path: Path(path).resolve())

    derived = onnx_batch.named_spatial_dims(source)
    handle = _engine(source.parent, source, payload, monkeypatch).get_session(
        derived, providers=[Provider.CPU])
    values = np.array([[6.0]], dtype=np.float32)
    np.testing.assert_array_equal(handle.run({"input": values})[0], values)


def test_same_size_mtime_derived_cache_tamper_is_rejected_before_ort(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "models" / "identity.onnx"
    payload = _write_identity_model(source)
    monkeypatch.setattr(onnx_batch, "_admitted_source", lambda path: Path(path).resolve())
    derived = onnx_batch.batched_model(source)
    assert derived is not None
    stat = derived.stat()
    bytes_ = bytearray(derived.read_bytes())
    bytes_[0] ^= 0xFF
    derived.write_bytes(bytes(bytes_))
    os.utime(derived, ns=(stat.st_atime_ns, stat.st_mtime_ns))

    calls: list[object] = []

    def forbidden_ort(*args: object, **kwargs: object) -> None:
        calls.append((args, kwargs))
        pytest.fail("tampered derived bytes must not reach ONNX Runtime")

    monkeypatch.setattr(ort, "InferenceSession", forbidden_ort)
    engine = _engine(source.parent, source, payload, monkeypatch)
    with pytest.raises(ExecutionError, match="not an exact FaceEngine zoo artifact"):
        engine.get_session(derived, providers=[Provider.CPU])
    assert calls == []


def test_derivation_requires_admitted_source_before_parsing(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "models" / "unadmitted.onnx"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"not an admitted ONNX model")
    monkeypatch.setattr(onnx_batch, "_admitted_source",
                        lambda _path: (_ for _ in ()).throw(RuntimeError("blocked synthetic source")))
    with pytest.raises(RuntimeError, match="blocked synthetic source"):
        onnx_batch.batched_model(source)

