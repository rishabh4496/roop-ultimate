"""P1B session and HybridVideoMasker admission boundaries."""
from __future__ import annotations

import hashlib
import os
import sys
import types
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper

from face_engine.core.config import EngineConfig, Provider
from face_engine.core.execution import ExecutionEngine, ExecutionError
from face_engine.core.registry import ModelRegistry, ModelSpec, ModelTask
from face_engine.pipeline import hybrid_masker
from face_engine.pipeline.hybrid_masker import HybridVideoMasker


def _write_identity_model(path: Path) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    graph = helper.make_graph(
        [helper.make_node("Identity", ["input"], ["output"])], "admission-test",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return path.read_bytes()


def _synthetic_registry(models_dir: Path, payload: bytes) -> ModelRegistry:
    spec = ModelSpec(
        name="synthetic_identity", task=ModelTask.DETECTION,
        filename="synthetic_identity.onnx", sha256=hashlib.sha256(payload).hexdigest(),
        size=len(payload),
    )
    return ModelRegistry(models_dir, [spec])


def test_session_builds_after_synthetic_rights_and_exact_byte_admission(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        request: pytest.FixtureRequest) -> None:
    models_dir = tmp_path / "models"
    model_path = models_dir / "synthetic_identity.onnx"
    payload = _write_identity_model(model_path)
    registry = _synthetic_registry(models_dir, payload)
    monkeypatch.setattr(ModelRegistry, "_strict_free_admission",
                        staticmethod(lambda _spec: (True, "synthetic test grant")))

    engine = ExecutionEngine(EngineConfig(
        models_dir=models_dir, providers=[Provider.CPU], register_gpu_dlls=False))
    request.addfinalizer(engine.close)
    engine._admission_registry = registry

    handle = engine.get_session(model_path, providers=[Provider.CPU])
    assert handle.model_path == model_path.resolve()
    assert handle.primary_provider == Provider.CPU.value
    assert handle.run({"input": np.array([3.0], dtype=np.float32)})[0][0] == 3.0


def test_cached_session_rechecks_rights_before_return(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        request: pytest.FixtureRequest) -> None:
    models_dir = tmp_path / "models"
    model_path = models_dir / "synthetic_identity.onnx"
    payload = _write_identity_model(model_path)
    registry = _synthetic_registry(models_dir, payload)
    monkeypatch.setattr(ModelRegistry, "_strict_free_admission",
                        staticmethod(lambda _spec: (True, "synthetic test grant")))

    engine = ExecutionEngine(EngineConfig(
        models_dir=models_dir, providers=[Provider.CPU], register_gpu_dlls=False))
    request.addfinalizer(engine.close)
    engine._admission_registry = registry
    handle = engine.get_session(model_path, providers=[Provider.CPU])

    monkeypatch.setattr(ModelRegistry, "_strict_free_admission",
                        staticmethod(lambda _spec: (False, "synthetic test revocation")))
    with pytest.raises(ExecutionError, match="blocked by strict-free artifact admission"):
        engine.get_session(model_path, providers=[Provider.CPU])
    assert engine.cached_sessions == [handle]


def test_cached_session_rechecks_same_size_same_mtime_replacement(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        request: pytest.FixtureRequest) -> None:
    models_dir = tmp_path / "models"
    model_path = models_dir / "synthetic_identity.onnx"
    payload = _write_identity_model(model_path)
    registry = _synthetic_registry(models_dir, payload)
    monkeypatch.setattr(ModelRegistry, "_strict_free_admission",
                        staticmethod(lambda _spec: (True, "synthetic test grant")))

    engine = ExecutionEngine(EngineConfig(
        models_dir=models_dir, providers=[Provider.CPU], register_gpu_dlls=False))
    request.addfinalizer(engine.close)
    engine._admission_registry = registry
    handle = engine.get_session(model_path, providers=[Provider.CPU])

    original_stat = model_path.stat()
    replacement = bytes([payload[0] ^ 0xFF]) + payload[1:]
    assert len(replacement) == original_stat.st_size
    model_path.write_bytes(replacement)
    os.utime(model_path, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
    assert model_path.stat().st_size == original_stat.st_size
    assert model_path.stat().st_mtime_ns == original_stat.st_mtime_ns

    calls: list[object] = []

    def forbidden_ort(*args: object, **kwargs: object) -> None:
        calls.append((args, kwargs))
        pytest.fail("a disk replacement must not trigger a second ORT construction for a cached session")

    monkeypatch.setattr(ort, "InferenceSession", forbidden_ort)
    cached = engine.get_session(model_path, providers=[Provider.CPU])
    assert cached is handle
    assert calls == []
    assert engine.cached_sessions == [handle]


def test_session_rejects_same_size_tampered_bytes_before_ort(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    models_dir = tmp_path / "models"
    model_path = models_dir / "synthetic_identity.onnx"
    payload = _write_identity_model(model_path)
    registry = _synthetic_registry(models_dir, payload)
    monkeypatch.setattr(ModelRegistry, "_strict_free_admission",
                        staticmethod(lambda _spec: (True, "synthetic test grant")))
    model_path.write_bytes(bytes([payload[0] ^ 0xFF]) + payload[1:])

    calls: list[object] = []

    def forbidden_ort(*args: object, **kwargs: object) -> None:
        calls.append((args, kwargs))
        pytest.fail("ORT must not receive bytes that fail the pinned digest")

    monkeypatch.setattr(ort, "InferenceSession", forbidden_ort)
    engine = ExecutionEngine(EngineConfig(
        models_dir=models_dir, providers=[Provider.CPU], register_gpu_dlls=False))
    engine._admission_registry = registry

    with pytest.raises(ExecutionError, match="blocked by strict-free artifact admission"):
        engine.get_session(model_path, providers=[Provider.CPU])
    assert calls == []


def test_existing_zoo_file_without_p1a_rights_is_rejected_before_ort(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    models_dir = tmp_path / "models"
    model_path = models_dir / "arcface_w600k_r50.onnx"
    model_path.parent.mkdir(parents=True)
    model_path.write_bytes(b"present but not an admitted model")
    calls: list[object] = []

    def forbidden_ort(*args: object, **kwargs: object) -> None:
        calls.append((args, kwargs))
        pytest.fail("ORT must not receive a locally present, unadmitted model")

    monkeypatch.setattr(ort, "InferenceSession", forbidden_ort)
    engine = ExecutionEngine(EngineConfig(
        models_dir=models_dir, providers=[Provider.CPU], register_gpu_dlls=False))

    with pytest.raises(ExecutionError, match="strict-free artifact admission"):
        engine.get_session(model_path, providers=[Provider.CPU])
    assert calls == []


def test_hybrid_masker_fails_closed_for_unadmitted_xseg_before_ort(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    models_dir = tmp_path / "models"
    model_path = models_dir / "xseg_3.onnx"
    model_path.parent.mkdir(parents=True)
    model_path.write_bytes(b"present but not an admitted XSeg model")
    calls: list[object] = []

    class GuardedZeroCopyEngine:
        def __init__(self) -> None:
            self.engine = ExecutionEngine(EngineConfig(
                models_dir=models_dir, providers=[Provider.CPU], register_gpu_dlls=False))

        def load_session(self, path: Path, **kwargs: object) -> object:
            return self.engine.get_session(path, providers=[Provider.CPU], **kwargs)

    def forbidden_ort(*args: object, **kwargs: object) -> None:
        calls.append((args, kwargs))
        pytest.fail("unadmitted XSeg bytes reached ORT")

    monkeypatch.setattr(hybrid_masker, "ZeroCopyExecutionEngine", GuardedZeroCopyEngine)
    monkeypatch.setattr(ort, "InferenceSession", forbidden_ort)
    masker = HybridVideoMasker(xseg3_path=model_path, device="cpu")

    with pytest.raises(RuntimeError, match="P1A-approved FaceEngine zoo artifact"):
        masker.initialize()
    assert masker._xseg_status.startswith("blocked:")
    assert calls == []


def test_hybrid_masker_does_not_construct_unadmitted_sam2_checkpoint(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    xseg_path = tmp_path / "models" / "xseg_3.onnx"
    sam2_path = tmp_path / "sam2.pt"
    sam2_path.write_bytes(b"present but unadmitted SAM2 checkpoint")
    built: list[object] = []

    sam2_package = types.ModuleType("sam2")
    sam2_package.__path__ = []  # type: ignore[attr-defined]
    sam2_builder = types.ModuleType("sam2.build_sam")

    def build_sam2(*args: object, **kwargs: object) -> object:
        built.append((args, kwargs))
        return object()

    sam2_builder.build_sam2_video_predictor = build_sam2  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sam2", sam2_package)
    monkeypatch.setitem(sys.modules, "sam2.build_sam", sam2_builder)

    class AdmittedXSegEngine:
        def load_session(self, _path: Path, **_kwargs: object) -> object:
            return object()

    monkeypatch.setattr(hybrid_masker, "ZeroCopyExecutionEngine", AdmittedXSegEngine)
    masker = HybridVideoMasker(xseg3_path=xseg_path, sam2_ckpt=sam2_path, device="cpu")
    masker.initialize()

    assert masker._initialized
    assert masker._sam2_predictor is None
    assert "P1A strict-free admission" in masker._sam2_status
    assert built == []
