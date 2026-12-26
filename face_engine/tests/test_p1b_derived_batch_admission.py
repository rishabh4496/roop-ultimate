"""P1B admission tests for process-local ONNX derivatives."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper

from face_engine.core.config import EngineConfig, Provider
from face_engine.core.execution import ExecutionEngine, ExecutionError
from face_engine.core.registry import ModelRegistry, ModelSpec, ModelTask, ModelUnavailableError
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


def test_batch_derivative_accepts_aliases_for_the_same_pinned_zoo_artifact(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "models" / "identity.onnx"
    payload = _write_identity_model(source)
    digest = hashlib.sha256(payload).hexdigest()
    from face_engine.models import zoo

    specs = [ModelSpec(name=name, task=ModelTask.DETECTION, filename=source.name,
                       sha256=digest, size=len(payload))
             for name in ("identity_primary", "identity_alias")]
    monkeypatch.setattr(zoo, "MODEL_ZOO", {spec.name: spec for spec in specs})
    rights = tmp_path / "owner-rights.json"
    rights.write_text(json.dumps({
        "schema": "roop.owner_local_rights.v1",
        "approved_by": "owner",
        "scope": "local_machine_only_not_for_release",
        "artifacts": [{"path": "models/identity.onnx", "sha256": digest,
                       "size": len(payload)}],
    }), encoding="utf-8")
    monkeypatch.setenv("ROOP_OWNER_LOCAL_RIGHTS", str(rights))

    derived = onnx_batch.batched_model(source)

    assert derived is not None
    assert onnx_batch.admitted_derived_source(derived) == (
        source.resolve(), digest, onnx_batch._sha256(derived))


@pytest.mark.parametrize("denied", [
    {"identity_alias"},
    {"identity_primary", "identity_alias"},
])
def test_batch_derivative_requires_every_matching_alias_to_be_admitted(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, denied: set[str]) -> None:
    source = tmp_path / "models" / "identity.onnx"
    payload = _write_identity_model(source)
    digest = hashlib.sha256(payload).hexdigest()
    specs = [ModelSpec(name=name, task=ModelTask.DETECTION, filename=source.name,
                       sha256=digest, size=len(payload))
             for name in ("identity_primary", "identity_alias")]
    calls: list[str] = []

    class Registry:
        def __iter__(self):
            return iter(specs)

        def local_path(self, _name: str) -> Path:
            return source

        def ensure(self, name: str, *, show_progress: bool = True) -> Path:
            calls.append(name)
            if name in denied:
                raise ModelUnavailableError(f"{name} is not admitted")
            return source

    from face_engine.models import zoo

    monkeypatch.setattr(zoo, "build_default_registry", lambda *_args: Registry())

    with pytest.raises(ModelUnavailableError, match="not admitted"):
        onnx_batch._admitted_source(source)
    assert calls == ["identity_primary", "identity_alias"]


def test_batch_derivative_rejects_aliases_with_conflicting_pinned_bytes(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "models" / "identity.onnx"
    payload = _write_identity_model(source)
    digest = hashlib.sha256(payload).hexdigest()
    specs = [ModelSpec(name="identity_primary", task=ModelTask.DETECTION,
                       filename=source.name, sha256=digest, size=len(payload)),
             ModelSpec(name="identity_alias", task=ModelTask.DETECTION,
                       filename=source.name, sha256="0" * 64, size=len(payload))]
    calls: list[str] = []

    class Registry:
        def __iter__(self):
            return iter(specs)

        def local_path(self, _name: str) -> Path:
            return source

        def ensure(self, name: str, *, show_progress: bool = True) -> Path:
            calls.append(name)
            return source

    from face_engine.models import zoo

    monkeypatch.setattr(zoo, "build_default_registry", lambda *_args: Registry())

    with pytest.raises(RuntimeError, match="not an exact FaceEngine zoo artifact"):
        onnx_batch._admitted_source(source)
    assert calls == []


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

