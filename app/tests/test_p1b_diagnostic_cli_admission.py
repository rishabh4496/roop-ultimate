"""P1B tests ensuring developer diagnostic CLIs and TRT builder fail closed before ORT."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from roop import model_integrity, trt_session_builder

APP_ROOT = Path(__file__).resolve().parents[1]


def _deny(_path):
    raise RuntimeError("model path is not uniquely admitted for STRICT_FREE use")


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def test_trt_session_builder_rejects_unadmitted_model_before_ort(tmp_path, monkeypatch):
    model = tmp_path / "m.onnx"
    model.write_bytes(b"synthetic")
    session = mock.Mock()
    fake_ort = SimpleNamespace(
        InferenceSession=session,
        SessionOptions=lambda: SimpleNamespace(
            graph_optimization_level=None,
            add_session_config_entry=lambda *_a, **_k: None,
        ),
        GraphOptimizationLevel=SimpleNamespace(ORT_ENABLE_ALL=1),
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    monkeypatch.setattr("roop.ort_support.available_providers", lambda: ["TensorrtExecutionProvider"])
    monkeypatch.setattr(model_integrity, "require_admitted_model_file", _deny)

    with pytest.raises(RuntimeError, match="not uniquely admitted"):
        trt_session_builder.build_tensorrt_session(model)

    session.assert_not_called()


def test_benchmark_speed_rejects_unadmitted_model_before_ort(tmp_path, monkeypatch):
    model = tmp_path / "m.onnx"
    model.write_bytes(b"synthetic")
    mod = _load_module("p1b_benchmark_speed_test", APP_ROOT / "benchmark_speed.py")
    session = mock.Mock()
    monkeypatch.setattr(mod.ort, "InferenceSession", session)
    monkeypatch.setattr(model_integrity, "require_admitted_model_file", _deny)
    monkeypatch.setattr(sys, "argv", ["benchmark_speed.py", "--model", str(model)])

    with pytest.raises(RuntimeError, match="not uniquely admitted"):
        mod.main()

    session.assert_not_called()


def test_trt_quant_rejects_unadmitted_model_and_forged_sidecar(tmp_path, monkeypatch):
    import hashlib
    import json
    from roop import trt_quant

    model = tmp_path / "m.onnx"
    model.write_bytes(b"synthetic")
    engine = tmp_path / "m.fp16.engine"
    engine.write_bytes(b"forged-engine")
    engine.with_suffix(".engine.json").write_text(
        json.dumps({"sha256": hashlib.sha256(b"forged-engine").hexdigest(), "identity": {}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(model_integrity, "require_admitted_model_file", _deny)
    with pytest.raises(RuntimeError, match="not uniquely admitted"):
        trt_quant.ensure_engine(model, tier="fp16")

    fake_trt = SimpleNamespace(Runtime=mock.Mock(), Logger=SimpleNamespace(ERROR=0, WARNING=0))
    monkeypatch.setitem(sys.modules, "tensorrt", fake_trt)
    monkeypatch.setattr(trt_quant, "TRUSTED_QUANT_RECEIPTS", {})
    with pytest.raises(trt_quant.QuantizationError, match="no independent trusted build receipt"):
        trt_quant.NativeTRTRunner(engine)
    with pytest.raises(trt_quant.QuantizationError, match="no independent trusted build receipt"):
        trt_quant.engine_precision_summary(engine)
    fake_trt.Runtime.assert_not_called()


def test_stage5b_grader_loads_only_admitted_models_no_faceanalysis_glob(monkeypatch):
    mod = _load_module("p1b_stage5b_gate_test", APP_ROOT / "tools" / "stage5b_expression_gate.py")
    session = mock.Mock()
    get_model = mock.Mock()
    fake_ort = SimpleNamespace(InferenceSession=session)
    fake_if = SimpleNamespace(model_zoo=SimpleNamespace(get_model=get_model))
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    monkeypatch.setitem(sys.modules, "insightface", fake_if)
    monkeypatch.setattr(model_integrity, "require_admitted_model_file", _deny)

    with pytest.raises(RuntimeError, match="not uniquely admitted"):
        mod.Grader()

    session.assert_not_called()
    get_model.assert_not_called()
    src = (APP_ROOT / "tools" / "stage5b_expression_gate.py").read_text(encoding="utf-8")
    assert "FaceAnalysis(" not in src


def test_stage3_trt_parity_gate_uses_admitted_path_for_ort_and_trt_quant():
    src = (APP_ROOT / "tools" / "stage3_trt_parity_gate.py").read_text(encoding="utf-8")
    assert "trt_quant.ensure_engine(admitted_model_path" in src
    assert "ort.InferenceSession(admitted_model_path" in src
    assert "ort.InferenceSession(model_path" not in src
    assert "trt_quant.ensure_engine(model_path" not in src


def test_hardlinked_oversized_part_fails_fast_without_unlink(tmp_path, monkeypatch):
    import os
    dest = tmp_path / "m.onnx"
    victim = tmp_path / "outside.bin"
    victim.write_bytes(b"x" * 2048)
    part = tmp_path / "m.onnx.part"
    try:
        os.link(victim, part)
    except (OSError, NotImplementedError):
        pytest.skip("hardlink creation unavailable")
    with pytest.raises(model_integrity.DownloadError, match="unsafe partial model file"):
        model_integrity.download_resumable(
            "https://example.com/m.onnx", str(dest),
            expected_size=64, expected_sha256="0" * 64,
            opener=mock.Mock(),
        )
    assert part.exists()
    assert victim.read_bytes() == b"x" * 2048


def test_bench_stages_guards_raw_path_before_ort():
    src = (APP_ROOT / "tools" / "bench_stages.py").read_text(encoding="utf-8")
    guard_idx = src.index("require_admitted_model_file(path)")
    ort_idx = src.index("onnxruntime.InferenceSession(admitted")
    assert guard_idx < ort_idx
    assert "onnxruntime.InferenceSession(path" not in src


def test_verify_trt_fps_uses_guarded_trt_session_builder():
    src = (APP_ROOT / "verify_trt_fps.py").read_text(encoding="utf-8")
    assert "build_tensorrt_session(model" in src
    assert "InferenceSession(" not in src


def test_trt_quant_admitted_bytes_pins_source_sha256(tmp_path):
    import hashlib
    from roop import trt_quant

    source = tmp_path / "m.onnx"
    engine = tmp_path / "m.fp16.engine"
    source_bytes, engine_bytes = b"source-onnx", b"quant-engine"
    source.write_bytes(source_bytes)
    engine.write_bytes(engine_bytes)
    engine_sha = hashlib.sha256(engine_bytes).hexdigest()
    source_sha = hashlib.sha256(source_bytes).hexdigest()

    assert trt_quant.TRUSTED_QUANT_RECEIPTS == {}
    with pytest.raises(trt_quant.QuantizationError, match="no independent trusted build receipt"):
        trt_quant._admitted_quant_engine_bytes(engine, source_path=source)
    with pytest.raises(trt_quant.QuantizationError, match="lacks pinned source SHA-256"):
        trt_quant._admitted_quant_engine_bytes(
            engine, source_path=source, trusted_receipt={"engine_sha256": engine_sha},
        )
    with pytest.raises(trt_quant.QuantizationError, match="no source path was provided"):
        trt_quant._admitted_quant_engine_bytes(
            engine, trusted_receipt={"engine_sha256": engine_sha, "source_sha256": source_sha},
        )
    with pytest.raises(trt_quant.QuantizationError, match="different ONNX bytes"):
        trt_quant._admitted_quant_engine_bytes(
            engine,
            source_path=source,
            trusted_receipt={"engine_sha256": engine_sha, "source_sha256": "0" * 64},
        )
    assert trt_quant._admitted_quant_engine_bytes(
        engine,
        source_path=source,
        trusted_receipt={"engine_sha256": engine_sha, "source_sha256": source_sha},
    ) == engine_bytes


def test_trt_quant_source_binding_is_mandatory(tmp_path):
    import hashlib
    from roop import trt_quant

    engine = tmp_path / "m.fp16.engine"
    engine.write_bytes(b"quant-engine")
    receipt = {"engine_sha256": hashlib.sha256(b"quant-engine").hexdigest()}
    # An engine hash alone is not enough: the source ONNX digest must be pinned and checked.
    with pytest.raises(trt_quant.QuantizationError, match="lacks pinned source SHA-256"):
        trt_quant._admitted_quant_engine_bytes(engine, trusted_receipt=receipt)


def test_read_model_input_shapes_admits_before_any_parser(monkeypatch, tmp_path):
    from roop import model_integrity, trt_session_builder as tsb

    model = tmp_path / "m.onnx"
    model.write_bytes(b"not-an-admitted-model")
    parsed = []
    monkeypatch.setattr(model_integrity, "require_admitted_model_file", _deny)
    fake_onnx = SimpleNamespace(load=lambda *a, **k: parsed.append(a) or None)
    monkeypatch.setitem(sys.modules, "onnx", fake_onnx)
    with pytest.raises(tsb.TensorRTSessionError, match="not uniquely admitted"):
        tsb._read_model_input_shapes(model)
    assert parsed == []  # onnx.load never saw the unadmitted bytes


def test_aux_canary_rebuild_admits_the_model_before_any_session(monkeypatch, tmp_path):
    import os
    import onnxruntime
    from roop import aux_canary, face_util

    model_file = str(tmp_path / "w600k_r50.onnx")
    model = SimpleNamespace(model_file=model_file, session=object())
    fa = SimpleNamespace(models={"recognition": model})
    chains = {os.path.normcase(os.path.abspath(model_file)): ["CPUExecutionProvider"]}
    opened = []
    monkeypatch.setattr(model_integrity, "require_admitted_model_file", _deny)
    monkeypatch.setattr(onnxruntime, "InferenceSession", lambda *a, **k: opened.append(a))
    monkeypatch.setattr(aux_canary, "enabled", lambda: True)
    monkeypatch.setattr(aux_canary, "stem_of", lambda _f: "w600k_r50")
    monkeypatch.setitem(aux_canary.SPECS, "w600k_r50", aux_canary.SPECS.get("w600k_r50", object()))
    outcome = []

    def guard(_stem, _session, _file, _chain, build):
        try:
            build(_chain)
        except RuntimeError as error:
            outcome.append(str(error))
        return _session, None, None

    monkeypatch.setattr(aux_canary, "guard", guard)
    face_util._guard_aux_models(fa, chains)
    assert outcome and "not uniquely admitted" in outcome[0]
    assert opened == []  # ORT never saw the unadmitted file


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
