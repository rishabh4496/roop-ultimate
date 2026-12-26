"""P1B checks for content-bound TensorRT cache sidecars."""

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from face_engine.core import trt_compiler as tc


def _record(path: Path, source: Path, gpu: tc.GpuInfo, *, graph: Path | None = None) -> dict:
    return {
        "ok": True,
        "tensorrt": "10.test",
        "gpu": {"sm": gpu.sm},
        "source": tc._stamp(source),
        "source_sha256": tc._sha256(source),
        "graph": tc._stamp(graph or source),
        "graph_sha256": tc._sha256(graph or source),
        "engine_sha256": tc._sha256(path),
    }


def _trusted(path: Path, source: Path, gpu: tc.GpuInfo, *, graph: Path | None = None) -> dict:
    out = {
        "ok": True,
        "tensorrt": "10.test",
        "gpu_sm": gpu.sm,
        "source_sha256": tc._sha256(source),
        "engine_sha256": tc._sha256(path),
    }
    if graph is not None:
        out["graph_sha256"] = tc._sha256(graph)
    return out


def test_find_and_aot_deny_forged_engine_and_sidecar_pair(tmp_path, monkeypatch):
    source = tmp_path / "xseg_3.onnx"
    source.write_bytes(b"source")
    gpu = tc.GpuInfo(0, "synthetic", "89", 12000)
    engine = tc.engine_path(tc.ENGINE_SPECS["xseg_3"], gpu, "fp16", tmp_path)
    engine.write_bytes(b"original-engine")
    sidecar = engine.with_suffix(".json")
    sidecar.write_text(json.dumps(_record(engine, source, gpu)), encoding="utf-8")
    monkeypatch.setattr(tc, "_trt", lambda: SimpleNamespace(__version__="10.test"))
    monkeypatch.setattr(tc, "discover_gpu", lambda _device_id: gpu)
    monkeypatch.setattr(tc, "ENGINE_DIR", tmp_path)
    monkeypatch.setattr(tc, "TRUSTED_ENGINE_RECEIPTS", {})
    constructor = mock.Mock()
    monkeypatch.setattr(tc, "TensorRTEngine", constructor)

    # Without an independent trusted receipt, even matching sidecar + engine is denied.
    assert tc.find_engine("xseg_3", source, "fp16", root=tmp_path) is None
    assert tc.aot_available(source, "fp16") is False
    assert tc.aot_engine(source, "fp16") is None
    constructor.assert_not_called()

    # Forging BOTH the engine and its adjacent JSON sidecar together must still be denied
    # even when another engine has a trusted receipt.
    trusted_receipts = {"xseg_3": _trusted(engine, source, gpu)}
    engine.write_bytes(b"forged-engine!!")
    sidecar.write_text(json.dumps(_record(engine, source, gpu)), encoding="utf-8")
    assert tc.find_engine("xseg_3", source, "fp16", root=tmp_path,
                          trusted_receipts=trusted_receipts) is None
    assert tc.aot_engine(source, "fp16", trusted_receipts=trusted_receipts) is None
    constructor.assert_not_called()


def test_find_engine_rejects_same_size_same_mtime_engine_tamper(tmp_path, monkeypatch):
    source = tmp_path / "xseg_3.onnx"
    source.write_bytes(b"source")
    gpu = tc.GpuInfo(0, "synthetic", "89", 12000)
    engine = tc.engine_path(tc.ENGINE_SPECS["xseg_3"], gpu, "fp16", tmp_path)
    engine.write_bytes(b"good!")
    sidecar = engine.with_suffix(".json")
    sidecar.write_text(json.dumps(_record(engine, source, gpu)), encoding="utf-8")
    trusted_receipt = _trusted(engine, source, gpu)
    monkeypatch.setattr(tc, "_trt", lambda: SimpleNamespace(__version__="10.test"))
    monkeypatch.setattr(tc, "discover_gpu", lambda _device_id: gpu)

    assert tc.find_engine("xseg_3", source, "fp16", root=tmp_path,
                          trusted_receipt=trusted_receipt) == engine
    stat = engine.stat()
    engine.write_bytes(b"evil!")
    os.utime(engine, ns=(stat.st_atime_ns, stat.st_mtime_ns))

    assert tc.find_engine("xseg_3", source, "fp16", root=tmp_path,
                          trusted_receipt=trusted_receipt) is None


def test_find_engine_rejects_same_size_same_mtime_source_tamper(tmp_path, monkeypatch):
    source = tmp_path / "xseg_3.onnx"
    source.write_bytes(b"source")
    gpu = tc.GpuInfo(0, "synthetic", "89", 12000)
    engine = tc.engine_path(tc.ENGINE_SPECS["xseg_3"], gpu, "fp16", tmp_path)
    engine.write_bytes(b"engine")
    engine.with_suffix(".json").write_text(
        json.dumps(_record(engine, source, gpu)), encoding="utf-8")
    trusted_receipt = _trusted(engine, source, gpu)
    monkeypatch.setattr(tc, "_trt", lambda: SimpleNamespace(__version__="10.test"))
    monkeypatch.setattr(tc, "discover_gpu", lambda _device_id: gpu)

    assert tc.find_engine("xseg_3", source, "fp16", root=tmp_path,
                          trusted_receipt=trusted_receipt) == engine
    stat = source.stat()
    source.write_bytes(b"change")
    os.utime(source, ns=(stat.st_atime_ns, stat.st_mtime_ns))

    assert tc.find_engine("xseg_3", source, "fp16", root=tmp_path,
                          trusted_receipt=trusted_receipt) is None


def test_find_engine_rejects_derived_graph_tamper(tmp_path, monkeypatch):
    source = tmp_path / "restoreformer_plus_plus.onnx"
    source.write_bytes(b"source")
    graph = tmp_path / "ephemeral" / "restoreformer_plus_plus.batch.onnx"
    graph.parent.mkdir()
    graph.write_bytes(b"graph")
    monkeypatch.setattr("face_engine.utils.onnx_batch.batched_model", lambda _source: graph)
    gpu = tc.GpuInfo(0, "synthetic", "89", 12000)
    engine = tc.engine_path(tc.ENGINE_SPECS["restoreformer_plus_plus"], gpu, "fp16", tmp_path)
    engine.write_bytes(b"engine")
    engine.with_suffix(".json").write_text(
        json.dumps(_record(engine, source, gpu, graph=graph)), encoding="utf-8")
    trusted_receipt = _trusted(engine, source, gpu, graph=graph)
    monkeypatch.setattr(tc, "_trt", lambda: SimpleNamespace(__version__="10.test"))
    monkeypatch.setattr(tc, "discover_gpu", lambda _device_id: gpu)

    assert tc.find_engine("restoreformer_plus_plus", source, "fp16", root=tmp_path,
                          trusted_receipt=trusted_receipt) == engine
    # A derived graph is rebuilt in a process-private temp directory. Its mtime
    # may change even when the admitted bytes are identical; the receipt is by hash.
    stat = graph.stat()
    os.utime(graph, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    assert tc.find_engine("restoreformer_plus_plus", source, "fp16", root=tmp_path,
                          trusted_receipt=trusted_receipt) == engine
    stat = graph.stat()
    graph.write_bytes(b"evil!")
    os.utime(graph, ns=(stat.st_atime_ns, stat.st_mtime_ns))

    assert tc.find_engine("restoreformer_plus_plus", source, "fp16", root=tmp_path,
                          trusted_receipt=trusted_receipt) is None


def test_find_engine_checks_persisted_precision_graph_digest(tmp_path, monkeypatch):
    source = tmp_path / "restoreformer_plus_plus.onnx"
    source.write_bytes(b"source")
    graph = tmp_path / "restoreformer_plus_plus_surged.onnx"
    graph.write_bytes(b"selected and surgically transformed graph")
    gpu = tc.GpuInfo(0, "synthetic", "89", 12000)
    engine = tc.engine_path(tc.ENGINE_SPECS["restoreformer_plus_plus"], gpu, "fp16", tmp_path)
    engine.write_bytes(b"engine")
    result = tc.BuildResult(
        tc.ENGINE_SPECS["restoreformer_plus_plus"], engine, "fp16", gpu,
        graph.name, 1.0, 0, 1.0, graph_path=graph,
    )
    monkeypatch.setattr(tc, "_trt", lambda: SimpleNamespace(__version__="10.test"))
    monkeypatch.setattr(tc, "discover_gpu", lambda _device_id: gpu)
    tc.write_sidecar(result, source)
    trusted_receipt = _trusted(engine, source, gpu, graph=graph)

    assert tc.find_engine("restoreformer_plus_plus", source, "fp16", root=tmp_path,
                          trusted_receipt=trusted_receipt) == engine
    graph.write_bytes(b"tampered graph")
    assert tc.find_engine("restoreformer_plus_plus", source, "fp16", root=tmp_path,
                          trusted_receipt=trusted_receipt) is None


def test_find_engine_rebuilds_a_missing_named_spatial_graph(tmp_path, monkeypatch):
    source = tmp_path / "scrfd_10g_bnkps.onnx"
    source.write_bytes(b"source")
    graph = tmp_path / "old-process" / "scrfd_10g_bnkps.dims-r3.onnx"
    graph.parent.mkdir()
    graph.write_bytes(b"named spatial graph")
    gpu = tc.GpuInfo(0, "synthetic", "89", 12000)
    engine = tc.engine_path(tc.ENGINE_SPECS["scrfd_10g_bnkps"], gpu, "fp16", tmp_path)
    engine.write_bytes(b"engine")
    engine.with_suffix(".json").write_text(
        json.dumps(_record(engine, source, gpu, graph=graph)), encoding="utf-8")
    trusted_receipt = _trusted(engine, source, gpu, graph=graph)
    monkeypatch.setattr(tc, "_trt", lambda: SimpleNamespace(__version__="10.test"))
    monkeypatch.setattr(tc, "discover_gpu", lambda _device_id: gpu)
    rebuilt = tmp_path / "new-process" / graph.name
    rebuilt.parent.mkdir()
    rebuilt.write_bytes(graph.read_bytes())
    monkeypatch.setattr("face_engine.utils.onnx_batch.named_spatial_dims",
                        lambda _source: rebuilt)

    assert tc.find_engine("scrfd_10g_bnkps", source, "fp16", root=tmp_path,
                          trusted_receipt=trusted_receipt) == engine


@pytest.mark.parametrize("mutation", ["downgrade_to_source", "omit_graph", "nul_filename"])
def test_find_engine_rejects_graph_metadata_downgrade_and_malformed_names(
        tmp_path, monkeypatch, mutation):
    source = tmp_path / "restoreformer_plus_plus.onnx"
    source.write_bytes(b"source")
    graph = tmp_path / "restoreformer_plus_plus.batch.onnx"
    graph.write_bytes(b"derived graph")
    gpu = tc.GpuInfo(0, "synthetic", "89", 12000)
    engine = tc.engine_path(tc.ENGINE_SPECS["restoreformer_plus_plus"], gpu, "fp16", tmp_path)
    engine.write_bytes(b"engine")
    record = _record(engine, source, gpu, graph=graph)
    trusted_receipt = _trusted(engine, source, gpu, graph=graph)
    if mutation == "downgrade_to_source":
        record["graph"] = tc._stamp(source)
        record["graph_sha256"] = tc._sha256(source)
    elif mutation == "omit_graph":
        record.pop("graph")
        record.pop("graph_sha256")
    else:
        record["graph"] = {"file": "invalid\0graph.onnx", "size": graph.stat().st_size}
    engine.with_suffix(".json").write_text(json.dumps(record), encoding="utf-8")
    monkeypatch.setattr(tc, "_trt", lambda: SimpleNamespace(__version__="10.test"))
    monkeypatch.setattr(tc, "discover_gpu", lambda _device_id: gpu)

    assert tc.find_engine("restoreformer_plus_plus", source, "fp16", root=tmp_path,
                          trusted_receipt=trusted_receipt) is None


def test_aot_engine_does_not_deserialize_bytes_that_changed_after_lookup(tmp_path, monkeypatch):
    source = tmp_path / "xseg_3.onnx"
    source.write_bytes(b"source")
    gpu = tc.GpuInfo(0, "synthetic", "89", 12000)
    engine = tc.engine_path(tc.ENGINE_SPECS["xseg_3"], gpu, "fp16", tmp_path)
    engine.write_bytes(b"good!")
    engine.with_suffix(".json").write_text(
        json.dumps(_record(engine, source, gpu)), encoding="utf-8")
    trusted_receipts = {"xseg_3": _trusted(engine, source, gpu)}
    monkeypatch.setattr(tc, "aot_available", lambda *args, **kwargs: True)
    monkeypatch.setattr(tc, "find_engine_for", lambda *args, **kwargs: engine)
    constructor = []

    def deserialize(path, device_id, *, engine_bytes):
        constructor.append((path, device_id, engine_bytes))
        return object()

    monkeypatch.setattr(tc, "TensorRTEngine", deserialize)
    original = engine.read_bytes()
    engine.write_bytes(b"evil!")

    assert tc.aot_engine(source, "fp16", trusted_receipts=trusted_receipts) is None
    assert constructor == []

    engine.write_bytes(original)
    assert tc.aot_engine(source, "fp16", trusted_receipts=trusted_receipts) is not None
    assert constructor == [(engine, 0, original)]



def test_admitted_fidelity_source_uses_exact_model_name_for_shared_path(tmp_path, monkeypatch):
    source = tmp_path / "xseg_3.onnx"
    source.write_bytes(b"synthetic source")
    specs = [SimpleNamespace(name="face_occluder_v3"), SimpleNamespace(name="xseg_3")]
    requested = []

    class Registry:
        def __iter__(self):
            return iter(specs)

        def local_path(self, name):
            assert name in {"face_occluder_v3", "xseg_3"}
            return source

        def ensure(self, name, show_progress=False):
            requested.append(name)
            return source

    monkeypatch.setattr("face_engine.models.zoo.build_default_registry", lambda: Registry())

    assert tc._admitted_fidelity_source(source, "xseg_3") == source
    assert requested == ["xseg_3"]

    with pytest.raises(RuntimeError, match="does not match admitted FaceEngine model"):
        tc._admitted_fidelity_source(source, "unknown_model")

def test_fidelity_check_rejects_unadmitted_source_before_ort(tmp_path, monkeypatch):
    ort = SimpleNamespace(InferenceSession=mock.Mock())
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)

    def reject_source(_source, _model):
        raise RuntimeError("unadmitted synthetic source")

    monkeypatch.setattr(tc, "_admitted_fidelity_source", reject_source)

    with pytest.raises(RuntimeError, match="unadmitted synthetic source"):
        tc.check_fidelity(object(), tc.ENGINE_SPECS["xseg_3"], tmp_path / "model.onnx", 1)

    ort.InferenceSession.assert_not_called()
