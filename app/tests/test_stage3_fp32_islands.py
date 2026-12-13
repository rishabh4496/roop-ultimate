"""Stage 3: the FP32 islands a guarded native TensorRT build pins, and the strict-FP32 CUDA replay.

The classification is what `trt_quant._build` hands `apply_layer_precision` under PREFER_PRECISION_CONSTRAINTS.
Before Stage 3 it pinned InstanceNormalization / LayerNormalization / GroupNormalization, softmax and the identity
matmul, and left the decomposed AdaIN variance (ReduceMean / Sqrt / Div with no Pow) of inswapper, hififace and
reswapper in FP16, and the final Conv's output in FP16.
"""
import os
import sys
from collections import Counter

import numpy as np
import pytest

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, APP)

gs = pytest.importorskip("onnx_graphsurgeon")
onnx = pytest.importorskip("onnx")

from roop import trt_graph_surgery as surgery  # noqa: E402


def _adain_graph(path):
    """x -> Conv -> decomposed AdaIN (ReduceMean, Sub, Mul, ReduceMean, Add, Sqrt, Div) -> GridSample
    -> Conv -> Tanh -> Add -> Div -> output. The shape of inswapper's blocks, with a GridSample added."""
    f32 = np.float32
    x = gs.Variable("x", dtype=f32, shape=(1, 4, 8, 8))
    grid = gs.Variable("grid", dtype=f32, shape=(1, 8, 8, 2))
    v = {n: gs.Variable(n, dtype=f32) for n in ("c1", "mu", "d", "sq", "var", "ve", "sd", "nrm", "gs", "c2",
                                                  "th", "ad", "output")}
    w = lambda n, s: gs.Constant(n, np.ones(s, f32))  # noqa: E731
    nodes = [
        gs.Node("Conv", "conv1", inputs=[x, w("w1", (4, 4, 1, 1))], outputs=[v["c1"]]),
        gs.Node("ReduceMean", "rm1", attrs={"axes": [2, 3]}, inputs=[v["c1"]], outputs=[v["mu"]]),
        gs.Node("Sub", "sub1", inputs=[v["c1"], v["mu"]], outputs=[v["d"]]),
        gs.Node("Mul", "sq1", inputs=[v["d"], v["d"]], outputs=[v["sq"]]),
        gs.Node("ReduceMean", "rm2", attrs={"axes": [2, 3]}, inputs=[v["sq"]], outputs=[v["var"]]),
        gs.Node("Add", "eps1", inputs=[v["var"], gs.Constant("eps", np.array(1e-5, f32))], outputs=[v["ve"]]),
        gs.Node("Sqrt", "sqrt1", inputs=[v["ve"]], outputs=[v["sd"]]),
        gs.Node("Div", "div1", inputs=[v["d"], v["sd"]], outputs=[v["nrm"]]),
        gs.Node("GridSample", "grid1", inputs=[v["nrm"], grid], outputs=[v["gs"]]),
        gs.Node("Conv", "conv_out", inputs=[v["gs"], w("w2", (3, 4, 1, 1))], outputs=[v["c2"]]),
        gs.Node("Tanh", "tanh_out", inputs=[v["c2"]], outputs=[v["th"]]),
        gs.Node("Add", "add_out", inputs=[v["th"], gs.Constant("one", np.array(1.0, f32))], outputs=[v["ad"]]),
        gs.Node("Div", "div_out", inputs=[v["ad"], gs.Constant("two", np.array(2.0, f32))], outputs=[v["output"]]),
    ]
    g = gs.Graph(nodes, [x, grid], [v["output"]], opset=17)
    onnx.save(gs.export_onnx(g), str(path))


def test_decomposed_adain_gridsample_and_head_are_fp32_and_the_backbone_conv_is_not(tmp_path):
    p = tmp_path / "inswapper_like.onnx"
    _adain_graph(p)
    by = surgery.classify_onnx_graph(p, model_family="inswapper").annotation_by_name
    for name in ("rm1", "rm2", "sqrt1", "div1"):
        assert by[name].precision == "fp32", name
    assert by["grid1"].precision == "fp32"
    for name in ("tanh_out", "add_out", "div_out"):
        assert by[name].precision == "fp32" and by[name].output_precision == "fp32", name
    # the last projection: FP16 compute, FP32 output into the head
    assert by["conv_out"].precision == "fp16" and by["conv_out"].output_precision == "fp32"
    # the backbone conv and the elementwise ops outside the head are left to TensorRT
    assert by["conv1"].precision == "auto"
    assert by["sub1"].precision == "auto" and by["sq1"].precision == "auto"


def test_head_walk_stops_at_the_last_projection(tmp_path):
    p = tmp_path / "g.onnx"
    _adain_graph(p)
    model = onnx.load(str(p))
    graph = gs.import_onnx(model)
    head = surgery.head_nodes(list(graph.nodes), {"output"})
    assert head == {"conv_out", "tanh_out", "add_out", "div_out"}


@pytest.mark.parametrize("stem, want", [
    # measured op counts in the shipped graphs (ReduceMean, Sqrt, Div): every one must be pinned
    ("inswapper_128", {"ReduceMean": 24, "Sqrt": 12, "Div": 13}),
    ("hififace_unofficial_256", {"ReduceMean": 24, "Sqrt": 12, "Div": 18, "InstanceNormalization": 20}),
    ("hyperswap_1a_256", {"InstanceNormalization": 16}),
])
def test_shipped_swap_graphs_pin_every_sensitive_node(stem, want):
    path = os.path.join(APP, "models", stem + ".onnx")
    if not os.path.isfile(path):
        pytest.skip(f"{stem} not installed")
    result = surgery.classify_onnx_graph(path)
    pinned = Counter(a.op_type for a in result.annotations if a.precision == "fp32")
    for op, n in want.items():
        assert pinned[op] >= n, (op, pinned[op], n)
    head = [a for a in result.annotations if "output head" in a.reason or "final projection" in a.reason]
    assert head, "no output head found"


def test_native_engine_identity_carries_the_classifier_version(monkeypatch):
    from roop import trt_quant
    monkeypatch.setattr(trt_quant, "file_sha256", lambda p: "x")
    monkeypatch.setattr(trt_quant, "device_identity", lambda d=0: {"tensorrt": "t", "gpu": "g", "capability": "c"})
    guarded = trt_quant.identity_for("m.onnx", None, "fp16", precision_guard=True)
    plain = trt_quant.identity_for("m.onnx", None, "fp16", precision_guard=False)
    assert f"cls={surgery.CLASSIFIER_VERSION}" in guarded.recipe
    assert "cls=" not in plain.recipe
    monkeypatch.setattr(surgery, "CLASSIFIER_VERSION", surgery.CLASSIFIER_VERSION + 1)
    assert trt_quant.identity_for("m.onnx", None, "fp16", precision_guard=True).key() != guarded.key()


def test_cuda_replay_session_is_strict_fp32(monkeypatch):
    """The re-run of a frame TensorRT got wrong must not use TF32 convolutions, whatever the chain asked for."""
    from roop import trt_health, strict_session
    seen = {}

    class _S:
        def get_providers(self):
            return [trt_health.CUDA]

        def disable_fallback(self):
            pass

    def fake(model, providers=None, tag=None, **kw):
        seen["providers"] = providers
        return _S()

    monkeypatch.setattr(strict_session, "create_strictly_accelerated_session", fake)
    chain = [(trt_health.TRT, {"device_id": 0, "trt_fp16_enable": True}),
             (trt_health.CUDA, {"device_id": 0, "use_tf32": "1"})]
    trt_health.cuda_replay_session("m.onnx", chain)
    (name, opts), = seen["providers"]
    assert name == trt_health.CUDA and opts["use_tf32"] == "0" and opts["enable_cuda_graph"] == "0"


def test_cast_in_the_head_is_never_annotated_and_apply_skips_trt_cast_layers():
    """hyperswap_1a's FP16-weight graph has Casts in its output head. Pinning a Cast (to=FP16) to an FP32
    output is rejected by TensorRT (castLayer validateTypes, seen building the guarded hyperswap engine)."""
    node = gs.Node("Cast", "cast_out", attrs={"to": 10},
                   inputs=[gs.Variable("a", dtype=np.float32)], outputs=[gs.Variable("output", dtype=np.float16)])
    ann = surgery._annotation_for(node, {"output"}, "fp32", head=frozenset({"cast_out"}))
    assert ann.precision == "auto"

    class _Layer:
        def __init__(self, name, kind):
            self.name, self.type, self.num_outputs, self.precision, self.out = name, kind, 1, None, {}

        def set_output_type(self, i, t):
            self.out[i] = t

    class _Net:
        def __init__(self, layers):
            self.layers, self.num_layers = layers, len(layers)

        def get_layer(self, i):
            return self.layers[i]

    class _Trt:
        class LayerType:
            CAST, ELEMENTWISE = "cast", "elementwise"
        float32, float16 = "f32", "f16"

    cast, add = _Layer("cast_out", "cast"), _Layer("add_out", "elementwise")
    forced = [surgery.LayerPrecisionAnnotation("cast_out", "Cast", "fp32", "fp32", "x", False, ("output",)),
              surgery.LayerPrecisionAnnotation("add_out", "Add", "fp32", "fp32", "x", False, ("y",))]
    applied = surgery.apply_layer_precision(_Net([cast, add]), _Trt, forced, tier="fp16")
    assert applied == ("add_out",)
    assert cast.precision is None and cast.out == {}


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
