"""Stage 3 addendum: the .dfm adapter, on synthetic graphs with the DFM signature (no real .dfm is shipped)."""
import os
import sys
import types

import numpy as np
import pytest

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, APP)

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
from onnx import TensorProto, helper

from roop.processors.frame import dfm_swapper


def make_dfm(path, size=64, layout="NHWC", names=True, morph=True):
    """celeb = in * morph * 0.5 + 0.25 per channel (BGR order preserved); masks = constant 0.8 / 0.5."""
    shape = [1, size, size, 3] if layout == "NHWC" else [1, 3, size, size]
    mshape = [1, size, size, 1] if layout == "NHWC" else [1, 1, size, size]
    n = (lambda a, b: a) if names else (lambda a, b: b)
    inputs = [helper.make_tensor_value_info(n("in_face:0", "x"), TensorProto.FLOAT, shape)]
    nodes, inits = [], [helper.make_tensor("half", TensorProto.FLOAT, [], [0.5]),
                        helper.make_tensor("quarter", TensorProto.FLOAT, [], [0.25]),
                        helper.make_tensor("m8", TensorProto.FLOAT, [], [0.8]),
                        helper.make_tensor("m5", TensorProto.FLOAT, [], [0.5])]
    src = n("in_face:0", "x")
    if morph:
        inputs.append(helper.make_tensor_value_info(n("morph_value:0", "m"), TensorProto.FLOAT, [1]))
        nodes.append(helper.make_node("Mul", [src, n("morph_value:0", "m")], ["xm"]))
        src = "xm"
    nodes += [helper.make_node("Mul", [src, "half"], ["h"]),
              helper.make_node("Add", ["h", "quarter"], [n("out_celeb_face:0", "y_face")])]
    axis = 3 if layout == "NHWC" else 1
    nodes += [helper.make_node("ReduceMean", [n("in_face:0", "x")], ["one"], axes=[axis], keepdims=1),
              helper.make_node("Mul", ["one", "half"], ["z"]), helper.make_node("Sub", ["z", "z"], ["zero"]),
              helper.make_node("Add", ["zero", "m8"], [n("out_celeb_face_mask:0", "y_m2")]),
              helper.make_node("Add", ["zero", "m5"], [n("out_face_mask:0", "y_m1")])]
    outputs = [helper.make_tensor_value_info(n("out_face_mask:0", "y_m1"), TensorProto.FLOAT, mshape),
               helper.make_tensor_value_info(n("out_celeb_face:0", "y_face"), TensorProto.FLOAT, shape),
               helper.make_tensor_value_info(n("out_celeb_face_mask:0", "y_m2"), TensorProto.FLOAT, mshape)]
    g = helper.make_graph(nodes, "dfm", inputs, outputs, inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    onnx.save(m, path)
    return path


def _session(path):
    return ort.InferenceSession(path, providers=["CPUExecutionProvider"])


@pytest.mark.parametrize("layout", ["NHWC", "NCHW"])
@pytest.mark.parametrize("names", [True, False])
def test_signature_and_run(tmp_path, layout, names):
    path = make_dfm(str(tmp_path / "a.dfm"), 64, layout, names)
    sw = dfm_swapper.DFMSwapper(_session(path), {"morph_factor": 0.6})
    sig = sw.signature
    assert (sig.layout, sig.size) == (layout, 64)
    assert sig.morph_input is not None
    blob = np.zeros((1, 3, 64, 64), np.float32)
    blob[0, 0] = 1.0                       # RGB: red channel only
    face, mask = sw.run(blob)
    assert face.shape == (3, 64, 64)
    # red in -> red out (two BGR flips cancel): 1*0.6*0.5+0.25 = 0.55 on R, 0.25 elsewhere
    np.testing.assert_allclose(face[0], 0.55, atol=1e-6)
    np.testing.assert_allclose(face[1:], 0.25, atol=1e-6)
    if names:
        np.testing.assert_allclose(mask, 0.8 * 0.5, atol=1e-6)
    else:
        assert mask is not None and mask.shape == (64, 64)


def test_feed_is_bgr_nhwc():
    sw = dfm_swapper.DFMSwapper.__new__(dfm_swapper.DFMSwapper)
    sw.signature = dfm_swapper.DFMSignature("in_face:0", "NHWC", 4, "morph_value:0", np.float32, (1,), 0, None, None)
    sw.morph_factor = 0.3
    blob = np.arange(48, dtype=np.float32).reshape(1, 3, 4, 4)
    feed = sw.feed(blob)
    x = feed["in_face:0"]
    assert x.shape == (1, 4, 4, 3)
    np.testing.assert_array_equal(x[0, ..., 0], blob[0, 2])     # B first
    np.testing.assert_array_equal(x[0, ..., 2], blob[0, 0])
    np.testing.assert_allclose(feed["morph_value:0"], [0.3])


def test_rejects_graphs_that_are_not_dfm(tmp_path):
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 64, 64, 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 64, 64, 4])
    g = helper.make_graph([helper.make_node("Identity", ["x"], ["y"])], "g", [x], [y])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)]); m.ir_version = 8
    p = str(tmp_path / "bad.dfm"); onnx.save(m, p)
    with pytest.raises(ValueError):
        dfm_swapper.DFMSwapper(_session(p))


def test_discovery_paths_and_keys(tmp_path):
    d = tmp_path / "dfm"; d.mkdir()
    (d / "Zed.dfm").write_bytes(b"x"); (d / "alpha.dfm").write_bytes(b"x"); (d / "notes.txt").write_text("x")
    assert dfm_swapper.discover(str(tmp_path)) == ["dfm:Zed", "dfm:alpha"]
    assert dfm_swapper.is_dfm_key("dfm:alpha") and not dfm_swapper.is_dfm_key("dfm:")
    assert not dfm_swapper.is_dfm_key("hyperswap")
    assert dfm_swapper.dfm_path("dfm:alpha", str(tmp_path)).endswith(os.path.join("dfm", "alpha.dfm"))
    for bad in ("dfm:../x", "dfm:a/b", "dfm:.."):
        with pytest.raises(ValueError):
            dfm_swapper.dfm_path(bad, str(tmp_path))
    assert dfm_swapper.discover(str(tmp_path / "missing")) == []


def test_spec_contract_and_scaled_template(tmp_path):
    from roop import face_util
    from roop.swapper_contract import audit_contract, contract_for
    path = make_dfm(str(tmp_path / "a.dfm"), 64)
    sig = dfm_swapper.DFMSwapper(_session(path)).signature
    spec = dfm_swapper.spec_for(sig, path, {"template_scale": 0.8})
    c = contract_for("dfm:a", spec)
    assert audit_contract(c) == []
    assert (c.identity, c.input_range, c.output_range, c.template) == ("none", "[0,1]", "[0,1]", "arcface_128@0.8")
    base = face_util.swap_template_points(64, "arcface_128")
    scaled = face_util.swap_template_points(64, "arcface_128@0.8")
    np.testing.assert_allclose(scaled, (base - 32) * 0.8 + 32, atol=1e-5)
    with pytest.raises(ValueError):
        face_util.swap_template_points(64, "arcface_128@9")


def test_face_swap_processor_loads_and_runs_a_dfm(tmp_path, monkeypatch):
    """Through FaceSwapInsightFace: the contract ProcessMgr reads, Run output, and the published mask."""
    import roop.globals
    from roop.processors import FaceSwapInsightFace as fsi
    (tmp_path / "dfm").mkdir()
    make_dfm(str(tmp_path / "dfm" / "synthetic.dfm"), 128)
    (tmp_path / "dfm" / "synthetic.dfm.json").write_text('{"morph_factor": 1.0}')
    monkeypatch.setattr(fsi, "resolve_relative_path", lambda rel: str(tmp_path))
    monkeypatch.setattr(roop.globals, "execution_providers", ["CPUExecutionProvider"], raising=False)
    p = fsi.FaceSwapInsightFace()
    p.Initialize({"devicename": "cpu", "swap_model": "dfm:synthetic"})
    try:
        assert p.loaded_model_key == "dfm:synthetic"
        assert (p.model_output_size, p.model_denormalize, p.model_template) == (128, False, "arcface_128")
        assert p.model_has_mask and p.model_contract.identity == "none"
        blob = np.random.default_rng(0).random((1, 3, 128, 128)).astype(np.float32)
        out = p.Run(None, None, blob)
        np.testing.assert_allclose(out, blob[0] * 0.5 + 0.25, atol=1e-6)
        masks = p.take_masks()
        assert masks is not None and np.allclose(masks[0], 0.4)
        # The batched entry points take the sequential path and keep one mask per crop.
        outs = p.RunBatchMulti([(None, None, blob), (None, None, blob)])
        assert len(outs) == 2 and len(p.take_masks()) == 2
    finally:
        p.Release()
    assert p._dfm is None and p.loaded_model_key is None


def test_missing_dfm_is_a_clear_error(tmp_path, monkeypatch):
    from roop.processors import FaceSwapInsightFace as fsi
    monkeypatch.setattr(fsi, "resolve_relative_path", lambda rel: str(tmp_path))
    with pytest.raises(FileNotFoundError):
        fsi.FaceSwapInsightFace().Initialize({"devicename": "cpu", "swap_model": "dfm:nope"})


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
