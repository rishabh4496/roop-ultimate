"""Stage 3: a model handed to ORT as bytes gets a TensorRT engine keyed on its CONTENT.

hyperswap_1a / 1b / 1c share every graph and tensor name; loaded as bytes (the swapper does on >= 10 GB cards)
they mapped to one engine file, so the second variant ran the first's engine. Reproduced here at toy size with
two graphs that differ only in a weight.
"""
import os
import sys

import numpy as np
import pytest

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, APP)

from roop import strict_session


def _toy(weight):
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 8])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 8])
    w = numpy_helper.from_array(np.full((8, 8), weight, np.float32), "w")
    g = helper.make_graph([helper.make_node("MatMul", ["x", "w"], ["y"], name="mm")], "main_graph", [x], [y], [w])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    return m.SerializeToString()


def test_prefix_is_content_derived_and_kept_with_a_caller_prefix():
    a, b = _toy(1.0), _toy(2.0)
    assert strict_session.content_engine_prefix(a) != strict_session.content_engine_prefix(b)
    assert strict_session.content_engine_prefix(a) == strict_session.content_engine_prefix(_toy(1.0))
    chain = [("TensorrtExecutionProvider", {"trt_fp16_enable": True}), "CUDAExecutionProvider"]
    out = strict_session.with_content_engine_prefix(chain, a)
    assert out[0][1]["trt_engine_cache_prefix"] == strict_session.content_engine_prefix(a)
    assert out[1] == "CUDAExecutionProvider" and "trt_engine_cache_prefix" not in chain[0][1]
    given = [("TensorrtExecutionProvider", {"trt_engine_cache_prefix": "mine"})]
    p = strict_session.with_content_engine_prefix(given, a)[0][1]["trt_engine_cache_prefix"]
    assert p.startswith("mine_") and p.endswith(strict_session.content_engine_prefix(a))
    # idempotent: a chain that already carries the key is not extended again
    again = strict_session.with_content_engine_prefix(strict_session.with_content_engine_prefix(given, a), a)
    assert again[0][1]["trt_engine_cache_prefix"] == p


@pytest.mark.gpu
def test_two_same_named_bytes_models_get_their_own_engines(tmp_path):
    ort = pytest.importorskip("onnxruntime")
    if "TensorrtExecutionProvider" not in ort.get_available_providers():
        pytest.skip("TensorRT EP not available")
    opts = {"device_id": 0, "trt_engine_cache_enable": True, "trt_engine_cache_path": str(tmp_path),
            "trt_timing_cache_enable": False, "trt_fp16_enable": False}
    chain = [("TensorrtExecutionProvider", opts), ("CUDAExecutionProvider", {"device_id": 0})]
    x = np.ones((1, 8), np.float32)
    outs = []
    for wv in (1.0, 2.0):
        try:
            s = strict_session.create_strictly_accelerated_session(_toy(wv), providers=chain, tag=f"toy{wv}")
        except Exception as exc:              # no usable GPU in this environment
            pytest.skip(f"accelerated session unavailable: {exc}")
        if "TensorrtExecutionProvider" not in s.get_providers():
            pytest.skip("TensorRT not active")
        outs.append(s.run(None, {"x": x})[0])
        del s
    np.testing.assert_allclose(outs[0], 8.0)
    np.testing.assert_allclose(outs[1], 16.0)           # was 8.0: the first model's engine
    engines = [f for f in os.listdir(tmp_path) if f.endswith(".engine")]
    assert len(engines) == 2, engines


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
