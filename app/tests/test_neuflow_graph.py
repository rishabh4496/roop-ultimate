"""NeuFlow v2 graph retargeting: exact round trip, shapes, shift recovery, rejected inputs, derived-file rebuild."""
import copy
import os
import sys
from pathlib import Path

import numpy as np
import pytest

APP = Path(__file__).resolve().parents[1]
for _p in (str(APP), str(APP / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from roop import neuflow_graph as ng  # noqa: E402

MODEL = APP / "models" / "neuflow_mixed.onnx"
needs_model = pytest.mark.skipif(not MODEL.is_file(), reason="app/models/neuflow_mixed.onnx is not installed")


@pytest.fixture(scope="module")
def original():
    import onnx
    return onnx.load(str(MODEL))


def _session(model):
    import onnxruntime as ort
    return ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])


def _flow(model, a, b):
    return _session(model).run(None, {"input1": a, "input2": b})[0][0].transpose(1, 2, 0)


def _texture(h, w, seed=0):
    import cv2
    rng = np.random.default_rng(seed)
    img = cv2.GaussianBlur(rng.random((h, w, 3), dtype=np.float32), (0, 0), 1.5)
    return ((img - img.min()) / (img.max() - img.min())).astype(np.float32)


def _nchw(img):
    return img.transpose(2, 0, 1)[None].copy()


@needs_model
def test_768x432_round_trip_is_identical(original):
    model = ng.retarget(original, 768, 432, 8)
    rng = np.random.default_rng(0)
    a = rng.random((1, 3, 432, 768), dtype=np.float32)
    b = rng.random((1, 3, 432, 768), dtype=np.float32)
    assert np.array_equal(_flow(model, a, b), _flow(original, a, b))


@needs_model
def test_512x384_shapes_and_checker(original):
    import onnx
    model = ng.retarget(original, 512, 384, 4)
    onnx.checker.check_model(model)
    dims = lambda v: [d.dim_value for d in v.type.tensor_type.shape.dim]  # noqa: E731
    assert [dims(i) for i in model.graph.input] == [[1, 3, 384, 512], [1, 3, 384, 512]]
    assert dims(model.graph.output[0]) == [1, 2, 384, 512]
    zeros = np.zeros((1, 3, 384, 512), np.float32)
    assert _flow(model, zeros, zeros).shape == (384, 512, 2)


@needs_model
@pytest.mark.parametrize("size", [(768, 432), (512, 384)])
def test_shift_recovered_within_1_5_px(original, size):
    W, H = size
    base = _texture(H, W)
    shift = 45
    moved = np.roll(base, shift, axis=1)
    model = ng.retarget(original, W, H, 8)
    flow = _flow(model, _nchw(base), _nchw(moved))
    inner = (slice(40, H - 40), slice(60 + shift, W - 60))
    err = np.abs(flow[..., 0][inner] - shift)
    assert np.median(err) <= 1.5, float(np.median(err))


@needs_model
@pytest.mark.parametrize("width, height, iters", [(100, 384, 8), (512, 380, 8), (0, 384, 8), (512, 384, 0),
                                                  (512, 384, 9), (512, -16, 1)])
def test_bad_sizes_and_iters_raise(original, width, height, iters):
    with pytest.raises(ValueError):
        ng.retarget(original, width, height, iters)


@needs_model
def test_foreign_or_altered_graph_raises(original):
    import onnx
    from onnx import helper, TensorProto
    identity = helper.make_model(helper.make_graph(
        [helper.make_node("Identity", ["x"], ["y"])], "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 8, 8])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3, 8, 8])]))
    with pytest.raises(ValueError):
        ng.retarget(identity, 512, 384, 8)
    altered = copy.deepcopy(original)
    for t in altered.graph.initializer:
        if t.name == "/Constant_39_output_0":
            t.float_data[:] = [46.0]
            t.raw_data = b""
    with pytest.raises(ValueError):
        ng.retarget(altered, 512, 384, 8)
    assert onnx.load(str(MODEL)).graph.initializer  # the source file is untouched


@needs_model
def test_ensure_rebuilds_corrupted_copy(tmp_path, monkeypatch):
    import onnx
    src = tmp_path / "models" / "neuflow_mixed.onnx"
    src.parent.mkdir()
    src.write_bytes(MODEL.read_bytes())
    monkeypatch.setattr(ng, "_verified_targets", {})
    path = ng.ensure(str(src), 512, 384, 2)
    assert path == str(src.parent / "neuflow_v2" / "neuflow_v2_mixed_512x384_i2.onnx")
    good = ng._sha256_file(path)
    onnx.checker.check_model(onnx.load(path))
    with open(path, "wb") as f:
        f.write(b"corrupted")
    assert ng.ensure(str(src), 512, 384, 2) == path
    assert ng._sha256_file(path) == good
    with open(path, "r+b") as f:
        f.truncate(1000)
    ng._verified_targets.clear()
    assert ng.ensure(str(src), 512, 384, 2) == path
    assert ng._sha256_file(path) == good


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
