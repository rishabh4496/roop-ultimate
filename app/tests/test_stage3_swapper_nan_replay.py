"""Stage 3 requirement 3: a swapper output that comes back NaN / Inf / all-zero from TensorRT is re-run in FP32.

The mechanism is Stage 2's `trt_health.guard_session`, installed by `create_strictly_accelerated_session` on every
TRT session, the swapper's included (FaceSwapInsightFace builds through it). This drives it with the REAL
inswapper_128 graph on TensorRT FP16: the primary is forced to return NaN (then all-zero), and the frame must
come back from the CUDA replay, finite and equal to a CPU FP32 reference within strict-FP32 tolerance (the
replay disables TF32, so it is not merely 'close'). Live: skipped without an NVIDIA device and the TRT EP.
"""
import os
import sys

import numpy as np
import pytest

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, APP)
MODEL = os.path.join(APP, "models", "inswapper_128.onnx")


@pytest.fixture(scope="module")
def live():
    if not os.path.isfile(MODEL):
        pytest.skip("inswapper_128.onnx not installed")
    import onnxruntime as ort
    torch = pytest.importorskip("torch")
    from roop import trt_health
    from roop.backend_manager import is_trt_allowed_for_device
    if not torch.cuda.is_available() or not is_trt_allowed_for_device():
        pytest.skip("TensorRT-admitted NVIDIA device required")
    if trt_health.TRT not in ort.get_available_providers():
        pytest.skip("TensorRT EP required")
    from roop.trt_session_builder import prepare_tensorrt_runtime
    prepare_tensorrt_runtime()
    cache = os.path.join(APP, "models", "trt_cache", "stage3_nan_replay_test")
    os.makedirs(cache, exist_ok=True)
    providers = [(trt_health.TRT, {"trt_fp16_enable": True, "trt_engine_cache_enable": True,
                                   "trt_engine_cache_path": cache, "trt_timing_cache_enable": True,
                                   "trt_timing_cache_path": cache}),
                 (trt_health.CUDA, {})]
    session = ort.InferenceSession(MODEL, providers=providers)
    if session.get_providers()[0] != trt_health.TRT:
        pytest.skip("TensorRT runtime unavailable")
    guarded = trt_health.guard_session(session, MODEL, providers, "swapper:inswapper(test)")
    cpu = ort.InferenceSession(MODEL, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    names = [i.name for i in cpu.get_inputs()]
    shapes = {i.name: i.shape for i in cpu.get_inputs()}
    feed = {}
    for n in names:
        if len(shapes[n]) == 4:
            feed[n] = rng.uniform(0, 1, (1, 3, 128, 128)).astype(np.float32)
        else:
            v = rng.standard_normal((1, 512)).astype(np.float32)
            feed[n] = v / np.linalg.norm(v) * 20.0
    ref = cpu.run(None, feed)[0]
    yield dict(session=session, guarded=guarded, feed=feed, ref=ref, trt_health=trt_health)
    del guarded, session, cpu


def test_the_raw_fp16_engine_is_measurably_off_fp32_so_the_replay_match_below_means_fp32(live):
    """This session is RAW TensorRT FP16 (none of production's face_swap guards): on this input it is ~2.2/255
    off FP32 (the FP16 AdaIN error the Stage 3 FP32 islands remove on the native path). So the replay's 1e-3
    agreement in the next test is a real FP32 re-run, not TensorRT answering again."""
    out = live["guarded"].run(None, live["feed"])[0]
    assert np.isfinite(out).all()
    assert float(np.abs(out - live["ref"]).mean()) > 1e-3


@pytest.mark.parametrize("poison", ["nan", "inf", "zero"])
def test_a_poisoned_trt_output_is_replayed_in_strict_fp32(live, monkeypatch, poison):
    import onnxruntime as ort
    primary = live["session"]
    original = ort.InferenceSession.run
    replay_calls = []

    def run(self, output_names, input_feed, run_options=None):
        if self is primary:
            out = original(self, output_names, input_feed, run_options)
            bad = {"nan": np.nan, "inf": np.inf, "zero": 0.0}[poison]
            return [np.full_like(o, bad) for o in out]
        replay_calls.append(self.get_providers()[0])
        return original(self, output_names, input_feed, run_options)

    monkeypatch.setattr(ort.InferenceSession, "run", run)
    out = live["guarded"].run(None, live["feed"])[0]
    assert replay_calls and replay_calls[0] == live["trt_health"].CUDA
    assert np.isfinite(out).all() and np.abs(out).max() > 0
    # strict FP32 (TF32 off): CUDA vs CPU agree to float rounding, far inside the 2/255 gate
    assert float(np.abs(out - live["ref"]).max()) < 1e-3


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
