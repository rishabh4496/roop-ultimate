"""Regression tests for TensorRT's lazy first inference and replay deadline."""

from __future__ import annotations

import sys
import gc
import threading
import time
import weakref
from types import SimpleNamespace

import numpy as np

from roop import trt_health


class _RunOptions:
    def __init__(self):
        self.terminate = False


class _Session:
    def __init__(self, run):
        self._run = run
        self.options = []

    def get_providers(self):
        return [trt_health.TRT]

    def get_provider_options(self):
        return {}

    def disable_fallback(self):
        pass

    def run(self, names, feed, options=None):
        self.options.append(options)
        return self._run(feed, options)


def _guard(monkeypatch, primary, providers=None):
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(RunOptions=_RunOptions))
    replay_calls = []

    class CUDA:
        def run(self, names, feed):
            replay_calls.append(tuple(feed["x"].shape))
            return [np.asarray([23.0], dtype=np.float32)]

    monkeypatch.setattr(trt_health, "cuda_replay_session", lambda *_: CUDA())
    session = trt_health.guard_session(
        _Session(primary), "test_model.onnx", providers or [trt_health.TRT], "test-model")
    return session, replay_calls


def test_first_lazy_build_is_not_terminated_but_later_inference_keeps_deadline(monkeypatch):
    monkeypatch.setenv("ROOP_TRT_FRAME_TIMEOUT", "0.03")
    calls = 0

    def primary(feed, options):
        nonlocal calls
        calls += 1
        if calls == 1:
            # A cold TensorRT engine can take minutes inside this first Run().
            deadline = time.monotonic() + 0.12
            while time.monotonic() < deadline:
                assert not options.terminate
                time.sleep(0.002)
            return [np.asarray([11.0], dtype=np.float32)]
        deadline = time.monotonic() + 0.5
        while not options.terminate:
            assert time.monotonic() < deadline
            time.sleep(0.002)
        raise TimeoutError("ORT acknowledged the inference deadline")

    session, replays = _guard(monkeypatch, primary)
    feed = {"x": np.asarray([1.0], dtype=np.float32)}

    first = session.run(None, feed)
    np.testing.assert_array_equal(first[0], [11.0])
    assert replays == []

    second = session.run(None, feed)
    np.testing.assert_array_equal(second[0], [23.0])
    assert replays == [(1,)]
    assert session.options[-1].terminate is False


def test_first_use_of_a_new_unprofiled_shape_gets_build_time_but_repeat_is_timed(monkeypatch):
    monkeypatch.setenv("ROOP_TRT_FRAME_TIMEOUT", "0.03")
    calls_by_batch = {}

    def primary(feed, options):
        batch = int(feed["x"].shape[0])
        calls_by_batch[batch] = calls_by_batch.get(batch, 0) + 1
        if batch == 2 and calls_by_batch[batch] == 1:
            time.sleep(0.12)
            assert not options.terminate
            return [np.ones((batch, 1), dtype=np.float32)]
        if batch == 2:
            deadline = time.monotonic() + 0.5
            while not options.terminate:
                assert time.monotonic() < deadline
                time.sleep(0.002)
            raise TimeoutError("ORT acknowledged the inference deadline")
        return [np.ones((batch, 1), dtype=np.float32)]

    session, replays = _guard(monkeypatch, primary)
    session.run(None, {"x": np.ones((1, 1), dtype=np.float32)})
    warmed_shape = session.run(None, {"x": np.ones((2, 1), dtype=np.float32)})
    assert warmed_shape[0].shape == (2, 1)
    assert replays == []

    session.run(None, {"x": np.ones((2, 1), dtype=np.float32)})
    assert replays == [(2, 1)]


def test_explicit_profile_shapes_share_one_engine_build_scope(monkeypatch):
    monkeypatch.setenv("ROOP_TRT_FRAME_TIMEOUT", "0.03")
    calls = 0

    def primary(feed, options):
        nonlocal calls
        calls += 1
        if calls == 1:
            time.sleep(0.08)
            return [np.ones_like(feed["x"])]
        deadline = time.monotonic() + 0.5
        while not options.terminate:
            assert time.monotonic() < deadline
            time.sleep(0.002)
        raise TimeoutError("ORT acknowledged the inference deadline")

    profile = (trt_health.TRT, {
        "trt_profile_min_shapes": "x:1x1",
        "trt_profile_opt_shapes": "x:4x1",
        "trt_profile_max_shapes": "x:8x1",
    })
    session, replays = _guard(monkeypatch, primary, [profile])
    session.run(None, {"x": np.ones((1, 1), dtype=np.float32)})

    # This shape is inside the already-built 1..8 profile and is inference,
    # not a second engine build.
    session.run(None, {"x": np.ones((7, 1), dtype=np.float32)})
    assert replays == [(7, 1)]


def test_first_build_scope_still_validates_output_and_replays_bad_tensor(monkeypatch):
    monkeypatch.setenv("ROOP_TRT_FRAME_TIMEOUT", "0.03")

    session, replays = _guard(
        monkeypatch,
        lambda feed, options: [np.asarray([np.nan], dtype=np.float32)],
    )
    output = session.run(None, {"x": np.asarray([1.0], dtype=np.float32)})

    np.testing.assert_array_equal(output[0], [23.0])
    assert replays == [(1,)]


def test_first_iobinding_shape_is_also_outside_the_inference_deadline(monkeypatch):
    monkeypatch.setenv("ROOP_TRT_FRAME_TIMEOUT", "0.03")
    replay_calls = []

    class Value:
        def __init__(self, target):
            self.target = target
            self._ortvalue = self

        def device_name(self):
            return "cpu"

        def numpy(self):
            return self.target

        @property
        def shape(self):
            return self.target.shape

    class Binding:
        def bind_cpu_input(self, name, value):
            self.feed = value

        def bind_ortvalue_output(self, name, value):
            self.target = value

        def get_outputs(self):
            return [self.target]

        def synchronize_outputs(self):
            pass

    class Session(_Session):
        def io_binding(self):
            return Binding()

        def run_with_iobinding(self, binding, options=None):
            deadline = time.monotonic() + 0.12
            while time.monotonic() < deadline:
                assert not options.terminate
                time.sleep(0.002)
            binding.target.target[:] = binding.feed + 1

    class CUDA:
        def io_binding(self):
            return Binding()

        def run_with_iobinding(self, binding, options=None):
            replay_calls.append(True)
            binding.target.target[:] = binding.feed + 2

        def run(self, names, feed):
            replay_calls.append(True)
            return [np.asarray([99.0], dtype=np.float32)]

    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(RunOptions=_RunOptions))
    monkeypatch.setattr(trt_health, "cuda_replay_session", lambda *_: CUDA())
    session = trt_health.guard_session(Session(lambda *_: None), "test_model.onnx", [trt_health.TRT])
    buffer = np.empty((2,), dtype=np.float32)
    binding = session.io_binding()
    binding.bind_cpu_input("x", np.asarray([2.0, 3.0], dtype=np.float32))
    binding.bind_ortvalue_output("y", Value(buffer))

    session.run_with_iobinding(binding)

    np.testing.assert_array_equal(buffer, [3.0, 4.0])
    assert replay_calls == []


def test_cuda_replay_session_is_dropped_after_primary_recovers(monkeypatch):
    monkeypatch.setenv("ROOP_TRT_FRAME_TIMEOUT", "0.03")
    calls = 0
    fallback_refs = []

    class CUDA:
        def run(self, names, feed):
            return [np.asarray([23.0], dtype=np.float32)]

    def build(*_):
        session = CUDA()
        fallback_refs.append(weakref.ref(session))
        return session

    def primary(feed, options):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("transient TensorRT failure")
        return [np.asarray([11.0], dtype=np.float32)]

    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(RunOptions=_RunOptions))
    monkeypatch.setattr(trt_health, "cuda_replay_session", build)
    session = trt_health.guard_session(
        _Session(primary), "test_model.onnx", [trt_health.TRT], "test-model")
    feed = {"x": np.asarray([1.0], dtype=np.float32)}

    np.testing.assert_array_equal(session.run(None, feed)[0], [23.0])
    assert fallback_refs[0]() is not None

    np.testing.assert_array_equal(session.run(None, feed)[0], [11.0])
    gc.collect()
    assert fallback_refs[0]() is None


def test_timed_out_primary_is_not_counted_as_recovered(monkeypatch):
    monkeypatch.setenv("ROOP_TRT_FRAME_TIMEOUT", "0.03")
    calls = 0
    fallback_refs = []

    class CUDA:
        def run(self, names, feed):
            return [np.asarray([23.0], dtype=np.float32)]

    def build(*_):
        session = CUDA()
        fallback_refs.append(weakref.ref(session))
        return session

    def primary(feed, options):
        nonlocal calls
        calls += 1
        if calls == 2:
            time.sleep(0.12)  # Simulate ORT returning despite cooperative terminate.
            assert options.terminate
            return [np.asarray([13.0], dtype=np.float32)]
        return [np.asarray([11.0], dtype=np.float32)]

    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(RunOptions=_RunOptions))
    monkeypatch.setattr(trt_health, "cuda_replay_session", build)
    session = trt_health.guard_session(
        _Session(primary), "test_model.onnx", [trt_health.TRT], "test-model")
    feed = {"x": np.asarray([1.0], dtype=np.float32)}

    session.run(None, feed)
    session.run(None, feed)
    assert fallback_refs[0]() is not None

    session.run(None, feed)
    gc.collect()
    assert fallback_refs[0]() is None


def test_primary_recovery_does_not_release_cuda_session_while_replay_is_active(monkeypatch):
    monkeypatch.setenv("ROOP_TRT_FRAME_TIMEOUT", "0.03")
    calls = 0
    fallback_entered = threading.Event()
    finish_fallback = threading.Event()
    fallback_refs = []
    errors = []

    class CUDA:
        def run(self, names, feed):
            fallback_entered.set()
            assert finish_fallback.wait(1.0)
            return [np.asarray([23.0], dtype=np.float32)]

    def build(*_):
        session = CUDA()
        fallback_refs.append(weakref.ref(session))
        return session

    def primary(feed, options):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("transient TensorRT failure")
        return [np.asarray([11.0], dtype=np.float32)]

    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(RunOptions=_RunOptions))
    monkeypatch.setattr(trt_health, "cuda_replay_session", build)
    session = trt_health.guard_session(
        _Session(primary), "test_model.onnx", [trt_health.TRT], "test-model")
    feed = {"x": np.asarray([1.0], dtype=np.float32)}

    def run_failing_call():
        try:
            session.run(None, feed)
        except Exception as exc:  # collected across the worker boundary
            errors.append(exc)

    replay_thread = threading.Thread(target=run_failing_call)
    replay_thread.start()
    assert fallback_entered.wait(1.0)

    np.testing.assert_array_equal(session.run(None, feed)[0], [11.0])
    assert fallback_refs[0]() is not None

    finish_fallback.set()
    replay_thread.join(1.0)
    assert not replay_thread.is_alive()
    assert errors == []
    gc.collect()
    assert fallback_refs[0]() is None


def test_pending_replay_release_survives_another_concurrent_replay(monkeypatch):
    monkeypatch.setenv("ROOP_TRT_FRAME_TIMEOUT", "0.03")
    calls = 0
    fallback_refs = []
    fallback_lock = threading.Lock()
    entered = threading.Condition(fallback_lock)
    replay_count = 0
    finish_fallback = threading.Event()
    errors = []

    class CUDA:
        def run(self, names, feed):
            nonlocal replay_count
            with entered:
                replay_count += 1
                entered.notify_all()
            assert finish_fallback.wait(1.0)
            return [np.asarray([23.0], dtype=np.float32)]

    def build(*_):
        session = CUDA()
        fallback_refs.append(weakref.ref(session))
        return session

    def primary(feed, options):
        nonlocal calls
        calls += 1
        if calls in (1, 3):
            raise RuntimeError("transient TensorRT failure")
        return [np.asarray([11.0], dtype=np.float32)]

    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(RunOptions=_RunOptions))
    monkeypatch.setattr(trt_health, "cuda_replay_session", build)
    session = trt_health.guard_session(
        _Session(primary), "test_model.onnx", [trt_health.TRT], "test-model")
    feed = {"x": np.asarray([1.0], dtype=np.float32)}

    def replay_call():
        try:
            session.run(None, feed)
        except Exception as exc:  # collected across the worker boundary
            errors.append(exc)

    first = threading.Thread(target=replay_call)
    first.start()
    with entered:
        assert entered.wait_for(lambda: replay_count == 1, timeout=1.0)

    session.run(None, feed)  # Healthy primary schedules release after active replays.
    second = threading.Thread(target=replay_call)
    second.start()
    with entered:
        assert entered.wait_for(lambda: replay_count == 2, timeout=1.0)

    finish_fallback.set()
    first.join(1.0)
    second.join(1.0)
    assert not first.is_alive() and not second.is_alive()
    assert errors == []
    gc.collect()
    assert fallback_refs[0]() is None


def test_replay_binding_does_not_keep_released_cuda_session_alive(monkeypatch):
    monkeypatch.setenv("ROOP_TRT_FRAME_TIMEOUT", "0.03")
    calls = 0
    fallback_refs = []

    class Value:
        def __init__(self, target):
            self.target = target
            self._ortvalue = self

        def device_name(self):
            return "cpu"

        def numpy(self):
            return self.target

        @property
        def shape(self):
            return self.target.shape

    class Binding:
        def bind_cpu_input(self, name, value):
            self.feed = value

        def bind_ortvalue_output(self, name, value):
            self.target = value

        def get_outputs(self):
            return [self.target]

        def synchronize_outputs(self):
            pass

    class Session(_Session):
        def io_binding(self):
            return Binding()

        def run_with_iobinding(self, binding, options=None):
            nonlocal calls
            calls += 1
            binding.target.target[:] = 0 if calls == 1 else binding.feed + 1

    class CUDA:
        def io_binding(self):
            return Binding()

        def run_with_iobinding(self, binding, options=None):
            binding.target.target[:] = binding.feed + 2

    def build(*_):
        session = CUDA()
        fallback_refs.append(weakref.ref(session))
        return session

    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(RunOptions=_RunOptions))
    monkeypatch.setattr(trt_health, "cuda_replay_session", build)
    session = trt_health.guard_session(
        Session(lambda *_: None), "test_model.onnx", [trt_health.TRT], "test-model")

    def binding_for(buffer):
        binding = session.io_binding()
        binding.bind_cpu_input("x", np.asarray([2.0, 3.0], dtype=np.float32))
        binding.bind_ortvalue_output("y", Value(buffer))
        return binding

    first_buffer = np.empty((2,), dtype=np.float32)
    first_binding = binding_for(first_buffer)
    session.run_with_iobinding(first_binding)
    np.testing.assert_array_equal(first_buffer, [4.0, 5.0])
    assert first_binding.active is first_binding.primary

    recovered_buffer = np.empty((2,), dtype=np.float32)
    session.run_with_iobinding(binding_for(recovered_buffer))
    gc.collect()
    assert fallback_refs[0]() is None
