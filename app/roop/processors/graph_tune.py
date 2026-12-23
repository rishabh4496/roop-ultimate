"""CUDA graphs for the app's ONNX networks: fixed device I/O and a per-GPU auto-tune.

Used by every face enhancer, the face swapper (single-face path) and the ORT face detectors.

A CUDA graph replays a network's captured kernels in one launch, which removes the per-kernel
launch cost. That cost is a large share of a small, launch-bound network (GPEN-256: 3.60 -> 2.81
ms on TensorRT, 9.42 -> 7.72 ms on the CUDA EP, RTX 4070) and a small share of a large one.
Whether it pays is therefore a property of the network, the GPU, the driver and the provider.
Whether capture works at all is a property of the ORT / TensorRT build. Nothing here assumes
either:

* ``decide(...)`` builds the enhancer's session twice, once plain and once with capture on. It
  runs one probe input through both, requires the graphed output to be finite and equal to the
  plain output, times them interleaved, and keeps the graph only if it is ``MIN_GAIN`` faster.
  The verdict is written to ``models/runtime_profiles/<name>_graph_<id>.json``. Its id covers
  the GPU, compute capability, driver, CUDA, TensorRT, ORT, the provider options and the model
  file, so it is measured once per machine and again after any of those changes.
* A replay reads and writes the device addresses it captured, so a graphed session owns one
  ``FixedIOSlot``: every input and output bound to one device buffer for life, refilled in
  place. A graphed session must never be run through any other binding. Each processor routes
  its ``Run`` through the slot, and its zero-copy ring path is off while it holds one.

Pins: ``ROOP_ENHANCER_GRAPH=0`` / ``1`` for every enhancer, or a list such as
``ROOP_ENHANCER_GRAPH="gfpgan:0,codeformer:1"``. ``ROOP_GPEN256_GRAPH`` still pins GPEN-256.
``ROOP_MODEL_GRAPH`` does the same for the swapper and the detectors (``swap_hyperswap_1a:0``,
``det_10g:0``...).
"""
from __future__ import annotations

import hashlib
import json
import os
import statistics
import threading
import time

import numpy as np

from roop.degrade import swallowed as _swallowed
from roop.stage_profiler import count_transfer

# The graph must be at least this much faster, single-threaded, to be kept. 3% was not enough:
# measured 2026-12-05 on an RTX 4070 (tools/ab_enhancer_graph_run.py), the 512-px GPEN networks
# won 3.1-3.5% in the tune and 1.7-2.9% per face, yet LOST 1.5-2.6% of throughput at 4 threads,
# where several contexts already hide the launch gaps a graph removes. GPEN-256 (10-11% in the
# tune) kept its lead under threads (+3% / +17.5% for GPEN 256 / Pro).
MIN_GAIN = 0.05
TUNE_CALLS = 40          # timed calls per arm per round (scaled down for slow networks)
TUNE_ROUNDS = 3          # interleaved rounds; the median per arm is compared
TUNE_BUDGET_S = 6.0      # rough cap on the timed part of one tune
MAX_ABS_DIFF = 1e-3      # graphed vs plain output, same engine, same input
ENV = 'ROOP_ENHANCER_GRAPH'
MODEL_ENV = 'ROOP_MODEL_GRAPH'   # the same pins for the swapper and the detectors

_lock = threading.Lock()
# ONNX Runtime records a graph on a session's 2nd run (after one ordinary run), in
# cudaStreamCaptureModeGlobal: while it records, ANY other thread's unsafe CUDA call in the
# process fails ("operation not permitted when stream is capturing") and the recording is
# invalidated. And it keeps the graph PER CALLING THREAD (the EP's per-thread context), so every
# new thread that runs a graphed session records again. Measured 2026-12-05 (RTX 4070, CUDA EP,
# 4 worker threads on one graphed swapper): each worker's first calls recorded mid-run and took
# the other threads' cuDNN calls down with them, even with the session recorded at creation.
# Hence two rules: a graphed slot runs on ONE dedicated thread of its own (``_PinnedThread``),
# whoever calls it, and it records there where it is created (``capture``), one slot at a time.
_capture_lock = threading.RLock()
CAPTURE_RUNS = 3
_memo: dict = {}
tune_log: list = []      # every decision taken in this process, for tests and harnesses

_NP = {'tensor(float)': np.float32, 'tensor(float16)': np.float16, 'tensor(double)': np.float64,
       'tensor(int64)': np.int64, 'tensor(int32)': np.int32}


def _lead_name(p) -> str:
    return str(p[0] if isinstance(p, (tuple, list)) else p)


def _is_trt(p) -> bool:
    return 'tensorrt' in _lead_name(p).lower()


def _is_cuda(p) -> bool:
    return _lead_name(p) == 'CUDAExecutionProvider'


def gpu_capable(providers) -> bool:
    """True when the chain leads with TensorRT or CUDA (a CPU-only chain keeps the plain path)."""
    providers = list(providers or ())
    return bool(providers) and (_is_trt(providers[0]) or _is_cuda(providers[0]))


def graph_providers(providers):
    """``providers`` with CUDA-graph capture on for the LEADING GPU provider only.

    TensorRT: ``trt_cuda_graph_enable``. The engine is the same with or without it, so the
    engine cache is shared and no rebuild is paid. CUDA EP: ``enable_cuda_graph``. In a TensorRT
    chain the CUDA EP is the fallback for unsupported nodes, and a graph there would capture
    across the partition boundary, so it is left alone.
    """
    out, done = [], False
    for p in list(providers or ()):
        if not done and isinstance(p, (tuple, list)) and len(p) == 2 and (_is_trt(p) or _is_cuda(p)):
            opts = dict(p[1])
            if _is_trt(p):
                opts['trt_cuda_graph_enable'] = True
            else:
                opts['enable_cuda_graph'] = 1
            out.append((p[0], opts))
            done = True
        elif not done and isinstance(p, str) and (_is_trt(p) or _is_cuda(p)):
            out.append((p, {'trt_cuda_graph_enable': True} if _is_trt(p) else {'enable_cuda_graph': 1}))
            done = True
        else:
            out.append(p)
    return out


def _concrete(shape):
    return all(isinstance(d, int) and d > 0 for d in shape)


def probe_outputs(session, feeds) -> dict:
    """``{output name: (shape, numpy dtype)}`` from one ordinary run. Needed when the model leaves
    output dimensions symbolic (CodeFormer, RestoreFormer++), because a graph needs its output
    buffers before the first run."""
    outs = session.run(None, feeds)
    return {o.name: (list(r.shape), np.dtype(r.dtype).name) for o, r in zip(session.get_outputs(), outs)}


def static_outputs(session):
    """The output spec from the model's metadata, or None if any dimension is symbolic."""
    spec = {}
    for o in session.get_outputs():
        if not _concrete(o.shape) or o.type not in _NP:
            return None
        spec[o.name] = (list(o.shape), np.dtype(_NP[o.type]).name)
    return spec


class _PinnedThread:
    """One daemon thread that runs every call of one graphed slot. Callers block until their
    call has run; an exception is re-raised in the caller."""

    def __init__(self, name):
        import queue
        self._q = queue.SimpleQueue()
        self._t = threading.Thread(target=self._loop, name=name, daemon=True)
        self._t.start()

    def _loop(self):
        while True:
            item = self._q.get()
            if item is None:
                return
            fn, box, ev = item
            try:
                box.append((True, fn()))
            except BaseException as exc:      # handed back to the caller, re-raised there
                box.append((False, exc))
            # Drop this call's references BEFORE waiting for the next one. The closure is
            # `lambda: self._run_many(feed)`, i.e. the slot: held here, it kept every slot (its
            # twin session, TensorRT engine and bound device buffers) alive for the life of the
            # process, and the slot's __del__ - the only thing that closes this thread - never
            # ran. Found 2026-12-07: after ~7,000 tests the full suite still held 36 mask twins.
            item = fn = box = None
            ev.set()

    def call(self, fn):
        if threading.current_thread() is self._t:
            return fn()
        box, ev = [], threading.Event()
        self._q.put((fn, box, ev))
        ev.wait()
        ok, value = box[0]
        if ok:
            return value
        raise value

    def close(self):
        self._q.put(None)


class FixedIOSlot:
    """One session with every input and output bound to one device buffer for its whole life.

    ``inputs``: ``{name: initial host array}`` for EVERY session input. ``primary`` (default: the
    first input) is the one ``run(x)`` refills; the others, such as CodeFormer's fidelity weight,
    are refilled with ``set``. ``outputs``: ``{name: (shape, dtype name)}`` for every output
    (``static_outputs`` or ``probe_outputs``). ``run(x)`` returns the first output as a host
    array; ``run_many(feed)`` refills any inputs and returns every output.
    """

    def __init__(self, session, inputs, outputs, device_id=0, primary=None, pinned=False):
        import onnxruntime as ort
        # A graphed slot runs on its own thread (see _capture_lock): ORT keeps one graph per
        # calling thread, and a second thread would record a second one mid-render.
        self._pin = _PinnedThread(f'graph-slot-{id(self):x}') if pinned else None
        self.session = session
        self.iob = session.io_binding()
        self.inputs = {}
        names = [i.name for i in session.get_inputs()]
        missing = [n for n in names if n not in inputs]
        if missing:
            raise ValueError(f'FixedIOSlot: no initial value for inputs {missing}')
        for n in names:
            v = ort.OrtValue.ortvalue_from_numpy(np.ascontiguousarray(inputs[n]), 'cuda', int(device_id))
            self.iob.bind_ortvalue_input(n, v)
            self.inputs[n] = v
        self.in_name = primary if primary in names else names[0]
        self.x = self.inputs[self.in_name]
        self._x_dtype = np.asarray(inputs[self.in_name]).dtype
        self.outputs = []
        self.out_names = []
        self._out_dtypes = []
        for o in session.get_outputs():
            shape, dtype = outputs[o.name]
            v = ort.OrtValue.ortvalue_from_shape_and_type(list(shape), np.dtype(dtype), 'cuda', int(device_id))
            self.iob.bind_ortvalue_output(o.name, v)
            self.outputs.append(v)
            self.out_names.append(o.name)
            self._out_dtypes.append(np.dtype(dtype))
            if len(self.outputs) == 1:
                self.initial_out_dtype = np.dtype(dtype)
        self.y = self.outputs[0]
        self.initial = {n: np.array(inputs[n], copy=True) for n in names}
        self.device_id = int(device_id)
        self._lock = threading.Lock()
        self._cp = None

    # Host <-> device copies run on this slot's own NON-BLOCKING stream. `update_inplace` and
    # `OrtValue.numpy()` copy on CUDA's legacy default stream, which waits for every other
    # blocking stream on the device: with several worker threads, each copy stalled the other
    # contexts' network runs (RTX 4070, 4 threads, 512 px: the graphed CodeFormer and GPEN-512
    # lost 9.5% and 1.5% of throughput while winning single-threaded).
    def _copier(self):
        if self._cp is None:
            self._cp = False
            if self.device_id >= 0:          # cudart copies use the thread's current device
                try:
                    import ctypes
                    from roop.processors.enhance_common import _cudart
                    lib = _cudart()
                    if lib is not None:
                        prev_dev = ctypes.c_int(-1)
                        restore_dev = False
                        has_get = hasattr(lib, 'cudaGetDevice')
                        has_set = hasattr(lib, 'cudaSetDevice')
                        if self.device_id > 0 and not has_set:
                            return None
                        if has_set:
                            got_prev = has_get and lib.cudaGetDevice(ctypes.byref(prev_dev)) == 0
                            if not got_prev or prev_dev.value != self.device_id:
                                if lib.cudaSetDevice(ctypes.c_int(self.device_id)) != 0:
                                    return None
                                restore_dev = got_prev
                        try:
                            stream = ctypes.c_void_p()
                            if lib.cudaStreamCreateWithFlags(
                                    ctypes.byref(stream), ctypes.c_uint(1)) == 0:     # cudaStreamNonBlocking
                                self._cp = (lib, stream)
                        finally:
                            if restore_dev:
                                lib.cudaSetDevice(prev_dev)
                except Exception as exc:
                    _swallowed('roop/processors/graph_tune.py:copier', exc, 'default-stream copies')
        return self._cp or None

    def _copy(self, dst, src, nbytes, kind):
        """cudaMemcpyAsync on the slot's stream + wait. kind 1 = host->device, 2 = device->host."""
        import ctypes
        cp = self._copier()
        if not cp:
            return False
        lib, stream = cp
        prev_dev = ctypes.c_int(-1)
        restore_dev = False
        if self.device_id >= 0 and hasattr(lib, 'cudaSetDevice'):
            got_prev = hasattr(lib, 'cudaGetDevice') and lib.cudaGetDevice(ctypes.byref(prev_dev)) == 0
            if not got_prev or prev_dev.value != self.device_id:
                if lib.cudaSetDevice(ctypes.c_int(self.device_id)) != 0:
                    return False
                restore_dev = got_prev
        try:
            if lib.cudaMemcpyAsync(ctypes.c_void_p(dst), ctypes.c_void_p(src), ctypes.c_size_t(nbytes),
                                   ctypes.c_int(kind), stream) != 0:
                return False
            return lib.cudaStreamSynchronize(stream) == 0
        finally:
            if restore_dev:
                lib.cudaSetDevice(prev_dev)

    def _call(self, fn):
        pin = getattr(self, '_pin', None)
        return pin.call(fn) if pin is not None else fn()

    def __del__(self):
        pin = getattr(self, '_pin', None)
        if pin is not None:
            pin.close()
        cp = getattr(self, '_cp', None)
        if cp:
            try:
                cp[0].cudaStreamDestroy(cp[1])
            except (AttributeError, TypeError, OSError):  # interpreter shutdown: runtime already gone
                return

    def _upload(self, value, array):
        if not self._copy(value.data_ptr(), array.ctypes.data, array.nbytes, 1):
            value.update_inplace(array)

    def set(self, name, value):
        """Refill a secondary input (same shape and dtype as its initial value)."""
        arr = np.ascontiguousarray(value, dtype=self.initial[name].dtype).reshape(self.initial[name].shape)

        def go():
            with self._lock:
                self._upload(self.inputs[name], arr)
        self._call(go)

    def run(self, x):
        """``x``: host array shaped like the first input -> first output as a host array."""
        out = self._call(lambda: self._run(x))
        # counted here, not in _copy: a pinned slot copies on a thread of its own, which is in no stage
        count_transfer('h2d', np.size(x) * np.dtype(self._x_dtype).itemsize)
        count_transfer('d2h', getattr(out, 'nbytes', 0))
        return out

    def _run(self, x):
        with self._lock:
            self._upload(self.x, np.ascontiguousarray(x, dtype=self._x_dtype))
            self.session.run_with_iobinding(self.iob)
            self.iob.synchronize_outputs()
            out = np.empty(tuple(self.y.shape()), dtype=self.initial_out_dtype)
            if self._copy(out.ctypes.data, self.y.data_ptr(), out.nbytes, 2):
                return out
            return self.y.numpy()

    def matches(self, feed, dtype=True) -> bool:
        """True when ``feed`` names only this slot's inputs, each with its bound shape (and, with
        ``dtype``, its dtype; without, ``run_many`` casts)."""
        try:
            for n, a in feed.items():
                if n not in self.initial:
                    return False
                ref = self.initial[n]
                if tuple(np.shape(a)) != ref.shape:
                    return False
                if dtype and np.asarray(a).dtype != ref.dtype:
                    return False
            return True
        except (TypeError, AttributeError):
            return False

    def run_many(self, feed):
        """Refill the inputs in ``feed`` (others keep their last value), run, and return every
        output as a host array, in the session's output order."""
        outs = self._call(lambda: self._run_many(feed))
        count_transfer('h2d', sum(np.size(a) * self.initial[n].dtype.itemsize for n, a in feed.items()))
        count_transfer('d2h', sum(getattr(out, 'nbytes', 0) for out in outs))
        return outs

    def _run_many(self, feed):
        with self._lock:
            for n, a in feed.items():
                self._upload(self.inputs[n], np.ascontiguousarray(a, dtype=self.initial[n].dtype))
            self.session.run_with_iobinding(self.iob)
            self.iob.synchronize_outputs()
            outs = []
            for v, dt in zip(self.outputs, self._out_dtypes):
                out = np.empty(tuple(v.shape()), dtype=dt)
                if not self._copy(out.ctypes.data, v.data_ptr(), out.nbytes, 2):
                    out = v.numpy()
                outs.append(out)
            return outs

    def run_device(self, x_t, out_dtype=None):
        """The zero-copy route: ``x_t`` (a CUDA torch tensor shaped like the first input) is
        copied device-to-device into the fixed input, the session runs, and a NEW torch tensor
        holding the first output is returned (so it stays valid after the caller's lease ends).
        Both buffers stay ORT-owned. A torch-owned output pointer is what gave UltraMax a
        striped face under TensorRT (``enhance_common.ort_cuda_output_to_torch``). Returns None
        when the CUDA runtime cannot be loaded or the sizes disagree. The caller then takes
        its host path.
        """
        import ctypes
        import torch
        from roop.processors.enhance_common import _cudart, ort_cuda_output_to_torch
        lib = _cudart()
        if lib is None:
            return None
        src = x_t.contiguous()
        nbytes = int(self.x.tensor_size_in_bytes())
        if src.numel() * src.element_size() != nbytes or np.dtype(self._x_dtype).itemsize != src.element_size():
            return None
        # The input was written on the caller's torch stream; wait for it HERE, on the caller's
        # thread, before the slot's own thread copies it.
        torch.cuda.current_stream(src.device).synchronize()
        return self._call(lambda: self._run_device(lib, src, nbytes, out_dtype))

    def run_device_streamed(self, x_t, out_dtype=None):
        """``run_device`` with stream-local ordering only.

        ``run_device`` copies with synchronous ``cudaMemcpy`` on the legacy default stream and
        then ``ort_cuda_output_to_torch``, which calls ``torch.cuda.synchronize()``: a DEVICE-WIDE
        wait, inside the session lease, for every other worker's detector / swapper / mask
        kernels. With a one-context pool every worker queues on that lease, so the wait
        lengthens the serialised section for all of them. This route keeps the discipline the
        host route ``run`` already uses in production: both copies (device-to-device here) go
        on the slot's own non-blocking stream and only that stream is waited on.

        Ordering, all stream-local: the output tensor is allocated on the caller's stream and
        that stream is synchronised BEFORE the slot thread writes it, which covers both the
        input having been written and any earlier kernel still reading the block the caching
        allocator recycled. The slot stream is synchronised before ORT runs and again before
        the tensor is returned. Both buffers stay ORT-owned (no Torch pointer is ever bound).

        Falls back to ``run_device`` when the slot has no private stream (no CUDA runtime or
        stream creation fails). Returns None when the sizes disagree.
        """
        import torch
        if not self._copier():
            return self.run_device(x_t, out_dtype)
        src = x_t.contiguous()
        nbytes = int(self.x.tensor_size_in_bytes())
        if src.numel() * src.element_size() != nbytes or np.dtype(self._x_dtype).itemsize != src.element_size():
            return None
        out = torch.empty(tuple(self.y.shape()), dtype=out_dtype or src.dtype, device=src.device)
        out_bytes = int(self.y.tensor_size_in_bytes())
        if out.numel() * out.element_size() != out_bytes:
            return None
        torch.cuda.current_stream(src.device).synchronize()
        return self._call(lambda: self._run_device_streamed(src, out, nbytes, out_bytes))

    def _run_device_streamed(self, src, out, nbytes, out_bytes):
        with self._lock:
            if not self._copy(self.x.data_ptr(), src.data_ptr(), nbytes, 3):
                return None
            self.session.run_with_iobinding(self.iob)
            self.iob.synchronize_outputs()
            if not self._copy(out.data_ptr(), self.y.data_ptr(), out_bytes, 3):
                return None
            return out

    def _run_device(self, lib, src, nbytes, out_dtype):
        import ctypes
        import torch
        from roop.processors.enhance_common import ort_cuda_output_to_torch
        with self._lock:
            if lib.cudaMemcpy(ctypes.c_void_p(self.x.data_ptr()), ctypes.c_void_p(src.data_ptr()),
                              ctypes.c_size_t(nbytes), ctypes.c_int(3)) != 0:
                return None
            sync = getattr(lib, 'cudaStreamSynchronize', None)
            if sync is None or sync(ctypes.c_void_p(0)) != 0:
                torch.cuda.synchronize()
            self.session.run_with_iobinding(self.iob)
            self.iob.synchronize_outputs()
            return ort_cuda_output_to_torch(self.y, out_dtype or src.dtype)


def image_feeds(session, size, extra=None, dtype=None):
    """Initial inputs for a face network: a probe image for the first input and ``extra`` values
    (default: 0.5 of the declared type, rank 0) for the others."""
    feeds = {}
    for k, i in enumerate(session.get_inputs()):
        if k == 0:
            dt = dtype or _NP.get(i.type, np.float32)
            feeds[i.name] = probe_input(size).astype(dt)
        elif extra and i.name in extra:
            feeds[i.name] = np.asarray(extra[i.name])
        else:
            feeds[i.name] = np.array(0.5, dtype=_NP.get(i.type, np.float32))
    return feeds


def probe_input(size=256):
    """A deterministic face-like input in [-1, 1] (smooth gradients + texture), float32 (1,3,S,S)."""
    rng = np.random.default_rng(1234)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / size
    base = 0.4 * np.sin(6 * xx) * np.cos(5 * yy)
    x = np.stack([base + 0.1 * rng.standard_normal((size, size)).astype(np.float32)
                  for _ in range(3)])[None]
    return np.clip(x, -1.0, 1.0).astype(np.float32)


def _alternate(value):
    """A different value of the same shape and dtype. A scalar goes 0.5 -> 0.9, 0.9 -> 0.3. A
    vector (a swapper's identity embedding) is reversed and negated, which keeps its norm."""
    v = np.asarray(value)
    if v.size > 1 and not np.allclose(v, v.flat[0]):
        return np.ascontiguousarray(-v.reshape(-1)[::-1].reshape(v.shape)).astype(v.dtype)
    return np.where(np.isclose(v, 0.9), 0.3, 0.9).astype(v.dtype).reshape(v.shape)


def _max_diff(a_list, b_list):
    diff, finite = 0.0, True
    for a, b in zip(a_list, b_list):
        a = np.asarray(a, dtype=np.float32)
        b = np.asarray(b, dtype=np.float32)
        finite = finite and bool(np.isfinite(a).all() and np.isfinite(b).all())
        if a.shape != b.shape:
            return float('inf'), finite
        if a.size:
            diff = max(diff, float(np.abs(a - b).max()))
    return diff, finite


def measure(plain_slot, graph_slot, calls=TUNE_CALLS, rounds=TUNE_ROUNDS, x=None):
    """``{'plain_ms', 'graph_ms', 'max_abs_diff', 'finite'}`` for two slots on one input.

    Every SECONDARY input (CodeFormer's fidelity weight) is also changed on both slots and the
    graphed output must follow the plain one. Under TensorRT a replayed graph can keep the value
    it captured for such an input. Measured 2026-12-05: CodeFormer under a TensorRT graph ignored
    a new weight and moved the face by up to 52 levels of 255.
    """
    if x is None:
        shape = plain_slot.x.shape()
        x = probe_input(shape[-1]).astype(plain_slot._x_dtype)
    feed = {plain_slot.in_name: x}
    # EVERY output is compared (a detector has up to nine), not just the first.
    ref = [o.copy() for o in plain_slot.run_many(feed)]
    for _ in range(3):              # capture + settle
        got = [o.copy() for o in graph_slot.run_many(feed)]
    diff, finite = _max_diff(ref, got)
    for name in [n for n in plain_slot.inputs if n != plain_slot.in_name]:
        alt = _alternate(plain_slot.initial[name])
        plain_slot.set(name, alt)
        graph_slot.set(name, alt)
        d, f = _max_diff(plain_slot.run_many(feed), graph_slot.run_many(feed))
        diff, finite = max(diff, d), finite and f
        plain_slot.set(name, plain_slot.initial[name])
        graph_slot.set(name, graph_slot.initial[name])
    # A slow network gets fewer calls so the one-time tune stays a few seconds.
    t0 = time.perf_counter()
    plain_slot.run_many(feed)
    one = max(time.perf_counter() - t0, 1e-4)
    calls = int(max(8, min(calls, TUNE_BUDGET_S / (2 * rounds * one))))
    times = {'plain': [], 'graph': []}
    for r in range(rounds):
        order = (('plain', plain_slot), ('graph', graph_slot))
        for name, slot in (order if r % 2 == 0 else order[::-1]):
            for _ in range(3):
                slot.run_many(feed)
            t0 = time.perf_counter()
            for _ in range(calls):
                slot.run_many(feed)
            times[name].append((time.perf_counter() - t0) / calls * 1e3)
    return {'plain_ms': round(statistics.median(times['plain']), 3),
            'graph_ms': round(statistics.median(times['graph']), 3),
            'max_abs_diff': diff, 'finite': finite, 'calls': calls}


def verdict(m) -> tuple:
    """(use_graph, reason) from a ``measure`` result."""
    if not m.get('finite'):
        return False, 'graph or plain output not finite'
    if m.get('max_abs_diff', 1.0) > MAX_ABS_DIFF:
        return False, f"graphed output differs from plain by {m['max_abs_diff']:.4g}"
    plain, graph = float(m.get('plain_ms') or 0), float(m.get('graph_ms') or 0)
    if plain <= 0 or graph <= 0:
        return False, 'no timing'
    gain = 1.0 - graph / plain
    if gain < MIN_GAIN:
        return False, f'graph {graph:.2f} ms vs plain {plain:.2f} ms ({gain * 100:+.1f}%): below {MIN_GAIN:.0%}'
    return True, f'graph {graph:.2f} ms vs plain {plain:.2f} ms ({gain * 100:+.1f}%)'


def _identity(providers, model_path, device_id, input_shapes=None, precision=None) -> str:
    from roop import backend_manager
    lead = list(providers or ())[:1]
    name, opts = (lead[0] if isinstance(lead[0], (tuple, list)) else (lead[0], {})) if lead else ('', {})
    opts = opts if isinstance(opts, dict) else {}
    if precision is not None:
        eff_precision = str(precision).lower()
    elif opts.get('trt_fp8_enable'):
        eff_precision = 'fp8'
    elif opts.get('trt_bf16_enable'):
        eff_precision = 'bf16'
    elif opts.get('trt_fp16_enable'):
        eff_precision = 'fp16'
    elif opts.get('trt_int8_enable'):
        eff_precision = 'int8'
    else:
        eff_precision = 'fp32'
    digest = None
    try:
        from roop import precision_policy
        digest_fn = getattr(precision_policy, '_model_digest', None)
        if callable(digest_fn):
            candidate = digest_fn(model_path)
            if candidate and candidate != 'missing':
                digest = str(candidate)
    except Exception as exc:
        _swallowed('roop/processors/graph_tune.py:identity_digest', exc, 'falling back to file size')
    if digest is not None:
        model = f"{os.path.basename(str(model_path))}:{digest}"
    else:
        try:
            stat = os.stat(model_path)
            model = f"{os.path.basename(model_path)}:{stat.st_size}"
        except (OSError, TypeError):
            model = os.path.basename(str(model_path))
    ident = {
        'ns': backend_manager.cache_namespace(eff_precision, device_id),
        'provider': str(name),
        'engine_cache': os.path.basename(str(opts.get('trt_engine_cache_path', ''))),
        'level': opts.get('trt_builder_optimization_level'),
        'fp16': opts.get('trt_fp16_enable'),
        'bf16': opts.get('trt_bf16_enable'),
        'fp8': opts.get('trt_fp8_enable'),
        'build_heuristics': opts.get('trt_build_heuristics_enable'),
        'cudnn': opts.get('cudnn_conv_algo_search'),
        'model': model,
    }
    if input_shapes is not None:
        ident['input_shapes'] = input_shapes
    return hashlib.sha256(json.dumps(ident, sort_keys=True, default=str).encode()).hexdigest()[:24]


def _cache_file(name, ident) -> str:
    from roop.utilities import resolve_relative_path
    d = resolve_relative_path('../models/runtime_profiles')
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f'{name}_graph_{ident}.json')


#: Networks whose graph passes the one-thread tune but loses in a render's thread pool, measured; off unless the
#: environment pins them on. The tune times one thread, so it cannot see this.
#: codeformer_fp16 (the CodeFormer fp16 tier's own name; UltraMax runs the same file as 'ultramax' and gains):
#: RTX 4070 TensorRT, in-app Run(), two runs: +6.1% on one thread, -9.4% / -15.0% faces/s at 4 threads, the graph
#: arm swinging 34-47 faces/s round to round against a steady 46 plain (2026-12-05). UltraMax, device input through
#: run_device, gained +6.1% at 4 threads on the same network; this tier copies its input from the host in each call.
DEFAULT_OFF = {'codeformer_fp16'}
#: Name prefixes off by default for the same reason, measured in a real render.
#: 'swap_': RTX 4070 TensorRT, s7.mp4 600 frames, 20 threads, swap not batched (ROOP_BATCH_SWAP=0, the < 10 GB card
#: path), counterbalanced: the job +0.7% (noise; HyperSwap alone is +21% per call), set-up +1.9 s for the swap graph
#: sessions (2026-12-05). On cards >= 10 GB the swap is batched and the graph never ran anyway.
DEFAULT_OFF_PREFIXES = ('swap_',)


def pinned(name, legacy_env=None, env=ENV):
    """'on', 'off' or None for network ``name``: the environment first, then ``DEFAULT_OFF``."""
    pin = _env_pin(name, legacy_env, env)
    key = str(name).lower()
    if pin is None and (key in DEFAULT_OFF or key.startswith(DEFAULT_OFF_PREFIXES)):
        return 'off'
    return pin


def _env_pin(name, legacy_env=None, env=ENV):
    def word(v):
        v = str(v).strip().lower()
        return 'off' if v in ('0', 'off', 'false', 'no') else 'on' if v in ('1', 'on', 'true', 'yes') else None
    if legacy_env and os.environ.get(legacy_env, '').strip():
        w = word(os.environ[legacy_env])
        if w:
            return w
    raw = os.environ.get(env, '').strip()
    if not raw:
        return None
    if ':' not in raw:
        return word(raw)
    for part in raw.split(','):
        k, _, v = part.partition(':')
        if k.strip().lower() == name.lower():
            return word(v)
    return None


class Plan:
    """The tune's answer for one network: ``use`` and the output spec a slot needs."""

    def __init__(self, use, outputs=None, reason=''):
        self.use = bool(use)
        self.outputs = outputs
        self.reason = reason

    def __bool__(self):
        return self.use


def _vram_tight(device_id) -> bool:
    """True when the GPU had under 5% free after the measurement: a timing taken while the
    card pages engine memory says nothing about this network, so it is not cached."""
    try:
        import torch
        if not torch.cuda.is_available():
            return False
        free, total = torch.cuda.mem_get_info(int(device_id))
        return total > 0 and free / total < 0.05
    except Exception as exc:
        _swallowed('roop/processors/graph_tune.py:vram', exc, 'VRAM not checked')
        return False


def decide(model_path, providers, build_session, *, name, size=None, device_id=0, tag=None,
           extra_inputs=None, legacy_env=None, input_dtype=None, plain_session=None,
           feeds=None, primary=None, env=ENV) -> Plan:
    """Whether this machine runs network ``name`` under a CUDA graph. Measured once, then cached.

    ``build_session(providers) -> session`` builds one session with the caller's own builder, so
    provider assertions and engine caches stay the app's. Returns ``Plan(False)`` without
    measuring for a chain that does not lead with a GPU provider, or when a pin says off.
    ``plain_session``: the caller's already-built plain session, used as the plain arm so the
    tune holds one extra session instead of two (it matters on a 6-8 GB card).
    ``feeds`` / ``primary``: explicit initial inputs and the per-call input, for networks that
    are not "one face image first" (a swapper's target + identity, a detector's frame).
    """
    tag = tag or name
    pin = pinned(name, legacy_env, env)
    if pin == 'off' or not gpu_capable(providers):
        return Plan(False, reason='pinned off' if pin == 'off' else 'no GPU provider')
    input_shapes = None
    try:
        if feeds is not None:
            input_shapes = {str(k): list(np.shape(v)) for k, v in sorted(feeds.items())}
        elif size is not None:
            input_shapes = size
        elif plain_session is not None and hasattr(plain_session, 'get_inputs'):
            input_shapes = {str(i.name): list(i.shape) for i in plain_session.get_inputs()}
    except Exception as exc:
        _swallowed('roop/processors/graph_tune.py:input_shapes', exc, 'omitting input_shapes from key', strict=False)
        input_shapes = None
    try:
        ident = _identity(providers, model_path, device_id, input_shapes=input_shapes)
    except Exception as exc:
        _swallowed('roop/processors/graph_tune.py:identity', exc, 'graph off')
        return Plan(False, reason='identity failed')
    with _lock:
        if ident in _memo and (pin != 'on' or _memo[ident].outputs):
            plan = _memo[ident]
            return Plan(True, plan.outputs, 'pinned on') if pin == 'on' else plan
        path = _cache_file(name, ident)
        if pin != 'on':
            try:
                with open(path, encoding='utf-8') as f:
                    cached = json.load(f)
                plan = Plan(cached.get('use_graph'), cached.get('outputs'), cached.get('reason', ''))
                _memo[ident] = plan
                tune_log.append({'tag': tag, 'cached': True, 'use_graph': plan.use})
                # One line per network per process, so a render log shows which graphs ran.
                print(f"[{tag}] CUDA graph {'ON' if plan.use else 'off'} (this GPU's saved verdict)", flush=True)
                return plan
            except (OSError, ValueError):
                pass
        if pin != 'on':
            print(f"[{tag}] auto-tune: measuring CUDA graph vs plain on this GPU (one time)...", flush=True)
        use, record, keep = False, {}, True
        try:
            plain_sess = plain_session if plain_session is not None else build_session(providers)
            if feeds is None:
                feeds = image_feeds(plain_sess, size, extra_inputs, input_dtype)
            outputs = static_outputs(plain_sess) or probe_outputs(plain_sess, feeds)
            if pin == 'on':
                record = {'use_graph': True, 'outputs': outputs, 'reason': 'pinned on'}
                use = True
            else:
                plain = FixedIOSlot(plain_sess, feeds, outputs, device_id, primary)
                graph = FixedIOSlot(build_session(graph_providers(providers)), feeds, outputs,
                                    device_id, primary)
                with _capture_lock:
                    m = measure(plain, graph, x=feeds[plain.in_name])
                use, reason = verdict(m)
                correct = m.get('finite') and m.get('max_abs_diff', 1.0) <= MAX_ABS_DIFF
                if correct and _vram_tight(device_id):
                    # Only the TIMING depends on memory pressure. A graph that returned the wrong
                    # output is refused and cached whatever the memory state.
                    use, keep = False, False
                    reason = f'GPU memory nearly full during the measurement ({reason}); not cached'
                record = dict(m, use_graph=use, reason=reason, outputs=outputs,
                              provider=_lead_name(list(providers)[0]))
                del plain, graph
            del plain_sess
        except Exception as exc:
            reason = f'{type(exc).__name__}: {exc}'
            use, record = False, {'use_graph': False, 'reason': f'capture/measure failed: {reason}'}
            # Running out of memory says nothing about this network: measure again next start.
            keep = not any(k in reason.lower() for k in ('out of memory', 'failed to allocate', 'cudaerrormemoryallocation'))
            _swallowed('roop/processors/graph_tune.py:decide', exc, 'CUDA graph probe failed; plain session')
        plan = Plan(use, record.get('outputs'), record.get('reason', ''))
        if pin != 'on':
            print(f"[{tag}] auto-tune: CUDA graph {'ON' if use else 'off'} -- {plan.reason}", flush=True)
        if pin != 'on' and keep:
            try:
                tmp = f'{path}.{os.getpid()}.tmp'
                with open(tmp, 'w', encoding='utf-8') as f:
                    json.dump(record, f, indent=1)
                os.replace(tmp, path)
            except OSError as exc:
                _swallowed('roop/processors/graph_tune.py:cache_write', exc, 're-measured next start')
        if keep:
            _memo[ident] = plan
        tune_log.append(dict(record, tag=tag, cached=False))
        return plan


def plan_for(model_path, providers, build_session, devicename, *, name, size, tag=None, **kw):
    """``(plan, chain, device_id)`` for a processor's Initialize: the tune's plan (``Plan(False)``
    off the GPU) and the provider chain to build every session of this network with."""
    import roop.globals
    device_id = int(getattr(roop.globals, 'cuda_device_id', 0) or 0)
    if not str(devicename or '').startswith('cuda') or not gpu_capable(providers):
        return Plan(False, reason='not a CUDA device'), providers, device_id
    plan = decide(model_path, providers, build_session, name=name, size=size,
                  device_id=device_id, tag=tag, **kw)
    return plan, (graph_providers(providers) if plan.use else providers), device_id


def capture(slot, runs=CAPTURE_RUNS):
    """Run ``slot`` on its initial inputs until ORT has recorded (and once replayed) its graph,
    holding the process-wide capture lock. Call it where the session is created."""
    with _capture_lock:
        slot.run_many(slot.initial)
        for _ in range(runs - 1):
            slot.run_many({})


def make_slot(plan, session, size=None, device_id=0, extra_inputs=None, input_dtype=None,
              feeds=None, primary=None):
    """The fixed slot for a graphed ``session`` built from ``plan``, its graph already recorded
    (``capture``). Raises if the recording fails."""
    if feeds is None:
        feeds = image_feeds(session, size, extra_inputs, input_dtype)
    outputs = plan.outputs or static_outputs(session)
    if outputs is None:
        raise ValueError('graphed session with symbolic outputs and no probed output spec')
    slot = FixedIOSlot(session, feeds, outputs, device_id, primary, pinned=bool(plan.use))
    capture(slot)
    return slot


class GraphedSession:
    """A drop-in for an ORT session in code that calls ``session.run(names, feed)`` (insightface's
    detectors, YOLOFace). A call whose inputs match the captured shapes replays the graph
    through the slot. Any other call (another detection size, a batch) and every other
    attribute go to the plain session, so behaviour off the captured shape is unchanged.
    If the slot ever raises, it is dropped for good and the plain session takes over.
    """

    def __init__(self, plain, slot, tag=''):
        self._plain = plain
        self._slot = slot
        self._tag = tag
        self._index = {n: i for i, n in enumerate(slot.out_names)}
        self.graph_calls = 0

    @property
    def graphed(self):
        return self._slot is not None

    def run(self, output_names, input_feed, run_options=None):
        slot = self._slot
        if slot is not None and run_options is None and slot.matches(input_feed):
            try:
                outs = slot.run_many(input_feed)
                self.graph_calls += 1
                if not output_names:
                    return outs
                return [outs[self._index[n]] for n in output_names]
            except Exception as exc:
                self._slot = None
                print(f"[{self._tag}] CUDA graph replay failed ({type(exc).__name__}: {exc}); "
                      f"plain session from now on.", flush=True)
                _swallowed('roop/processors/graph_tune.py:GraphedSession.run', exc, 'plain session')
        return self._plain.run(output_names, input_feed, run_options)

    def __getattr__(self, name):
        return getattr(self._plain, name)


def attach(session, model_path, providers, build_session, *, name, feeds, primary=None,
           tag=None, device_id=0):
    """``session``, or a ``GraphedSession`` over it when this GPU's tune keeps a graph for
    network ``name``. ``feeds``: one initial value per input at the shape the app calls most
    (a detector's 1x3x640x640 frame). The graphed twin is built with ``build_session``; the
    plain one stays for every other shape. Never raises: any failure keeps ``session``.
    """
    try:
        if not gpu_capable(providers) or session is None or not hasattr(session, 'run_with_iobinding'):
            return session
        providers_list = list(providers or ())
        sess_providers = list(session.get_providers() or ())
        if not providers_list or not sess_providers:
            return session
        if sess_providers[0] != _lead_name(providers_list[0]):
            return session          # built on a different chain (a step-down): its verdict is not ours
        plan = decide(model_path, providers, build_session, name=name, device_id=device_id,
                      tag=tag, plain_session=session, feeds=feeds, primary=primary, env=MODEL_ENV)
        if not plan:
            return session
        twin = build_session(graph_providers(providers))
        slot = make_slot(plan, twin, device_id=device_id, feeds=feeds, primary=primary)
        return GraphedSession(session, slot, tag or name)
    except Exception as exc:
        _swallowed('roop/processors/graph_tune.py:attach', exc, 'plain session')
        print(f"[{tag or name}] CUDA graph not attached ({type(exc).__name__}: {exc}); plain session.",
              flush=True)
        return session


def strict_builder(model_path, sess_options, tag):
    """``build(chain) -> session`` for a graph twin: the project's strict GPU factory, CPU fallback off."""
    def build(chain):
        from roop.strict_session import create_strictly_accelerated_session
        s = create_strictly_accelerated_session(model_path, providers=chain, sess_options=sess_options,
                                                tag=f'graph:{tag}')
        s.disable_fallback()
        return s
    return build


def detector_graphs_enabled() -> bool:
    """Detector graphs are OPT-IN (``ROOP_DETECTOR_GRAPH=1``). The detector and analyser pools
    are built lazily and rebuilt mid-job (widened for the pre-pass, shrunk back while the video
    reader is still decoding on the GPU), and a graph recorded then would fail that thread's
    CUDA calls (see ``_capture_lock``). The enhancers, the swapper and the masks are built in
    ``ProcessMgr.initialize`` before any worker starts."""
    return os.environ.get('ROOP_DETECTOR_GRAPH', '').strip().lower() in ('1', 'on', 'true', 'yes')


def attach_model(model, providers, *, name, hw, tag=None):
    """Graph an insightface-style model in place (anything holding ``.session`` and
    ``.model_file`` whose code calls ``session.run``): ``model.session`` becomes a
    ``GraphedSession`` when the tune keeps a graph at a ``hw`` x ``hw`` input. ``providers`` must
    be the chain the session was BUILT with; a session whose lead provider differs (a step-down,
    a canary rebuild) is left alone. Returns True when a graph was attached."""
    import roop.globals
    import onnxruntime
    if not detector_graphs_enabled():
        return False
    sess = getattr(model, 'session', None)
    path = getattr(model, 'model_file', None)
    # isinstance: insightface's model_zoo builds a PickableInferenceSession subclass.
    if (not isinstance(sess, onnxruntime.InferenceSession) or isinstance(sess, GraphedSession)
            or not path):
        return False
    try:
        if len(sess.get_inputs()) != 1 or not gpu_capable(providers):
            return False
        providers_list = list(providers or ())
        sess_providers = list(sess.get_providers() or ())
        if not providers_list or not sess_providers:
            return False
        if sess_providers[0] != _lead_name(providers_list[0]):
            return False
        inp = sess.get_inputs()[0]
        if len(inp.shape) != 4:
            return False
        dt = _NP.get(inp.type, np.float32)
        x = probe_input(int(hw)).astype(dt)
        if x.shape[1] != (inp.shape[1] if isinstance(inp.shape[1], int) else 3):
            return False
    except Exception as exc:
        _swallowed('roop/processors/graph_tune.py:attach_model', exc, 'plain session')
        return False
    from roop.utilities import get_onnx_session_options

    def build(chain, _p=path):
        from roop.strict_session import create_strictly_accelerated_session
        s = create_strictly_accelerated_session(_p, providers=chain, sess_options=get_onnx_session_options(),
                                                tag=f'graph:{name}')
        s.disable_fallback()
        return s
    device_id = int(getattr(roop.globals, 'cuda_device_id', 0) or 0)
    new = attach(sess, path, providers, build, name=name, feeds={inp.name: x},
                 tag=tag or name, device_id=device_id)
    if new is sess:
        return False
    model.session = new
    return True


def fixed_feeds(session, hw, low=0.0, high=1.0, seed=11):
    """One deterministic input per session input: batch 1, every other free dimension ``hw``,
    values uniform in [low, high]."""
    rng = np.random.default_rng(seed)
    feeds = {}
    for i in session.get_inputs():
        shape = [d if isinstance(d, int) and d > 0 else (1 if k == 0 else int(hw))
                 for k, d in enumerate(i.shape)]
        feeds[i.name] = rng.uniform(low, high, shape).astype(_NP.get(i.type, np.float32))
    return feeds


def attach_fixed(session, model_path, providers, build_session, *, name, hw, tag=None,
                 low=0.0, high=1.0):
    """``attach`` for a fixed-shape model (the masks): inputs from ``fixed_feeds``. Only a plain
    ``onnxruntime.InferenceSession`` is considered (not an OpenVINO runner or a recorder)."""
    import onnxruntime
    import roop.globals
    if not isinstance(session, onnxruntime.InferenceSession):
        return session
    try:
        feeds = fixed_feeds(session, hw, low, high)
    except Exception as exc:
        _swallowed('roop/processors/graph_tune.py:attach_fixed', exc, 'plain session')
        return session
    return attach(session, model_path, providers, build_session, name=name, feeds=feeds,
                  tag=tag or name, device_id=int(getattr(roop.globals, 'cuda_device_id', 0) or 0))


def reset():
    """Forget in-process verdicts (tests)."""
    with _lock:
        _memo.clear()
        tune_log.clear()
