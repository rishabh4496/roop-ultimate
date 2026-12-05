"""CUDA graphs for the face enhancers' networks: fixed device I/O and a per-GPU auto-tune.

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

Pins: ``ROOP_ENHANCER_GRAPH=0`` / ``1`` for every network, or a list such as
``ROOP_ENHANCER_GRAPH="gfpgan:0,codeformer:1"``. ``ROOP_GPEN256_GRAPH`` still pins GPEN-256.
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

_lock = threading.Lock()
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


class FixedIOSlot:
    """One session with every input and output bound to one device buffer for its whole life.

    ``inputs``: ``{name: initial host array}`` for EVERY session input. The first input is the
    face. The others, such as CodeFormer's fidelity weight, are refilled with ``set``.
    ``outputs``: ``{name: (shape, dtype name)}`` for every output (``static_outputs`` or
    ``probe_outputs``). ``run(x)`` returns the first output as a host array.
    """

    def __init__(self, session, inputs, outputs, device_id=0):
        import onnxruntime as ort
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
        self.in_name = names[0]
        self.x = self.inputs[self.in_name]
        self._x_dtype = np.asarray(inputs[self.in_name]).dtype
        self.outputs = []
        for o in session.get_outputs():
            shape, dtype = outputs[o.name]
            v = ort.OrtValue.ortvalue_from_shape_and_type(list(shape), np.dtype(dtype), 'cuda', int(device_id))
            self.iob.bind_ortvalue_output(o.name, v)
            self.outputs.append(v)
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
            if self.device_id == 0:          # cudart copies use the thread's current device
                try:
                    import ctypes
                    from roop.processors.enhance_common import _cudart
                    lib = _cudart()
                    stream = ctypes.c_void_p()
                    if lib is not None and lib.cudaStreamCreateWithFlags(
                            ctypes.byref(stream), ctypes.c_uint(1)) == 0:     # cudaStreamNonBlocking
                        self._cp = (lib, stream)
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
        if lib.cudaMemcpyAsync(ctypes.c_void_p(dst), ctypes.c_void_p(src), ctypes.c_size_t(nbytes),
                               ctypes.c_int(kind), stream) != 0:
            return False
        return lib.cudaStreamSynchronize(stream) == 0

    def __del__(self):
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
        with self._lock:
            self._upload(self.inputs[name], np.ascontiguousarray(value, dtype=self.initial[name].dtype)
                         .reshape(self.initial[name].shape))

    def run(self, x):
        """``x``: host array shaped like the first input -> first output as a host array."""
        with self._lock:
            self._upload(self.x, np.ascontiguousarray(x, dtype=self._x_dtype))
            self.session.run_with_iobinding(self.iob)
            self.iob.synchronize_outputs()
            out = np.empty(tuple(self.y.shape()), dtype=self.initial_out_dtype)
            if self._copy(out.ctypes.data, self.y.data_ptr(), out.nbytes, 2):
                return out
            return self.y.numpy()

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
        with self._lock:
            # The input was written on the caller's torch stream; cudaMemcpy runs on the legacy
            # default stream and ORT on its own, so each hand-over is a host-side wait.
            torch.cuda.current_stream(src.device).synchronize()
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
    """A different value of the same shape and dtype (0.5 -> 0.9, 0.9 -> 0.3)."""
    v = np.asarray(value)
    return np.where(np.isclose(v, 0.9), 0.3, 0.9).astype(v.dtype).reshape(v.shape)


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
    ref = np.asarray(plain_slot.run(x), dtype=np.float32).copy()
    for _ in range(3):              # capture + settle
        got = np.asarray(graph_slot.run(x), dtype=np.float32).copy()
    diff = float(np.abs(got - ref).max())
    finite = bool(np.isfinite(got).all() and np.isfinite(ref).all())
    for name in [n for n in plain_slot.inputs if n != plain_slot.in_name]:
        alt = _alternate(plain_slot.initial[name])
        plain_slot.set(name, alt)
        graph_slot.set(name, alt)
        a = np.asarray(plain_slot.run(x), dtype=np.float32)
        b = np.asarray(graph_slot.run(x), dtype=np.float32)
        diff = max(diff, float(np.abs(a - b).max()))
        finite = finite and bool(np.isfinite(b).all())
        plain_slot.set(name, plain_slot.initial[name])
        graph_slot.set(name, graph_slot.initial[name])
    # A slow network gets fewer calls so the one-time tune stays a few seconds.
    t0 = time.perf_counter()
    plain_slot.run(x)
    one = max(time.perf_counter() - t0, 1e-4)
    calls = int(max(8, min(calls, TUNE_BUDGET_S / (2 * rounds * one))))
    times = {'plain': [], 'graph': []}
    for r in range(rounds):
        order = (('plain', plain_slot), ('graph', graph_slot))
        for name, slot in (order if r % 2 == 0 else order[::-1]):
            for _ in range(3):
                slot.run(x)
            t0 = time.perf_counter()
            for _ in range(calls):
                slot.run(x)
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


def _identity(providers, model_path, device_id) -> str:
    from roop import backend_manager
    lead = list(providers or ())[:1]
    name, opts = (lead[0] if isinstance(lead[0], (tuple, list)) else (lead[0], {})) if lead else ('', {})
    try:
        stat = os.stat(model_path)
        model = f"{os.path.basename(model_path)}:{stat.st_size}"
    except OSError:
        model = os.path.basename(str(model_path))
    ident = {
        'ns': backend_manager.cache_namespace('fp32', device_id),
        'provider': str(name),
        'engine_cache': os.path.basename(str(opts.get('trt_engine_cache_path', ''))),
        'level': opts.get('trt_builder_optimization_level'),
        'fp16': opts.get('trt_fp16_enable'),
        'cudnn': opts.get('cudnn_conv_algo_search'),
        'model': model,
    }
    return hashlib.sha256(json.dumps(ident, sort_keys=True, default=str).encode()).hexdigest()[:24]


def _cache_file(name, ident) -> str:
    from roop.utilities import resolve_relative_path
    d = resolve_relative_path('../models/runtime_profiles')
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f'{name}_graph_{ident}.json')


def pinned(name, legacy_env=None):
    """'on', 'off' or None for network ``name`` from the environment."""
    def word(v):
        v = str(v).strip().lower()
        return 'off' if v in ('0', 'off', 'false', 'no') else 'on' if v in ('1', 'on', 'true', 'yes') else None
    if legacy_env and os.environ.get(legacy_env, '').strip():
        w = word(os.environ[legacy_env])
        if w:
            return w
    raw = os.environ.get(ENV, '').strip()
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


def decide(model_path, providers, build_session, *, name, size, device_id=0, tag=None,
           extra_inputs=None, legacy_env=None, input_dtype=None, plain_session=None) -> Plan:
    """Whether this machine runs network ``name`` under a CUDA graph. Measured once, then cached.

    ``build_session(providers) -> session`` builds one session with the caller's own builder, so
    provider assertions and engine caches stay the app's. Returns ``Plan(False)`` without
    measuring for a chain that does not lead with a GPU provider, or when a pin says off.
    ``plain_session``: the caller's already-built plain session, used as the plain arm so the
    tune holds one extra session instead of two (it matters on a 6-8 GB card).
    """
    tag = tag or name
    pin = pinned(name, legacy_env)
    if pin == 'off' or not gpu_capable(providers):
        return Plan(False, reason='pinned off' if pin == 'off' else 'no GPU provider')
    try:
        ident = _identity(providers, model_path, device_id)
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
                return plan
            except (OSError, ValueError):
                pass
        if pin != 'on':
            print(f"[{tag}] auto-tune: measuring CUDA graph vs plain on this GPU (one time)...", flush=True)
        use, record, keep = False, {}, True
        try:
            plain_sess = plain_session if plain_session is not None else build_session(providers)
            feeds = image_feeds(plain_sess, size, extra_inputs, input_dtype)
            outputs = static_outputs(plain_sess) or probe_outputs(plain_sess, feeds)
            if pin == 'on':
                record = {'use_graph': True, 'outputs': outputs, 'reason': 'pinned on'}
                use = True
            else:
                plain = FixedIOSlot(plain_sess, feeds, outputs, device_id)
                graph = FixedIOSlot(build_session(graph_providers(providers)), feeds, outputs, device_id)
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


def make_slot(plan, session, size, device_id=0, extra_inputs=None, input_dtype=None):
    """The fixed slot for a graphed ``session`` built from ``plan``."""
    feeds = image_feeds(session, size, extra_inputs, input_dtype)
    outputs = plan.outputs or static_outputs(session)
    if outputs is None:
        raise ValueError('graphed session with symbolic outputs and no probed output spec')
    return FixedIOSlot(session, feeds, outputs, device_id)


def reset():
    """Forget in-process verdicts (tests)."""
    with _lock:
        _memo.clear()
        tune_log.clear()
