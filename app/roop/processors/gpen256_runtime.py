"""GPEN-256 fast path: fixed device I/O, a CUDA graph, and an automatic per-GPU tune.

Shared by ``Enhance_GPEN`` (size 256, the "GPEN 256" enhancer) and
``Enhance_GPEN256Pro``, which run the same network (gpen_bfr_256.onnx).

WHAT WAS MEASURED (2026-12-05, RTX 4070, tools/bench_gpen256_network.py: network
alone, GPU-resident binding, 32 real FFHQ-aligned faces, interleaved rounds)::

    arm                                 ms/face   vs the FP32 model (32 faces)
    TensorRT shipped (FP16 mixed, L3)     3.98    SSIM 0.850, cosine min 0.916
    TensorRT FP32, builder level 3        4.33    SSIM 0.9999
    TensorRT FP32, builder level 5        3.60    SSIM 0.9998
    TensorRT FP32, L5 + CUDA graph        2.81    SSIM 0.9998   <- shipped from here
    TensorRT FP16 mixed, level 5          3.27    SSIM 0.85 (one build); FP32-faithful (another build)
    CUDA EP FP32 (the RTX 3060 path)      9.42    reference
    CUDA EP FP32 + CUDA graph             7.72    bit-identical
    CUDA EP FP16 weights                  9.34    SSIM 0.85, and not faster
    CUDA EP cudnn EXHAUSTIVE              9.44    no change

So the FP32 network at builder level 5 under a CUDA graph is 29% faster than
what shipped AND it is the model's own output: the FP16 engine's 0.85 SSIM is
the smoother, pinker "plastic GPEN" look (see the look sheet in the commit),
and a FP16 level-5 build lands on either look depending on TensorRT's timing
noise, which no look tuned by eye can rely on. The precision and the builder
level are per-model entries in ``precision_policy`` (``gpen_bfr_256``); this
module owns the session shape a CUDA graph needs.

WHY FIXED I/O. A CUDA graph replays the kernels it captured against the device
addresses it captured. ``bind_cpu_input`` lets ORT allocate a fresh device input
per call, which a replay would not see, so every session here owns one input and
one output buffer on the device for its whole life, refilled in place
(``OrtValue.update_inplace``). One slot per session; the caller's ``exclusive``
lease/lock already guarantees one thread per session at a time.

THE AUTO-TUNE. Whether the graph pays is a property of the GPU, driver and
provider (on a slow card the launch overhead it removes is a smaller share), and
whether capture works at all is a property of the ORT/TensorRT build. So the
first time a GPEN-256 enhancer is initialised on a machine, ``decide_graph``
builds the session both ways, checks the graphed output against the plain one
on the same input, times both interleaved, and keeps the graph only if it is
correct AND at least ``MIN_GAIN`` faster. The verdict is cached under the GPU /
driver / CUDA / TensorRT / ORT identity (``backend_manager.cache_namespace``)
plus the provider chain and model file, so it is paid once per machine and
re-measured after any upgrade. ``ROOP_GPEN256_GRAPH=0/1`` pins it.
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

MIN_GAIN = 0.03          # the graph must be at least this much faster to be kept
TUNE_CALLS = 40          # timed calls per arm per round
TUNE_ROUNDS = 3          # interleaved A/B/A... rounds; the median per arm is compared
MAX_ABS_DIFF = 1e-3      # graphed vs plain output, same engine, same input
ENV = 'ROOP_GPEN256_GRAPH'

_lock = threading.Lock()
_memo: dict = {}
tune_log: list = []      # every decision taken in this process, for tests and harnesses


def _is_trt(p) -> bool:
    return 'tensorrt' in str(p[0] if isinstance(p, (tuple, list)) else p).lower()


def _is_cuda(p) -> bool:
    return str(p[0] if isinstance(p, (tuple, list)) else p) == 'CUDAExecutionProvider'


def gpu_capable(providers) -> bool:
    """True when the chain leads with TensorRT or CUDA (a CPU-only chain keeps the plain path)."""
    providers = list(providers or ())
    return bool(providers) and (_is_trt(providers[0]) or _is_cuda(providers[0]))


def graph_providers(providers):
    """``providers`` with CUDA-graph capture turned on for the leading GPU provider.

    TensorRT: ``trt_cuda_graph_enable``. The engine is the same with or without it,
    so the engine cache is shared and no rebuild is paid. CUDA EP:
    ``enable_cuda_graph``. Only the FIRST GPU provider is changed: in a TensorRT
    chain the CUDA EP is the fallback for unsupported nodes, and a graph there
    would capture across the partition boundary.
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
            key = 'trt_cuda_graph_enable' if _is_trt(p) else 'enable_cuda_graph'
            out.append((p, {key: True if _is_trt(p) else 1}))
            done = True
        else:
            out.append(p)
    return out


class FixedIOSlot:
    """One session with one device input and one device output for its whole life."""

    def __init__(self, session, device_id=0, size=256):
        import onnxruntime as ort
        self.session = session
        self.in_name = session.get_inputs()[0].name
        self.out_name = session.get_outputs()[0].name
        shape = (1, 3, size, size)
        self.x = ort.OrtValue.ortvalue_from_shape_and_type(shape, np.float32, 'cuda', int(device_id))
        self.y = ort.OrtValue.ortvalue_from_shape_and_type(shape, np.float32, 'cuda', int(device_id))
        self.iob = session.io_binding()
        self.iob.bind_ortvalue_input(self.in_name, self.x)
        self.iob.bind_ortvalue_output(self.out_name, self.y)

    def run(self, x):
        """``x``: float32 (1, 3, S, S) host array -> float32 (1, 3, S, S) host array."""
        self.x.update_inplace(np.ascontiguousarray(x, dtype=np.float32))
        self.session.run_with_iobinding(self.iob)
        return self.y.numpy()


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


def _cache_file(ident) -> str:
    from roop.utilities import resolve_relative_path
    d = resolve_relative_path('../models/runtime_profiles')
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f'gpen256_graph_{ident}.json')


def _probe_input(size=256):
    """A deterministic face-like input in [-1, 1] (smooth gradients + texture)."""
    rng = np.random.default_rng(1234)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / size
    base = 0.4 * np.sin(6 * xx) * np.cos(5 * yy)
    x = np.stack([base + 0.1 * rng.standard_normal((size, size)).astype(np.float32)
                  for _ in range(3)])[None]
    return np.clip(x, -1.0, 1.0).astype(np.float32)


def measure(plain_slot, graph_slot, calls=TUNE_CALLS, rounds=TUNE_ROUNDS):
    """``{'plain_ms', 'graph_ms', 'max_abs_diff', 'finite'}`` for two slots on one input."""
    x = _probe_input(plain_slot.x.shape()[-1])
    ref = plain_slot.run(x).copy()
    for _ in range(3):              # capture + settle
        got = graph_slot.run(x).copy()
    diff = float(np.abs(got - ref).max())
    finite = bool(np.isfinite(got).all() and np.isfinite(ref).all())
    times = {'plain': [], 'graph': []}
    for r in range(rounds):
        order = (('plain', plain_slot), ('graph', graph_slot))
        for name, slot in (order if r % 2 == 0 else order[::-1]):
            for _ in range(5):
                slot.run(x)
            t0 = time.perf_counter()
            for _ in range(calls):
                slot.run(x)
            times[name].append((time.perf_counter() - t0) / calls * 1e3)
    return {'plain_ms': round(statistics.median(times['plain']), 3),
            'graph_ms': round(statistics.median(times['graph']), 3),
            'max_abs_diff': diff, 'finite': finite}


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


def decide_graph(model_path, providers, build_session, device_id=0, tag='gpen256'):
    """Whether this machine runs GPEN-256 under a CUDA graph. Measured once, then cached.

    ``build_session(providers) -> session`` builds one session (the caller's own
    strict builder, so provider assertions and engine caches are the app's).
    Returns False without measuring for a chain that does not lead with a GPU
    provider, or when the env var pins it.
    """
    pinned = os.environ.get(ENV, '').strip().lower()
    if pinned in ('0', 'off', 'false', 'no'):
        return False
    if not gpu_capable(providers):
        return False
    if pinned in ('1', 'on', 'true', 'yes'):
        return True
    try:
        ident = _identity(providers, model_path, device_id)
    except Exception as exc:
        _swallowed('roop/processors/gpen256_runtime.py:identity', exc, 'graph off')
        return False
    with _lock:
        if ident in _memo:
            return _memo[ident]
        path = _cache_file(ident)
        try:
            with open(path, encoding='utf-8') as f:
                cached = json.load(f)
            use = bool(cached.get('use_graph'))
            _memo[ident] = use
            tune_log.append({'tag': tag, 'cached': True, 'use_graph': use})
            return use
        except (OSError, ValueError):
            pass
        print(f"[{tag}] auto-tune: measuring CUDA graph vs plain on this GPU (one time)...",
              flush=True)
        use, record = False, {}
        try:
            plain = FixedIOSlot(build_session(providers), device_id)
            graph = FixedIOSlot(build_session(graph_providers(providers)), device_id)
            m = measure(plain, graph)
            use, reason = verdict(m)
            record = dict(m, use_graph=use, reason=reason, provider=str(
                (providers[0][0] if isinstance(providers[0], (tuple, list)) else providers[0])))
            del plain, graph
        except Exception as exc:
            reason = f'{type(exc).__name__}: {exc}'
            record = {'use_graph': False, 'reason': f'capture/measure failed: {reason}'}
            _swallowed('roop/processors/gpen256_runtime.py:decide_graph', exc,
                       'CUDA graph probe failed; plain session')
        print(f"[{tag}] auto-tune: CUDA graph {'ON' if use else 'off'} -- {record.get('reason')}",
              flush=True)
        try:
            tmp = f'{path}.{os.getpid()}.tmp'
            with open(tmp, 'w', encoding='utf-8') as f:
                json.dump(record, f, indent=1)
            os.replace(tmp, path)
        except OSError as exc:
            _swallowed('roop/processors/gpen256_runtime.py:cache_write', exc, 're-measured next start')
        _memo[ident] = use
        tune_log.append(dict(record, tag=tag, cached=False))
        return use


def reset():
    """Forget in-process verdicts (tests)."""
    with _lock:
        _memo.clear()
        tune_log.clear()
