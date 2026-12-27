"""Validate TensorRT outputs before the caller consumes them and retry on CUDA."""
from __future__ import annotations

from contextlib import contextmanager
import logging
import os
import sys
import threading
import time
import weakref

import numpy as np

from roop.stage_profiler import count_transfer


TRT = 'TensorrtExecutionProvider'
CUDA = 'CUDAExecutionProvider'
_log = logging.getLogger(__name__)
_reported = set()
_report_lock = threading.Lock()
_frame = threading.local()


class TensorRTReplayError(RuntimeError):
    """Neither accelerator could produce an output for an admitted operation."""


def begin_frame():
    _frame.error = None


def check_frame():
    error = getattr(_frame, 'error', None)
    if error is not None:
        _frame.error = None
        raise error


@contextmanager
def frame_scope():
    begin_frame()
    try:
        yield
    finally:
        check_frame()


@contextmanager
def measure_primary():
    """Canaries must see the original provider's result."""
    saved = getattr(_frame, 'measure_primary', False)
    _frame.measure_primary = True
    try:
        yield
    finally:
        _frame.measure_primary = saved


_report_lock = threading.Lock()
_reported = set()
_replay_counts = {}


@contextmanager
def _primary_attempt(ignore_deadline=False):
    saved = getattr(_frame, 'primary_attempt', None)
    attempt = {'ignore_deadline': bool(ignore_deadline), 'healthy': False}
    _frame.primary_attempt = attempt
    try:
        yield attempt
    finally:
        _frame.primary_attempt = saved


@contextmanager
def allow_engine_build():
    """Let a lazy TensorRT build finish, while still checking its output."""
    with _primary_attempt(ignore_deadline=True) as attempt:
        yield attempt


@contextmanager
def exempt_deadline():
    """Skip the per-frame inference deadline during cold engine warmup builds.

    Output validation still runs, and real render calls keep the watchdog.
    """
    saved = getattr(_frame, 'exempt_deadline', False)
    _frame.exempt_deadline = True
    try:
        yield
    finally:
        _frame.exempt_deadline = saved


def replay_counts():
    """Return a snapshot of how many times each tag replayed on CUDA."""
    with _report_lock:
        return dict(_replay_counts)


@contextmanager
def allow_batch_split(size):
    saved = getattr(_frame, 'batch_size', 1)
    _frame.batch_size = size
    try:
        yield
    finally:
        _frame.batch_size = saved


def _report(tag, error):
    with _report_lock:
        _replay_counts[tag] = _replay_counts.get(tag, 0) + 1
        if tag in _reported:
            return
        _reported.add(tag)
    _log.warning('%s: TensorRT inference failed (%s); replaying this operation on CUDA', tag, error)


def validate(outputs, reject_zero=True):
    batch_size = getattr(_frame, 'batch_size', 1)
    for value in outputs:
        if hasattr(value, '_ortvalue'):
            if value.device_name().lower() == 'cpu':
                value = value.numpy()
            else:
                import torch
                value = torch.from_dlpack(value._ortvalue)
        if isinstance(value, np.ndarray):
            if value.size == 0:
                raise ValueError('empty TensorRT tensor')
            low, high = value.min(), value.max()
            healthy = np.isfinite(low) and np.isfinite(high)
            healthy &= not reject_zero or low != 0 or high != 0
            if healthy and reject_zero and batch_size > 1 and value.ndim and value.shape[0] == batch_size:
                healthy = np.any(value.reshape(batch_size, -1), axis=1).all()
        else:
            import torch
            low, high = torch.aminmax(value)
            healthy = bool(torch.isfinite(low) & torch.isfinite(high)
                           & ((low != 0) | (high != 0) | (not reject_zero)))
            if healthy and reject_zero and batch_size > 1 and value.ndim and value.shape[0] == batch_size:
                healthy = bool(value.reshape(batch_size, -1).any(dim=1).all())
        if not healthy:
            raise ValueError('non-finite or all-zero inference tensor')
    return outputs


def run_with_cuda_replay(tag, primary, replay, *, timeout=30.0):
    if getattr(_frame, 'measure_primary', False):
        return primary()
    attempt = getattr(_frame, 'primary_attempt', None)
    skip_deadline = bool(getattr(_frame, 'exempt_deadline', False)) or bool(
        attempt and attempt['ignore_deadline'])
    started = time.monotonic()
    try:
        result = validate(primary())
        if not skip_deadline and time.monotonic() - started >= timeout:
            raise TimeoutError('TensorRT inference deadline exceeded')
        if attempt is not None:
            attempt['healthy'] = True
        return result
    except Exception as error:
        _report(tag, error)
        try:
            return replay()
        except Exception as fallback_error:
            if getattr(_frame, 'batch_size', 1) > 1:
                raise error from fallback_error
            terminal = TensorRTReplayError(f'{tag}: TensorRT and CUDA inference both failed: {fallback_error}')
            _frame.error = terminal
            raise terminal from fallback_error


class _Deadlines:
    """One cooperative ORT watchdog for all in-flight calls."""

    def __init__(self):
        self.condition = threading.Condition()
        self.pending = {}
        self.worker = None

    @contextmanager
    def watch(self, options, timeout):
        token = object()
        with self.condition:
            if self.worker is None:
                self.worker = threading.Thread(target=self._monitor, name='ORT inference deadlines', daemon=True)
                self.worker.start()
            self.pending[token] = time.monotonic() + timeout, options
            self.condition.notify()
        try:
            yield
        finally:
            with self.condition:
                self.pending.pop(token, None)
                self.condition.notify()

    def _monitor(self):
        with self.condition:
            while True:
                if not self.pending:
                    self.condition.wait()
                    continue
                token = min(self.pending, key=lambda item: self.pending[item][0])
                deadline, options = self.pending[token]
                if (remaining := deadline - time.monotonic()) > 0:
                    self.condition.wait(remaining)
                    continue
                options.terminate = True
                self.pending.pop(token)


_deadlines = _Deadlines()


class _Binding:
    """Record the current binding so the CUDA session can use the same buffers."""

    def __init__(self, binding):
        self.active = self.primary = binding
        self.inputs = {}
        self.outputs = {}

    def __getattr__(self, name):
        return getattr(self.active, name)

    def _bind(self, records, method, name, args, kwargs):
        getattr(self.primary, method)(name, *args, **kwargs)
        records[name] = method, args, kwargs

    def bind_input(self, name, *args, **kwargs):
        self._bind(self.inputs, 'bind_input', name, args, kwargs)

    def bind_cpu_input(self, name, *args, **kwargs):
        self._bind(self.inputs, 'bind_cpu_input', name, args, kwargs)

    def bind_ortvalue_input(self, name, *args, **kwargs):
        self._bind(self.inputs, 'bind_ortvalue_input', name, args, kwargs)

    def bind_output(self, name, *args, **kwargs):
        self._bind(self.outputs, 'bind_output', name, args, kwargs)

    def bind_ortvalue_output(self, name, *args, **kwargs):
        self._bind(self.outputs, 'bind_ortvalue_output', name, args, kwargs)

    def clear_binding_inputs(self):
        self.primary.clear_binding_inputs()
        self.inputs.clear()

    def clear_binding_outputs(self):
        self.active = self.primary
        self.primary.clear_binding_outputs()
        self.outputs.clear()

    def synchronize_inputs(self):
        self.primary.synchronize_inputs()

    def replay(self, session):
        try:
            torch = sys.modules.get('torch')
            if torch is not None and torch.cuda.is_initialized():
                options = session.get_provider_options().get(CUDA, {})
                torch.cuda.current_stream(device=int(options.get('device_id', 0))).synchronize()
            self.active = session.io_binding()
            for name, (method, args, kwargs) in (*self.inputs.items(), *self.outputs.items()):
                getattr(self.active, method)(name, *args, **kwargs)
            session.run_with_iobinding(self.active)
            self.active.synchronize_outputs()
            return validate(self.active.get_outputs(), reject_zero=False)
        finally:
            self.active = self.primary


def cuda_replay_session(model, providers):
    from roop.strict_session import create_strictly_accelerated_session

    names = {p[0] if isinstance(p, (tuple, list)) else p: p for p in providers}
    cuda = names.get(CUDA)
    if isinstance(cuda, (tuple, list)):
        options = dict(cuda[1])
    else:
        trt = names.get(TRT)
        options = {'device_id': trt[1].get('device_id', 0)} if isinstance(trt, (tuple, list)) else {}
    options.pop('user_compute_stream', None)
    options.pop('has_user_compute_stream', None)
    options['enable_cuda_graph'] = '0'
    # A replay session is single-operation recovery, not a pooled render session;
    # keep its ORT arena bounded so a rare fallback cannot reserve 10 GiB.
    try:
        _limit = int(options.get('gpu_mem_limit', 0) or 0)
    except (TypeError, ValueError):
        _limit = 0
    _replay_cap = 3 * 1024 * 1024 * 1024
    if _limit <= 0 or _limit > _replay_cap:
        options['gpu_mem_limit'] = str(_replay_cap)
    # Stage 3: the replay is the FP32 re-run of a frame the TensorRT engine got wrong, so it must not drop to
    # TF32 (10-bit mantissa) convolutions, which the chain's CUDA entry enables for speed. A replay is rare
    # (one per failed operation), so strict FP32 costs nothing that matters.
    options['use_tf32'] = '0'
    name = os.path.basename(model) if isinstance(model, (str, os.PathLike)) else 'serialized-onnx'
    session = create_strictly_accelerated_session(
        model, providers=[(CUDA, options)], tag=f'cuda-replay:{name}')
    if session.get_providers()[0] != CUDA:
        raise RuntimeError('CUDA replay session failed provider admission')
    session.disable_fallback()
    return session


def count_host_run(feed, outputs):
    """Count what a run with host arrays moved to the GPU and back. Returns `outputs`."""
    count_transfer('h2d', sum(getattr(value, 'nbytes', 0) for value in feed.values()))
    count_transfer('d2h', sum(getattr(value, 'nbytes', 0) for value in outputs))
    return outputs


def _shape(value):
    shape = getattr(value, 'shape', None)
    if callable(shape):
        try:
            shape = shape()
        except Exception:
            return None
    try:
        return tuple(int(dim) for dim in shape)
    except (TypeError, ValueError):
        return None


def _feed_signature(feed):
    return tuple((str(name), _shape(value), str(getattr(value, 'dtype', '')))
                 for name, value in sorted((feed or {}).items()))


def _binding_signature(binding):
    signature = []
    for name, (method, args, kwargs) in sorted(binding.inputs.items()):
        if method == 'bind_input':
            shape = kwargs.get('shape')
            if shape is None and len(args) >= 4:
                shape = args[3]
            try:
                shape = tuple(int(dim) for dim in shape)
            except (TypeError, ValueError):
                shape = None
            dtype = str(kwargs.get('element_type', args[2] if len(args) >= 3 else ''))
        else:
            value = kwargs.get('input_value')
            if value is None and args:
                value = args[0]
            shape = _shape(value)
            dtype = str(getattr(value, 'dtype', ''))
        signature.append((str(name), shape, dtype))
    return tuple(signature)


def _has_explicit_profile(providers):
    for provider in providers or ():
        if not isinstance(provider, (tuple, list)) or len(provider) != 2:
            continue
        if str(provider[0]) != TRT:
            continue
        options = provider[1] or {}
        if all(options.get(key) for key in (
                'trt_profile_min_shapes', 'trt_profile_opt_shapes', 'trt_profile_max_shapes')):
            return True
    return False


def guard_session(session, model=None, providers=None, tag=None):
    """Install at construction time while retaining the actual ORT session type."""
    import onnxruntime as ort

    if (not hasattr(session, 'disable_fallback') or TRT not in session.get_providers()
            or getattr(session, '_roop_trt_guard', False)):
        return session
    model = model or session._model_path or session._model_bytes
    providers = providers or [(name, options) for name, options in session.get_provider_options().items()]
    tag = tag or (os.path.basename(model) if isinstance(model, str) else 'serialized ONNX')
    session_ref = weakref.ref(session)
    cls = type(session)
    lock = threading.Lock()
    fallback = None
    fallback_users = 0
    fallback_release_pending = False
    primary_ready = set()
    state_lock = threading.Lock()
    profiled = _has_explicit_profile(providers)
    try:
        timeout = max(0.1, float(os.environ.get('ROOP_TRT_FRAME_TIMEOUT', 30.0)))
    except ValueError:
        timeout = 30.0

    def with_cuda_replay(run):
        nonlocal fallback, fallback_users, fallback_release_pending
        with lock:
            if fallback is None:
                fallback = cuda_replay_session(model, providers)
            replay_sess = fallback
            fallback_users += 1
        try:
            return run(replay_sess)
        finally:
            drop = None
            with lock:
                fallback_users -= 1
                if fallback_users == 0 and fallback_release_pending:
                    drop, fallback = fallback, None
                    fallback_release_pending = False
            del drop

    def release_replay_if_primary_healthy():
        nonlocal fallback, fallback_release_pending
        drop = None
        with lock:
            if fallback is None:
                return
            if fallback_users:
                fallback_release_pending = True
            else:
                drop, fallback = fallback, None
                fallback_release_pending = False
        del drop

    def call(primary, replay, run_options, signature):
        if getattr(_frame, 'measure_primary', False):
            return primary(run_options)
        key = None if profiled else signature
        with state_lock:
            building = (key not in primary_ready) or bool(getattr(_frame, 'exempt_deadline', False))
        options = run_options if run_options is not None else ort.RunOptions()

        def watched():
            with _deadlines.watch(options, timeout):
                return primary(options)

        def leased_replay():
            return with_cuda_replay(replay)

        try:
            scope = allow_engine_build() if building else _primary_attempt()
            with scope as attempt:
                result = run_with_cuda_replay(
                    tag, (lambda: primary(options)) if building else watched,
                    leased_replay, timeout=timeout)
            if attempt['healthy']:
                with state_lock:
                    primary_ready.add(key)
                release_replay_if_primary_healthy()
            return result
        finally:
            # A fixed I/O slot can reuse its RunOptions on the following frame.
            if options.terminate:
                options.terminate = False

    def run(output_names, input_feed, run_options=None):
        return count_host_run(input_feed, call(
            lambda opts: cls.run(session_ref(), output_names, input_feed, opts),
            lambda replay_session: validate(
                replay_session.run(output_names, input_feed), reject_zero=False),
            run_options, _feed_signature(input_feed)))

    def io_binding():
        return _Binding(cls.io_binding(session_ref()))

    def run_bound(binding, run_options=None):
        binding.active = binding.primary

        def primary(options):
            cls.run_with_iobinding(session_ref(), binding.primary, options)
            binding.primary.synchronize_outputs()
            return binding.primary.get_outputs()

        call(primary, binding.replay, run_options, _binding_signature(binding))

    session.disable_fallback()
    session._roop_trt_guard = True
    session._roop_release_replay = release_replay_if_primary_healthy
    session.run = run
    session.io_binding = io_binding
    session.run_with_iobinding = run_bound
    return session
