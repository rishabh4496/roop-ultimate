from roop.degrade import swallowed as _swallowed
from roop.gpu_recovery import is_fatal_cuda_error as _is_fatal_cuda_error
import math
import os
import sys
import threading
import contextlib
from queue import Queue
from typing import Any, Optional
import insightface

import roop.globals
from roop.typing import Frame, Face
from roop import session_pool

import cv2
import numpy as np
from skimage import transform as trans
from roop.capturer import get_video_frame
from roop.utilities import resolve_relative_path, conditional_download, get_onnx_session_options
from roop.nms import bind_instance_nms
from roop import face_contact
from roop.face_sanity import sanitize_faces
from roop.precision_policy import providers_for, bundle_member_providers
from roop.backend_manager import build_session_with_fallback
from roop import baseline_probe as _bp
from roop import face_detector as _fd

# Pool of independent insightface FaceAnalysis instances (opt-in, ROOP_DETMASK_POOL).
#
# Detection is ~43% of video time and runs single-threaded behind the global GPU
# lock. A single FaceAnalysis instance is NOT safe to call concurrently (its models
# share buffers/caches), so to detect on N threads at once each worker leases its
# OWN instance from this pool — the same pattern the swapper uses. Instances keep
# the normal providers (TensorRT) so per-call speed is unchanged (CUDA FP32 was
# benchmarked slower); only the serialisation is removed. Without the env var the
# pool is size 1 and detection falls back to the single shared instance serialised
# by the global lock — the original, known-safe behaviour.
FACE_ANALYSER = None              # primary instance (== FACE_ANALYSER_POOL[0])
FACE_ANALYSER_POOL = []           # all instances (length 1 when not pooling)
_ANALYSER_Q = None                # lease queue (only used when pooling)
_ANALYSER_DET_SIZE = None         # det_size the pool was built with (rebuild on change)
_ANALYSER_DET_THRESH = None       # det_thresh the pool was built with (rebuild on change)
_ANALYSER_ENGINE = None           # detector engine the pool was built with (rebuild on change)
_ANALYSER_LM68_LAZY = None        # lm68_lazy the pool was built with (rebuild on change)
# Set by shrink_analysis_pools once a replayed render's pre-pass is over: the widest the
# pool may be until it is next released. None = the pool's own sizing rules.
_ANALYSER_POOL_CEILING = None
THREAD_LOCK_ANALYSER = threading.Lock()
THREAD_LOCK_SWAPPER = threading.Lock()
FACE_SWAPPER = None
# Pool rebuilds can happen while a preview detector is still using an instance.
# Keep leases tied to the queue they acquired from and make teardown wait for
# those leases before destroying the old sessions. Without this, the global
# queue was replaced with None and the returning worker raised
# ``AttributeError: 'NoneType' object has no attribute 'put'``; get_all_faces
# swallowed that exception as "no faces", making preview return the raw frame.
_ANALYSER_LEASE_COND = threading.Condition()
_ANALYSER_LEASES = 0


def _desired_det_size():
    val = getattr(roop.globals, 'face_detector_size', '640')
    if val is None or str(val).strip().lower() in ('', 'auto', 'default'):
        # RuntimeOptimizer publishes this only for an automatic setting.  An
        # explicit face_detector_size is never replaced by a workload hint.
        val = os.environ.get('ROOP_RUNTIME_DETECTOR_RESOLUTION', '640')
    if isinstance(val, bool):
        return (640, 640) if val else (320, 320)
    try:
        sz = max(320, min(1280, int(val)))
        return (sz, sz)
    except Exception as _degrade_error:
        _swallowed("roop/face_util.py:56", _degrade_error, "fallback continued")
        return (640, 640)


# Engines that bring their OWN detector and only borrow buffalo_l's aux models
# via _hybrid_detector_faces (which skips taskname == 'detection').
_HYBRID_ENGINES = ('yoloface', 'retinaface', 'retinaface_r50', 'retinaface_r50_gpu', 'yunet')


def _current_engine():
    return getattr(roop.globals, 'detector_engine', 'scrfd')


def _hybrid_engine_active() -> bool:
    return _current_engine() in _HYBRID_ENGINES


def _face_analysis_providers():
    """Use the configured provider chain for every RTX hardware tier.

    Low-VRAM cards remain bounded by the single-context/session-pool policy.
    TensorRT is not silently removed from the FaceAnalysis bundle based only on
    total VRAM, because that made the UI claim TensorRT was unavailable even
    when the provider was installed and usable.
    """
    providers = list(roop.globals.execution_providers or [])
    # CFG IS NOT POPULATED UNTIL THE FIRST RUN PREPARES THE ENVIRONMENT, but the
    # API starts serving as soon as it binds.  A request that reaches a detector
    # before then -- loading a faceset from the library right after launch, for
    # instance -- raised `AttributeError: 'NoneType' has no attribute
    # 'force_cpu'` here.  `get_all_faces` swallows detector exceptions, so the
    # visible result was a faceset that ingested ZERO faces, and in a render it
    # is every frame written through unswapped with no error.
    #
    # `retinaface.py` and `yoloface.py` already guard this exact attribute the
    # same way; face_util was the outlier.  Absent config means "no override",
    # which is the same answer a default Settings gives.
    if roop.globals.CFG is not None and roop.globals.CFG.force_cpu:
        return ["CPUExecutionProvider"]
    return _detector_offload(providers)


def _detector_offload(providers):
    """Offer this small-model bundle to an OpenVINO NPU / iGPU when configured.

    Off unless the user sets ROOP_DETECTOR_OPENVINO, and a no-op on a build
    without the provider -- see the rationale in face_analyser. Imported
    locally because face_analyser imports this module.
    """
    try:
        from roop.face_analyser import detector_providers
        return detector_providers(providers, 'face_detection')
    except Exception as _degrade_error:
        _swallowed("roop/face_util.py:131", _degrade_error, "fallback continued")
        return providers


def analysis_pooled() -> bool:
    """True when >1 independent FaceAnalysis instance exists, i.e. detection can
    run lock-free concurrently (each worker leases its own instance)."""
    return len(FACE_ANALYSER_POOL) > 1


def _probe_analyser(fa, requested):
    """Measurement only (roop/baseline_probe.py): log every session this
    FaceAnalysis owns once, and count the aux models' own `get` calls.

    The counters wrap the MODEL, not a caller, so they hold for every path that
    reaches it: `FaceAnalysis.get`, `_hybrid_detector_faces`, the CLAHE rescue and
    `ensure_landmark_3d_68`.
    """
    try:
        _bp.log_analyser_build(fa, getattr(roop.globals, 'g_desired_face_analysis', None))
        owned = dict(fa.models)
        if getattr(fa, 'lm68_model', None) is not None:
            owned['landmark_3d_68'] = fa.lm68_model
        if getattr(fa, 'det_model', None) is not None:
            owned['detection'] = fa.det_model
        for task, model in owned.items():
            sess = getattr(model, 'session', None)
            if sess is not None and hasattr(sess, 'get_providers'):
                _bp.log_session('buffalo_l:%s' % task, sess, requested,
                                model_file=getattr(model, 'model_file', None))
            if task == 'detection':
                _bp.wrap_counter(model, 'detect', 'aux.buffalo_l.detection.detect')
            else:
                _bp.wrap_counter(model, 'get', 'aux.buffalo_l.%s.get' % task)
    except Exception as _degrade_error:
        _swallowed("roop/face_util.py:_probe_analyser", _degrade_error, "probe skipped")


@contextlib.contextmanager
def _per_model_precision(chains):
    """While a FaceAnalysis is constructed, give each file of the bundle its own precision.

    insightface builds every file of buffalo_l from ONE provider chain, so trt_precision could only ever be global. The
    router resolves `model_zoo.get_model` at call time, so wrapping it here (and restoring it in `finally`) needs no change
    to site-packages. A file with no per-model precision gets the chain it was handed, untouched. `chains` records the chain
    each file was really built with, which the canary needs to rebuild a file on FP32 without guessing at options.
    Callers hold THREAD_LOCK_ANALYSER, so the swap is never observed by a second builder.
    """
    from insightface.model_zoo import model_zoo as _mz
    original = _mz.get_model

    def get_model(name, **kwargs):
        chain = kwargs.get('providers')
        if chain:
            member = bundle_member_providers('recognition:buffalo_l', chain, name)
            if member is not None:
                kwargs['providers'] = chain = member
        chains[os.path.normcase(os.path.abspath(name))] = list(chain or [])
        return original(name, **kwargs)

    _mz.get_model = get_model
    try:
        yield
    finally:
        _mz.get_model = original


def _guard_aux_models(fa, chains):
    """Startup canary (roop/aux_canary.py) for the buffalo files it covers: w600k_r50, 2d106det, 1k3d68.

    Each live TensorRT session is compared against a CUDA FP32 reference on two fixed inputs; the verdict is cached by engine
    hash, so only the first start after an engine changes pays for a reference session. A failing file is rebuilt on a
    TensorRT FP32 engine and then CUDA/CPU - the model's `session` is replaced in place, which is all insightface reads.
    """
    try:
        from roop import aux_canary
        if not aux_canary.enabled():
            return
        import onnxruntime
        owned = dict(fa.models)
        if getattr(fa, 'lm68_model', None) is not None:
            owned['landmark_3d_68'] = fa.lm68_model
        for _task, model in owned.items():
            model_file = getattr(model, 'model_file', None)
            stem = aux_canary.stem_of(model_file)
            chain = chains.get(os.path.normcase(os.path.abspath(model_file))) if model_file else None
            if stem not in aux_canary.SPECS or not chain or getattr(model, 'session', None) is None:
                continue

            def _build(c, _f=model_file):
                return onnxruntime.InferenceSession(_f, get_onnx_session_options(), providers=c)
            session, _used, _verdict = aux_canary.guard(stem, model.session, model_file, chain, _build)
            if session is not model.session:
                model.session = session
    except Exception as _degrade_error:
        _swallowed("roop/face_util.py:_guard_aux_models", _degrade_error, "canary skipped")


# The bundle models graphed at their fixed input (graph_tune): the detector, which the default
# 'scrfd' engine always runs at 640, and the 106-point landmark model (192). Recognition and
# gender/age are not: recognition is batched per frame and w600k_r50 is 166 MB per twin.
_GRAPH_BUNDLE = {'detection': 640, 'landmark_2d_106': 192}


def _graph_bundle_models(fa, chains, built):
    """Per-GPU CUDA-graph auto-tune for the bundle's detector and 2d106 landmark model. A model
    whose session the canary or the OpenVINO offload replaced keeps that session untouched."""
    try:
        from roop.processors import graph_tune
        for task, hw in _GRAPH_BUNDLE.items():
            model = fa.models.get(task)
            if model is None or getattr(model, 'session', None) is not built.get(task):
                continue
            model_file = getattr(model, 'model_file', None)
            chain = chains.get(os.path.normcase(os.path.abspath(model_file))) if model_file else None
            if not chain:
                continue
            stem = os.path.splitext(os.path.basename(model_file))[0]
            graph_tune.attach_model(model, chain, name=f'det_{stem}' if task == 'detection' else stem,
                                    hw=hw, tag=f'buffalo_l:{stem}')
    except Exception as _degrade_error:
        _swallowed("roop/face_util.py:_graph_bundle_models", _degrade_error, "plain sessions")


def _offload_aux_models(fa):
    """Hand the bundle's SCRFD detector and w600k_r50 embedder to the native OpenVINO runner, when asked.

    Off unless ROOP_OPENVINO_NATIVE names a usable device (see roop/openvino_runner.py for why it is opt-in and
    why `auto` never takes the discrete NVIDIA card). Only the small per-face graphs move; the swapper and the
    restorer stay on the primary provider. `model.session` is replaced in place, which is all insightface reads,
    so `fa.det_model` (the same object) follows. With the variable unset this is a dict lookup per model.
    With ROOP_OPENVINO_RECORD set the ORT session is wrapped to capture real INT8 calibration inputs instead."""
    try:
        from roop import openvino_runner
        for _task, model in list(fa.models.items()):
            model_file = getattr(model, 'model_file', None)
            session = getattr(model, 'session', None)
            if session is None or openvino_runner.family_for_file(model_file) not in ('scrfd', 'arcface'):
                continue
            adopted = openvino_runner.adopt(model_file, session)
            if adopted is not session:
                model.session = adopted
    except Exception as _degrade_error:
        _swallowed("roop/face_util.py:_offload_aux_models", _degrade_error, "aux models stay on the primary provider")


def _build_face_analyser():
    model_path = resolve_relative_path('..')
    allowed_modules = roop.globals.g_desired_face_analysis
    providers = _face_analysis_providers()
    providers, _precision = providers_for('recognition:buffalo_l', providers)
    _requested_providers = list(providers)      # before any step-down (baseline_probe)
    _bundle_chains = {}                         # file -> the chain it was built with (per-model precision, canary)

    def _construct(chain):
        with _per_model_precision(_bundle_chains):
            return insightface.app.FaceAnalysis(
                name="buffalo_l", root=model_path, providers=chain,
                allowed_modules=allowed_modules,
                sess_options=get_onnx_session_options())
    # buffalo_l builds several sessions at once, so a TensorRT engine failure
    # here used to take the whole application down at startup on a machine
    # where CUDA would have run every one of them. Step down instead, loudly.
    fa, providers = build_session_with_fallback(_construct, providers, tag='buffalo_l')
    fa.prepare(
        ctx_id=0,
        det_size=_desired_det_size(),
        det_thresh=getattr(roop.globals, 'face_detector_threshold', 0.60),
    )
    # With a hybrid engine selected, buffalo_l's own SCRFD detector is never
    # called — _hybrid_detector_faces skips taskname == 'detection' and uses the
    # engine's detector instead. insightface asserts 'detection' is present at
    # construction and prepare() needs it, so it can only be dropped afterwards;
    # doing so frees one unused det_10g session PER pool instance. fa.det_model
    # is left None deliberately: the det_size/det_thresh writes onto it in
    # _detect_faces_raw are guarded on getattr(fa.det_model, ...) being non-None,
    # and are only how SCRFD is steered — a hybrid engine is passed the effective
    # values as arguments instead, so the hole costs it nothing.
    # _ensure_face_analyser tracks the engine so switching back to SCRFD (which
    # does need fa.get()) rebuilds the pool rather than hitting the hole.
    # Same trick, for the same reason, on the OTHER model the pipeline does not
    # always need. When landmark_3d_68 was requested by autorotate alone
    # (roop.globals.lm68_lazy — see ProcessMgr.initialize), it is loaded but
    # taken out of the per-face loop, and run on demand by ensure_landmark_3d_68
    # for the frames whose orientation is actually in question. Measured on this
    # machine it is 2.23 ms per face, and leaving it in the loop cost 19% of
    # detection throughput (230 -> 187 calls/s, 4 threads, RTX 4070 / TensorRT /
    # retinaface_r50 @640) on footage where no head is rolled at all.
    fa.lm68_model = None
    if getattr(roop.globals, 'lm68_lazy', False):
        fa.lm68_model = fa.models.pop('landmark_3d_68', None)
    if _hybrid_engine_active():
        fa.models.pop('detection', None)
        fa.det_model = None
    else:
        # The default engine decodes and suppresses inside insightface (det_10g
        # routes to its RetinaFace class, whatever our engine name says), so its
        # own nms() is the one that would delete the second of two touching
        # faces. Give this INSTANCE the shared rule the other engines use
        # (identical signature and contract; site-packages untouched) —
        # otherwise the DEFAULT engine would be the only one still dropping
        # them. See roop/nms.py.
        bind_instance_nms(fa.det_model)
    _built_sessions = {t: getattr(m, 'session', None) for t, m in fa.models.items()}
    _guard_aux_models(fa, _bundle_chains)
    _offload_aux_models(fa)
    _graph_bundle_models(fa, _bundle_chains, _built_sessions)
    from roop.trt_health import guard_session
    for model in (*fa.models.values(), fa.lm68_model):
        if model is not None:
            model.session = guard_session(getattr(model, 'session', None))
    _probe_analyser(fa, _requested_providers)
    try:
        from roop.model_lifecycle import register_model_lifecycle, format_shape_from_session
        dev_id = getattr(roop.globals, 'cuda_device_id', 0) or 0
        dev_str = f"cuda:{dev_id}" if "cpu" not in str(providers[0]).lower() else "cpu"
        all_models = dict(fa.models)
        if getattr(fa, 'lm68_model', None) is not None:
            all_models['landmark_3d_68'] = fa.lm68_model
        if getattr(fa, 'det_model', None) is not None:
            all_models['detection'] = fa.det_model
        for task, m in all_models.items():
            sess = getattr(m, 'session', None)
            if sess is not None and hasattr(sess, 'get_inputs'):
                act_p = sess.get_providers()[0] if sess.get_providers() else str(providers[0])
                in_shape = format_shape_from_session(sess)
                register_model_lifecycle(
                    model=f"buffalo_l:{task}",
                    device=dev_str,
                    provider=act_p,
                    precision=_precision if '_precision' in locals() else "mixed",
                    input_shape=in_shape,
                    engine_cache="N/A (InsightFace)" if "tensorrt" not in act_p.lower() else "ENABLED",
                    vram_cost="shared",
                    init_time="included in fa.prepare",
                    session_id=id(sess),
                )
    except Exception:
        pass

    return fa


def _cleanup_fa_pool(pool):
    if not pool:
        return
    for fa in pool:
        try:
            models = getattr(fa, 'models', None)
            if isinstance(models, dict):
                for m in list(models.values()):
                    if hasattr(m, 'session'):
                        m.session = None
                models.clear()
            if getattr(fa, 'lm68_model', None) is not None:
                if hasattr(fa.lm68_model, 'session'):
                    fa.lm68_model.session = None
                fa.lm68_model = None
            if getattr(fa, 'det_model', None) is not None:
                if hasattr(fa.det_model, 'session'):
                    fa.det_model.session = None
                fa.det_model = None
        except Exception as _degrade_error:
            _swallowed("roop/face_util.py:216", _degrade_error, "fallback continued")
            pass
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            with torch.cuda.device(roop.globals.cuda_device_id):
                torch.cuda.empty_cache()
    except Exception as _degrade_error:
        _swallowed("roop/face_util.py:225", _degrade_error, "fallback continued")
        pass


def _modules_satisfied(pool, desired) -> bool:
    """True when resident `pool` already provides every module in `desired` without rebuilding."""
    if roop.globals.g_current_face_analysis == desired:
        return True
    if _current_engine() == 'scrfd' or not isinstance(desired, (list, tuple, set)):
        return False
    if not pool or not all(isinstance(getattr(fa, 'models', None), dict) for fa in pool):
        return False
    needed = {m for m in desired if m != 'detection'}
    return all(needed.issubset(fa.models.keys()) for fa in pool)


def _ensure_face_analyser():
    """(Re)build the FaceAnalysis pool when missing, when the requested module set
    changed, or when the detection resolution (face_detector_size) or threshold changed. Returns
    the primary instance."""
    global FACE_ANALYSER, FACE_ANALYSER_POOL, _ANALYSER_Q, _ANALYSER_DET_SIZE, _ANALYSER_DET_THRESH
    global _ANALYSER_ENGINE, _ANALYSER_LM68_LAZY
    # Fast path (no lock): pool is built once before the run and the module set,
    # det_size, det_thresh, and engine are stable during it, so the hot per-frame detect path skips the lock.
    cur_det_thresh = getattr(roop.globals, 'face_detector_threshold', 0.60)
    cur_engine = _current_engine()
    cur_lm68_lazy = bool(getattr(roop.globals, 'lm68_lazy', False))
    target_pool_size = (session_pool.detmask_pool_size(
        model_key='detector:face-analysis',
        input_shape=(1, 3, _desired_det_size(), _desired_det_size()))
        if session_pool.detmask_pooling_enabled() else 1)
    if _PREPASS_POOL > target_pool_size:
        target_pool_size = _PREPASS_POOL
    if _ANALYSER_POOL_CEILING:
        target_pool_size = min(target_pool_size, _ANALYSER_POOL_CEILING)
    # A preview wants ONE instance, but it must not SHRINK a pool a render
    # built. `detmask_pooling_enabled()` is False whenever `is_preview` is set,
    # so without this the width flips 2 -> 1 on entering the preview and 1 -> 2
    # on leaving it, and each flip is a full teardown plus rebuild of every
    # FaceAnalysis instance (det_10g + landmark_2d_106 + w600k_r50 apiece, with
    # their TensorRT engines). `live_swap` runs on every /api/preview, so a
    # normal tweak-then-render loop pays that round trip continuously -- it is
    # most of what "the pre-pass is slow" looks like from the UI.
    #
    # A wider pool is strictly fine for a preview: it leases one instance and
    # returns it. So accept whatever is already resident and only build the
    # narrow pool when there is nothing to reuse.
    if (getattr(roop.globals, 'is_preview', False)
            and FACE_ANALYSER_POOL
            and target_pool_size < len(FACE_ANALYSER_POOL)):
        target_pool_size = len(FACE_ANALYSER_POOL)
    if (FACE_ANALYSER_POOL
            and len(FACE_ANALYSER_POOL) == target_pool_size
            and _modules_satisfied(FACE_ANALYSER_POOL, roop.globals.g_desired_face_analysis)
            and _ANALYSER_DET_SIZE == _desired_det_size()
            and _ANALYSER_DET_THRESH == cur_det_thresh
            and _ANALYSER_ENGINE == cur_engine
            and _ANALYSER_LM68_LAZY == cur_lm68_lazy):
        roop.globals.g_current_face_analysis = roop.globals.g_desired_face_analysis
        return FACE_ANALYSER
    with THREAD_LOCK_ANALYSER:
        # If pool already satisfies the structural configuration and only det_thresh changed,
        # mutate the threshold in-place across all pooled instances without tearing down sessions.
        structural_match = (
            bool(FACE_ANALYSER_POOL)
            and len(FACE_ANALYSER_POOL) == target_pool_size
            and _modules_satisfied(FACE_ANALYSER_POOL, roop.globals.g_desired_face_analysis)
            and _ANALYSER_DET_SIZE == _desired_det_size()
            and _ANALYSER_ENGINE == cur_engine
            and _ANALYSER_LM68_LAZY == cur_lm68_lazy
        )
        if structural_match:
            roop.globals.g_current_face_analysis = roop.globals.g_desired_face_analysis
            if _ANALYSER_DET_THRESH != cur_det_thresh:
                _ANALYSER_DET_THRESH = cur_det_thresh
                targets = list(FACE_ANALYSER_POOL)
                if FACE_ANALYSER is not None and FACE_ANALYSER not in targets:
                    targets.append(FACE_ANALYSER)
                for fa in targets:
                    if hasattr(fa, 'det_thresh'):
                        fa.det_thresh = cur_det_thresh
                    if getattr(fa, 'det_model', None) is not None and hasattr(fa.det_model, 'det_thresh'):
                        fa.det_model.det_thresh = cur_det_thresh
            if FACE_ANALYSER is None and FACE_ANALYSER_POOL:
                FACE_ANALYSER = FACE_ANALYSER_POOL[0]
            return FACE_ANALYSER

        if (not FACE_ANALYSER_POOL
                or len(FACE_ANALYSER_POOL) != target_pool_size
                or not _modules_satisfied(FACE_ANALYSER_POOL, roop.globals.g_desired_face_analysis)
                or _ANALYSER_DET_SIZE != _desired_det_size()
                or _ANALYSER_ENGINE != cur_engine
                or _ANALYSER_LM68_LAZY != cur_lm68_lazy):
            if FACE_ANALYSER_POOL:
                old_pool = list(FACE_ANALYSER_POOL)
                FACE_ANALYSER_POOL = []
                FACE_ANALYSER = None
                _ANALYSER_Q = None
                with _ANALYSER_LEASE_COND:
                    while _ANALYSER_LEASES:
                        _ANALYSER_LEASE_COND.wait()
                _cleanup_fa_pool(old_pool)
            roop.globals.g_current_face_analysis = roop.globals.g_desired_face_analysis
            _ANALYSER_DET_SIZE = _desired_det_size()
            _ANALYSER_DET_THRESH = cur_det_thresh
            _ANALYSER_ENGINE = cur_engine
            _ANALYSER_LM68_LAZY = cur_lm68_lazy
            if roop.globals.CFG is not None and roop.globals.CFG.force_cpu:
                print("Forcing CPU for Face Analysis")
            n = target_pool_size
            FACE_ANALYSER_POOL = [_build_face_analyser() for _ in range(n)]
            FACE_ANALYSER = FACE_ANALYSER_POOL[0]
            q = Queue()
            for fa in FACE_ANALYSER_POOL:
                q.put(fa)
            _ANALYSER_Q = q
            if n > 1:
                # Name the provider the pool actually built on, not "TRT"
                # unconditionally: on a CPU or CUDA run the label was wrong, and
                # a wrong provider label is exactly what this audit is meant to
                # stop appearing in logs.
                # Any of buffalo_l's sessions was built on the same chain; the
                # 'detection' one is dropped for hybrid engines, so read the
                # first model that is present rather than assuming a key.
                try:
                    _models = getattr(FACE_ANALYSER_POOL[0], 'models', {}) or {}
                    _sess = next(m.session for m in _models.values()
                                 if getattr(m, 'session', None) is not None)
                    _prov = _sess.get_providers()[0].replace('ExecutionProvider', '')
                except Exception as _degrade_error:
                    _swallowed("roop/face_util.py:analyser_pool_label", _degrade_error,
                               "provider label fell back to GPU")
                    _prov = 'GPU'
                print(f"[FaceAnalysis] pool of {n} {_prov} instances -- detection runs {n}-way concurrent (lock-free).")
    return FACE_ANALYSER


def analysis_pool_ceiling():
    return _ANALYSER_POOL_CEILING


def set_analysis_pool_ceiling(width):
    """None lifts the cap shrink_analysis_pools set; the pool rebuilds at its own width on the next call."""
    global _ANALYSER_POOL_CEILING
    with THREAD_LOCK_ANALYSER:
        _ANALYSER_POOL_CEILING = width


def shrink_analysis_pools(width=1):
    """Shrink the FaceAnalysis pool and every hybrid detector pool to ``width``.

    Called once the temporal pre-pass has materialised every detection a render will
    consume (ProcessMgr._release_replayed_analysis). The pre-pass is what the pools'
    width is for -- on d4 it ran 2598 detector executions against 170 + 37 in the whole
    swap phase -- so afterwards each extra instance is a TensorRT context and its
    activations held for nothing. The kept instance serves verification, autorotation and
    the rescue paths exactly as before; with one instance ``analysis_pooled()`` is False and
    those calls take the analysis stage lock, which is what a width-1 pool has always done.

    ``_ANALYSER_POOL_CEILING`` stops ``_ensure_face_analyser`` rebuilding the pool at its
    configured width on the next call; it ends with the pool (``release_face_analyser``,
    which the run's cleanup calls), so the next render's pre-pass is full width again.
    Returns {'analyser': n dropped, 'detectors': n dropped}.
    """
    global FACE_ANALYSER, FACE_ANALYSER_POOL, _ANALYSER_Q, _ANALYSER_POOL_CEILING
    width = max(1, int(width))
    dropped = []
    with THREAD_LOCK_ANALYSER:
        _ANALYSER_POOL_CEILING = width
        if len(FACE_ANALYSER_POOL) > width:
            keep = list(FACE_ANALYSER_POOL[:width])
            dropped = list(FACE_ANALYSER_POOL[width:])
            FACE_ANALYSER_POOL = keep
            FACE_ANALYSER = keep[0]
            q = Queue()
            for fa in keep:
                q.put(fa)
            _ANALYSER_Q = q
            # A lease taken before the swap may still hold a dropped instance.
            with _ANALYSER_LEASE_COND:
                while _ANALYSER_LEASES:
                    _ANALYSER_LEASE_COND.wait()
    if dropped:
        _cleanup_fa_pool(dropped)
    n_detectors = 0
    for module in ('roop.yoloface', 'roop.retinaface', 'roop.retinaface_gpu_engine', 'roop.yunet'):
        try:
            n_detectors += int(__import__(module, fromlist=['shrink_detector'])
                               .shrink_detector(width) or 0)
        except Exception as _degrade_error:
            _swallowed("roop/face_util.py:shrink_detector:%s" % module, _degrade_error,
                       "that detector pool keeps its width")
    if n_detectors:
        import gc
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                with torch.cuda.device(getattr(roop.globals, 'cuda_device_id', 0)):
                    torch.cuda.empty_cache()
        except Exception as _degrade_error:
            _swallowed("roop/face_util.py:shrink_empty_cache", _degrade_error, "fallback continued")
    return {'analyser': len(dropped), 'detectors': n_detectors}


def clear_analysis_pool_ceiling():
    """End shrink_analysis_pools' ceiling. Called at the start of every run so a ceiling
    that outlived its pool (a render that died between the shrink and the cleanup) cannot
    hold the next render's pre-pass at width 1; the pool is rebuilt at its own width."""
    global _ANALYSER_POOL_CEILING
    with THREAD_LOCK_ANALYSER:
        _ANALYSER_POOL_CEILING = None


def release_face_analyser():
    global FACE_ANALYSER, FACE_ANALYSER_POOL, _ANALYSER_Q, _ANALYSER_POOL_CEILING
    with THREAD_LOCK_ANALYSER:
        _ANALYSER_POOL_CEILING = None
        old_pool = list(FACE_ANALYSER_POOL)
        FACE_ANALYSER = None
        FACE_ANALYSER_POOL = []
        _ANALYSER_Q = None
        with _ANALYSER_LEASE_COND:
            while _ANALYSER_LEASES:
                _ANALYSER_LEASE_COND.wait()
    _cleanup_fa_pool(old_pool)
    try:
        from roop.yoloface import release_detector
        release_detector()
    except Exception as _degrade_error:
        _swallowed("roop/face_util.py:312", _degrade_error, "fallback continued")
        pass
    try:
        from roop.retinaface import release_detector as _release_retina
        _release_retina()
    except Exception as _degrade_error:
        _swallowed("roop/face_util.py:317", _degrade_error, "fallback continued")
        pass
    try:
        from roop.retinaface_gpu_engine import release_detector as _release_retina_gpu
        _release_retina_gpu()
    except Exception as _degrade_error:
        _swallowed("roop/face_util.py:release_retina_gpu", _degrade_error, "fallback continued")
    try:
        from roop.yunet import release_detector as _release_yunet
        _release_yunet()
    except Exception as _degrade_error:
        _swallowed("roop/face_util.py:322", _degrade_error, "fallback continued")
        pass


def release_face_analyser_aux():
    """Release auxiliary analysis sessions while retaining the detector.

    A complete temporal replay already contains embeddings and landmarks for
    every frame.  The main pass may still need detector-only ROI checks for
    autorotation or swap verification, so dropping the whole FaceAnalysis
    object would be unsafe.  Removing only the auxiliary models preserves
    those detector-only calls and lets all device tiers reclaim their VRAM and host RSS.
    """
    with THREAD_LOCK_ANALYSER:
        targets = list(FACE_ANALYSER_POOL)
        if FACE_ANALYSER is not None and FACE_ANALYSER not in targets:
            targets.append(FACE_ANALYSER)
        for fa in targets:
            models = getattr(fa, 'models', None)
            if isinstance(models, dict):
                for name in ('recognition', 'landmark_2d_106',
                             'landmark_3d_68', 'genderage'):
                    m = models.pop(name, None)
                    if m is not None and hasattr(m, 'session'):
                        try:
                            m.session = None
                        except Exception as _degrade_error:
                            _swallowed("roop/face_util.py:348", _degrade_error, "fallback continued")
                            pass
            if getattr(fa, 'lm68_model', None) is not None:
                if hasattr(fa.lm68_model, 'session'):
                    try:
                        fa.lm68_model.session = None
                    except Exception as _degrade_error:
                        _swallowed("roop/face_util.py:354", _degrade_error, "fallback continued")
                        pass
                fa.lm68_model = None
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            with torch.cuda.device(getattr(roop.globals, 'cuda_device_id', 0)):
                torch.cuda.empty_cache()
    except Exception as _degrade_error:
        _swallowed("roop/face_util.py:364", _degrade_error, "fallback continued")
        pass


def get_face_analyser() -> Any:
    return _ensure_face_analyser()


@contextlib.contextmanager
def lease_face_analyser():
    """Lease one FaceAnalysis instance for a detect call. With a pool each waiting
    thread gets its OWN instance (safe concurrency); the queue blocks once all N are
    out, capping concurrency at the pool size. Without a pool it yields the single
    shared instance (caller serialises via the global lock)."""
    global _ANALYSER_LEASES
    _ensure_face_analyser()
    with _ANALYSER_LEASE_COND:
        # Capture the queue locally. The global queue may be replaced by a
        # settings-driven rebuild after this function starts, but teardown now
        # waits for this lease and the finally block returns to the queue that
        # actually issued the instance.
        queue = _ANALYSER_Q if analysis_pooled() else None
        if queue is not None:
            _ANALYSER_LEASES += 1
    if queue is not None:
        fa = queue.get()
        # Holding one of N pooled instances makes this thread one of the N pool workers:
        # the multi-scale detector reads that to run its scale passes in this thread
        # instead of queueing more threads behind the pool (face_detector.in_pool_worker).
        _fd.pool_worker_enter()
        try:
            yield fa
        finally:
            _fd.pool_worker_exit()
            queue.put(fa)
            with _ANALYSER_LEASE_COND:
                _ANALYSER_LEASES -= 1
                _ANALYSER_LEASE_COND.notify_all()
    else:
        yield FACE_ANALYSER


def _refine_kps_from_68(face) -> None:
    """Replace the detector's 5 arcface keypoints with ones derived from the
    68-point landmarks (eye centers, nose tip, mouth corners). The 68-point
    model is more stable than the 5-point regressor at angles, so this reduces
    residual alignment wobble. No-op when the 68-point landmarks are absent.

    Standard dlib/300-W ordering: left eye 36-41, right eye 42-47, nose tip 30,
    left/right mouth corners 48/54 (all image-left/right, matching the arcface
    template's kps order)."""
    lm = getattr(face, 'landmark_3d_68', None)
    if lm is None:
        return
    try:
        pts = np.asarray(lm)[:, :2].astype(np.float32)
        if pts.shape[0] < 68:
            return
        _bp.count('aux.refine_kps.applied')
        refined = np.array([
            pts[36:42].mean(axis=0),   # left eye center
            pts[42:48].mean(axis=0),   # right eye center
            pts[30],                    # nose tip
            pts[48],                    # left mouth corner
            pts[54],                    # right mouth corner
        ], dtype=np.float32)
        face.kps = refined
    except Exception as _degrade_error:
        _swallowed("roop/face_util.py:413", _degrade_error, "fallback continued")
        pass


REC_CROP_KEY = '_rec_crop_arcface_112_v2'


def _isolate_and_reembed(frame, faces):
    """Re-embed every face whose recognition crop another face's claim reaches, on a frame where the pixels it does
    not own (face_overlap.ownership_regions: the nearer face owns shared pixels) are ISOLATE_FILL. Returns the regions
    (None when no padded boxes overlap: two rectangle tests, nothing rasterised).

    face_contact.py records a flat fill inside the crop as measured harmful (d(own) 0.18 -> 0.74 on frames the plain
    crop got right); built anyway on the 2026-12-16 brief, default on. `_emb_contam` is left as measured, so its
    disbelief gate still drops the heavily covered crops. Re-measure on sample1.mp4 before trusting this."""
    from roop.face_overlap import ownership_regions, ISOLATE_FILL
    regions = ownership_regions(faces, frame.shape)
    if not regions:
        return None
    todo = [(i, r) for i, r in regions.items()
            if getattr(faces[i], 'embedding', None) is not None and float(r.own.min()) < 0.999]
    if not todo:
        return regions
    with lease_face_analyser() as fa:
        rec = getattr(fa, 'models', {}).get('recognition')
        if rec is None:
            return regions
        for i, r in todo:
            img = frame.copy()
            roi = img[r.y0:r.y1, r.x0:r.x1].astype(np.float32)
            own = r.own[:, :, None]
            img[r.y0:r.y1, r.x0:r.x1] = (roi * own + ISOLATE_FILL * (1.0 - own)).astype(frame.dtype)
            try:
                rec.get(img, faces[i])
                faces[i]['_emb_isolated'] = True
                _bp.count('aux.overlap_isolation.reembedded')
            except Exception as exc:
                _swallowed("roop/face_util.py:_isolate_and_reembed", exc, "face keeps its plain embedding")
                if _is_fatal_cuda_error(exc):
                    raise
    return regions


def _stash_recognition_crops(frame, faces, own_regions=None) -> None:
    """Attach the 112 ArcFace crop built from the DETECTOR's keypoints, before the 68-point refinement
    replaces them. Only when a non-w600k recogniser is enabled (AdaFace); otherwise it costs nothing.

    buffalo_l embeds on the detector's keypoints, so w600k is unaffected by the refinement; but every other
    recogniser aligns from the final `face.kps`, and measured on 16 real clips that crop is worse (AdaFace
    AUC 0.9830 vs 0.9883, false accepts at w600k's false-reject rate 19.0% vs 8.5%; see
    docs/development/RECOGNIZER_CALIBRATION.md). A crop is an image, so no later move/scale/rotation of
    `kps` can leave it stale. It is a SEPARATE key from `_src_crop_arcface_112_v2`, which is also the swap
    input of the image-source swap models and must keep following the refined keypoints."""
    try:
        from roop import recognizer_adaface
        policy = recognizer_adaface.crop_policy()      # "skip" also covers AdaFace disabled
        if policy == "skip":
            return
    except Exception as _degrade_error:
        _swallowed("roop/face_util.py:_stash_recognition_crops import", _degrade_error, "no recognition crops")
        return
    for i, f in enumerate(faces):
        try:
            kps = getattr(f, 'kps', None)
            if kps is not None:
                crop, m = align_crop(frame, np.asarray(kps, dtype=np.float32), 112, mode='arcface_112_v2')
                if own_regions and i in own_regions:          # the AdaFace twin of _isolate_and_reembed
                    from roop.face_overlap import isolate_crop
                    crop = isolate_crop(crop, own_regions[i], m)
                f[REC_CROP_KEY] = crop
        except Exception as _degrade_error:
            _swallowed("roop/face_util.py:_stash_recognition_crops", _degrade_error, "face keeps refined-keypoint crop")
            continue
        if policy == "embed":
            # A render matching on AdaFace: embed from this crop now (the embedding Stage 3 would compute from it)
            # and let face_embedding drop the 37.6 KB crop, instead of carrying it through the whole pre-pass.
            try:
                recognizer_adaface.face_embedding(f)
            except Exception as _degrade_error:
                _swallowed("roop/face_util.py:_stash_recognition_crops embed", _degrade_error,
                           "crop kept; Stage 3 embeds it")


def _scale_face_coords(face, inv_scale: float) -> None:
    """Scale a Face's spatial fields by inv_scale in place (used to map faces
    detected on an upscaled frame back to original-frame coordinates)."""
    for attr in ('bbox', 'kps', 'landmark_2d_106'):
        v = getattr(face, attr, None)
        if v is not None:
            try:
                setattr(face, attr, np.asarray(v, dtype=np.float32) * inv_scale)
            except Exception as _degrade_error:
                _swallowed("roop/face_util.py:425", _degrade_error, "fallback continued")
                pass
    lm68 = getattr(face, 'landmark_3d_68', None)
    if lm68 is not None:
        try:
            lm68 = np.asarray(lm68, dtype=np.float32).copy()
            lm68[:, :2] *= inv_scale   # only x,y are pixel coords; z is depth
            face.landmark_3d_68 = lm68
        except Exception as _degrade_error:
            _swallowed("roop/face_util.py:433", _degrade_error, "fallback continued")
            pass


#: Roll pre-orientation triggers: a face rolled past this (degrees, from the label-free eye -> mouth axis) or detected
#: below this confidence is re-detected on an upright window (see _preorient_faces).
ROLL_TRIGGER_DEG = 35.0
LOW_DET_SCORE = 0.5


def _redetect_upright(frame, face, roll):
    """`face` re-detected on a window rotated by -roll about it, its points mapped back to the frame (bbox kept),
    or None when the window holds no face. One refinement: a residual roll the window detection still shows
    (the first estimate came from mislabelled points) is composed in and the window cut again."""
    from roop.geometry.face_geometry import apply_affine, invert_affine, roll_from_kps, upright_window
    b = np.asarray(face.bbox, np.float64)
    size = 2.0 * max(b[2] - b[0], b[3] - b[1])
    if not np.isfinite(size) or size < 8.0:     # a degenerate box: nothing to cut out
        return None
    side = int(np.clip(round(size), 160, 640))
    centre = np.asarray(face.kps, np.float64).reshape(5, 2).mean(0)
    for attempt in range(2):
        win_m = upright_window(centre, size, roll, side)
        win = cv2.warpAffine(frame, win_m, (side, side), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        found = [w for w in (_detect_faces_raw(win) or []) if getattr(w, 'kps', None) is not None
                 and np.linalg.norm(np.asarray(w.kps, np.float64).mean(0) - side / 2.0) < 0.25 * side]
        best = max(found, key=lambda w: float(getattr(w, 'det_score', 0.0) or 0.0), default=None)
        if best is None:
            return None
        residual = roll_from_kps(best.kps)
        if attempt == 0 and abs(residual) > 15.0:
            roll += residual
            continue
        break
    inv = invert_affine(win_m)
    for attr in ('kps', 'landmark_2d_106', 'landmark_3d_68'):
        v = getattr(best, attr, None)
        if v is not None:
            a = np.asarray(v, np.float32).copy()
            a[:, :2] = apply_affine(inv, a[:, :2])
            if a.shape[1] == 3:
                a[:, 2] *= size / side          # depth is in window pixels too
            setattr(best, attr, a)
    best.bbox = np.asarray(face.bbox, np.float32)
    best['_roll_pre_rot'] = float((roll + 180.0) % 360.0 - 180.0)
    for k, v in face.items():                   # annotations the first detection already carries
        best.setdefault(k, v)
    _bp.count('aux.preorient.redetected')
    return best


def _preorient_faces(frame, faces):
    """Re-detect rolled (or weakly detected) faces on a window rotated upright, before anything reads their landmarks.

    A detector and its landmark models are trained on upright faces: on a face rolled past ~45 degrees they label the
    eyes and mouth corners in screen order, which mirrors the alignment crop. Each such face is cut out by ONE affine
    (rotate by -roll about the face, scale to the window), detected again with every aux model, and its points mapped
    back through the inverse of that same affine (_redetect_upright). Upright, confident faces pay one angle
    computation. When the window finds nothing, the keypoints are only relabelled into upright order."""
    from roop.geometry.face_geometry import roll_from_kps, upright_order_kps
    out = []
    for f in faces:
        if getattr(f, 'kps', None) is None or getattr(f, 'bbox', None) is None:
            out.append(f)
            continue
        roll = roll_from_kps(f.kps)
        score = float(getattr(f, 'det_score', 1.0) or 0.0)
        if abs(roll) <= ROLL_TRIGGER_DEG and score >= LOW_DET_SCORE:
            out.append(f)
            continue
        best = _redetect_upright(frame, f, roll)
        if best is None or (abs(roll) <= ROLL_TRIGGER_DEG and float(best.det_score or 0.0) <= score):
            if abs(roll) > ROLL_TRIGGER_DEG:
                f.kps = upright_order_kps(f.kps, roll)
                f['_roll_pre_rot'] = float(roll)
            out.append(f)
            continue
        out.append(best)
    return out


def _reorient_inverted(frame, faces):
    """Faces whose 3DMM fit was rejected and that were never pre-rotated: the detector may have read an upside-down
    face as upright (mouth corners labelled as eyes, so the keypoint roll says ~0). Try the window turned by 180
    degrees; keep the re-detection only when its own fit is accepted."""
    from roop.geometry.face_geometry import roll_from_kps
    from roop.geometry.tddfa3d_trt import fit_faces
    out = []
    for f in faces:
        g = f.get('_geom')
        if g is None or np.size(g) != 0 or f.get('_roll_pre_rot') is not None:
            out.append(f)
            continue
        best = _redetect_upright(frame, f, roll_from_kps(f.kps) + 180.0)
        if best is not None:
            best['_geom'] = None
            fit_faces(frame, [best])
        out.append(best if best is not None and np.size(best.get('_geom')) else f)
    return out


def _offset_face_coords(face, ox: float, oy: float) -> None:
    """Shift a Face's spatial fields by (ox, oy) in place (used to map faces
    detected in a cropped ROI back to full-frame coordinates)."""
    bbox = getattr(face, 'bbox', None)
    if bbox is not None:
        try:
            b = np.asarray(bbox, dtype=np.float32).copy()
            b[0::2] += ox
            b[1::2] += oy
            face.bbox = b
        except Exception as _degrade_error:
            _swallowed("roop/face_util.py:447", _degrade_error, "fallback continued")
            pass
    for attr in ('kps', 'landmark_2d_106'):
        v = getattr(face, attr, None)
        if v is not None:
            try:
                a = np.asarray(v, dtype=np.float32).copy()
                a[:, 0] += ox
                a[:, 1] += oy
                setattr(face, attr, a)
            except Exception as _degrade_error:
                _swallowed("roop/face_util.py:457", _degrade_error, "fallback continued")
                pass
    lm68 = getattr(face, 'landmark_3d_68', None)
    if lm68 is not None:
        try:
            lm68 = np.asarray(lm68, dtype=np.float32).copy()
            lm68[:, 0] += ox   # only x,y are pixel coords; z is depth
            lm68[:, 1] += oy
            face.landmark_3d_68 = lm68
        except Exception as _degrade_error:
            _swallowed("roop/face_util.py:466", _degrade_error, "fallback continued")
            pass


def _roi_window(frame, bbox, pad_ratio=1.0, min_crop=160):
    """The padded crop window around `bbox`, clipped to the frame.

    Returns (crop, x0, y0) or None when the box is degenerate or falls outside
    the frame entirely.
    """
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox]
    bw, bh = x2 - x1, y2 - y1
    if bw <= 0 or bh <= 0:
        return None
    mx, my = bw * pad_ratio, bh * pad_ratio
    cx1, cy1, cx2, cy2 = x1 - mx, y1 - my, x2 + mx, y2 + my
    if cx2 - cx1 < min_crop:
        pad = (min_crop - (cx2 - cx1)) / 2.0
        cx1 -= pad
        cx2 += pad
    if cy2 - cy1 < min_crop:
        pad = (min_crop - (cy2 - cy1)) / 2.0
        cy1 -= pad
        cy2 += pad
    cx1, cy1 = max(0, int(round(cx1))), max(0, int(round(cy1)))
    cx2, cy2 = min(w, int(round(cx2))), min(h, int(round(cy2)))
    if cx2 <= cx1 or cy2 <= cy1:
        return None
    return frame[cy1:cy2, cx1:cx2], cx1, cy1


def get_all_faces_in_roi(frame, bbox, pad_ratio=1.0, min_crop=160, rescue=True,
                         rotation_action=None):
    """Detect faces within a padded crop around `bbox` (a tracked face's
    previous/predicted location) instead of the full frame. Returns faces in
    full-frame coordinates, or an empty list if none were found in the crop."""
    win = _roi_window(frame, bbox, pad_ratio, min_crop)
    if win is None:
        return []
    crop, cx1, cy1 = win
    faces = (get_all_faces(crop, expected_count=1) if rescue else get_all_faces(crop, rescue=False)) or []
    for face in faces:
        _offset_face_coords(face, cx1, cy1)
    return faces


def detect_boxes_in_roi(frame, bbox, pad_ratio=1.0, min_crop=160, rotation_action=None):
    """Like `get_all_faces_in_roi`, but the DETECTOR ONLY — no aux models."""
    win = _roi_window(frame, bbox, pad_ratio, min_crop)
    if win is None:
        return []
    crop, cx1, cy1 = win
    try:
        faces = _detect_faces_raw(crop, aux=False) or []
    except Exception as _degrade_error:
        _swallowed("roop/face_util.py:551", _degrade_error, "fallback continued")
        if _is_fatal_cuda_error(_degrade_error):
            raise
        return []
    for face in faces:
        _offset_face_coords(face, cx1, cy1)
    return faces


def _hybrid_detector_faces(frame, fa, bboxes, kpss, aux=True):
    """Wrap raw detector output (bbox + 5 kps per face) into full Face objects
    using buffalo_l's aux models (recognition + 106/68 landmarks) — mirrors
    insightface FaceAnalysis.get but with the detector swapped out. Lets any
    alternate detector feed the exact same Face objects the pipeline expects
    (embedding, landmark_2d_106, optional 68).

    `aux=False` returns bbox/kps/det_score alone, for a caller that reads
    nothing else — see `detect_boxes_in_roi`.
    """
    from insightface.app.common import Face
    if bboxes.shape[0] == 0:
        return []
    frame_h, frame_w = frame.shape[:2]
    ret = []
    for i in range(bboxes.shape[0]):
        # Alternate detectors can return a box/keypoint just beyond the source
        # canvas, especially for a clipped close-up. Passing that geometry to
        # buffalo_l's affine/crop helpers can make OpenCV construct an invalid
        # Mat ROI. Clamp to the actual frame before any auxiliary model sees it;
        # a partially visible face is still useful, while an empty/degenerate
        # detection is not.
        try:
            raw_box = np.asarray(bboxes[i], dtype=np.float32).reshape(-1)
            if raw_box.size < 5 or not np.isfinite(raw_box[:5]).all():
                continue
            x1, y1, x2, y2 = [float(v) for v in raw_box[:4]]
            x1 = min(max(x1, 0.0), max(0.0, float(frame_w - 1)))
            y1 = min(max(y1, 0.0), max(0.0, float(frame_h - 1)))
            x2 = min(max(x2, 0.0), float(frame_w))
            y2 = min(max(y2, 0.0), float(frame_h))
            if x2 <= x1 or y2 <= y1:
                continue

            kps = None
            if kpss is not None:
                kps = np.asarray(kpss[i], dtype=np.float32).reshape(-1, 2)
                if not np.isfinite(kps).all():
                    continue
                kps = kps.copy()
                kps[:, 0] = np.clip(kps[:, 0], 0.0, max(0.0, float(frame_w - 1)))
                kps[:, 1] = np.clip(kps[:, 1], 0.0, max(0.0, float(frame_h - 1)))
            if aux and (kps is None or kps.shape != (5, 2)):
                continue
        except (TypeError, ValueError, IndexError, FloatingPointError):
            continue

        face = Face(bbox=np.array([x1, y1, x2, y2], dtype=np.float32),
                    kps=kps, det_score=float(raw_box[4]))
        if aux:
            allowed = getattr(roop.globals, 'g_desired_face_analysis', None)
            allowed_set = set(allowed) if isinstance(allowed, (list, tuple, set)) else None
            for taskname, model in fa.models.items():
                if taskname == 'detection':
                    continue
                if allowed_set is not None and taskname not in allowed_set:
                    continue
                model.get(frame, face)
        ret.append(face)
    return ret


def _hybrid_yolo_faces(frame, fa, det_size, det_thresh, aux=True):
    # Module-level detect(), not get_detector().detect(): the instance has to be
    # LEASED for the call, or concurrent workers share one ORT session again.
    from roop import yoloface
    bboxes, kpss = yoloface.detect(frame, det_size=det_size, det_thresh=det_thresh)
    return _hybrid_detector_faces(frame, fa, bboxes, kpss, aux=aux)


def _hybrid_retinaface_faces(frame, fa, det_size, det_thresh, model_type='10g', aux=True):
    from roop import retinaface
    bboxes, kpss = retinaface.detect(frame, det_size=det_size, det_thresh=det_thresh, model_type=model_type)
    return _hybrid_detector_faces(frame, fa, bboxes, kpss, aux=aux)


def _hybrid_retinaface_gpu_faces(frame, fa, det_thresh, aux=True):
    """face_engine's on-device RetinaFace R50 (roop/retinaface_gpu_engine.py): padding, the
    pyramid, the network, decode and the score gate on the GPU; the app's shared NMS rules on
    the few survivors. Same (bboxes, kpss) contract as `retinaface.detect`."""
    from roop import retinaface_gpu_engine
    bboxes, kpss = retinaface_gpu_engine.detect(frame, det_thresh=det_thresh)
    return _hybrid_detector_faces(frame, fa, bboxes, kpss, aux=aux)


def _hybrid_yunet_faces(frame, fa, det_size, det_thresh, aux=True):
    from roop import yunet
    bboxes, kpss = yunet.detect(frame, det_size=det_size, det_thresh=det_thresh)
    return _hybrid_detector_faces(frame, fa, bboxes, kpss, aux=aux)


def _faces_like_insightface(bboxes, kpss):
    """`Face` objects built exactly as `FaceAnalysis.get()` builds them: no clamping to
    the frame, no filtering. `_hybrid_detector_faces` clamps boxes and keypoints to the
    canvas, which is right for a caller that only reads them but would move an
    edge face's geometry (and the crop its embedding is taken from) relative to the
    `fa.get()` path the rescues used before they split detection from the aux models."""
    from insightface.app.common import Face
    faces = []
    for i in range(bboxes.shape[0]):
        faces.append(Face(bbox=bboxes[i, 0:4], kps=(kpss[i] if kpss is not None else None),
                          det_score=bboxes[i, 4]))
    return faces


def _detect_faces_raw(frame, det_size=None, det_thresh=None, aux=True, unclamped=False, fa=None):
    """Run the selected detector engine and return raw Face objects (unsorted) without rescues.

    `unclamped=True` (only meaningful with `aux=False` on SCRFD) returns the faces with
    the geometry `fa.get()` would have given them -- see `_faces_like_insightface`.

    det_size / det_thresh override the configured detection resolution and
    confidence floor for THIS call. They must reach whichever engine is selected,
    not just SCRFD: the overrides used to be written onto `fa.det_model`, which a
    hybrid engine does not own (_build_face_analyser pops it, leaving None), and
    the hybrid branches then re-read the unchanged globals. That made
    _rescue_downscaled — the close-up rescue, and the only rescue that varies
    detector PARAMETERS rather than the image — an exact re-run of the pass that
    had just returned nothing, on four of the five engines.

    `aux=False` skips the per-face models (recognition, landmark_2d_106,
    landmark_3d_68) and returns bbox/kps/det_score only — 39% of the call on the
    measured machine, and pure waste for a caller that reads neither the
    embedding nor the landmarks.

    `fa` is an instance the caller already LEASED (see `detect_faces_for_prescan`,
    which needs the same instance for the recognition model afterwards). Leasing a
    second one while holding the first would deadlock a pool whose every instance
    is held by a worker.
    """
    engine = getattr(roop.globals, 'detector_engine', 'scrfd')
    if _bp.enabled():
        # Counted at the call that runs the detector, attributed to its direct
        # caller, so "rescue X ran" is read off real executions.
        _bp.count('raw.total')
        _bp.count('raw.aux' if aux else 'raw.noaux')
        _bp.count('raw.engine.%s' % engine)
        _bp.count('raw.caller.%s' % _bp.caller_name())
        if det_size is not None:
            _bp.count('raw.det_size_override.%s' % det_size)
    nms_thresh = getattr(roop.globals, 'face_detector_nms', 0.40)
    eff_size = det_size if det_size is not None else _desired_det_size()[0]
    # RetinaFace r50's dynamic ONNX axes are a TensorRT optimization profile,
    # not a license to change the spatial resolution.  Its anchor priors and
    # mixed-precision engine are calibrated at 640x640; feeding the configured
    # 512 size produced valid-looking tensors but zero confidence scores.
    if engine in ('retinaface_r50', 'retinaface', 'scrfd'):
        eff_size = 640
    eff_thresh = (det_thresh if det_thresh is not None
                  else getattr(roop.globals, 'face_detector_threshold', 0.60))
    with (contextlib.nullcontext(fa) if fa is not None else lease_face_analyser()) as fa:
        for model in fa.models.values():
            if hasattr(model, 'nms_thresh'):
                model.nms_thresh = nms_thresh

        # Temporarily override detection size and threshold on the underlying model if requested
        orig_input_size = getattr(fa.det_model, 'input_size', None)
        orig_det_thresh = getattr(fa.det_model, 'det_thresh', None)
        if orig_input_size is not None:
            if engine in ('retinaface_r50', 'retinaface', 'scrfd'):
                fa.det_model.input_size = (640, 640)
            elif det_size is not None:
                fa.det_model.input_size = (det_size, det_size)
        if det_thresh is not None and orig_det_thresh is not None:
            fa.det_model.det_thresh = det_thresh
            
        try:
            if engine == 'yoloface':
                faces = _hybrid_yolo_faces(frame, fa, eff_size, eff_thresh, aux=aux)
            elif engine == 'retinaface':
                faces = _hybrid_retinaface_faces(frame, fa, eff_size, eff_thresh, model_type='10g', aux=aux)
            elif engine == 'retinaface_r50':
                faces = _hybrid_retinaface_faces(frame, fa, eff_size, eff_thresh, model_type='r50', aux=aux)
            elif engine == 'retinaface_r50_gpu':
                faces = _hybrid_retinaface_gpu_faces(frame, fa, eff_thresh, aux=aux)
            elif engine == 'yunet':
                faces = _hybrid_yunet_faces(frame, fa, eff_size, eff_thresh, aux=aux)
            elif not aux:
                # SCRFD's own detector, without FaceAnalysis.get()'s aux loop.
                # Same call insightface makes internally; max_num=0 means "all".
                bboxes, kpss = fa.det_model.detect(frame, max_num=0, metric='default')
                if unclamped:
                    faces = _faces_like_insightface(bboxes, kpss)
                else:
                    faces = _hybrid_detector_faces(frame, fa, bboxes, kpss, aux=False)
            else:
                faces = fa.get(frame)
        finally:
            if orig_input_size is not None and (det_size is not None or engine in ('retinaface_r50', 'retinaface', 'scrfd')):
                fa.det_model.input_size = orig_input_size
            if det_thresh is not None and orig_det_thresh is not None:
                fa.det_model.det_thresh = orig_det_thresh

    _bp.count('raw.faces_out', len(faces or []))
    return faces or []


def _rescue_upscaled(frame: Frame):
    """Retry detection on a 2x upscale of the frame, mapping any faces back to
    the original coordinate space. For frames where the face is too small for
    the current det size to catch."""
    try:
        up = cv2.resize(frame, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_LINEAR)
        faces = _detect_faces_raw(up)
        if faces:
            for f in faces:
                _scale_face_coords(f, 0.5)
            return faces
    except Exception as _degrade_error:
        _swallowed("roop/face_util.py:683", _degrade_error, "fallback continued")
        if _is_fatal_cuda_error(_degrade_error):
            raise
        pass
    return None


def _rescue_downscaled(frame: Frame):
    """Retry detection with a smaller input_size (320x320) directly on the detector.
    SCRFD anchors are tuned for faces in the 50-200px range; when a close-up face 
    fills most of the frame (400px+ face in a 640px det-size pass) confidence scores 
    drop sharply. By dropping the detector's input size to 320, the image is shrunk 
    more aggressively before passing through the network, putting the face back 
    within the anchor sweet-spot.

    Also lowers the detection threshold slightly for this rescue attempt since
    close-up faces that partially exit the frame may have lower confidence."""
    try:
        h, w = frame.shape[:2]
        if min(h, w) < 128:
            return None

        # Temporarily lower the detection threshold
        orig_thresh = getattr(roop.globals, 'face_detector_threshold', 0.50)
        lowered_thresh = max(0.30, orig_thresh - 0.15)
        
        # This is the ONLY rescue that varies detector parameters instead of the
        # image, so it is worth nothing unless the override reaches the engine
        # actually in use — see the note in _detect_faces_raw.
        faces = _detect_faces_raw(frame, det_size=320, det_thresh=lowered_thresh)
        
        if faces:
            return faces
    except Exception as _degrade_error:
        _swallowed("roop/face_util.py:714", _degrade_error, "fallback continued")
        if _is_fatal_cuda_error(_degrade_error):
            raise
        pass
    return None


def _rescue_padded(frame: Frame):
    """Pad the frame by 25% on all sides. When a face is extremely close-up or
    clipped at the boundaries, anchor-based detectors fail because critical face
    structure is cut off. Adding padding provides background padding, allowing
    the detector to lock on."""
    try:
        h, w = frame.shape[:2]
        pad = int(max(h, w) * 0.25)
        padded = cv2.copyMakeBorder(frame, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
        
        faces = _detect_faces_raw(padded)
        if faces:
            for f in faces:
                f.bbox[0] -= pad
                f.bbox[1] -= pad
                f.bbox[2] -= pad
                f.bbox[3] -= pad
                if getattr(f, 'kps', None) is not None:
                    f.kps -= pad
                if getattr(f, 'landmark_2d_106', None) is not None:
                    f.landmark_2d_106 = np.asarray(f.landmark_2d_106) - pad
                if getattr(f, 'landmark_3d_68', None) is not None:
                    lm = np.asarray(f.landmark_3d_68)
                    lm[:, :2] -= pad
                    f.landmark_3d_68 = lm
            return faces
    except Exception as _degrade_error:
        _swallowed("roop/face_util.py:745", _degrade_error, "fallback continued")
        if _is_fatal_cuda_error(_degrade_error):
            raise
        pass
    return None


# CLAHE keeps scratch state while applying a frame. The rescue runs from the
# parallel detection workers, so one shared OpenCV object can race and corrupt
# the internal ROI it is processing. Keep one tiny instance per worker instead
# of serialising the rescue or constructing one for every frame.
_CLAHE_LOCAL = threading.local()


def _clahe_for_current_worker():
    clahe = getattr(_CLAHE_LOCAL, 'instance', None)
    if clahe is None:
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        _CLAHE_LOCAL.instance = clahe
    return clahe


def _rescue_clahe(frame: Frame):
    """Retry detection after CLAHE contrast normalization, when the upright pass
    at native exposure finds nothing.

    Underexposed (dark room / night exterior) or blown-out (backlit / bright
    room) footage can put a face's geometry intact but its edge/gradient signal
    under the detector's confidence floor — none of the size/rotation rescues
    above address this, since the face is neither too small, too close, nor
    misoriented. Detection is performed on the CLAHE frame with aux=False so
    embeddings are not contaminated by contrast alterations, allowing downstream
    enrichment from the untouched original input frame."""
    try:
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        eq = cv2.cvtColor(cv2.merge((_clahe_for_current_worker().apply(l), a, b)),
                          cv2.COLOR_LAB2BGR)
        faces = _detect_faces_raw(eq, aux=False)
        if faces:
            with lease_face_analyser() as fa:
                for face in faces:
                    if getattr(face, 'kps', None) is not None:
                        for taskname, model in fa.models.items():
                            if taskname == 'detection':
                                continue
                            try:
                                model.get(frame, face)
                            except Exception as _aux_err:
                                _swallowed("roop/face_util.py:clahe_aux", _aux_err, "fallback continued")
                                if _is_fatal_cuda_error(_aux_err):
                                    raise
            return faces
    except Exception as _degrade_error:
        _swallowed("roop/face_util.py:790", _degrade_error, "fallback continued")
        if _is_fatal_cuda_error(_degrade_error):
            raise
        pass
    return None


_MERGED_LOCK = threading.Lock()
_MERGED_N = 0           # junction detections dropped since the run started


def _note_merged(n):
    global _MERGED_N
    with _MERGED_LOCK:
        _MERGED_N += n


def merged_detections_count():
    """How many junction detections face_contact removed this run.

    Reported at the end of a run rather than per frame: a phantom that appears
    on a third of the frames would otherwise print a third of the log, and the
    number is only interesting as a total against the clip length.
    """
    with _MERGED_LOCK:
        return _MERGED_N


def reset_merged_count():
    global _MERGED_N
    with _MERGED_LOCK:
        _MERGED_N = 0


def _enrich_detected_faces(frame, faces):
    """Shared post-detection pipeline: junction/contact annotation, on-demand
    68-point orientation measurement, upright re-measurement, and keypoint
    refinement. Factored out of _detect_faces so a caller that ran its OWN raw
    detector pass (e.g. get_all_faces_hires's higher-resolution retry) gets the
    exact same enrichment a normal detect would have applied, rather than a
    partial/divergent pipeline."""
    # Two faces in contact, before anything reads the detections: drop the
    # phantom the detector fires at the junction between them. A property of
    # the FRAME's set of faces, decided once here rather than re-derived by
    # each consumer from whatever subset it holds. See roop/face_contact.py.
    # (The companion stamp, how much of each survivor's recognition crop
    # belongs to its neighbour, is taken further down, once the keypoints are
    # the ones the recogniser really cropped with.)
    _bp.count('aux.enrich.calls')
    if faces:
        faces, _merged = face_contact.suppress_merged(faces)
        if _merged:
            _bp.count('aux.contact.merged_dropped', int(_merged))
            _note_merged(_merged)

    # Before the landmarks are refined or read: a rolled face is re-landmarked upright.
    from roop.render_policy import flag_on as _flag_on
    if faces and _flag_on(getattr(roop.globals, 'auto_roll_recovery', 'auto')):
        faces = _preorient_faces(frame, faces)

    # On the keypoints the recogniser cropped with, i.e. after the pre-orientation (face_contact.stamp_contamination).
    if faces:
        face_contact.stamp_contamination(faces)

    # Pre-ArcFace isolation: faces in contact re-embed on crops with the other person's pixels neutralised.
    own_regions = None
    if (faces and len(faces) > 1
            and str(getattr(roop.globals, 'pre_recognition_overlap_isolation', 'auto')).lower() not in ('off', 'false', '0')):
        own_regions = _isolate_and_reembed(frame, faces)

    if faces and getattr(roop.globals, 'refine_landmarks', False):
        _bp.count('aux.refine_kps.calls')
        _stash_recognition_crops(frame, faces, own_regions)
        for f in faces:
            _refine_kps_from_68(f)
    # Everything above can write kps / landmarks / embeddings, and this is the one
    # exit every analyser path shares. See roop/face_sanity.py.
    faces = sanitize_faces(faces) if faces else []
    # Last: the 3DMM fit reads the final keypoints (roop/geometry; a no-op without its weights).
    if faces and _flag_on(getattr(roop.globals, 'use_3dmm_geometry', True)):
        from roop.geometry.tddfa3d_trt import fit_faces
        if fit_faces(frame, faces) < len(faces) and _flag_on(getattr(roop.globals, 'auto_roll_recovery', 'auto')):
            turned = _reorient_inverted(frame, faces)
            if any(a is not b for a, b in zip(turned, faces)):
                face_contact.stamp_contamination(turned)
            faces = turned
    return faces


def _bbox_iou_simple(a, b):
    ax0, ay0, ax1, ay1 = (float(v) for v in a)
    bx0, by0, bx1, by1 = (float(v) for v in b)
    iw = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    ih = max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    union = max(1e-6, (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter)
    return inter / union


def _is_face_duplicate(candidate, existing_items, iou_thresh=0.35, min_sep_ratio=0.35):
    """Check if candidate face/bbox is a duplicate of an existing face.
    Two genuine touching or kissing faces often overlap with IoU >= 0.35, but have distinct
    centers (centre separation / min_radius >= 0.35) or distinct landmarks.
    Only concentric boxes (IoU >= 0.35 AND sep < 0.35 without landmark divergence)
    or near-identical boxes (IoU >= 0.85) are duplicates of the same face.
    """
    c_box = getattr(candidate, 'bbox', candidate)
    cx0, cy0, cx1, cy1 = (float(v) for v in c_box[:4])
    ccx = (cx0 + cx1) * 0.5
    ccy = (cy0 + cy1) * 0.5
    crad = 0.5 * max(cx1 - cx0, cy1 - cy0)
    c_kps = getattr(candidate, 'kps', None)

    for item in existing_items:
        e_box = getattr(item, 'bbox', item)
        ex0, ey0, ex1, ey1 = (float(v) for v in e_box[:4])
        iou = _bbox_iou_simple((cx0, cy0, cx1, cy1), (ex0, ey0, ex1, ey1))
        if iou < 0.20:
            continue
        if iou >= 0.85:
            return True

        ecx = (ex0 + ex1) * 0.5
        ecy = (ey0 + ey1) * 0.5
        erad = 0.5 * max(ex1 - ex0, ey1 - ey0)
        min_r = max(1.0, min(crad, erad))
        sep = float(np.hypot(ccx - ecx, ccy - ecy)) / min_r

        # If centers are separated by >= min_sep_ratio, distinct touching/kissing faces
        if sep >= min_sep_ratio:
            continue

        # If keypoints exist on both, verify landmark divergence -- but never
        # on a MIRRORED fit. The 180-degree pass of the partial-miss rescue
        # finds an UPRIGHT face on the upside-down copy and, once un-rotated,
        # its keypoints come back left/right swapped: same face, same box
        # (IoU 0.68, centres 0.16 apart on the measured frame), keypoints 89px
        # "apart". Read as landmark divergence, that admitted a second box on
        # one face; the pair then stamped each other's recognition crop as
        # shared (0.47, over CONTAM_MAX) and the REAL face was refused as
        # "crop shared with the face beside it" -- with nobody beside it.
        # In the pre-pass the extra box also kept a second track alive, which
        # kept expected_count at 2 and re-ran the rescue every frame.
        # Measured on Monica Bellucci .mp4 frames 676-728 (2026-09-27).
        e_kps = getattr(item, 'kps', None)
        if c_kps is not None and e_kps is not None:
            try:
                ka = np.asarray(c_kps, dtype=np.float32)[:, :2]
                kb = np.asarray(e_kps, dtype=np.float32)[:, :2]
                if (len(ka) == 5 and len(kb) == 5
                        and not face_contact._fit_reflected(ka)
                        and not face_contact._fit_reflected(kb)):
                    kps_dist = float(np.mean(np.linalg.norm(ka - kb, axis=1)))
                    if kps_dist >= 0.50 * min_r:
                        continue
            except Exception as _degrade_error:
                _swallowed("roop/face_util.py:1333", _degrade_error, "fallback continued")
                pass

        if iou >= iou_thresh:
            return True

    return False


# ── Small-card pre-pass rescue policy (VRAM < 7 GB only) ──────────────────────
# Measured 2026-09-29 on the RTX 3060 Laptop 6GB by sampling the live render
# with py-spy: 72% of the temporal pre-pass's WALL clock was rescue detection,
# and only 28% the first detector call. Two causes, both hidden on the 4070
# because its detector pool runs them 2-4 wide and hardware absorbs the rest:
#
#   1. A ROI crop around ONE tracked face inherited expected_count from the
#      global target list (2 people -> 2), so every crop "came up short" and
#      paid the 3-turn partial-miss rescue for a second person who was simply
#      not in the crop. The crop already falls back to a full-frame detect on a
#      miss, so a ladder inside the crop is run twice.
#   2. On the full frame the same shortfall (one of two people in shot, or
#      nobody) re-ran the whole ladder - 2x upscale, three cardinal turns,
#      CLAHE, then the partial-miss turns - on every frame, for as long as the
#      person stayed away.
#
# The pool cannot be widened on this tier (0/0 is the memory-safety decision),
# so the fix is fewer passes. ROOP_SMALL_CARD_PREPASS=full restores the old
# behaviour for an A/B; a card of 7 GB or more never takes this path.
_RESCUE_TL = threading.local()

# The pre-pass's own analyser-pool width (0 = none requested). The scan is one
# serial thread on this tier and the GPU idles ~70% of it: half of every frame
# is Python-side pre/post-processing between detector calls. Two independent
# FaceAnalysis instances let frame N+1's CPU work overlap frame N's GPU work.
# Set by the scan for its duration only; the swap phase drops back to 1 (the
# memory-safety decision for this tier) on its next _ensure_face_analyser.
_PREPASS_POOL = 0


def set_prepass_pool(n: int) -> None:
    global _PREPASS_POOL
    _PREPASS_POOL = max(0, int(n))


def prepass_pool_headroom_ok(min_free_mb: float = 2200.0) -> bool:
    """Is there VRAM for one more analyser instance right now?"""
    try:
        import torch
        free, _total = torch.cuda.mem_get_info(getattr(roop.globals, 'cuda_device_id', 0))
        return free / (1024 ** 2) >= min_free_mb
    except Exception as _degrade_error:
        _swallowed("roop/face_util.py:prepass_pool_headroom", _degrade_error,
                   "no headroom reading; scan stays single-instance")
        return False


def small_card_prepass_active() -> bool:
    if os.environ.get('ROOP_SMALL_CARD_PREPASS', 'auto').strip().lower() in (
            'full', 'off', '0', 'false', 'no'):
        return False
    gb = session_pool._detect_vram_gb()
    return 0 < gb < 7.0


def last_rescue_outcome():
    """(attempted, gained) for the last _detect_faces on THIS thread.

    `attempted`: any rescue pass actually ran. `gained`: faces those passes
    added beyond the first detector call. (True, 0) is a futile rescue - the
    signal RescueBackoff spends."""
    return getattr(_RESCUE_TL, 'outcome', (False, 0))


class RescueBackoff:
    """Stops re-running a rescue that keeps finding nothing.

    After `patience` consecutive futile rescues, the next attempt waits `every`
    frames. A rescue that gains a face, a frame that needed none, or a hard cut
    resets it - so a rotated face that only the rescue can see (which SUCCEEDS
    every frame) is never throttled, and a person walking out of shot costs one
    ladder per `every` frames instead of one per frame. Deterministic: it is
    only used when detection runs inline, in frame order."""

    def __init__(self, every=8, patience=2):
        self.every = max(1, int(every))
        self.patience = max(1, int(patience))
        self.streak = 0
        self.last_attempt = None
        self.skipped = 0

    def allow(self, idx, cut=False):
        if cut:
            self.streak = 0
        ok = (self.streak < self.patience or self.last_attempt is None
              or idx - self.last_attempt >= self.every)
        return ok

    def record(self, idx, allowed, outcome):
        attempted, gained = outcome
        if attempted:
            self.last_attempt = idx
            self.streak = 0 if gained > 0 else self.streak + 1
        elif allowed:
            self.streak = 0     # nothing was short: the faces are back
        else:
            self.skipped += 1


def _detect_faces(frame, expected_count=None, rescue=True):
    """Run the selected detector engine and return raw Face objects (unsorted).
    Applies small-face (upscale), close-up scale (downscale), clipped boundary
    (padded), rotated face, and dark/backlit lighting (CLAHE) rescues.
    When multiple target identities are expected, applies partial-miss rotated rescue
    to recover rotated or inverted faces (e.g. interacting/kissing faces in d1.mp4)."""
    if expected_count is None:
        tg = getattr(roop.globals, 'TARGET_FACE_GROUP', None)
        if tg and len(set(tg)) > 1:
            expected_count = len(set(tg))
        else:
            ifs = getattr(roop.globals, 'INPUT_FACESETS', None)
            if ifs and len(ifs) > 1:
                expected_count = len(ifs)

    faces = _detect_faces_raw(frame) or []
    raw_n = len(faces)
    attempted = False
    completed_turns = None
    _bp.count('detect.calls' if rescue else 'detect.calls_norescue')
    _bp.count('detect.first_pass_faces', raw_n)
    if not raw_n:
        _bp.count('detect.first_pass_empty')
    if expected_count:
        _bp.count('detect.expected_count_set')
        if raw_n < expected_count:
            _bp.count('detect.first_pass_short_of_expected')
    if not rescue:
        # The caller has a cheaper way to recover (a ROI crop falls back to the
        # full frame; a backed-off pre-pass tries again later).
        _RESCUE_TL.outcome = (False, 0)
        return _enrich_detected_faces(frame, faces)
    if not faces:
        attempted = True
        engine = getattr(roop.globals, 'detector_engine', 'scrfd')
        has_multiscale = (engine in ('retinaface', 'retinaface_r50', 'retinaface_r50_gpu')
                          or bool(getattr(roop.globals, 'detector_scale_pyramid', None)))
        # 1. Small-face rescue.
        #
        # NOT skipped on retinaface_r50, though that was proposed (its direct square
        # resize to 640 makes a 2x upscale a near-identical input, and the upscaled
        # frame trips the >=500 px pyramid) and the gate was "skip only if it never
        # gains a face". Measured 2026-10-04 with tests/probe_r50_upscale_gain.py on the
        # baseline clips' own frames: of the 175 frames where r50's first pass is empty
        # (all there are in the four baseline windows), `_rescue_upscaled` returned a
        # face on 13 -- Love 10, d4 3. Mostly large (240-425 px), partly occluded kiss
        # faces that scrfd also misses on 10 of the 13; a few are spurious (two
        # frame-corner boxes on d4). The gate failed, so the rescue stays. Re-run the
        # probe before revisiting; test_rotated_pass pins that it still runs.
        if getattr(roop.globals, 'rescue_small_faces', False):
            faces = _rescue_upscaled(frame) or []
            _bp.rescue('upscaled', faces)
        # 2. Close-up rescue (skip if multiscale detector already ran downscaled passes)
        if not faces and not has_multiscale:
            faces = _rescue_downscaled(frame) or []
            _bp.rescue('downscaled', faces)
        elif not faces:
            _bp.rescue_skipped('downscaled', engine)
        # 3. Boundary padding rescue (skip if multiscale detector already applied border context padding)
        if not faces and not has_multiscale:
            faces = _rescue_padded(frame) or []
            _bp.rescue('padded', faces)
        elif not faces:
            _bp.rescue_skipped('padded', engine)
        # 4. Lighting rescue (dark/backlit footage; CLAHE contrast normalization)
        if not faces:
            faces = _rescue_clahe(frame) or []
            _bp.rescue('clahe', faces)

    _RESCUE_TL.outcome = (attempted, max(0, len(faces) - raw_n))
    return _enrich_detected_faces(frame, faces)


def get_first_face(frame: Frame) -> Any:
    try:
        faces = get_all_faces(frame)
        if faces:
            return min(faces, key=lambda x: x.bbox[0])
    except Exception as _degrade_error:
        _swallowed("roop/face_util.py:1167", _degrade_error, "fallback continued")
        if _is_fatal_cuda_error(_degrade_error):
            raise
        pass
    return None


def get_first_face_detector_only(frame: Frame) -> Any:
    """Return the leftmost detector result without auxiliary model inference."""
    try:
        faces = _detect_faces_raw(frame, aux=False)
        if faces:
            return min(faces, key=lambda x: x.bbox[0])
    except Exception as _degrade_error:
        _swallowed("roop/face_util.py:1178", _degrade_error, "fallback continued")
        if _is_fatal_cuda_error(_degrade_error):
            raise
        pass
    return None


def get_faces_detector_only(frame: Frame) -> list:
    """Every detector result, without auxiliary model inference.

    For a caller that must pick ITS face out of a crop that can hold more than
    one -- autorotate's padded cut around a face in contact with another holds
    both, and "the leftmost" is then the neighbour as often as not.
    """
    try:
        return list(_detect_faces_raw(frame, aux=False) or [])
    except Exception as _degrade_error:
        _swallowed("roop/face_util.py:get_faces_detector_only", _degrade_error,
                   "fallback continued")
        if _is_fatal_cuda_error(_degrade_error):
            raise
        return []


# Detector failures reported once per distinct signature. The RETURN VALUE of
# `get_all_faces` is deliberately unchanged -- an exception still yields an empty
# list, because callers throughout the pipeline treat "no faces here" as normal
# and must keep doing so. What changes is that the failure is no longer SILENT.
#
# This has cost this project two separate investigations. `yoloface_8n.onnx` is
# a fixed [1,3,640,640] export, so any other `det_size` raises InvalidArgument
# on every frame; the swallow turned that into "no faces in this video" with no
# error anywhere, and the tell was a suspiciously fast 329 fps -- fast because
# it was doing nothing. Separately, a bench that called this without bringing
# roop up graded 0 of 600 frames on valid footage and reported
# `insufficient_detections`, i.e. "your clips are hard" rather than "the
# detector was never started".
#
# Bounded on purpose: a per-frame warning on a 60,000-frame render is its own
# denial of service, so each distinct signature prints once per process.
_DETECT_FAIL_SEEN = set()
_DETECT_FAIL_LOCK = threading.Lock()


def _warn_detect_failure(exc):
    """Announce a swallowed detector exception once per distinct signature."""
    sig = (type(exc).__name__, str(exc)[:200])
    with _DETECT_FAIL_LOCK:
        if sig in _DETECT_FAIL_SEEN:
            return
        _DETECT_FAIL_SEEN.add(sig)
    print('[FaceAnalysis] DETECTOR FAILED on this frame and returned NO FACES: '
          '%s: %s\n'
          '[FaceAnalysis] Every frame hitting this path is written through '
          'UNSWAPPED. A run can therefore finish with return code 0, valid '
          'output, and a swap audit reading 100%% -- that audit counts faces it '
          'was HANDED, not faces in the clip. If the output is unswapped, this '
          'is why. A common cause is a detector/det_size mismatch: yoloface_8n '
          'and det_10g are fixed 640x640 exports.'
          % sig, flush=True)


def detector_failure_signatures():
    """Distinct swallowed detector failures seen so far, for harness reporting."""
    with _DETECT_FAIL_LOCK:
        return sorted(_DETECT_FAIL_SEEN)


def reset_detector_failures():
    """Clear the once-per-process warning state (used by tests)."""
    with _DETECT_FAIL_LOCK:
        _DETECT_FAIL_SEEN.clear()


def get_all_faces(frame: Frame, expected_count: Optional[int] = None,
                  rescue: bool = True) -> Any:
    try:
        # `rescue` is only forwarded when it is False, so every existing caller
        # (and every test double with the narrower signature) is untouched.
        extra = {} if rescue else {'rescue': False}
        if expected_count is not None:
            try:
                faces = _detect_faces(frame, expected_count=expected_count, **extra)
            except TypeError:
                faces = _detect_faces(frame, **extra)
        else:
            faces = _detect_faces(frame, **extra)
        if not faces:
            return []
        return sorted(faces, key=lambda x: x.bbox[0])
    except Exception as exc:
        _swallowed("roop/face_util.py:1239", exc, "fallback continued")
        _warn_detect_failure(exc)
        if _is_fatal_cuda_error(exc):
            raise
        return []


def prescan_pool_size() -> int:
    """Number of FaceAnalysis instances the Stage 1 pre-scan may run at once.

    Builds the pool if it is not resident, so the caller (the MAIN thread, before it
    starts any worker) pays the construction, and with it the engine-hash-cached aux
    canary that `_build_face_analyser` runs synchronously (`_guard_aux_models`).
    Leasing blocks once every instance is out, so more workers than this only queue.
    """
    _ensure_face_analyser()
    return max(1, len(FACE_ANALYSER_POOL))


def prescan_has_recognition() -> bool:
    """True when every pooled instance carries the recognition model."""
    _ensure_face_analyser()
    pool = list(FACE_ANALYSER_POOL) or ([FACE_ANALYSER] if FACE_ANALYSER is not None else [])
    return bool(pool) and all('recognition' in getattr(fa, 'models', {}) for fa in pool)


def _prescan_embed(rec, image, faces):
    """Recognition on `faces` of `image` only (5 keypoints required); never raises."""
    for f in faces:
        kps = getattr(f, 'kps', None)
        if kps is None or np.asarray(kps).shape != (5, 2):
            continue
        try:
            rec.get(image, f)
        except Exception as exc:
            _swallowed("roop/face_util.py:_prescan_embed", exc, "embedding skipped")
            if _is_fatal_cuda_error(exc):
                raise


def detect_faces_for_prescan(frame: Frame, det_thresh: float, embed: bool = False,
                             turn: Optional[str] = None) -> Any:
    """Stage 1 sparse pre-scan detection: detector (+ recognition when `embed`) only."""
    with lease_face_analyser() as fa:
        rec = fa.models.get('recognition') if embed else None
        faces = list(_detect_faces_raw(frame, det_thresh=det_thresh, aux=False, fa=fa) or [])
        if rec is None or not faces:
            return faces
        _prescan_embed(rec, frame, faces)
        return faces


def get_all_faces_hires(frame: Frame, det_size: int) -> Any:
    """Like get_all_faces, but at an explicit (typically higher) detector
    resolution instead of the configured one, for a full-frame RETRY when the
    configured resolution already came back short of the number of faces
    expected. Deliberately skips the size/rotation/lighting rescue chain (a
    caller reaching for this already has a first-pass result and just wants
    more resolution to separate faces the configured pass under-resolved —
    not a general substitute for get_all_faces).

    A higher-resolution FULL-FRAME retry, not a crop around whichever face is
    missing: for two people standing close together or touching, a crop
    around just the missing one is ambiguous — it can also re-see the
    ALREADY-found person, at a different scale than the first pass gave it,
    producing a near-duplicate detection that corrupts anything (e.g. track
    association) built on top of the result. A full-frame pass keeps the
    detector's own NMS working across the whole image, telling two close
    faces apart the same way it already does at the configured resolution,
    just with more pixels to do it with."""
    try:
        faces = _detect_faces_raw(frame, det_size=det_size)
        faces = _enrich_detected_faces(frame, faces)
        if not faces:
            return []
        return sorted(faces, key=lambda x: x.bbox[0])
    except Exception as _degrade_error:
        _swallowed("roop/face_util.py:1268", _degrade_error, "fallback continued")
        if _is_fatal_cuda_error(_degrade_error):
            raise
        return []


def get_adaptive_faces(frame: Frame, frame_idx: Optional[int] = None,
                       expected_count: Optional[int] = None,
                       force_full: bool = False) -> Any:
    """Detect faces using the adaptive detector strategy:
    Reuses valid tracks when motion is low, triggers full re-detection on
    motion/confidence/count/geometry/occlusion events, and employs ROI rescue for
    missing tracked faces before full recovery.
    """
    try:
        from roop.adaptive_detector import get_adaptive_face_detector
        detector = get_adaptive_face_detector()
        return detector.detect(
            frame,
            frame_idx=frame_idx,
            expected_count=expected_count,
            det_fn=lambda fr: get_all_faces(fr, expected_count=expected_count),
            roi_det_fn=lambda fr, box: get_all_faces_in_roi(fr, box),
            force_full=force_full
        )
    except Exception as exc:
        _swallowed("roop/face_util.py:get_adaptive_faces", exc, "fallback continued")
        if _is_fatal_cuda_error(exc):
            raise
        return get_all_faces(frame, expected_count=expected_count)


def _attach_source_crops(face, img):
    """Pre-warp and cache the aligned source-face crops the image-source swap
    models (BlendSwap / UniFace) consume. Cheap (a couple of small warps) and
    tiny to keep (112² + 256²), so we don't retain the full source image.
    `img` must be the frame `face.kps` are expressed in."""
    try:
        kps = getattr(face, 'kps', None)
        if kps is None:
            return
        crop112, _ = align_crop(img, kps, 112, mode='arcface_112_v2')
        crop256, _ = align_crop(img, kps, 256, mode='ffhq_512')
        # CSCS's recognizer and id adapter both take 112 on the ffhq template.
        # Warped straight to 112 rather than downsampled from the 256 above:
        # one resample instead of two.
        crop_ffhq112, _ = align_crop(img, kps, 112, mode='ffhq_512')
        face['_src_crop_arcface_112_v2'] = crop112
        face['_src_crop_ffhq_256'] = crop256
        face['_src_crop_ffhq_112'] = crop_ffhq112
    except Exception as _degrade_error:
        _swallowed("roop/face_util.py:1290", _degrade_error, "fallback continued")
        pass


def extract_face_images(source_filename, video_info, extra_padding=-1.0):
    face_data = []
    source_image = None

    if video_info[0]:
        frame = get_video_frame(source_filename, video_info[1])
        if frame is not None:
            source_image = frame
        else:
            return face_data
    else:
        source_image = cv2.imdecode(np.fromfile(source_filename, dtype=np.uint8), cv2.IMREAD_COLOR)

    faces = get_all_faces(source_image)
    if faces is None:
        return face_data

    i = 0
    for face in faces:
        (startX, startY, endX, endY) = face["bbox"].astype("int")
        startX, endX, startY, endY = clamp_cut_values(startX, endX, startY, endY, source_image)
        if extra_padding > 0.0:
            # ── Close-up shortcut ─────────────────────────────────────────────
            # When the face bbox covers the majority of the source image there is
            # no useful room to pad. The padded-crop loop would just reproduce the
            # same image and the re-detection would fail for the same reason the
            # initial call nearly failed. Use the original detection directly.
            img_h, img_w = source_image.shape[:2]
            img_area = img_h * img_w
            bbox_arr = face["bbox"].astype("int")
            bw = max(0, min(bbox_arr[2], img_w) - max(0, bbox_arr[0]))
            bh = max(0, min(bbox_arr[3], img_h) - max(0, bbox_arr[1]))
            is_close_up = (bw * bh) > img_area * 0.40

            if is_close_up or source_image.shape[:2] == (512, 512):
                i += 1
                _attach_source_crops(face, source_image)
                face_data.append([face, source_image])
                continue

            found = False
            for i in range(1, 3):
                (startX, startY, endX, endY) = face["bbox"].astype("int")
                startX, endX, startY, endY = clamp_cut_values(startX, endX, startY, endY, source_image)
                cutout_padding = extra_padding
                # top needs extra room for detection
                padding = int((endY - startY) * cutout_padding)
                oldY = startY
                startY -= padding

                factor = 0.25 if i == 1 else 0.5
                cutout_padding = factor
                padding = int((endY - oldY) * cutout_padding)
                endY += padding
                padding = int((endX - startX) * cutout_padding)
                startX -= padding
                endX += padding
                startX, endX, startY, endY = clamp_cut_values(
                    startX, endX, startY, endY, source_image
                )
                face_temp = source_image[startY:endY, startX:endX]
                face_temp = resize_image_keep_content(face_temp)
                testfaces = get_all_faces(face_temp)
                if testfaces is not None and len(testfaces) > 0:
                    i += 1
                    _attach_source_crops(testfaces[0], face_temp)
                    face_data.append([testfaces[0], face_temp])
                    found = True
                    break

            if not found:
                # All padded-crop re-detections failed (can happen when the face is near
                # an image edge, or the padded 512×512 crop has too much background for
                # the detector at the current threshold). Fall back to the original
                # (unpadded) detection — it is valid, just without the wider context.
                print("Re-detection in padded crop failed — falling back to original unpadded detection.")
                (startX, startY, endX, endY) = face["bbox"].astype("int")
                startX, endX, startY, endY = clamp_cut_values(startX, endX, startY, endY, source_image)
                face_temp = source_image[startY:endY, startX:endX]
                if face_temp.size > 0:
                    _attach_source_crops(face, source_image)
                    face_data.append([face, face_temp])
            continue

        face_temp = source_image[startY:endY, startX:endX]
        if face_temp.size < 1:
            continue

        # face.kps are in source_image coords (not the bbox crop), so warp the
        # source crops from source_image.
        _attach_source_crops(face, source_image)
        i += 1
        face_data.append([face, face_temp])
    return face_data


def clamp_cut_values(startX, endX, startY, endY, image):
    if startX < 0:
        startX = 0
    if endX > image.shape[1]:
        endX = image.shape[1]
    if startY < 0:
        startY = 0
    if endY > image.shape[0]:
        endY = image.shape[0]
    return startX, endX, startY, endY


def face_offset_top(face: Face, offset):
    face["bbox"][1] += offset
    face["bbox"][3] += offset
    lm106 = face.landmark_2d_106
    add = np.full_like(lm106, [0, offset])
    face["landmark_2d_106"] = lm106 + add
    return face


def resize_image_keep_content(image, new_width=512, new_height=512):
    dim = None
    (h, w) = image.shape[:2]
    if h > w:
        r = new_height / float(h)
        dim = (int(w * r), new_height)
    else:
        # Calculate the ratio of the width and construct the dimensions
        r = new_width / float(w)
        dim = (new_width, int(h * r))
    image = cv2.resize(image, dim, interpolation=cv2.INTER_AREA)
    (h, w) = image.shape[:2]
    if h == new_height and w == new_width:
        return image
    resize_img = np.zeros(shape=(new_height, new_width, 3), dtype=image.dtype)
    offs = (new_width - w) if h == new_height else (new_height - h)
    startoffs = int(offs // 2) if offs % 2 == 0 else int(offs // 2) + 1
    offs = int(offs // 2)

    if h == new_height:
        resize_img[0:new_height, startoffs : new_width - offs] = image
    else:
        resize_img[startoffs : new_height - offs, 0:new_width] = image
    return resize_img


# alignment code from insightface https://github.com/deepinsight/insightface/blob/master/python-package/insightface/utils/face_align.py

arcface_dst = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)

# Normalized (0-1) 5-point warp templates for swap models NOT trained on the
# insightface arcface alignment. Values from FaceFusion face_helper.py
# WARP_TEMPLATE_SET; multiplied by the crop size at estimation time.
#   arcface_112_v1 — ghost_* and simswap_* training alignment
#   mtcnn_512      — hififace training alignment
#   ffhq_512       — uniface/blendswap training alignment (FFHQ-style)
WARP_TEMPLATES = {
    "arcface_112_v1": np.array(
        [
            [0.35473214, 0.45658929],
            [0.64526786, 0.45658929],
            [0.50000000, 0.61154464],
            [0.37913393, 0.77687500],
            [0.62086607, 0.77687500],
        ],
        dtype=np.float32,
    ),
    # blendswap source alignment (FaceFusion face_helper WARP_TEMPLATE_SET)
    "arcface_112_v2": np.array(
        [
            [0.34191607, 0.46157411],
            [0.65653393, 0.45983393],
            [0.50022500, 0.64050536],
            [0.37097589, 0.82469196],
            [0.63151696, 0.82325089],
        ],
        dtype=np.float32,
    ),
    "mtcnn_512": np.array(
        [
            [0.36562865, 0.46733799],
            [0.63305391, 0.46585885],
            [0.50019127, 0.61942959],
            [0.39032951, 0.77598822],
            [0.61178945, 0.77476328],
        ],
        dtype=np.float32,
    ),
    "ffhq_512": np.array(
        [
            [0.37691676, 0.46864664],
            [0.62285697, 0.46912813],
            [0.50123859, 0.61331904],
            [0.39308822, 0.72541100],
            [0.61150205, 0.72490465],
        ],
        dtype=np.float32,
    ),
}


# NOTE: a yaw-ratio -> yaw lookup table used to live here, because the 'pose'
# mode read the head's yaw by inverting that scalar. It has no callers since
# solve_pose_5pt replaced it: inverting yaw_ratio could not recover pitch at all,
# and could not even recover YAW on a face that was pitched, because pitch
# inflates the ratio (see solve_pose_5pt). Removed rather than left as a second,
# worse way to ask the same question.


def swap_template_points(image_size, mode="arcface"):
    """The 5 destination points `estimate_norm` fits the keypoints to, in crop
    pixels — i.e. WHERE THE FACE LANDS in the crop, for this model's template and
    this crop size.

    Split out of estimate_norm because anything else that needs to know where the
    face sits in the crop has to ask the same question, and guessing it is a trap:
    every crop size this app actually uses (128/256/512/1024) falls through the
    `% 112` test and lands on the `% 128` branch, which scales by size/128 AND
    shifts x. Reconstructing it as `arcface_dst * size/112` — the obvious guess —
    is wrong by 13 px at 128 and 53 px at 512, and wrong in a way that still looks
    plausible on screen. A since-removed visibility polygon was built on exactly
    that guess.
    """
    if mode in WARP_TEMPLATES:
        return WARP_TEMPLATES[mode] * float(image_size)
    # '<template>@<scale>': the named template scaled about the crop centre
    # (scale < 1 frames more of the head). For swap nets whose training framing
    # is a coverage factor rather than one of the named templates: DFM models
    # (processors/frame/dfm_swapper.py) carry it in their sidecar.
    if isinstance(mode, str) and "@" in mode:
        base, _, scale = mode.partition("@")
        scale = float(scale)
        if not (0.2 <= scale <= 5.0):
            raise ValueError(f"template scale {scale} outside [0.2, 5]")
        centre = float(image_size) / 2.0
        return (swap_template_points(image_size, base) - centre) * scale + centre
    # Explicit names for the two insightface conventions (Stage 3 swapper
    # contract). They reproduce the legacy 'arcface' branches below with the
    # same arithmetic, so a crop aligned on 'arcface_128' at 256 is
    # bit-identical to one aligned on 'arcface' at 256. Unlike 'arcface' they do
    # not depend on which of 112 / 128 / 512 the size happens to divide, which
    # is how a 448 or 384 px swap net trained on the shifted template would
    # otherwise be aligned on the unshifted one.
    if mode == "arcface_112":
        return arcface_dst * (float(image_size) / 112.0)
    if mode == "arcface_128":
        ratio = float(image_size) / 128.0
        dst = arcface_dst * ratio
        dst[:, 0] += 8.0 * ratio
        return dst
    if mode == "ffhq_256":
        # The FFHQ template is normalised, so its 256 px crop is the 512 one scaled.
        return WARP_TEMPLATES["ffhq_512"] * float(image_size)

    if image_size % 112 == 0:
        ratio = float(image_size) / 112.0
        diff_x = 0
    elif image_size % 128 == 0:
        ratio = float(image_size) / 128.0
        diff_x = 8.0 * ratio
    elif image_size % 512 == 0:
        ratio = float(image_size) / 512.0
        diff_x = 32.0 * ratio
    else:
        # Generic fallback so a swap model with an unusual output size (e.g.
        # 320/384) can't hit an UnboundLocalError here — scale like the 112
        # template with no x-shift, matching insightface's base alignment.
        ratio = float(image_size) / 112.0
        diff_x = 0

    dst = arcface_dst * ratio
    dst[:, 0] += diff_x
    return dst


def estimate_norm(lmk, image_size=112, mode="arcface", sar=None, weights=None):
    """`weights`: per-keypoint confidence (5,); a hidden keypoint at ~0 stops tilting the fit. None or all ~1 is
    the unweighted estimate exactly (same code path, bit-identical)."""
    assert lmk.shape == (5, 2)

    # Force SimilarityTransform (use_affine = False) for all faces.
    # AffineTransform introduces non-uniform scaling and shearing, which causes
    # severe perspective warping and facial distortion (e.g. stretched foreheads)
    # on angled/close-up faces. Using SimilarityTransform preserves the face's
    # natural aspect ratio and matches the training distribution of the models.
    use_affine = False

    if sar is None:
        sar = getattr(roop.globals, "video_sar", 1.0)
    try:
        sar_val = float(sar)
    except (TypeError, ValueError):
        sar_val = 1.0

    dst = swap_template_points(image_size, mode)
    if weights is not None and float(np.min(weights)) < 0.999:
        from roop.geometry.face_geometry import similarity
        return similarity(lmk, dst, weights, sar=sar_val)
    tform = trans.AffineTransform() if use_affine else trans.SimilarityTransform()

    if abs(sar_val - 1.0) > 0.005:
        # Non-square pixel video (e.g. 720x576 PAL SAR 16:15 or 64:45, NTSC):
        # Physical display space has x_display = x_pixel * sar_val.
        # Fit similarity transform in display space to match the square ArcFace template:
        lmk_display = lmk.copy()
        lmk_display[:, 0] *= sar_val
        tform.estimate(lmk_display, dst)
        M_display = tform.params[0:2, :]
        # Map back to pixel raster space so warpAffine can sample directly from the raster:
        # [x_dst, y_dst]^T = M_display * [x_pixel * sar_val, y_pixel, 1]^T
        M_pixel = M_display.copy()
        M_pixel[:, 0] *= sar_val
        return M_pixel
    else:
        tform.estimate(lmk, dst)
        return tform.params[0:2, :]


# aligned, M = norm_crop2(f[1], face.kps, 512)
def align_crop(img, landmark, image_size=112, mode="arcface", dst=None, M=None):
    """`M` = a frame -> crop matrix already solved (FaceGeometry.M_frame_to_crop); else estimate_norm's."""
    if M is None:
        M = estimate_norm(landmark, image_size, mode)
    # Replicate the frame edge instead of filling with BLACK.
    #
    # This crop is the swap model's input. When a face runs off the edge of the
    # frame — the "only part of the face is visible" case — the aligned crop
    # samples outside the image, and the default BORDER_CONSTANT/0 filled that
    # with pure black: measured 22,449 of 65,536 pixels (34% of the crop) for a
    # face at the left edge. The swap models were trained on complete crops, so
    # a third of the input being a hard black wedge is far outside their
    # distribution, and whatever they hallucinate over it gets pasted back onto
    # the frame. Replicated edge pixels are not correct either, but they are
    # continuous with the face and in-distribution, which is what the models can
    # actually cope with — and it is what the paste-back path (procmgr_masking)
    # and every other warp in the pipeline already use.
    #
    # Costs nothing anywhere else: warpAffine only consults the border mode for
    # samples that fall OUTSIDE the source image, so for a face fully inside the
    # frame this is bit-identical to the old call (verified).
    if dst is not None:
        warped = cv2.warpAffine(img, M, (image_size, image_size), dst=dst,
                                flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        return dst, M
    warped = cv2.warpAffine(img, M, (image_size, image_size),
                            flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return warped, M


def square_crop(im, S):
    if im.shape[0] > im.shape[1]:
        height = S
        width = int(float(im.shape[1]) / im.shape[0] * S)
        scale = float(S) / im.shape[0]
    else:
        width = S
        height = int(float(im.shape[0]) / im.shape[1] * S)
        scale = float(S) / im.shape[1]
    resized_im = cv2.resize(im, (width, height))
    det_im = np.zeros((S, S, 3), dtype=np.uint8)
    det_im[: resized_im.shape[0], : resized_im.shape[1], :] = resized_im
    return det_im, scale


def transform(data, center, output_size, scale, rotation):
    scale_ratio = scale
    rot = float(rotation) * np.pi / 180.0
    # translation = (output_size/2-center[0]*scale_ratio, output_size/2-center[1]*scale_ratio)
    t1 = trans.SimilarityTransform(scale=scale_ratio)
    cx = center[0] * scale_ratio
    cy = center[1] * scale_ratio
    t2 = trans.SimilarityTransform(translation=(-1 * cx, -1 * cy))
    t3 = trans.SimilarityTransform(rotation=rot)
    t4 = trans.SimilarityTransform(translation=(output_size / 2, output_size / 2))
    t = t1 + t2 + t3 + t4
    M = t.params[0:2]
    cropped = cv2.warpAffine(data, M, (output_size, output_size), borderValue=0.0)
    return cropped, M


def trans_points2d(pts, M):
    new_pts = np.zeros(shape=pts.shape, dtype=np.float32)
    for i in range(pts.shape[0]):
        pt = pts[i]
        new_pt = np.array([pt[0], pt[1], 1.0], dtype=np.float32)
        new_pt = np.dot(M, new_pt)
        # print('new_pt', new_pt.shape, new_pt)
        new_pts[i] = new_pt[0:2]

    return new_pts


def trans_points3d(pts, M):
    scale = np.sqrt(M[0][0] * M[0][0] + M[0][1] * M[0][1])
    # print(scale)
    new_pts = np.zeros(shape=pts.shape, dtype=np.float32)
    for i in range(pts.shape[0]):
        pt = pts[i]
        new_pt = np.array([pt[0], pt[1], 1.0], dtype=np.float32)
        new_pt = np.dot(M, new_pt)
        # print('new_pt', new_pt.shape, new_pt)
        new_pts[i][0:2] = new_pt[0:2]
        new_pts[i][2] = pts[i][2] * scale

    return new_pts


def trans_points(pts, M):
    if pts.shape[1] == 2:
        return trans_points2d(pts, M)
    else:
        return trans_points3d(pts, M)
    
def create_blank_image(width, height):
    img = np.zeros((height, width, 4), dtype=np.uint8)
    img[:] = [0,0,0,0]
    return img


# ── Did the swap move the face? ──────────────────────────────────────────────
# Threshold in interocular units for how far the swapped face's keypoints may
# sit from the plate's before the swap is discarded.
#
# A swap is image-to-image: the output face belongs where the input face was, so
# this number is tiny for any honest result. Measured on a clip rotating a head
# through a full turn (317 graded frames), keypoint displacement against the
# plate:
#
#   clean frames                 median 0.019   p90 0.056
#   frames the swap wrecks       median 3.752   p10 1.978
#
# — a 35x gap with nothing in between, against a correlation of only 0.46
# between this and yaw, which is exactly why the pose-threshold and
# crop-self-consistency gates both failed: they measured the POSE, and the
# failure is not a pose, it is an outcome. 1.0 sits ~18x above the clean p90 and
# ~2x below the wrecked p10. The 80-88 degree band — real profiles, which swap
# acceptably — sits at 0.340 and is deliberately spared.
SWAP_MOVED_TOL = 1.0


# Second condition, and the one that decides on profile footage: how much the
# keypoint CONSTELLATION changed, after removing translation and normalised by
# its own extent. Displacement alone cannot separate a wrecked swap from a good
# one once the faces are small and turned — measured over 229 correct swaps on
# a two-person contact clip against 148 faces of the yaw +-90 studio sweep:
#
#   displacement > 1.0 (the test above, alone)   discards 28.4% of the CORRECT
#                                                swaps, and 78.4% of the sweep
#                                                — most of which are also fine
#
# because a legitimate swap of a 120px profile moves the five points ~10px, and
# ten pixels over a six-pixel interocular distance is 1.7. The shape term does
# not have that problem: it is scale-free, and it is what physically changes
# when a frontal face is painted onto a head pointing away — the collapsed
# profile constellation is replaced by a spread frontal one.
#
# Measured, same two sets:
#
#   correct swaps (n=229)   max 0.730, p99 0.714, NOTHING above 0.75
#   studio sweep  (n=148)   bimodal: 76 under 0.75 (which look correct in the
#                           contact sheet), a second mode from 1.0 to 4.3 with
#                           doubled mouths and ghosted features
#
# 0.75 therefore sits above every correct swap measured and at the point where
# the picture starts to degrade. Both conditions must hold, so this can only
# ever discard a SUBSET of what the displacement test discarded on its own —
# the existing per-model tolerances (verify_tol_for) keep their meaning.
# ROOP_SWAP_SHAPE_TOL=0 restores the displacement-only rule.
#
# KNOWN LIMIT, stated because it is not obvious from the numbers above. A
# frontal face pasted onto a profile at the SAME orientation and the same
# constellation extent measures 0.706 — below the 0.730 maximum of the correct
# swaps. That particular failure is therefore not separable by this metric at
# ANY threshold, and it is not separable by displacement either without
# discarding a quarter of the correct swaps. It does not appear in the measured
# wrecked set, whose whole mode sits at 1.0+ because the orientation changes
# too, so this is a gap in what the guard can see rather than a regression from
# a rule that used to catch it. ROOP_VERIFY_SWAP=0 turns the guard off entirely
# for footage where even the residual costs more than it saves.
try:
    SWAP_SHAPE_TOL = float(os.environ.get('ROOP_SWAP_SHAPE_TOL', '0.75'))
except ValueError:
    SWAP_SHAPE_TOL = 0.75


def keypoint_shape_change(plate_kps, result_kps):
    """How much the 5-point constellation changed, ignoring where it sits.

    Both sets are centred on their own centroid, so a face that merely moved
    scores 0; the mean displacement that remains is divided by the plate
    constellation's own mean radius, so the number is free of scale and of the
    interocular distance that collapses on a profile.
    """
    k = np.asarray(plate_kps, dtype=np.float64)
    k2 = np.asarray(result_kps, dtype=np.float64)
    if k.shape != k2.shape or k.shape[0] < 5:
        return 0.0
    ck = k - k.mean(axis=0)
    ck2 = k2 - k2.mean(axis=0)
    extent = float(np.linalg.norm(ck, axis=1).mean())
    if extent < 1e-6:
        return 0.0
    return float(np.linalg.norm(ck2 - ck, axis=1).mean() / extent)


def _bbox_iou_1d(a, b):
    """IoU of two boxes, with the centre distance as the tie-break.

    Returned as a single sortable number so `max()` can pick the detection that
    corresponds to a given box: IoU decides whenever the boxes overlap at all,
    and when none of them do (a swap that really did move the face out of its
    own box) the nearest centre still wins instead of the choice being
    arbitrary.
    """
    ax0, ay0, ax1, ay1 = (float(v) for v in a)
    bx0, by0, bx1, by1 = (float(v) for v in b)
    iw = min(ax1, bx1) - max(ax0, bx0)
    ih = min(ay1, by1) - max(ay0, by0)
    inter = iw * ih if (iw > 0 and ih > 0) else 0.0
    union = max(1e-6, (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter)
    iou = inter / union
    d = math.hypot((ax0 + ax1 - bx0 - bx1) * 0.5, (ay0 + ay1 - by0 - by1) * 0.5)
    scale = max(1e-6, (bx1 - bx0))
    return iou - 1e-3 * (d / scale)


def swap_moved_the_face(result, plate_kps, bbox, tol=None, rotation_action=None,
                        shape_tol=None):
    """True when the swapped result no longer has the face where the plate did.

    Past roughly 90 degrees of yaw a head shows cheek and ear and no face at
    all, but the detector still returns one at 0.985 confidence, every gate
    passes it, and the swapper paints a complete frontal face onto the side of a
    head that is pointing away. Nothing about the POSE separates that from a
    legitimate profile — both gates built on pose were measured and thrown away.
    What separates it is the result: a real swap leaves the eyes, nose and mouth
    where they were, and this one does not.

    Re-detects inside a padded box around the face rather than the whole frame,
    and with the DETECTOR ALONE: the only things read below are `bbox` and
    `kps`, so running recognition and the two landmark models on the result — as
    this did when it shipped — spent 6.6 of its 11.7 ms per swapped face
    computing an embedding and 174 landmark points that were thrown away
    immediately (RTX 4070 / TensorRT / retinaface_r50 @640). See
    `detect_boxes_in_roi`.

    A miss (no face found in the box) returns False — the swap stands. On the
    measured clip that is 2 frames in 317, and refusing on a miss would throw
    away good swaps to catch almost nothing.

    `rotation_action` is the turn the pipeline applied to this face, and it is
    passed to the re-detection so the result is read the same way up the plate
    was. Without it this guard destroys good swaps on rolled faces: the plate's
    keypoints have been corrected by `_preorient_faces`, the re-detection has
    not, and on an inverted face the raw detector confidently returns an upright
    constellation with the mouth points on the forehead. The two disagree by the
    whole inversion error, `moved` lands far over any tolerance, and a correct
    swap is replaced with the original face. Measured on a 0-360 roll of a real
    frontal face: 2 frames of 180, at roll 192 and 194, silently un-swapped.
    """
    if tol is None:
        tol = SWAP_MOVED_TOL
    # `shape_tol` is the second condition's per-call override (the guard is
    # stricter on a head turned past profile -- see VERIFY_AWAY_YAW). None keeps
    # the module default, which is every caller's behaviour before it existed.
    _shape_tol = SWAP_SHAPE_TOL if shape_tol is None else float(shape_tol)
    try:
        if plate_kps is None or bbox is None:
            return False
        kps = np.asarray(plate_kps, dtype=np.float64)
        if kps.shape[0] < 5:
            return False
        interocular = float(np.linalg.norm(kps[0] - kps[1]))
        extent = float(np.linalg.norm(kps - kps.mean(axis=0), axis=1).mean())
        # On profile faces, the interocular distance collapses along the line of sight.
        # When shape checking is enabled, floor scale by physical extent to prevent false unswaps.
        scale = interocular if (SWAP_SHAPE_TOL <= 0) else max(interocular, extent * 0.70)
        if not (scale > 1e-6):
            return False
        found = detect_boxes_in_roi(result, bbox, pad_ratio=0.6)
        if not found:
            return False
        # WHICH detection in the window. The padding is 0.6 of the box, so with
        # two people in contact the window routinely holds the neighbour and the
        # junction phantom as well, and both are commonly the biggest thing in
        # it — the phantom spans two faces by construction. Taking the largest
        # then measures how far the NEIGHBOUR's keypoints are from this face's,
        # which is a large number for two different faces, so the swap is
        # discarded. Measured over the contact stretch of the sample clip, on
        # the untouched plate where the answer must be "nothing moved": largest
        # fires on 13% of faces, corresponding fires on 4%.
        found, _ = face_contact.suppress_merged(found)
        if not found:
            return False
        best = max(found, key=lambda f: _bbox_iou_1d(f.bbox, bbox))
        # Ensure best is actually the target face, not a neighbor in the 0.6-padded ROI
        bx0, by0, bx1, by1 = (float(v) for v in bbox)
        fx0, fy0, fx1, fy1 = (float(v) for v in best.bbox)
        iw = min(bx1, fx1) - max(bx0, fx0)
        ih = min(by1, fy1) - max(by0, fy0)
        inter = iw * ih if (iw > 0 and ih > 0) else 0.0
        union = max(1e-6, (bx1 - bx0) * (by1 - by0) + (fx1 - fx0) * (fy1 - fy0) - inter)
        iou = inter / union
        cdist = math.hypot((bx0 + bx1 - fx0 - fx1) * 0.5, (by0 + by1 - fy0 - fy1) * 0.5)
        box_radius = 0.55 * max(bx1 - bx0, by1 - by0)
        if iou < 0.20 and cdist > box_radius:
            return False
        k2 = np.asarray(best.kps, dtype=np.float64)
        moved = float(np.linalg.norm(k2 - kps, axis=1).mean() / scale)
        if moved <= float(tol):
            return False
        # ...and the constellation must actually have changed shape, not just
        # sat further from where it was than a tiny interocular distance makes
        # it look. See SWAP_SHAPE_TOL for the two measured distributions.
        if _shape_tol > 0:
            return keypoint_shape_change(kps, k2) > _shape_tol
        return True
    except Exception as _degrade_error:
        # A check that throws must never cost a swap that would otherwise stand.
        _swallowed("roop/face_util.py:2778", _degrade_error, "fallback continued")
        return False
