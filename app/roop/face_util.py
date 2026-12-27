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
from roop import orientation as _orientation
from roop.observation_geometry import inverse_rotate_box, rotated_dimensions
from roop.rescue_budget import RescueBudget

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
    from roop.model_integrity import require_admitted_model_file
    original = _mz.get_model

    def get_model(name, **kwargs):
        name = require_admitted_model_file(name)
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
                from roop.model_integrity import require_admitted_model_file
                return onnxruntime.InferenceSession(require_admitted_model_file(_f), get_onnx_session_options(), providers=c)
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


def _admit_buffalo_l_embedding_namespace(model_path, bundle_files):
    """Return the default ArcFace namespace only after bundle admission and byte match.

    `require_admitted_model_file` is the existing STRICT_FREE boundary.  The
    additional hash comparison binds the returned Face objects to the exact
    recognition spec used by swapper contracts; no model ID is asserted for a
    merely present, blocked, or differently-hashed file.
    """
    from roop.model_integrity import require_admitted_model_file
    from roop.recognition_registry import compute_file_sha256, get_model_spec

    spec = get_model_spec("default")
    expected_path = os.path.normcase(os.path.abspath(
        os.path.join(model_path, "models", spec.filename)))
    normalized_bundle = {os.path.normcase(os.path.abspath(path)): path for path in bundle_files}
    admitted_paths = {}
    for path in bundle_files:
        admitted = require_admitted_model_file(path)
        admitted_paths[os.path.normcase(os.path.abspath(path))] = admitted

    if expected_path not in normalized_bundle:
        raise RuntimeError(
            "FaceAnalysis buffalo_l bundle does not contain the registered default recognition file")

    admitted_recognition_path = admitted_paths[expected_path]
    actual_sha256 = compute_file_sha256(admitted_recognition_path)
    if actual_sha256.lower() != spec.sha256.lower():
        raise RuntimeError(
            "FaceAnalysis buffalo_l recognition bytes do not match the registered default model spec")
    return spec.embedding_space_id


def _build_face_analyser():
    model_path = resolve_relative_path('..')
    bundle_dir = os.path.join(model_path, 'models', 'buffalo_l')
    bundle_files = sorted(
        os.path.join(bundle_dir, name)
        for name in os.listdir(bundle_dir)
        if name.lower().endswith('.onnx')
    ) if os.path.isdir(bundle_dir) else []
    if not bundle_files:
        raise RuntimeError("FaceAnalysis buffalo_l has no local ONNX bundle to admit")
    def _require_bundle():
        return _admit_buffalo_l_embedding_namespace(model_path, bundle_files)

    allowed_modules = roop.globals.g_desired_face_analysis
    providers = _face_analysis_providers()
    providers, _precision = providers_for('recognition:buffalo_l', providers)
    _requested_providers = list(providers)      # before any step-down (baseline_probe)
    _bundle_chains = {}                         # file -> the chain it was built with (per-model precision, canary)

    def _construct(chain):
        embedding_space_id = _require_bundle()
        with _per_model_precision(_bundle_chains):
            fa = insightface.app.FaceAnalysis(
                name="buffalo_l", root=model_path, providers=chain,
                allowed_modules=allowed_modules,
                sess_options=get_onnx_session_options())
        # This marker is written only after every bundle file was strictly
        # admitted and the exact w600k bytes matched RecognitionModelSpec.
        fa._roop_admitted_embedding_space_id = embedding_space_id
        return fa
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
            and roop.globals.g_current_face_analysis == roop.globals.g_desired_face_analysis
            and _ANALYSER_DET_SIZE == _desired_det_size()
            and _ANALYSER_DET_THRESH == cur_det_thresh
            and _ANALYSER_ENGINE == cur_engine
            and _ANALYSER_LM68_LAZY == cur_lm68_lazy):
        return FACE_ANALYSER
    with THREAD_LOCK_ANALYSER:
        # If pool already satisfies the structural configuration and only det_thresh changed,
        # mutate the threshold in-place across all pooled instances without tearing down sessions.
        structural_match = (
            bool(FACE_ANALYSER_POOL)
            and len(FACE_ANALYSER_POOL) == target_pool_size
            and roop.globals.g_current_face_analysis == roop.globals.g_desired_face_analysis
            and _ANALYSER_DET_SIZE == _desired_det_size()
            and _ANALYSER_ENGINE == cur_engine
            and _ANALYSER_LM68_LAZY == cur_lm68_lazy
        )
        if structural_match:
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
                or roop.globals.g_current_face_analysis != roop.globals.g_desired_face_analysis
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


def _stash_recognition_crops(frame, faces) -> None:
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
    for f in faces:
        try:
            kps = getattr(f, 'kps', None)
            if kps is not None:
                f[REC_CROP_KEY] = align_crop(frame, np.asarray(kps, dtype=np.float32), 112, mode='arcface_112_v2')[0]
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
    detected on an upscaled frame back to original-frame coordinates).

    The box is pixel EDGES and scales plainly; points are pixel CENTRES, which cv2.resize
    maps as x = (x' + 0.5) * inv_scale - 0.5."""
    shift = 0.5 * inv_scale - 0.5
    for attr in ('bbox', 'kps', 'landmark_2d_106', 'landmark_2d_68'):
        v = getattr(face, attr, None)
        if v is not None:
            try:
                scaled = np.asarray(v, dtype=np.float32) * inv_scale
                setattr(face, attr, scaled if attr == 'bbox' else scaled + shift)
            except Exception as _degrade_error:
                _swallowed("roop/face_util.py:425", _degrade_error, "fallback continued")
                pass
    lm68 = getattr(face, 'landmark_3d_68', None)
    if lm68 is not None:
        try:
            lm68 = np.asarray(lm68, dtype=np.float32).copy()
            lm68[:, :2] = lm68[:, :2] * inv_scale + shift   # only x,y are pixel coords; z is depth
            face.landmark_3d_68 = lm68
        except Exception as _degrade_error:
            _swallowed("roop/face_util.py:433", _degrade_error, "fallback continued")
            pass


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
    for attr in ('kps', 'landmark_2d_106', 'landmark_2d_68'):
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


def rotate_clockwise(frame):
    """Rotate an image 90 degrees clockwise using exact pixel-center geometry."""
    return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)


def rotate_anticlockwise(frame):
    """Rotate an image 90 degrees counter-clockwise."""
    return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)


def rotate_image_180(frame):
    """Rotate an image 180 degrees."""
    return cv2.rotate(frame, cv2.ROTATE_180)


def _inverse_rotate_point_array(points, width, height, degrees_clockwise):
    """Map pixel-center coordinates from a rotated crop to the source crop.

    This is the continuous-coordinate form of ``observation_geometry.rotate_point``;
    landmarks are fractional floats, while the public helper intentionally accepts
    integer pixel indices only. Bounding boxes use ``inverse_rotate_box`` below,
    which follows half-open pixel-edge coordinates instead.
    """
    values = np.asarray(points, dtype=np.float32)
    if values.ndim < 2 or values.shape[-1] < 2 or not np.isfinite(values[..., :2]).all():
        raise ValueError("landmarks must be finite points with x/y coordinates")
    width, height = int(width), int(height)
    turned_width, turned_height = rotated_dimensions(width, height, degrees_clockwise)
    out = values.copy()
    x = values[..., 0].copy()
    y = values[..., 1].copy()
    if degrees_clockwise == 90:
        out[..., 0], out[..., 1] = y, float(turned_width - 1) - x
    elif degrees_clockwise == 180:
        out[..., 0], out[..., 1] = float(turned_width - 1) - x, float(turned_height - 1) - y
    else:  # 270 degrees clockwise
        out[..., 0], out[..., 1] = float(turned_height - 1) - y, x
    return out


def _set_face_value(face, name, value):
    if isinstance(face, dict):
        face[name] = value
    else:
        setattr(face, name, value)


def _face_value(face, name):
    return face.get(name) if isinstance(face, dict) else getattr(face, name, None)


def _map_derotated_face(face, width, height, degrees_clockwise):
    """Return one detector result in the original crop's coordinate system."""
    bbox = _face_value(face, "bbox")
    if bbox is None:
        return False
    try:
        mapped_box = inverse_rotate_box(
            np.asarray(bbox, dtype=np.float64).reshape(4), width, height,
            degrees_clockwise, clip=True)
    except (TypeError, ValueError, OverflowError):
        return False
    _set_face_value(face, "bbox", np.asarray(mapped_box, dtype=np.float32))

    has_roll_landmarks = False
    for name in ("kps", "landmark_2d_106", "landmark_2d_68", "landmark_3d_68"):
        points = _face_value(face, name)
        if points is None:
            continue
        try:
            mapped = _inverse_rotate_point_array(points, width, height, degrees_clockwise)
        except (TypeError, ValueError, OverflowError):
            continue
        _set_face_value(face, name, mapped)
        has_roll_landmarks = has_roll_landmarks or name in ("kps", "landmark_2d_68", "landmark_3d_68")

    return has_roll_landmarks


def _roi_faces_derotated(crop, rotation_action, detector=None):
    """Run one hinted quarter-turn detector pass and return checked crop-space faces.

    A candidate is admitted only when its mapped-back roll still selects the same
    quarter turn. This rejects detector results with genuine sideways geometry on
    the turned crop. It cannot prove that the detector did not hallucinate an upright
    face layout; that limitation is covered by the named Stage 8 test.
    """
    degrees = _orientation.rotation_degrees(rotation_action)
    if degrees is None or crop is None or not isinstance(crop, np.ndarray) or crop.ndim < 2:
        return []
    rotate = {
        90: rotate_clockwise,
        180: rotate_image_180,
        270: rotate_anticlockwise,
    }[degrees]
    height, width = crop.shape[:2]
    try:
        turned = rotate(crop)
        faces = (get_all_faces(turned, rescue=False) if detector is None
                 else detector(turned)) or []
    except Exception as exc:
        _swallowed("roop/face_util.py:roi-derotate", exc, "fallback continued")
        if _is_fatal_cuda_error(exc):
            raise
        return []

    accepted = []
    for face in faces:
        if not _map_derotated_face(face, width, height, degrees):
            continue
        roll = _orientation.roll_from_face(face)
        if _orientation.action_for_roll(roll) == rotation_action:
            accepted.append(face)
    return accepted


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
    faces = _roi_faces_derotated(crop, rotation_action) if rotation_action else []
    if not faces:
        faces = (get_all_faces(crop, expected_count=1) if rescue
                 else get_all_faces(crop, rescue=False)) or []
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
        faces = (_roi_faces_derotated(
            crop, rotation_action,
            detector=lambda image: _detect_faces_raw(image, aux=False))
                 if rotation_action else _detect_faces_raw(crop, aux=False)) or []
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
            for taskname, model in fa.models.items():
                if taskname == 'detection':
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


def _stamp_admitted_embedding_namespace(fa, faces, aux=True):
    """Tag only actual aux embeddings from an admitted analyser instance."""
    producer_space_id = getattr(fa, '_roop_admitted_embedding_space_id', None)
    if not aux or not producer_space_id:
        return faces
    for face in faces or []:
        embedding = _face_value(face, 'embedding')
        if embedding is None:
            continue
        existing_space_id = _face_value(face, 'embedding_space_id')
        if existing_space_id not in (None, producer_space_id):
            raise RuntimeError(
                "FaceAnalysis embedding namespace conflicts with its admitted buffalo_l source")
        _set_face_value(face, 'embedding_space_id', producer_space_id)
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

    # All aux embeddings from this analyser come from the admitted buffalo_l
    # bundle checked in _build_face_analyser. Attach the spec-derived namespace
    # to the Face itself so downstream consumers can reject equal-width vectors
    # from any other recogniser. Detector-only calls have no embedding to tag.
    _stamp_admitted_embedding_namespace(fa, faces, aux=aux)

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

    Engines whose input `_detect_faces_raw` fixes at 640 (scrfd, retinaface, retinaface_r50)
    ignore the 320; on those only the threshold below changes.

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
                _stamp_admitted_embedding_namespace(fa, faces, aux=True)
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

    # The orientation axis, before anything reads it - including _upright_remeasure below,
    # whose whole gate is that axis.
    if faces and _lm68_should_measure(faces):
        _bp.count('aux.lm68.measure_requested')
        ensure_landmark_3d_68(frame, faces)
        # A probe that lands on a head the keypoints read wrongly proves they cannot be trusted
        # here, so it arms the latch rather than being spent on a single frame.
        for f in faces:
            a68 = _tilt_from_axis(_axis_from_68(f))
            akp = _tilt_from_axis(_axis_from_kps(f))
            if a68 is not None and akp is not None:
                if abs((a68 - akp + 180.0) % 360.0 - 180.0) >= LM68_DISAGREE_DEG:
                    _lm68_arm()
                    break

    # Before anything downstream reads the keypoints or the embedding.
    if faces and UPRIGHT_REMEASURE:
        _bp.count('aux.upright_remeasure.calls')
        faces = _upright_remeasure(frame, faces)

    if faces:
        face_contact.stamp_contamination(faces)

    if faces and getattr(roop.globals, 'refine_landmarks', False):
        _bp.count('aux.refine_kps.calls')
        _stash_recognition_crops(frame, faces)
        for f in faces:
            _refine_kps_from_68(f)
    # Last: everything above can write kps / landmarks / embeddings, and this is the one
    # exit every analyser path shares. See roop/face_sanity.py.
    if not faces:
        return []
    faces = sanitize_faces(faces)
    annotate_landmark_visibility(faces)
    return faces


def annotate_landmark_visibility(faces, predicted_kps=None):
    """Attach five-point visibility and a bounded occlusion ratio to each face.

    `predicted_kps` is an optional face-aligned kinematic prior. Bbox and yaw
    checks only reduce confidence; they never alter detector geometry.
    """
    faces = list(faces or ())
    if not faces:
        return faces
    predicted_kps = predicted_kps or {}
    contamination = face_contact.crop_contamination(faces) if len(faces) > 1 else [0.0] * len(faces)
    boxes = []
    for face in faces:
        try:
            boxes.append(np.asarray(_face_value(face, 'bbox'), dtype=np.float32).reshape(4))
        except (TypeError, ValueError):
            boxes.append(None)
    for index, face in enumerate(faces):
        try:
            kps = np.asarray(_face_value(face, 'kps'), dtype=np.float32).reshape(5, 2)
        except (TypeError, ValueError):
            continue
        visibility = np.ones(5, dtype=np.float32)
        own = boxes[index]
        if own is not None and np.isfinite(own).all():
            own_area = max(float((own[2] - own[0]) * (own[3] - own[1])), 1e-6)
            for other_index, other_box in enumerate(boxes):
                if other_index == index or other_box is None or not np.isfinite(other_box).all():
                    continue
                ix0, iy0 = max(own[0], other_box[0]), max(own[1], other_box[1])
                ix1, iy1 = min(own[2], other_box[2]), min(own[3], other_box[3])
                overlap = max(0.0, float(ix1 - ix0)) * max(0.0, float(iy1 - iy0))
                if overlap / own_area <= 0.01:
                    continue
                other_area = float((other_box[2] - other_box[0]) * (other_box[3] - other_box[1]))
                if own_area >= other_area:
                    continue                    # without depth, the smaller (farther) box is the hidden one
                inside = ((kps[:, 0] >= other_box[0]) & (kps[:, 0] <= other_box[2])
                          & (kps[:, 1] >= other_box[1]) & (kps[:, 1] <= other_box[3]))
                visibility[inside] = np.minimum(visibility[inside], 0.15)

        pose = solve_pose_5pt(kps)
        if pose is not None and abs(float(pose[0])) > 45.0:
            # The eye and mouth on the turned-away side are the least reliable.
            far = (0, 3) if float(pose[0]) > 0.0 else (1, 4)
            visibility[list(far)] = np.minimum(visibility[list(far)], 0.2)

        prior = predicted_kps.get(index) if isinstance(predicted_kps, dict) else None
        if prior is not None:
            try:
                prior = np.asarray(prior, dtype=np.float32).reshape(5, 2)
                iod = max(float(np.linalg.norm(kps[0] - kps[1])), 1e-6)
                spikes = np.linalg.norm(kps - prior, axis=1) > 0.5 * iod
                visibility[spikes] = np.minimum(visibility[spikes], 0.1)
            except (TypeError, ValueError):
                pass
        # Yaw and prediction doubt stay in landmark_visibility: a turned face is not a covered one.
        ratio = float(contamination[index])
        _set_face_value(face, 'landmark_visibility', np.clip(visibility, 0.0, 1.0).astype(np.float32))
        _set_face_value(face, 'occlusion_ratio', float(np.clip(ratio, 0.0, 1.0)))
    return faces


def _bbox_iou_simple(a, b):
    ax0, ay0, ax1, ay1 = (float(v) for v in a)
    bx0, by0, bx1, by1 = (float(v) for v in b)
    iw = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    ih = max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    union = max(1e-6, (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter)
    return inter / union


def _upside_down(kps_a, kps_b):
    """Do the eyes-to-mouth lines of two five-point fits point more than 120 degrees apart?"""
    a, b = (k[3:5].mean(axis=0) - k[:2].mean(axis=0) for k in (kps_a, kps_b))
    return float(a @ b) < -0.5 * float(np.linalg.norm(a) * np.linalg.norm(b))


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
        # Nor on a fit that is UPSIDE DOWN against the other: that pass also reads a
        # head seen from the side with its eyes at the chin. Two heads do not share
        # one centre head to foot (measured on a full turn, 2026-12-25).
        e_kps = getattr(item, 'kps', None)
        if c_kps is not None and e_kps is not None:
            try:
                ka = np.asarray(c_kps, dtype=np.float32)[:, :2]
                kb = np.asarray(e_kps, dtype=np.float32)[:, :2]
                if (len(ka) == 5 and len(kb) == 5
                        and not face_contact._fit_reflected(ka)
                        and not face_contact._fit_reflected(kb)
                        and not _upside_down(ka, kb)):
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


# -- Cardinal-turn rescue: detect on a turned frame, map back to the plate ---------------
# Turn name -> clockwise degrees the frame was turned by before detection.
_TURN_DEGREES = {"clockwise": 90, "anticlockwise": 270, "180": 180}
_POINT_FIELDS = ("kps", "landmark_2d_106", "landmark_2d_68", "landmark_3d_68")


def _unrotate_face_coords(face, orig_w, orig_h, angle):
    """Map a face found on a turned frame back to the plate, in place.

    ``orig_w``/``orig_h`` are the PLATE's size; ``angle`` is the turn applied before detection.
    Points use integer pixel-centre coordinates (``W-1``/``H-1``); the box is half-open pixel-edge
    (``W``/``H``) and all four corners are mapped, then clipped to the plate (V5 P2A rotation
    contract). Strict on purpose: a face left half in turned space would land in the wrong place,
    so an unknown turn, a missing box or a non-finite coordinate raises instead of passing through.
    """
    try:
        degrees = _TURN_DEGREES[angle]
    except KeyError:
        raise ValueError(f"unknown turn {angle!r}; expected one of {sorted(_TURN_DEGREES)}") from None
    bbox = _face_value(face, "bbox")
    if bbox is None:
        raise ValueError("face has no bbox to map back")
    mapped_box = inverse_rotate_box(np.asarray(bbox, dtype=np.float64).reshape(4),
                                    orig_w, orig_h, degrees, clip=True)
    _set_face_value(face, "bbox", np.asarray(mapped_box, dtype=np.float32))
    for name in _POINT_FIELDS:
        points = _face_value(face, name)
        if points is not None:
            _set_face_value(face, name, _inverse_rotate_point_array(points, orig_w, orig_h, degrees))


class _Geometry:
    """bbox + kps only: what ``_is_face_duplicate`` reads. A throw-away copy of a face's
    coordinates that can be un-rotated without touching the face itself."""
    __slots__ = ("bbox", "kps")

    def __init__(self, face):
        self.bbox = np.array(_face_value(face, "bbox"), dtype=np.float32)
        kps = _face_value(face, "kps")
        self.kps = None if kps is None else np.array(kps, dtype=np.float32)


def _rotated_pass(frame, angle, rotate, known, w, h):
    """One cardinal-turn detection pass of a rescue: the NEW faces, in plate coordinates.

    Detection runs without the aux models; duplicates of ``known`` (and of this pass's earlier
    survivors) are rejected on an un-rotated COPY of each candidate's geometry; only survivors
    get the aux models (recognition, 106/68-point landmarks), run on the TURNED frame from their
    TURNED-space keypoints, where the face is upright. Survivors are then un-rotated in place.
    A failing aux step drops the whole pass. Never nests leases.
    """
    rframe = rotate(frame)
    cands = _detect_faces_raw(rframe, aux=False, unclamped=True) or []
    hybrid = _hybrid_engine_active()
    seen = list(known)
    survivors = []
    for rf in cands:
        if hybrid:
            # The hybrid aux path skips a face without a 5-point fit before the duplicate test.
            kps = _face_value(rf, "kps")
            if kps is None or np.asarray(kps).shape != (5, 2):
                continue
        geo = _Geometry(rf)
        try:
            _unrotate_face_coords(geo, w, h, angle)
        except ValueError:
            _bp.count("rescue.rotated_pass.unmappable_skipped")   # off-plate / non-finite candidate
            continue
        if _is_face_duplicate(geo, seen):
            _bp.count("rescue.rotated_pass.duplicates_aux_skipped")
            continue
        seen.append(geo)
        survivors.append(rf)
    _bp.count("rescue.rotated_pass.detected", len(cands))
    _bp.count("rescue.rotated_pass.survivors", len(survivors))
    if survivors:
        with lease_face_analyser() as fa:
            for face in survivors:
                for taskname, model in fa.models.items():
                    if taskname != "detection":
                        model.get(rframe, face)
            _stamp_admitted_embedding_namespace(fa, survivors, aux=True)
        for face in survivors:
            _unrotate_face_coords(face, w, h, angle)
    return survivors


def _rescue_rotated(frame: Frame, expected_count=None, completed_turns=None, budget=None,
                    reason="no_detection"):
    """Retry detection on the three cardinal turns (clockwise, anticlockwise, 180).

    Faces accumulate across turns in plate coordinates (one tilted clockwise and another inverted
    are both kept); a turn that raises does not stop the others. ``completed_turns`` (a set)
    records turns that ran to the end so the partial-miss retry only repeats the ones that failed.
    """
    try:
        h, w = frame.shape[:2]
        accumulated = []
        for angle, rotated in (("clockwise", rotate_clockwise),
                               ("anticlockwise", rotate_anticlockwise),
                               ("180", rotate_image_180)):
            if budget is not None and not budget.request(reason):
                continue          # denied turns are recorded as needs_review by the budget
            try:
                accumulated.extend(_rotated_pass(frame, angle, rotated, accumulated, w, h))
                if completed_turns is not None:
                    completed_turns.add(angle)
                if expected_count and len(accumulated) >= expected_count:
                    break
            except Exception as _rot_err:
                _swallowed("roop/face_util.py:_rescue_rotated turn", _rot_err, "next turn tried")
                if _is_fatal_cuda_error(_rot_err):
                    raise
                if budget is not None:
                    budget.refund(reason)   # the turn did no work; the partial-miss retry may repeat it
        if accumulated:
            return accumulated
    except Exception as _degrade_error:
        _swallowed("roop/face_util.py:_rescue_rotated", _degrade_error, "no rotated faces")
        if _is_fatal_cuda_error(_degrade_error):
            raise
    return None


# -- 5-keypoint head pose ---------------------------------------------------------------
# Project convention: (yaw, pitch, roll) degrees; +yaw = head turned toward the viewer's right,
# +pitch = tilted down, +roll = counter-clockwise in the image. Restored from the angle-maths
# archive (angle_maths.md section 1.1): weak-perspective least squares against a fixed reference.
def kps_pose_ratios(kps):
    """(yaw_ratio, pitch_ratio) from the 5 arcface keypoints, or (None, None) when unusable.

    yaw_ratio = |eye_L - eye_R| / |eye_mid - mouth_mid|; pitch_ratio = where the nose tip sits
    along the eye_mid -> mouth_mid axis as a fraction of it. Both are roll-invariant."""
    try:
        if kps is None:
            return None, None
        pts = np.asarray(kps, dtype=np.float32)
        if pts.shape[0] != 5:
            return None, None
        eye_mid = (pts[0] + pts[1]) / 2.0
        mouth_mid = (pts[3] + pts[4]) / 2.0
        axis = mouth_mid - eye_mid
        vert = float(np.linalg.norm(axis))
        if vert < 1e-6:
            return None, None
        return (float(np.linalg.norm(pts[1] - pts[0])) / vert,
                float(np.dot(pts[2] - eye_mid, axis / vert) / vert))
    except Exception as _degrade_error:
        _swallowed("roop/face_util.py:kps_pose_ratios", _degrade_error, "ratios unavailable")
        return None, None


# Reference head (68-point 3D mean shape, ~unit scale, OpenCV axes): only the rows the 5-point
# fit reads. Values are verbatim from the archived table.
_REF3D_ROWS = {
    30: (0.000, -0.098, 0.547),                                              # nose tip
    36: (-0.547, 0.390, 0.063), 37: (-0.406, 0.478, 0.185), 38: (-0.252, 0.473, 0.239),
    39: (-0.134, 0.367, 0.230), 40: (-0.257, 0.282, 0.183), 41: (-0.411, 0.282, 0.120),
    42: (0.134, 0.367, 0.230), 43: (0.252, 0.473, 0.239), 44: (0.406, 0.478, 0.185),
    45: (0.547, 0.390, 0.063), 46: (0.411, 0.282, 0.120), 47: (0.257, 0.282, 0.183),
    48: (-0.368, -0.547, 0.299), 54: (0.368, -0.547, 0.299),                 # mouth corners
}


def _reference_5pt():
    """The 5 reference points (eyes, nose tip, mouth corners), centred, OpenCV axes (+y up)."""
    rows = lambda lo, hi: np.mean([_REF3D_ROWS[i] for i in range(lo, hi)], axis=0)  # noqa: E731
    ref = np.vstack([rows(36, 42), rows(42, 48), _REF3D_ROWS[30], _REF3D_ROWS[48], _REF3D_ROWS[54]])
    return ref - ref.mean(axis=0)


def _project_reference(yaw_deg, pitch_deg=0.0, jaw=0.0):
    """Orthographic projection of the reference head at yaw/pitch (+optional jaw drop) into image axes."""
    y, p = np.radians(yaw_deg), np.radians(pitch_deg)
    ry = np.array([[np.cos(y), 0.0, np.sin(y)],
                   [0.0, 1.0, 0.0],
                   [-np.sin(y), 0.0, np.cos(y)]])
    rx = np.array([[1.0, 0.0, 0.0],
                   [0.0, np.cos(p), -np.sin(p)],
                   [0.0, np.sin(p), np.cos(p)]])
    ref = _reference_5pt()
    if jaw:
        ref = np.asarray(ref, dtype=np.float64).copy()
        drop = float(jaw) * ((ref[3] + ref[4]) / 2.0 - (ref[0] + ref[1]) / 2.0)
        ref[3] = ref[3] + drop
        ref[4] = ref[4] + drop
    pts = ref @ (rx @ ry).T
    return np.column_stack([pts[:, 0], -pts[:, 1]])


def _reference_5pt_image():
    """The 5 reference points (eyes, nose tip, mouth corners), centred, in image axes (+y down)."""
    return _reference_5pt() * np.array([1.0, -1.0, 1.0])


_REF5_IMAGE = _reference_5pt_image()

# The reference head is CONSTANT, so the least-squares solve against it reduces
# to one precomputed pseudo-inverse and a 3x5 @ 5x2 matmul: 0.79 us against
# 6.49 us for np.linalg.lstsq, which redoes a full SVD on every call.
_REF5_PINV = np.linalg.pinv(_REF5_IMAGE)


# ── The jaw axis, and the normal equations as polynomials in it ──────────────
# The mouth corners are two of the five keypoints and the jaw is a moving part,
# so the observed points are a SIX degree-of-freedom family, not five: yaw,
# pitch, roll, scale and translation, plus how far the mouth has opened. This is
# that sixth direction — both mouth corners sliding down the head's own
# eye->mouth axis — expressed in the same centred image-axis frame as
# _REF5_IMAGE, so a head with the jaw at `j` is _REF5_IMAGE + j * _JAW5.
def _jaw_axis_5pt():
    ref = np.asarray(_REF5_IMAGE, dtype=np.float64)
    drop = (ref[3] + ref[4]) / 2.0 - (ref[0] + ref[1]) / 2.0
    axis = np.zeros((5, 3), dtype=np.float64)
    axis[3] = drop
    axis[4] = drop
    return axis


_JAW5 = _jaw_axis_5pt()
# Centred, because a pose solve removes translation before it does anything else.
_JAW5C = _JAW5 - _JAW5.mean(axis=0)

# X(j) = _REF5_IMAGE + j*_JAW5C, so the normal-equation matrix X(j)^T X(j) is a
# QUADRATIC in j and the right-hand side X(j)^T x is LINEAR in it. Precomputing
# the coefficients turns each Newton step below into 3x3 arithmetic on constants
# instead of re-forming and re-factorising a least-squares problem.
_JQ0 = _REF5_IMAGE.T @ _REF5_IMAGE
_JQ1 = _REF5_IMAGE.T @ _JAW5C + _JAW5C.T @ _REF5_IMAGE
_JQ2 = _JAW5C.T @ _JAW5C

# Unpacked into plain floats for the hot loop, for the same reason the tail of
# solve_pose_5pt is: on 3x3 data every numpy call costs more in dispatch than in
# arithmetic.
_JQ0F = tuple(float(v) for v in (_JQ0[0, 0], _JQ0[0, 1], _JQ0[0, 2],
                                 _JQ0[1, 1], _JQ0[1, 2], _JQ0[2, 2]))
_JQ1F = tuple(float(v) for v in (_JQ1[0, 0], _JQ1[0, 1], _JQ1[0, 2],
                                 _JQ1[1, 1], _JQ1[1, 2], _JQ1[2, 2]))
_JQ2F = tuple(float(v) for v in (_JQ2[0, 0], _JQ2[0, 1], _JQ2[0, 2],
                                 _JQ2[1, 1], _JQ2[1, 2], _JQ2[2, 2]))

# How far the mouth is allowed to travel, as a fraction of the eye->mouth
# distance. Negative because the parameter also absorbs a real difference in
# eye-to-mouth PROPORTION between the reference head and the person in frame —
# which is welcome, it is exactly the "one head's proportions forced onto
# everybody" cost the pose template otherwise pays — but only within the range
# real anatomy spans. Outside it the solve has gone somewhere the model does not
# describe, and clamping keeps a bad frame merely uncorrected instead of wrong.
JAW_SOLVE_MIN = -0.35
JAW_SOLVE_MAX = 0.90


def _decompose_projection(A):
    """(yaw, pitch, roll, scale) from a 3x2 weak-perspective matrix, or None.

    Orthonormalise the two row directions (Gram-Schmidt), complete the frame with their cross
    product, then read the angles out. Plain floats: on 3-vectors numpy dispatch costs more than
    the arithmetic."""
    a0x, a0y, a0z = float(A[0][0]), float(A[1][0]), float(A[2][0])
    a1x, a1y, a1z = float(A[0][1]), float(A[1][1]), float(A[2][1])
    n1 = math.sqrt(a0x * a0x + a0y * a0y + a0z * a0z)
    if not (n1 > 1e-9):
        return None
    r1x, r1y, r1z = a0x / n1, a0y / n1, a0z / n1
    dot = a1x * r1x + a1y * r1y + a1z * r1z
    r2x, r2y, r2z = a1x - dot * r1x, a1y - dot * r1y, a1z - dot * r1z
    n2 = math.sqrt(r2x * r2x + r2y * r2y + r2z * r2z)
    if not (n2 > 1e-9):
        return None
    r2x, r2y, r2z = r2x / n2, r2y / n2, r2z / n2
    r3x = r1y * r2z - r1z * r2y
    r3y = r1z * r2x - r1x * r2z
    r3z = r1x * r2y - r1y * r2x
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, -r3y))))
    yaw = -math.degrees(math.atan2(r3x, r3z))
    # +roll tilts the head counter-clockwise on screen (right eye ABOVE the left): the convention
    # pinned by tests/facegeom.py and test_alignment. face_analyser.face_roll_degrees is the
    # opposite sign (+ = right eye lower); consumers must not mix the two.
    roll = math.degrees(math.atan2(r1y, r2y))
    if not (math.isfinite(yaw) and math.isfinite(pitch) and math.isfinite(roll)):
        return None
    return yaw, pitch, roll, 0.5 * (n1 + n2)


def solve_pose_5pt(kps):
    """(yaw, pitch, roll) in degrees from the 5 arcface keypoints, or None.

    Solves yaw and pitch jointly by weak perspective (scaled orthographic): observed points are
    x = s*R(2x3)*X for the reference head X, so least squares gives the 2x3 matrix directly and
    orthonormalising its rows recovers R. Well posed because the nose tip stands proud of the
    eye/mouth plane; the ratio proxies in ``kps_pose_ratios`` cannot separate the two angles."""
    try:
        if kps is None:
            return None
        x = np.asarray(kps, dtype=np.float64)
        if x.shape != (5, 2) or not np.isfinite(x).all():
            return None
        x = x - x.mean(axis=0)
        if float((x ** 2).sum()) < 1e-9:
            return None                       # all five points coincide
        out = _decompose_projection(_REF5_PINV @ x)
        return None if out is None else out[:3]
    except Exception as _degrade_error:
        _swallowed("roop/face_util.py:solve_pose_5pt", _degrade_error, "pose unavailable")
        return None


# ── In-plane roll: orientation axis, turn choice, 68-point latch, upright re-measure ──
# Restored from angle_maths.md ("Unrotation, rotated passes, 68pt orientation latch,
# upright remeasure"). The axis is eye-mid -> mouth-mid; its tilt is 0 upright, +-180 inverted.
FACE_ROLL_LOWER = 54.5          # vs the 9.1 deg worst-case keypoint axis error
FACE_ROLL_UPPER = 135.0         # above this a quarter turn stops helping and a half turn starts
PRESCAN_TURNS = ("clockwise", "anticlockwise", "180")
# How far the 68-point axis may disagree with the keypoint one on a probe before the keypoints
# are treated as compromised (their worst honest error is 9.1 deg, their failure 172 deg).
LM68_DISAGREE_DEG = 45.0


def _env_number(name, default, cast=float):
    try:
        return cast(os.environ.get(name, default))
    except (TypeError, ValueError):
        return cast(default)


LM68_ARM_DEG = _env_number('ROOP_LM68_ARM_DEG', 20.0)    # keypoint tilt that arms the 68-point model
LM68_PROBE = _env_number('ROOP_LM68_PROBE', 12, int)     # measure every Nth detection; 0 = ramp only
LM68_HOLD = _env_number('ROOP_LM68_HOLD', 90, int)       # detections the model stays armed for
UPRIGHT_REMEASURE = os.environ.get('ROOP_UPRIGHT_REMEASURE', '1') != '0'

_LM68_LOCK = threading.Lock()
_LM68_N = 0                     # detections seen this run
_LM68_UNTIL = 0                 # armed while _LM68_N is below this


def reset_lm68_state():
    """Forget the latch; called when a run starts so one clip's arming never leaks into the next."""
    global _LM68_N, _LM68_UNTIL
    with _LM68_LOCK:
        _LM68_N = 0
        _LM68_UNTIL = 0


_JAW_NEWTON_STEPS = 5

# The rotation-consistency error is NOT unimodal in the jaw. Besides the true
# minimum there is a second, shallower one 0.4 to 0.8 higher, which reads as a
# head tilted ~35 deg further back with the mouth open wider. Two facts about it
# set the search below, and both were measured rather than assumed:
#
#   * Its floor (error ~1e-4) is well BELOW the true basin's shoulders (~5e-3 a
#     tenth of a jaw away from the true minimum, whose floor is ~1e-31). So
#     ranking sampled points does not work — a grid that misses the true
#     minimum by a little ranks the decoy first. Only floors may be compared
#     with floors, which means refining before choosing.
#   * Gauss-Newton settles into whichever basin it starts in, and no small fixed
#     set of starting points covers both for every pose. Starting only at 0
#     misreads every yaw-0 head tilted UP (over a 9360-pose grid, 104 misreads,
#     all at pitch +40, worst 8.6 deg); adding a second and a third fixed start
#     moved the failures around rather than removing them.
#
# So: sample the range on a grid comfortably finer than the basin spacing, take
# the best sample AND the best sample from the other basin, refine both, and
# choose on the error each one actually reaches.
_JAW_SCAN_STEP = 0.1
_JAW_BASIN_SEP = 0.25

# And when refinement finds that both basins fit EXACTLY, which happens.
#
# At yaw 0 the ambiguity is not numerical, it is real. A frontal head projects
# its eyes to one height, its mouth to another and its nose in between, and the
# nose's sideways offset — the thing that separates a tilt from a jaw once the
# head has turned — is zero. Two unknowns, two informative heights, a quadratic
# system, two roots. Measured on an exact projection of a head at pitch +10 with
# the mouth 5% closed: jaw -0.05 gives error 1.1e-31, and jaw +0.83 with pitch
# +66.7 gives 2.1e-31. Both are the truth as far as five points can tell.
#
# So the choice is a prior, and there is an obvious one. The decoy is ALWAYS the
# root with the WIDER mouth — it sits 0.4 to 0.8 above the true jaw at every
# pose sampled — and the two readings are not equally costly to get wrong:
# taking the more closed mouth on a head that really is tilted back merely
# leaves the alignment uncorrected, while taking the wider one on an ordinary
# face swings the template through 57 degrees of pitch that is not there. So
# prefer the most closed reading, and let a rival overturn it only by fitting
# distinctly better. (Ordered on the signed jaw, not its magnitude: when the
# true jaw is negative — a face whose mouth simply sits higher than the
# reference head's — the decoy is the one NEARER zero, and ranking by magnitude
# picks it.)
_JAW_TIE_RATIO = 0.5
# The floor exists so that two roots which BOTH fit exactly are not ranked on
# the ratio of two numbers that are pure rounding noise — at that point the
# comparison is meaningless and the prior should simply win.
#
# It has to sit near the true floor of an exact fit (~1e-30), NOT at some
# generously small number. 1e-8 was tried and is a bug: a candidate that has
# converged to within 0.06 of the right jaw scores ~1e-9, which is twenty-one
# orders of magnitude WORSE than the exact root sitting next to it and is in no
# sense a tie — but the floor called it perfect, stopped the comparison, and
# kept it. That cost 14 misreads of up to 5.9 deg on the pose grid, every one of
# them a case where the right answer had already been computed and was thrown
# away. On real footage the error never approaches either number (it runs 1e-2
# to 1e-1, dominated by how far a real face is from the reference head), so the
# floor is inert there and the ratio does all the work.
_JAW_TIE_FLOOR = 1e-20


def _jaw_fit_at(j, b, q, want_step=True):
    """Fit the reference head with its jaw at `j`, and say how far the result is
    from being a rigid pose.

    Returns `(A, err, step)`: the 3x2 weak-perspective matrix, the squared
    rotation-consistency error (scale-free, so it is comparable across
    candidates), and the Gauss-Newton step that would reduce it — or None if the
    normal equations are singular. `want_step=False` skips the derivative, which
    is about 40% of the work and is not needed while merely scoring candidates.

    `b` is the right-hand side split into its constant and jaw-linear parts, `q`
    the three quadratic coefficients of X(j)^T X(j). Both are precomputed by the
    caller because they do not depend on j.
    """
    (b0_00, b0_01, b0_10, b0_11, b0_20, b0_21,
     b1_00, b1_01, b1_10, b1_11, b1_20, b1_21) = b
    q0, q1, q2 = q

    jj = j * j
    g11 = q0[0] + j * q1[0] + jj * q2[0]
    g12 = q0[1] + j * q1[1] + jj * q2[1]
    g13 = q0[2] + j * q1[2] + jj * q2[2]
    g22 = q0[3] + j * q1[3] + jj * q2[3]
    g23 = q0[4] + j * q1[4] + jj * q2[4]
    g33 = q0[5] + j * q1[5] + jj * q2[5]

    # Adjugate of the symmetric 3x3, then Cramer.
    c11 = g22 * g33 - g23 * g23
    c12 = g13 * g23 - g12 * g33
    c13 = g12 * g23 - g13 * g22
    det = g11 * c11 + g12 * c12 + g13 * c13
    if not (abs(det) > 1e-12):
        return None
    c22 = g11 * g33 - g13 * g13
    c23 = g13 * g12 - g11 * g23
    c33 = g11 * g22 - g12 * g12
    inv = 1.0 / det

    # A = G^-1 B, columns a0 (image x) and a1 (image y).
    a00 = (c11 * b0_00 + c12 * b0_10 + c13 * b0_20 + j * (c11 * b1_00 + c12 * b1_10 + c13 * b1_20)) * inv
    a10 = (c12 * b0_00 + c22 * b0_10 + c23 * b0_20 + j * (c12 * b1_00 + c22 * b1_10 + c23 * b1_20)) * inv
    a20 = (c13 * b0_00 + c23 * b0_10 + c33 * b0_20 + j * (c13 * b1_00 + c23 * b1_10 + c33 * b1_20)) * inv
    a01 = (c11 * b0_01 + c12 * b0_11 + c13 * b0_21 + j * (c11 * b1_01 + c12 * b1_11 + c13 * b1_21)) * inv
    a11 = (c12 * b0_01 + c22 * b0_11 + c23 * b0_21 + j * (c12 * b1_01 + c22 * b1_11 + c23 * b1_21)) * inv
    a21 = (c13 * b0_01 + c23 * b0_11 + c33 * b0_21 + j * (c13 * b1_01 + c23 * b1_11 + c33 * b1_21)) * inv

    # The fit is a scaled rotation exactly when its two rows have equal norm AND
    # are orthogonal, so the residual is the PAIR
    #
    #     u = |a0|^2 - |a1|^2        v = 2 (a0 . a1)
    #
    # and the jaw is the j that drives both to zero. Both terms are needed: an
    # in-plane roll of theta turns (u, v) through 2*theta, so u alone is
    # identically zero at 45 degrees of roll, and a root find on it wanders off
    # to the clamp. u^2 + v^2 is roll-invariant, which a head lying on its side
    # in shot makes a requirement rather than a nicety.
    n0 = a00 * a00 + a10 * a10 + a20 * a20
    n1 = a01 * a01 + a11 * a11 + a21 * a21
    u = n0 - n1
    v = 2.0 * (a00 * a01 + a10 * a11 + a20 * a21)
    s2 = 0.5 * (n0 + n1)
    if not (s2 > 1e-12):
        return None
    # Divided by the scale so the error means the same thing on a face 40 px
    # across and one 400 px across — otherwise the scan below would compare
    # candidates by how big the face is.
    err = (u * u + v * v) / (s2 * s2)
    if not want_step:
        return ((a00, a01), (a10, a11), (a20, a21)), err, 0.0

    # dA/dj = G^-1 (B' - G' A) reuses the same inverse, so the exact derivative
    # costs one more application rather than a second solve.
    p11 = q1[0] + 2.0 * j * q2[0]
    p12 = q1[1] + 2.0 * j * q2[1]
    p13 = q1[2] + 2.0 * j * q2[2]
    p22 = q1[3] + 2.0 * j * q2[3]
    p23 = q1[4] + 2.0 * j * q2[4]
    p33 = q1[5] + 2.0 * j * q2[5]

    r00 = b1_00 - (p11 * a00 + p12 * a10 + p13 * a20)
    r10 = b1_10 - (p12 * a00 + p22 * a10 + p23 * a20)
    r20 = b1_20 - (p13 * a00 + p23 * a10 + p33 * a20)
    r01 = b1_01 - (p11 * a01 + p12 * a11 + p13 * a21)
    r11 = b1_11 - (p12 * a01 + p22 * a11 + p23 * a21)
    r21 = b1_21 - (p13 * a01 + p23 * a11 + p33 * a21)

    d00 = (c11 * r00 + c12 * r10 + c13 * r20) * inv
    d10 = (c12 * r00 + c22 * r10 + c23 * r20) * inv
    d20 = (c13 * r00 + c23 * r10 + c33 * r20) * inv
    d01 = (c11 * r01 + c12 * r11 + c13 * r21) * inv
    d11 = (c12 * r01 + c22 * r11 + c23 * r21) * inv
    d21 = (c13 * r01 + c23 * r11 + c33 * r21) * inv

    du = 2.0 * ((a00 * d00 + a10 * d10 + a20 * d20)
                - (a01 * d01 + a11 * d11 + a21 * d21))
    dv = 2.0 * ((d00 * a01 + d10 * a11 + d20 * a21)
                + (a00 * d01 + a10 * d11 + a20 * d21))
    # Gauss-Newton on (u, v) jointly — a plain Newton on either one alone
    # inherits that term's blind roll angle.
    den = du * du + dv * dv
    step = 0.0 if not (den > 1e-12) else -(u * du + v * dv) / den
    if not math.isfinite(step):
        step = 0.0
    return ((a00, a01), (a10, a11), (a20, a21)), err, step


def solve_pose_jaw_5pt(kps):
    """(yaw, pitch, roll, jaw) in degrees + jaw fraction, or None.

    Same weak-perspective model as solve_pose_5pt, with the mouth allowed to
    open. That matters because it is not a small correction:

        frontal head, jaw dropping, NOTHING else moving
        jaw drop        0%     15%     30%     45%     60%
        solve_pose_5pt  0.0   -11.0   -18.7   -24.1   -28.0 deg of "pitch"

    A talking head reports up to 28 degrees of pitch that is not there, and
    The projection then places the reference head in a position the person
    is not in — which is worse than not correcting at all. Two consequences, both
    measured on REAL detected keypoints (seven faces from this project's test
    clip, mouth opened synthetically so nothing else changes):

      * The crop breathes. Opening the mouth 45% of the eye-to-mouth distance
        moves the reported pitch by up to 17 deg and swings the crop scale
        1.36x on average, 1.46x worst. With the jaw solved out, the reported
        pitch is constant to 0.1 deg and the swing is 1.03x / 1.06x.
      * The correction fires on faces that have not moved. A frontal head with
        the mouth 45% open reported 24 deg of pitch, which is most of the way
        through the 15->40 deg engagement band, so the template was being
        swapped in on the strength of an expression. It now scores 0 and the
        alignment is bit-identical to leaving the mode off.

    Note what this does NOT claim: on turned heads the correction was mostly
    engaging for real reasons. Across 18 high-angle frames sampled from that
    clip the engagement verdict does not change on any of them, and the pitch
    moves by only a few degrees — those heads really are tilted. The win is
    steadiness across an expression, not a different set of frames.

    WHY A LINEAR SOLVE CANNOT DO THIS, and this one can. After centring, the
    jaw displacement lies EXACTLY in the span of the reference head's own
    coordinates (least-squares residual 4e-16 — see tests/test_open_mouth_pose),
    so adding a jaw column to the linear system changes nothing: both eyes sit
    at one y and both mouth corners at another, and dropping the jaw is a
    reweighting of that axis, which is what pitch is. What breaks the tie is the
    ROTATION CONSTRAINT — a jaw drop leaves a residual no rigid rotation can
    produce. The unconstrained fit answers a jaw drop by stretching the y axis,
    so its two projection rows come out unequal and non-orthogonal; driving that
    inconsistency to zero is a one-dimensional problem in the jaw. Not a convex
    one, though — see _JAW_SCAN_STEP and _JAW_TIE_RATIO for the two basins and
    the genuine yaw-0 ambiguity, which is most of what the code below is doing.

    ACCURACY, and where it is worst. Exact to 0.0000 deg over |yaw| 5-90 x
    pitch +/-40 x roll +/-90 x jaw -0.21..0.74. At |yaw| BELOW about 5 it can be
    wrong by up to 36 deg, because that is where the two readings described under
    _JAW_TIE_RATIO stop being distinguishable — 28 of 9576 grid poses, every one
    of them at yaw 0, half over-reading the pitch and half under-reading it.
    That sounds bad until it is compared with the alternative, which is what
    matters here. Under 0.5 px of keypoint noise on a 180 px face:

        pitch error, mean / p95 / sd across draws
        yaw pitch   solve_pose_5pt          this
          0     0   16.5 / 28.2 / 10.0      0.5 /  1.1 / 0.6
          0    20   22.3 / 39.1 / 13.9      3.3 / 34.6 / 9.0   <- the bad case
          0    40   25.1 / 46.3 / 16.4      6.2 / 12.9 / 5.8
         15    40   24.5 / 45.3 / 16.0      1.5 /  3.9 / 1.8
         60    40   16.5 / 31.1 / 10.9      0.4 /  0.9 / 0.5

    It is better on the mean and on the spread in every condition, including the
    bad one. The spread is the part that shows on video: what reaches the render
    is the engagement weight, and on a STILL head at yaw 15 / pitch 40 (true
    weight 1.0) the jaw-blind pose delivers 0.341 +/- 0.404 — the correction
    fading in and out on a face that is not moving — against 1.000 +/- 0.001
    here. At yaw 0 / pitch 0 (true weight 0.0) it is 0.178 +/- 0.210 against
    0.000 +/- 0.000. Most of what looked like pose-mode flicker was this.

    Costs ~9x solve_pose_5pt (112 us against 13), so it is used only where it
    changes an outcome: the 'pose' and 'stabilize' alignment templates, both
    opt-in. solve_pose_5pt stays the answer everywhere else — the mask router,
    the mouth and eye restore fades, the tracking gates — unchanged and
    bit-exact. Those read pose to decide how far a head has TURNED, where a few
    degrees of jaw-borrowed pitch changes no verdict; the templates are the one
    consumer that projects a head at the angle it is handed.
    """
    try:
        if kps is None:
            return None
        x = np.asarray(kps, dtype=np.float64)
        if x.shape != (5, 2) or not np.isfinite(x).all():
            return None
        x = x - x.mean(axis=0)
        if float((x ** 2).sum()) < 1e-9:
            return None

        # Right-hand side, also linear in j: X(j)^T x = B0 + j*B1.
        B0 = _REF5_IMAGE.T @ x
        B1 = _JAW5C.T @ x
        b0_00, b0_01 = float(B0[0][0]), float(B0[0][1])
        b0_10, b0_11 = float(B0[1][0]), float(B0[1][1])
        b0_20, b0_21 = float(B0[2][0]), float(B0[2][1])
        b1_00, b1_01 = float(B1[0][0]), float(B1[0][1])
        b1_10, b1_11 = float(B1[1][0]), float(B1[1][1])
        b1_20, b1_21 = float(B1[2][0]), float(B1[2][1])

        b = (b0_00, b0_01, b0_10, b0_11, b0_20, b0_21,
             b1_00, b1_01, b1_10, b1_11, b1_20, b1_21)
        q = (_JQ0F, _JQ1F, _JQ2F)

        # 1. Score the whole range cheaply, and pick one candidate per basin.
        scored = []
        jc = JAW_SOLVE_MIN
        while jc <= JAW_SOLVE_MAX + 1e-9:
            got = _jaw_fit_at(jc, b, q, False)
            if got is not None:
                scored.append((got[1], jc))
            jc += _JAW_SCAN_STEP
        if not scored:
            return None
        scored.sort()
        starts = [scored[0][1]]
        for _err, cand in scored[1:]:
            if abs(cand - starts[0]) >= _JAW_BASIN_SEP:
                starts.append(cand)
                break

        # 2. Refine each, and let them compete on the error they reach.
        refined = []
        for start in starts:
            j = start
            for _step in range(_JAW_NEWTON_STEPS):
                got = _jaw_fit_at(j, b, q)
                if got is None:
                    break
                # A trust region, because Gauss-Newton on a near-flat error can
                # throw the jaw across the whole range in one step and not come
                # back.
                step = max(-0.4, min(0.4, got[2]))
                j_new = max(JAW_SOLVE_MIN, min(JAW_SOLVE_MAX, j + step))
                settled = abs(j_new - j) < 1e-5
                j = j_new
                if settled:
                    break
            # Re-fit at the jaw this start settled on — both to score it and so
            # the pose returned and the jaw returned describe the same head
            # rather than being one Gauss-Newton step apart.
            got = _jaw_fit_at(j, b, q)
            if got is not None:
                refined.append((got[1], j, got[0]))

        if not refined:
            return None
        # 3. The most closed mouth wins unless another fits distinctly better —
        #    see _JAW_TIE_RATIO for why that is the safe way round.
        refined.sort(key=lambda c: c[1])
        best_err, best_j, best_A = refined[0]
        for err, j, A in refined[1:]:
            if best_err <= _JAW_TIE_FLOOR:
                break
            if err < best_err * _JAW_TIE_RATIO:
                best_err, best_j, best_A = err, j, A

        out = _decompose_projection(best_A)
        if out is None:
            return None
        return out[0], out[1], out[2], best_j
    except Exception as _degrade_error:
        _swallowed("roop/face_util.py:2364", _degrade_error, "fallback continued")
        return None

def offaxis_deg(yaw_deg, pitch_deg):
    """Angle between the face's forward axis and the view axis, combining yaw and pitch.

    yaw 75 / pitch 40 is 79 deg off-axis, not 75, so a turned-AND-tilted head ranks as the
    extreme pose it is."""
    c = np.cos(np.radians(yaw_deg)) * np.cos(np.radians(pitch_deg))
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def _axis_from_68(face):
    """Eye-mid -> mouth-mid from the 68-point landmarks, or None.

    Load-bearing on an inverted face: between roll 140 and 210 the detector reports ~0.98
    confidence and hallucinates an UPRIGHT face, so the 5-point axis reads +7.6 deg on a head
    that is at 180. Over a full turn the worst axis error is 172 deg for the 5 keypoints and
    5.4 deg for this one."""
    lm = getattr(face, 'landmark_3d_68', None)
    if lm is None:
        return None
    try:
        pts = np.asarray(lm, dtype=np.float64)[:, :2]
    except Exception as _degrade_error:
        _swallowed("roop/face_util.py:_axis_from_68", _degrade_error, "axis unavailable")
        return None
    if pts.shape[0] < 68 or not np.isfinite(pts).all():
        return None
    eye_mid = (pts[36:42].mean(axis=0) + pts[42:48].mean(axis=0)) / 2.0
    axis = (pts[48] + pts[54]) / 2.0 - eye_mid
    if float(np.hypot(axis[0], axis[1])) < 1e-3:
        return None
    return float(axis[0]), float(axis[1])


def _axis_from_kps(face):
    """Eye-mid -> mouth-mid from the 5 detector keypoints, or None. Accurate to 9.1 deg worst case
    under any POSE, but see _axis_from_68 for the roll band where it is wrong by up to 172 deg."""
    kps = getattr(face, 'kps', None)
    if kps is None or len(kps) < 5:
        return None
    kps = np.asarray(kps, dtype=np.float32)
    axis = (kps[3] + kps[4]) / 2.0 - (kps[0] + kps[1]) / 2.0
    if not np.isfinite(axis).all() or float(np.hypot(axis[0], axis[1])) < 1e-3:
        return None
    return float(axis[0]), float(axis[1])


def _tilt_from_axis(axis):
    """(dx, dy) -> degrees, 0 upright, +-180 inverted. None passes through."""
    if axis is None:
        return None
    return float(np.degrees(np.arctan2(axis[0], axis[1])))


def face_down_axis(face):
    """The face's chin direction as (dx, dy) in image space, or None.

    The 68-point midline when the landmark model supplied one, otherwise the 5 keypoints. When
    the two disagree by more than a quarter turn, the one that reads the face as rolled wins."""
    axis_68 = _axis_from_68(face)
    axis_kps = _axis_from_kps(face)
    if axis_kps is not None and axis_68 is not None:
        tilt_kps = _tilt_from_axis(axis_kps)
        tilt_68 = _tilt_from_axis(axis_68)
        # kps says inverted while 68 says upright: 68 hallucinated upright landmarks on an
        # inverted crop, trust kps. The mirrored case trusts 68.
        if abs(tilt_kps) > 90.0 and abs(tilt_68) < 50.0:
            return axis_kps
        if abs(tilt_68) > 90.0 and abs(tilt_kps) < 50.0:
            return axis_68
        if abs((tilt_kps - tilt_68 + 180.0) % 360.0 - 180.0) > 90.0:
            return axis_kps if abs(tilt_kps) > 90.0 else axis_68
    if axis_68 is not None:
        return axis_68
    return axis_kps


def face_roll_tilt(face):
    """In-plane tilt of *face* in degrees, or None. 0 = upright, +-180 = upside down."""
    return _tilt_from_axis(face_down_axis(face))


def _action_for_down_axis(dx, dy):
    """Which way to turn the FRAME so a face whose chin points (dx, dy) stands up.

    np.rot90 sends a direction (dx, dy) to (dy, -dx): a chin pointing image-left is stood up by
    rotate_anticlockwise, image-right by rotate_clockwise, and a chin pointing back UP the frame
    (an inverted face) only by a half turn."""
    tilt = float(np.degrees(np.arctan2(dx, dy)))
    if abs(tilt) < FACE_ROLL_LOWER:
        return None
    if abs(tilt) > FACE_ROLL_UPPER:
        return "rotate_180"
    return "rotate_anticlockwise" if tilt < 0 else "rotate_clockwise"


def face_rotation_action(face, frame_shape=None):
    """'rotate_clockwise' / 'rotate_anticlockwise' / 'rotate_180' / None.

    Single source of truth for render and the Frame Editor crop preview, so the two cannot
    disagree about orientation."""
    axis = face_down_axis(face)
    if axis is not None:
        return _action_for_down_axis(*axis)     # a trustworthy axis that says "upright" is final
    lm106 = getattr(face, 'landmark_2d_106', None)
    if lm106 is not None and len(lm106) > 72:   # forehead[72] -> chin[0], same midline
        return _action_for_down_axis(float(lm106[0][0]) - float(lm106[72][0]),
                                     float(lm106[0][1]) - float(lm106[72][1]))
    if frame_shape is not None:                 # last resort: a wide box means a face on its side
        bbox_w = float(face.bbox[2]) - float(face.bbox[0])
        bbox_h = float(face.bbox[3]) - float(face.bbox[1])
        if bbox_w > 1.1 * bbox_h:
            bbox_cx = float(face.bbox[0]) + bbox_w / 2.0
            return "rotate_anticlockwise" if bbox_cx >= frame_shape[1] / 2.0 else "rotate_clockwise"
    return None


def rotation_improves_upright(before_face, after_face):
    """True when re-detecting on the rotated frame actually stood the face up.

    The orientation call is a heuristic on noisy landmarks; this is the check that makes acting
    on it safe. A bad call then costs an unrotated swap instead of a corrupted one."""
    if before_face is None or after_face is None:
        return False
    try:
        kps_b = getattr(before_face, 'kps', None)
        kps_a = getattr(after_face, 'kps', None)
        if kps_b is not None and kps_a is not None and len(kps_b) >= 5 and len(kps_a) >= 5:
            pose_b, pose_a = solve_pose_5pt(kps_b), solve_pose_5pt(kps_a)
            if (pose_b is not None and pose_a is not None
                    and abs(pose_b[2]) > 110.0 and abs(pose_a[2]) < 80.0):
                return True
        before = face_roll_tilt(before_face)
        after = face_roll_tilt(after_face)
    except Exception as _degrade_error:
        _swallowed("roop/face_util.py:rotation_improves_upright", _degrade_error,
                   "rejecting rotation")
        return False
    if before is None or after is None:
        return False    # accept a turn only when the re-detection proves it helped
    # A safety gate, not an identity vote: embedding magnitude is not comparable between
    # detections of one face. Keep a rotated detection only when measurably more upright.
    return abs(after) < abs(before) - 5.0


def _lm68_arm():
    global _LM68_UNTIL
    with _LM68_LOCK:
        _LM68_UNTIL = max(_LM68_UNTIL, _LM68_N + LM68_HOLD)


def _lm68_should_measure(faces):
    """Does this detection need the 68-point axis? (hold / probe / ramp)

    The cheap keypoint axis may decide WHEN to ask, never what the answer is."""
    global _LM68_N
    if not getattr(roop.globals, 'lm68_lazy', False):
        return False            # already in the pipeline, or not wanted at all
    with _LM68_LOCK:
        _LM68_N += 1
        n = _LM68_N
        if n < _LM68_UNTIL:
            return True
    if LM68_PROBE and n % LM68_PROBE == 0:
        return True
    for f in faces:
        tilt = _tilt_from_axis(_axis_from_kps(f))
        if tilt is not None and abs(tilt) >= LM68_ARM_DEG:
            _lm68_arm()
            return True
    return False


def ensure_landmark_3d_68(frame, faces):
    """Run the lazily-held 68-point model on the faces that lack landmarks. Returns `faces`.

    A no-op unless the model was taken out of the per-face loop (roop.globals.lm68_lazy): when it
    is in the pipeline the faces already carry the landmarks, and when nobody asked there is no
    model. A face without 5 keypoints, or one the model fails on, is left as it was."""
    if not faces or not getattr(roop.globals, 'lm68_lazy', False):
        return faces
    todo = [f for f in faces
            if getattr(f, 'landmark_3d_68', None) is None and getattr(f, 'kps', None) is not None]
    if not todo:
        return faces
    with lease_face_analyser() as fa:
        model = getattr(fa, 'lm68_model', None)
        if model is None:
            return faces
        for face in todo:
            try:
                model.get(frame, face)
            except Exception as _degrade_error:
                _swallowed("roop/face_util.py:ensure_landmark_3d_68", _degrade_error, "landmarks skipped")
                if _is_fatal_cuda_error(_degrade_error):
                    raise
    _bp.count('aux.lm68.measured', len(todo))
    return faces


# A head upside down AND seen from the side reads as an upright face on both axes. What gives it away is the
# detector's doubt: 0.57-0.91 there, 0.97 or more on the same profile the right way up.
UNSURE_FACE_SCORE = 0.93


def _half_turn_unsure(frame, faces, unsure):
    """Look at the faces the detector doubts once more with the frame upside down, and keep that reading only
    when both the detector and the recogniser are clearly surer of it. Changes `faces` in place."""
    h, w = frame.shape[:2]
    others = [f for i, f in enumerate(faces) if i not in unsure]
    try:
        cands = _rotated_pass(frame, "180", rotate_image_180, others, w, h)
    except Exception as exc:
        _swallowed("roop/face_util.py:_half_turn_unsure", exc, "kept the first reading")
        if _is_fatal_cuda_error(exc):
            raise
        return
    for i in unsure:
        orig = faces[i]
        cx, cy = (orig.bbox[0] + orig.bbox[2]) / 2.0, (orig.bbox[1] + orig.bbox[3]) / 2.0
        size = max(orig.bbox[2] - orig.bbox[0], orig.bbox[3] - orig.bbox[1])
        near = [c for c in cands
                if np.hypot((c.bbox[0] + c.bbox[2]) / 2.0 - cx, (c.bbox[1] + c.bbox[3]) / 2.0 - cy) <= 0.5 * size]
        if not near:
            continue
        cand = max(near, key=lambda c: c.det_score)
        if cand.det_score < orig.det_score + 0.05 or cand.embedding is None:
            continue
        if orig.embedding is not None and np.linalg.norm(cand.embedding) <= np.linalg.norm(orig.embedding) + 2.0:
            continue
        _bp.count('aux.upright_remeasure.unsure_replaced')
        setattr(cand, '_upright_rotation', 'rotate_180')
        faces[i] = cand
        cands = [c for c in cands if c is not cand]


def _upright_remeasure(frame, faces):
    """Re-measure heavily ROLLED faces on an uprighted frame, in place.

    `_rescue_rotated` turns the frame when the upright pass finds NOTHING. This is the other half,
    and the one that matters on an inverted face: the detector does not fail there, it succeeds
    badly (0.98 confidence, keypoints crushed: interocular 177 -> 136 px, eye->mouth 202 -> 134 px).
    Recognition then scores ~0.0 cosine against the SAME person upright and alignment is mis-scaled.
    Re-detected on an uprighted frame the face scores 1.000 against its upright self at every roll,
    and the embedding survives the coordinate mapping because it is not a coordinate.

    Guarded by the same outcome test autorotate uses, measured BEFORE the coordinates are mapped
    back. A turn that did not stand the face up is discarded, so a bad call costs the old reading
    rather than a worse one.
    """
    turns = {"rotate_clockwise": ("clockwise", rotate_clockwise),
             "rotate_anticlockwise": ("anticlockwise", rotate_anticlockwise),
             "rotate_180": ("180", rotate_image_180)}
    # One detection pass per DISTINCT turn (at most three), not one per face.
    wanted, unsure = {}, []
    for i, f in enumerate(faces):
        axis = face_down_axis(f)
        if axis is None:
            continue
        action = _action_for_down_axis(*axis)
        if action in turns:
            wanted.setdefault(action, []).append(i)
        elif float(_face_value(f, 'det_score') or 1.0) < UNSURE_FACE_SCORE:
            unsure.append(i)
    if unsure:
        _bp.count('aux.upright_remeasure.unsure_faces', len(unsure))
        _half_turn_unsure(frame, faces, unsure)
    if not wanted:
        return faces

    _bp.count('aux.upright_remeasure.rolled_calls')
    _bp.count('aux.upright_remeasure.rolled_faces', sum(len(v) for v in wanted.values()))
    h, w = frame.shape[:2]
    # The outcome test compares a candidate's tilt with the original's, and a 68-point reading
    # against a keypoint reading is not a comparison (they differ by up to 172 deg on these faces).
    used_68 = any(_axis_from_68(faces[i]) is not None for idxs in wanted.values() for i in idxs)
    for action, idxs in wanted.items():
        angle, rotate = turns[action]
        rframe = rotate(frame)
        try:
            cands = _detect_faces_raw(rframe)
        except Exception as _degrade_error:
            _swallowed("roop/face_util.py:_upright_remeasure", _degrade_error, "fallback continued")
            if _is_fatal_cuda_error(_degrade_error):
                raise
            continue
        if not cands:
            continue
        if used_68:
            ensure_landmark_3d_68(rframe, cands)
        # Uprightness is read here, in rotated space, while the turn is still in the coordinates.
        scored = []
        for c in cands:
            tilt = face_roll_tilt(c)
            try:
                _unrotate_face_coords(c, w, h, angle)
            except ValueError as _bad:
                _swallowed("roop/face_util.py:_upright_remeasure.unrotate", _bad, "candidate dropped")
                continue
            scored.append((c, tilt))

        for i in idxs:
            orig = faces[i]
            ox = (float(orig.bbox[0]) + float(orig.bbox[2])) / 2.0
            oy = (float(orig.bbox[1]) + float(orig.bbox[3])) / 2.0
            osize = max(float(orig.bbox[2] - orig.bbox[0]), float(orig.bbox[3] - orig.bbox[1]))
            otilt = face_roll_tilt(orig)
            best, best_d = None, None
            for c, tilt in scored:
                cx = (float(c.bbox[0]) + float(c.bbox[2])) / 2.0
                cy = (float(c.bbox[1]) + float(c.bbox[3])) / 2.0
                d = float(np.hypot(cx - ox, cy - oy))
                if d > 0.5 * osize:         # same face, not the neighbour
                    continue
                if best_d is None or d < best_d:
                    best, best_d = (c, tilt), d
            if best is None:
                continue
            cand, tilt = best
            if tilt is None or otilt is None:
                continue
            emb_c = getattr(cand, 'embedding', None)
            emb_o = getattr(orig, 'embedding', None)
            nc = float(np.linalg.norm(emb_c)) if emb_c is not None else 0.0
            no = float(np.linalg.norm(emb_o)) if emb_o is not None else 0.0
            if nc > no + 2.0 or abs(tilt) < abs(otilt) - 5.0 or (abs(tilt) < 65.0 and nc >= no - 0.5):
                _bp.count('aux.upright_remeasure.replaced')
                setattr(cand, '_upright_rotation', action)
                faces[i] = cand
    return faces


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
        # 4. Rotated face rescue (tilted / inverted / lying faces)
        _frame_budget = RescueBudget(per_frame=3)
        if not faces:
            completed_turns = set() if expected_count else None
            faces = _rescue_rotated(frame, expected_count=expected_count,
                                    completed_turns=completed_turns, budget=_frame_budget) or []
            if _frame_budget.needs_review:
                _bp.count('rescue.budget_denied', len(_frame_budget.needs_review))
            _bp.rescue('rotated', faces)
        # 5. Lighting rescue (dark/backlit footage; CLAHE contrast normalization)
        if not faces:
            faces = _rescue_clahe(frame) or []
            _bp.rescue('clahe', faces)
    else:
        _frame_budget = RescueBudget(per_frame=3)

    # Partial miss: several people expected and one or more is turned, so try the turns that have
    # not already run to completion and add only faces that do not duplicate what we have.
    if expected_count and len(faces) < expected_count:
        attempted = True
        _bp.count('rescue.partial_miss.entered')
        try:
            h, w = frame.shape[:2]
            new_faces = []
            for angle, rot in (("180", rotate_image_180), ("clockwise", rotate_clockwise),
                               ("anticlockwise", rotate_anticlockwise)):
                if completed_turns is not None and angle in completed_turns:
                    _bp.count('rescue.partial_turn_already_completed')
                    continue
                if not _frame_budget.request("partial_miss"):
                    _bp.count('rescue.budget_denied')
                    continue
                try:
                    _bp.count('rescue.partial_%s.attempted' % angle)
                    gained = _rotated_pass(frame, angle, rot, list(faces) + new_faces, w, h)
                    new_faces.extend(gained)
                    _bp.count('rescue.partial_%s.gained' % angle, len(gained))
                    if len(faces) + len(new_faces) >= expected_count:
                        break
                except Exception as _rot_err:
                    _swallowed("roop/face_util.py:partial-miss turn", _rot_err, "next turn tried")
                    if _is_fatal_cuda_error(_rot_err):
                        raise
            if new_faces:
                faces = list(faces) + new_faces
        except Exception as _degrade_error:
            _swallowed("roop/face_util.py:partial-miss", _degrade_error, "kept first-pass faces")
            if _is_fatal_cuda_error(_degrade_error):
                raise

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
    """Stage 1 sparse pre-scan detection: detector (+ recognition when `embed`) only.

    One call is ONE pass: the frame as it is (`turn` None) or turned by one of PRESCAN_TURNS, with
    the face upright in the turned frame so its embedding is the right one. The CALLER decides
    whether to try the turns: "the first pass found nothing" is the wrong trigger, because at the
    relaxed pre-scan threshold a junk detection makes the frame non-empty and would switch the
    rescue off exactly when it is needed.

    With `embed`, a face of the un-turned pass whose keypoint roll is past FACE_ROLL_LOWER is
    embedded on the frame turned to stand it up, as `_upright_remeasure` does (on the raw crop an
    inverted face scores ~0.02 cosine against itself upright). One lease covers every pass, so a
    pool of N cannot be deadlocked by N workers each waiting for a second instance. Geometry is in
    the coordinates of whichever (possibly turned) image it was measured on; nothing here reads it.
    """
    rotators = {"clockwise": rotate_clockwise, "anticlockwise": rotate_anticlockwise,
                "180": rotate_image_180}
    action_turns = {"rotate_clockwise": rotate_clockwise,
                    "rotate_anticlockwise": rotate_anticlockwise,
                    "rotate_180": rotate_image_180}
    if turn is not None and turn not in rotators:
        raise ValueError(f"unknown prescan turn {turn!r}; expected one of {PRESCAN_TURNS}")
    with lease_face_analyser() as fa:
        rec = fa.models.get('recognition') if embed else None
        image = frame if turn is None else rotators[turn](frame)
        faces = list(_detect_faces_raw(image, det_thresh=det_thresh, aux=False, fa=fa) or [])
        if rec is None or not faces:
            return faces
        if turn is not None:
            _prescan_embed(rec, image, faces)           # upright in this frame
            return faces

        upright, rolled = [], {}
        for f in faces:
            axis = face_down_axis(f)
            action = _action_for_down_axis(*axis) if axis is not None else None
            if action in action_turns:
                rolled.setdefault(action, []).append(f)
            else:
                upright.append(f)
        _prescan_embed(rec, frame, upright)
        out = list(upright)
        for action, group in rolled.items():
            rframe = action_turns[action](frame)
            found = list(_detect_faces_raw(rframe, det_thresh=det_thresh, aux=False, fa=fa) or [])
            if found:
                _prescan_embed(rec, rframe, found)
                out.extend(found)
            else:                       # the turn found nothing: keep the raw reading
                _prescan_embed(rec, frame, group)
                out.extend(group)
        return out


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


def extract_face_images(source_filename, video_info, extra_padding=-1.0, expected_count=0):
    """[[face, crop], ...] of one picture or clip frame.

    `expected_count` 0: no guess. None lets the detector expect as many people as there are sources, which
    fits a target; on a source picture it found upside-down false faces once two sources were loaded.
    """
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

    faces = get_all_faces(source_image, expected_count=expected_count)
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


def estimate_norm(lmk, image_size=112, mode="arcface", sar=None, weights=None, predicted=None):
    """Similarity crop matrix. ``weights`` (per-keypoint visibility) opts into the qualified
    visibility-weighted fit; a fit that abstains falls back to the unweighted solve below."""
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
        if not math.isfinite(sar_val) or sar_val <= 0.0:
            sar_val = 1.0
    except (TypeError, ValueError):
        sar_val = 1.0

    dst = swap_template_points(image_size, mode)
    tform = trans.AffineTransform() if use_affine else trans.SimilarityTransform()

    if weights is not None and abs(sar_val - 1.0) <= 0.005:
        from roop.visibility_alignment import qualify_alignment
        qualified = qualify_alignment(lmk, weights, dst, predicted=predicted)
        if qualified.matrix is not None:
            return qualified.matrix
        from roop.degrade import swallowed as _swallowed
        _swallowed("roop/face_util.py:estimate_norm", RuntimeError(qualified.reason),
                   "visibility-weighted fit abstained; fell back to unweighted SimilarityTransform")
    if abs(sar_val - 1.0) > 0.005:
        # Non-square pixel video (e.g. 720x576 PAL SAR 16:15 or 64:45, NTSC):
        # Physical display space has x_display = x_pixel * sar_val.
        # Fit similarity transform in display space to match the square ArcFace template:
        lmk_display = np.asarray(lmk, dtype=np.float64).copy()
        lmk_display[:, 0] *= sar_val
        if weights is not None:
            from roop.visibility_alignment import qualify_alignment
            qualified = qualify_alignment(lmk_display, weights, dst, predicted=predicted)
            if qualified.matrix is not None:
                M_pixel = qualified.matrix.copy()
                M_pixel[:, 0] *= sar_val
                return M_pixel
            from roop.degrade import swallowed as _swallowed
            _swallowed("roop/face_util.py:estimate_norm", RuntimeError(qualified.reason),
                       "visibility-weighted SAR fit abstained; fell back to unweighted SimilarityTransform")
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
def align_crop(img, landmark, image_size=112, mode="arcface", dst=None,
               sar=None, weights=None, predicted=None):
    M = estimate_norm(landmark, image_size, mode, sar=sar, weights=weights, predicted=predicted)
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
    keypoints have been corrected by `_upright_remeasure`, the re-detection has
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
        scale = interocular if (_shape_tol <= 0) else max(interocular, extent * 0.70)
        if not (scale > 1e-6):
            return False
        found = detect_boxes_in_roi(result, bbox, pad_ratio=0.6,
                                    rotation_action=rotation_action)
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
