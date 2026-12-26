from typing import Any, List, Callable
import threading
import os
import cv2
import numpy as np
import onnxruntime
import roop.globals

from roop.typing import Face, Frame, FaceSet
from roop.utilities import resolve_relative_path, conditional_download
from roop.processors.enhance_common import is_usable, looks_collapsed, sized, fp32_trt_providers, exclusive
from roop.precision_policy import providers_for
from roop import session_pool
from roop.processors import graph_tune


def _fp32_trt_providers(providers):
    """GPEN 1024/2048 overflow in FP16 under TensorRT and paint a solid black
    face. Delegates to the shared helper — see enhance_common.fp32_trt_providers
    for the two distinct FP16 failure modes and the measurements behind them.
    ROOP_GPEN_FP16=1 opts back in (not recommended at >=1024)."""
    import os
    if os.environ.get('ROOP_GPEN_FP16', '0') == '1':
        return providers
    return fp32_trt_providers(providers, 'gpen')


def _graph_name(size):
    """The auto-tune's cache name per GPEN size ('gpen256' keeps the 2026-12-05 verdicts)."""
    return f'gpen{int(size)}'


def _forced_pool(size):
    """ROOP_GPEN_POOL=N: exactly N contexts for GPEN <= 512, past every tier cap
    and past `pooling_enabled()` (which is False on the 12 GB auto tier, so plain
    GPEN otherwise never pools there). A measurement lever, like
    ROOP_GPEN256PRO_POOL. 0 / unset = the tier policy below."""
    if size >= 1024:
        return 0
    try:
        return max(0, int(os.environ.get('ROOP_GPEN_POOL', '') or 0))
    except ValueError:
        return 0


# GPEN blind face restoration at four native resolutions. 512 is the classic
# roop weight; 1024/2048 are the FaceFusion exports for large/close-up faces
# (better detail ceiling, proportionally more VRAM/time). 256 goes the other
# way: a quarter of 512's pixels through the net, for distant faces, comparison
# grids and preview scrubbing where 512's detail is thrown away by the paste
# downscale anyway.
GPEN_MODELS = {
    256: {
        "file": "gpen_bfr_256.onnx",
        "url": "https://huggingface.co/facefusion/models-3.0.0/resolve/main/gpen_bfr_256.onnx",
    },
    512: {
        "file": "GPEN-BFR-512.onnx",
        "url": "https://huggingface.co/CountFloyd/deepfake/resolve/main/GPEN-BFR-512.onnx",
    },
    1024: {
        "file": "gpen_bfr_1024.onnx",
        "url": "https://huggingface.co/facefusion/models-3.0.0/resolve/main/gpen_bfr_1024.onnx",
    },
    2048: {
        "file": "gpen_bfr_2048.onnx",
        "url": "https://huggingface.co/facefusion/models-3.0.0/resolve/main/gpen_bfr_2048.onnx",
    },
}


class Enhance_GPEN():
    plugin_options:dict = None

    model_gpen = None
    name = None
    devicename = None

    processorname = 'gpen'
    # Every session call goes through `exclusive()`, so no context of
    # this processor's is ever entered twice at once -- the only guarantee
    # ProcessMgr's enhance-stage lock provides. Declaring it lets that
    # stage skip the lock, so this class's HOST work stops serialising
    # against every other worker thread. See enhance_common.exclusive.
    self_excluding = True
    # Its network paints its own eye and lid colours: ProcessMgr puts the swap's back.
    paints_own_colour = True
    # Guards the single shared session. These two build a fresh io_binding
    # per call, but the SESSION (and so its TensorRT context) is shared,
    # and that is what must not be entered twice at once.
    _session_lock = threading.Lock()
    type = 'enhance'
    # FFHQ-trained — see Enhance_CodeFormer.model_template.
    model_template = 'ffhq_512'

    def __init__(self):
        self.model_size = 512
        self.sessions = {}
        self.pools = {}
        self.io_bindings = {}
        self.pool = None
        self.graphed = False
        self._graphed_by_size = {}
        self._state_lock = threading.Lock()
        self.output_name = None
        self._lut = ((np.arange(256, dtype=np.float32) / 127.5) - 1.0)

    def Initialize(self, plugin_options:dict):
        if self.plugin_options is not None:
            if self.plugin_options["devicename"] != plugin_options["devicename"]:
                self.Release()

        self.plugin_options = plugin_options

        size = int(plugin_options.get("size", 512))
        if size not in GPEN_MODELS:
            size = 512

        devicename = self.plugin_options["devicename"].replace('mps', 'cpu')

        with self._state_lock:
            need_build = size not in self.sessions

        built = False
        session = None
        iob = None
        new_pool = None
        graphed = False
        if need_build:
            built = True
            spec = GPEN_MODELS[size]
            model_dir = resolve_relative_path('../models')
            conditional_download(model_dir, [spec["url"]])
            model_path = f"{model_dir}/{spec['file']}"
            providers = roop.globals.execution_providers
            # 1024/2048 overflow in FP16 → black face; force FP32 on TensorRT.
            # 512 (classic weight) is stable in FP16, so leave it fast.
            if size >= 1024:
                providers = _fp32_trt_providers(providers)
            else:
                providers, _precision = providers_for(
                    f'gpen_{size}', providers, model_path)
            from roop.utilities import get_onnx_session_options
            opts = get_onnx_session_options()

            def _session(chain):
                from roop.strict_session import create_strictly_accelerated_session
                return create_strictly_accelerated_session(
                    model_path, providers=chain, sess_options=opts,
                    tag=f'enhancer:gpen_{size}')

            # Per-GPU quality check (aux_canary; GPEN 256 / 512 have specs): a TensorRT engine that collapses
            # against FP32 is replaced by the FP32 one, and everything below is built from that chain. The
            # checked session itself is dropped: the graph plan and the slots build their own. A chain whose
            # engines already passed on this machine is not rebuilt just to re-check it (~5 s per start).
            from roop import aux_canary
            if size < 1024 and not aux_canary.cached_pass(aux_canary.stem_of(model_path), model_path, providers):
                _checked, providers = aux_canary.guarded_build(
                    aux_canary.stem_of(model_path), model_path, providers, _session)
                del _checked

            # On a GPU every GPEN size asks the one-time per-GPU auto-tune whether its
            # network runs faster under a CUDA graph (processors/graph_tune.py). A graphed
            # session owns fixed device I/O. GPEN 256 keeps fixed I/O even without the
            # graph, as measured on 2026-12-05.
            dev_id = getattr(roop.globals, 'cuda_device_id', 0)
            gpu = devicename.startswith('cuda') and graph_tune.gpu_capable(providers)
            plan = (graph_tune.decide(model_path, providers, _session, name=_graph_name(size),
                                      size=size, device_id=dev_id, tag=f'GPEN {size}',
                                      legacy_env='ROOP_GPEN256_GRAPH' if size == 256 else None)
                    if gpu else graph_tune.Plan(False))
            graphed = plan.use
            fast = gpu and (size == 256 or graphed)
            chain = graph_tune.graph_providers(providers) if graphed else providers

            def _build(_i=0):
                sess = _session(chain)
                if fast:
                    return (sess, graph_tune.make_slot(plan, sess, size, dev_id))
                iob = sess.io_binding()
                iob.bind_output(sess.get_outputs()[0].name, devicename)
                return (sess, iob)

            session, iob = _build()
            from roop import predictor
            # A graphed session must only ever see its own fixed buffers, so the
            # generic warm-up (host input) is replaced by one through the slot.
            predictor.verify_and_warmup(session, providers,
                                        f'enhancer:gpen_{size}',
                                        default_hw=(size,), warmup=not fast)
            if fast:
                iob.run(np.zeros((1, 3, size, size), np.float32))

            forced = _forced_pool(size)
            if forced or session_pool.pooling_enabled():
                n = 1
                if session_pool.pooling_enabled():
                    n = session_pool.pool_size(
                        model_key=f'enhancer:gpen_{size}',
                        input_shape=(1, 3, size, size))
                    cap = plugin_options.get('pool_size')
                    if cap:
                        n = max(1, min(int(n), int(cap)))
                    gb = session_pool._detect_vram_gb()
                    if 0 < gb < 11.5 or size >= 1024:
                        n = 1
                    elif 11.5 <= gb < 15.5:
                        n = min(n, 2 if size >= 512 else 4)
                if forced:
                    n = forced
                if n > 1:
                    extras = []
                    try:
                        for i in range(n - 1):
                            extras.append(_build(i + 1))
                        primary = (session, iob)
                        new_pool = session_pool.SessionPool(
                            lambda i, _e=([primary] + extras): _e[i], n,
                            model_key=f'enhancer:gpen_{size}',
                            input_shape=(1, 3, size, size))
                    except Exception as e:
                        extras.clear()
                        new_pool = None
                        print(f"[GPEN] multi-context pool unavailable ({e}); "
                              f"falling back to one session behind the lock")

            if devicename.startswith('cuda'):
                _eff = getattr(locals().get('_precision'), 'effective', 'fp32' if size >= 1024 else '?')
                print(f"[GPEN {size}] engine: {session.get_providers()[0]} precision={_eff} "
                      f"cuda_graph={'on' if graphed else 'off'} "
                      f"contexts={new_pool.size if new_pool is not None else 1}", flush=True)

        old_pools = []
        with self._state_lock:
            if built:
                self.sessions[size] = session
                self.io_bindings[size] = iob
                self.pools[size] = new_pool
                self._graphed_by_size[size] = graphed
            if self.model_size != size:
                for d in (self.pools, self.io_bindings, self.sessions, self._graphed_by_size):
                    for k in [k for k in d if k != size]:
                        val = d.pop(k, None)
                        if d is self.pools and val is not None:
                            old_pools.append(val)
            self.devicename = devicename
            self.model_size = size
            self.model_gpen = self.sessions[size]
            self.pool = self.pools.get(size)
            self.graphed = self._graphed_by_size.get(size, False)
            self.name = self.model_gpen.get_inputs()[0].name
            self.output_name = self.model_gpen.get_outputs()[0].name
        for old_pool in old_pools:
            old_pool.release()

    def Run(self, source_faceset: FaceSet, target_face: Face, temp_frame: Frame) -> Frame:
        if temp_frame is None or getattr(temp_frame, 'size', 0) == 0:
            return temp_frame, 1
        with self._state_lock:
            sz = self.model_size
            sess = self.model_gpen
            iob = self.io_bindings.get(sz)
            pool = self.pools.get(sz)
            in_name = self.name
            out_name = self.output_name
        if sess is None:
            return temp_frame, 1
        _ = out_name

        if temp_frame.dtype != np.uint8:
            frame_u8 = np.clip(temp_frame, 0, 255).astype(np.uint8)
        else:
            frame_u8 = temp_frame
        fallback_bgr = frame_u8
        input_h, input_w = frame_u8.shape[:2]
        input_size = input_w
        if input_h != sz or input_w != sz:
            src = cv2.resize(frame_u8, (sz, sz), interpolation=cv2.INTER_CUBIC)
        else:
            src = frame_u8

        def _finish(img):
            if input_h != input_w:
                if img.shape[0] != input_h or img.shape[1] != input_w:
                    img = cv2.resize(img, (input_w, input_h), interpolation=cv2.INTER_CUBIC)
                return img, 1
            return sized(img, input_size)

        # One gather: uint8 BGR HWC -> float32 RGB CHW in [-1, 1].
        x = self._lut[src.transpose(2, 0, 1)[::-1]][None]

        with exclusive(pool, self._session_lock, (sess, iob)) as (active_sess, active_iob):
            if isinstance(active_iob, graph_tune.FixedIOSlot):
                ort_outs = [active_iob.run(x)]
            else:
                active_iob.bind_cpu_input(in_name, x)
                active_sess.run_with_iobinding(active_iob)
                ort_outs = active_iob.copy_outputs_to_cpu()
        result = ort_outs[0][0]
        del ort_outs

        # Defense-in-depth: FP16 overflow or a torn session can yield non-finite
        # output; np.clip would keep the NaN and uint8(NaN)=0 paints a solid black
        # face. Fall back to the unenhanced input so a black frame can
        # never reach the screen. The FP32 provider above is the real fix; this is
        # the safety net for any residual/other cause.
        if not is_usable(result):
            print("[GPEN] non-finite output — using unenhanced frame "
                  "(FP16 overflow? set trt precision to fp32 or ROOP_GPEN_FP16=0)")
            return _finish(fallback_bgr)

        # post-process
        hwc = np.ascontiguousarray(result[::-1].transpose(1, 2, 0), dtype=np.float32)
        np.maximum(hwc, -1.0, out=hwc)
        res = cv2.convertScaleAbs(hwc, alpha=127.5, beta=127.5)
        if looks_collapsed(res, src):
            print("[GPEN] output collapsed (flat) — using unenhanced frame")
            return _finish(fallback_bgr)
        return _finish(res)


    def Release(self):
        with self._state_lock:
            pools = list(self.pools.values())
            self.pools.clear()
            self.io_bindings.clear()
            self.sessions.clear()
            self._graphed_by_size.clear()
            self.pool = None
            self.model_gpen = None
            self.graphed = False
        for pool in pools:
            if pool is not None:
                pool.release()
