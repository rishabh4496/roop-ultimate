from typing import Any, List, Callable
import threading
import cv2 
import numpy as np
import onnxruntime
import roop.globals

from roop.typing import Face, Frame, FaceSet
from roop.utilities import resolve_relative_path
from roop.processors.enhance_common import is_usable, sized, exclusive
from roop.precision_policy import providers_for
from roop import session_pool
from roop.processors import graph_tune


# THREAD_LOCK = threading.Lock()


class Enhance_CodeFormer():
    model_codeformer = None

    plugin_options:dict = None
    fp16 = False
    in_dtype = np.float32
    pool = None        # SessionPool of independent sessions for TRT multi-context
    graphed = False    # this GPU's auto-tune kept a CUDA graph (processors/graph_tune.py)
    _w_dtype = np.float64   # the fidelity input's dtype (float32 on the codeformer_w32 copy)
    _graph_slots = None  # id(session) -> graph_tune.FixedIOSlot while graphed
    # Guards the SINGLE shared session used when there is no pool. This
    # class keeps its session on the CLASS, not the instance, so the lock lives
    # there too.
    _session_lock = threading.Lock()

    processorname = 'codeformer'
    # Every session call goes through `exclusive()`, so no context of
    # this processor's is ever entered twice at once -- the only guarantee
    # ProcessMgr's enhance-stage lock provides. Declaring it lets that
    # stage skip the lock, so this class's HOST work stops serialising
    # against every other worker thread. See enhance_common.exclusive.
    self_excluding = True
    # Its network paints its own eye and lid colours: ProcessMgr puts the swap's back.
    paints_own_colour = True
    type = 'enhance'
    # The 5-point alignment this model was TRAINED on. CodeFormer, like every
    # other restorer here that declares one, learned its prior from FFHQ-
    # aligned 512 faces — but the crop it is handed comes from the SWAPPER's
    # template, because the enhancer reuses the swap crop. Measured against
    # ffhq_512 at 512px, the mismatch is not small:
    #
    #   arcface (inswapper family)  scale 0.856   mean landmark error 22.1 px
    #   arcface_112_v1 (ghost…)     scale 0.828                       16.3 px
    #   arcface_112_v2 (blendswap)  scale 0.744                       30.7 px
    #   mtcnn_512 (hififace)        scale 0.875                       13.2 px
    #   ffhq_512 (uniface…)         scale 1.000                        0.0 px
    #
    # With the default swapper the face arrives ~17% larger than the prior
    # expects and the eyes sit 31 px too high. That matters more here than for
    # a plain CNN restorer: CodeFormer's codebook lookup is a discrete nearest
    # neighbour into a learned dictionary, so an off-distribution input
    # retrieves the wrong entries. ProcessMgr re-warps to this template when
    # `enhancer_align` is on. None = "leave the crop alone".
    model_template = 'ffhq_512'
    

    def Initialize(self, plugin_options:dict):
        if self.plugin_options is not None:
            if self.plugin_options["devicename"] != plugin_options["devicename"]:
                self.Release()

        # A precision switch, not a second processor: same graph, same `w`
        # input, same pre/post — only the weights differ. Measured on an
        # RTX 4070 / CUDA at 512: fp32 162.9 ms/call, fp16 102.0 ms/call
        # (1.60x), with a mean output difference of about 3/255.
        want_fp16 = bool(plugin_options.get('fp16', False))
        if self.plugin_options is not None and self.fp16 != want_fp16:
            self.Release()

        self.plugin_options = plugin_options
        self.fp16 = want_fp16
        if self.model_codeformer is None:
            # replace Mac mps with cpu for the moment
            self.devicename = self.plugin_options["devicename"].replace('mps', 'cpu')
            # conditional_download saves under the URL's basename, so this has
            # to be the name as published, dots and all.
            name = 'codeformer.fp16.onnx' if want_fp16 else 'CodeFormerv0.1.onnx'
            model_path = resolve_relative_path(f'../models/CodeFormer/{name}')
            from roop.model_integrity import require_admitted_model_file
            require_admitted_model_file(model_path)
            from roop.utilities import get_onnx_session_options
            opt_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_EXTENDED if want_fp16 else None
            opts = get_onnx_session_options(optimization_level=opt_level)
            session_providers, _precision = providers_for(
                'codeformer_fp16' if want_fp16 else 'codeformer',
                roop.globals.execution_providers, model_path)
            from roop.backend_manager import build_session_with_fallback
            tag = 'enhancer:codeformer_fp16' if want_fp16 else 'enhancer:codeformer'
            # `w` as float32 (codeformer_w32): TensorRT takes it itself instead of a float64
            # cast run outside the engine, and a CUDA graph sees each new fidelity value.
            from roop.processors import codeformer_w32
            session_path = codeformer_w32.model_for(model_path)
            require_admitted_model_file(model_path)

            def _create(chain):
                require_admitted_model_file(model_path)
                from roop.strict_session import create_strictly_accelerated_session
                return create_strictly_accelerated_session(
                    codeformer_w32.checked_path(model_path, session_path), providers=chain, sess_options=opts, tag=tag)

            # A CUDA graph when this GPU's one-time auto-tune measured it faster and
            # identical (processors/graph_tune.py). A graphed session owns a fixed slot
            # (image, fidelity weight and all three outputs bound for life).
            self.in_dtype = np.float16 if want_fp16 else np.float32
            self._graph_slots = {}
            # The plain primary first: the tune uses it as its plain arm (one extra session
            # during the tune instead of two), and it is what runs when the graph is refused.
            self.model_codeformer, session_providers = build_session_with_fallback(
                _create, session_providers, tag=tag)
            # Per-GPU quality check (aux_canary; 'codeformerv0.1' / 'codeformer.fp16'): a mixed engine that
            # diverges from FP32 is replaced by the TensorRT FP32 one, and the graph and pool follow its chain.
            from roop import aux_canary
            self.model_codeformer, session_providers, _verdict = aux_canary.guard(
                aux_canary.stem_of(session_path), self.model_codeformer, session_path,
                session_providers, _create)
            self._w_dtype = codeformer_w32.fidelity_dtype(self.model_codeformer)
            w0 = {'w': np.array([0.5], dtype=self._w_dtype)}
            plan, chain, dev_id = graph_tune.plan_for(
                session_path, session_providers, _create, self.devicename,
                name='codeformer_fp16' if want_fp16 else 'codeformer', size=512,
                tag='CodeFormer fp16' if want_fp16 else 'CodeFormer',
                extra_inputs=w0, input_dtype=self.in_dtype, plain_session=self.model_codeformer)
            self.graphed = plan.use

            def _attach(sess):
                if plan.use:
                    slot = graph_tune.make_slot(plan, sess, 512, dev_id, extra_inputs=w0,
                                                input_dtype=self.in_dtype)
                    slot.run(np.zeros((1, 3, 512, 512), self.in_dtype))
                    slot.w = 0.5
                    self._graph_slots[id(sess)] = slot
                return sess

            if plan.use:
                self.model_codeformer = _attach(_create(chain))
            def _build(_i=0):
                return _attach(_create(chain))
            self.model_inputs = self.model_codeformer.get_inputs()
            self.model_outputs = self.model_codeformer.get_outputs()
            self._lut = ((np.arange(256, dtype=np.float32) / 127.5) - 1.0).astype(self.in_dtype)

            # Optional TensorRT multi-context pool: the primary session plus
            # (N-1) independent extras, so N workers can enhance concurrently.
            #
            # Without this, `_gpu_guard` hands the enhance stage the GLOBAL GPU
            # lock (it only exempts a processor that owns a pool), which makes
            # the single most expensive stage in a render — ~36% of wall clock —
            # a one-thread-at-a-time queue while every other worker waits. That
            # is a hard ceiling no thread count can lift: with the enhancer at
            # ~22 ms/face and the rest of the per-face work at ~57 ms, the
            # pipeline saturates at ~4 threads and then simply stops scaling.
            #
            # Only SESSIONS are pooled here, not (session, io_binding) pairs as
            # in Enhance_RestoreFormerPPlus. The binding is cached on each
            # SESSION (see `_infer` in Run), so it travels with the session and
            # the lease already makes it single-threaded; only the TensorRT
            # context needs isolating.
            #
            # Sized from VRAM by session_pool, so a card that cannot afford the
            # extra engines gets 0 and the original single-session + global-lock
            # behaviour back, byte for byte.
            #
            # MEASURED cost of this pool, RTX 4070, trt_precision 'mixed',
            # 4 contexts, each one actually run (see the trap below):
            #
            #   RestoreFormer++   3345 MB   (683 MB per extra context)
            #   CodeFormer fp16   2763 MB   (530 MB per extra context)
            #   CodeFormer fp32   2700 MB   (560 MB per extra context)
            #
            # So BOTH tiers here are cheaper than RestoreFormer++, which has
            # always pooled 4. Pooling this one is not a new risk; it is less
            # than the risk already shipped as the recommended enhancer.
            #
            # Note fp32 is not the expensive tier — it is marginally cheaper.
            # The ONNX file sizes (359 MB fp32 vs 180 MB fp16) do NOT predict
            # VRAM, because 'mixed' has TensorRT build FP16 kernels from either
            # set of weights: what lives on the card is the engine, not the
            # file. Do not re-derive this budget from model file sizes.
            #
            # The trap, if these are ever remeasured: creating a session is not
            # what allocates the execution context. Measured without running an
            # inference, every extra context looks like 10 MB and the whole
            # question looks free.
            #
            # trt_precision 'fp32' is NOT covered by the above — that builds
            # genuinely FP32 engines and was not measured. The fallback below is
            # what carries that case.
            #
            # Building the extras can still run the card out of memory on a
            # config the VRAM tier did not anticipate — a big swapper, an
            # expression pool and four restorer contexts all want the same
            # 12GB. An OOM here must not take the render down, because the
            # single-session path is right there and works: on failure, drop
            # whatever was built and carry on with the global lock. Slower,
            # never broken.
            if session_pool.pooling_enabled():
                n = session_pool.pool_size(
                    model_key='enhancer:codeformer', input_shape=(1, 3, 512, 512))
                # A caller that is loading this net ALONGSIDE other heavy models
                # can cap the pool. Measured 2026-08-22: with realswap's two
                # nets, RealityUX and the detector pools already resident, this
                # pool's extra contexts push a 12GB card to 96% and the render
                # collapses to 0.2 fps -- 100% "utilisation" at a THIRD of the
                # power limit, which is thrashing, not compute. The comment
                # above anticipated exactly that ("a big swapper, an expression
                # pool and four restorer contexts all want the same 12GB").
                # Absent, nothing changes for any existing caller.
                cap = plugin_options.get('pool_size')
                if cap:
                    n = max(1, min(int(n), int(cap)))
                extras = []
                try:
                    extras = [_build(i) for i in range(n - 1)]
                    self.pool = session_pool.SessionPool(
                        lambda i, _e=([self.model_codeformer] + extras): _e[i], n,
                        model_key='enhancer:codeformer', input_shape=(1, 3, 512, 512))
                except Exception as e:
                    extras.clear()
                    self.pool = None
                    print(f"[CodeFormer] multi-context pool unavailable ({e}); "
                          f"falling back to one session behind the GPU lock")

            try:
                from roop.model_lifecycle import register_model_lifecycle, format_shape_from_session
                act_p = self.model_codeformer.get_providers()[0]
                in_shape = format_shape_from_session(self.model_codeformer)
                register_model_lifecycle(
                    model=getattr(self, 'processorname', 'codeformer'),
                    device=self.devicename,
                    provider=act_p,
                    precision="fp16" if getattr(self, 'fp16', False) else "fp32",
                    input_shape=in_shape,
                    engine_cache="ENABLED" if "tensorrt" in act_p.lower() else f"N/A ({act_p})",
                    vram_cost="pooled" if self.pool is not None else "shared",
                    init_time="initialized",
                    session_id=id(self.model_codeformer),
                )
            except Exception:
                pass


    def Run(self, source_faceset: FaceSet, target_face: Face, temp_frame: Frame) -> Frame:
        if temp_frame is None or getattr(temp_frame, 'size', 0) == 0:
            return temp_frame, 1
        from roop.smart_restorer_bypass import should_bypass_restorer, apply_dog_unsharp_mask
        _cfg = getattr(roop.globals, 'CFG', None)
        _bypass_toggle = getattr(_cfg, 'auto_bypass_restorer_native_swap', False) if _cfg else False
        _swap_m = getattr(roop.globals, 'swap_model', None)
        if should_bypass_restorer(target_face, _swap_m, self, enabled=_bypass_toggle, max_height_px=320.0):
            return apply_dog_unsharp_mask(temp_frame), 1
        input_size = temp_frame.shape[1]
        # preprocess
        if temp_frame.shape[0] != 512 or temp_frame.shape[1] != 512:
            src = cv2.resize(temp_frame, (512, 512), interpolation=cv2.INTER_CUBIC)
        else:
            src = temp_frame
        fallback_bgr = src

        # One gather: uint8 BGR HWC -> model dtype RGB CHW in [-1, 1].
        x = self._lut[src.transpose(2, 0, 1)[::-1]][None]

        # One io_binding PER SESSION, built on first use and cached on the
        # session (`_infer`). A binding is not thread-safe, but `exclusive()`
        # hands each session to one thread at a time, so the lease is the
        # guard. Only the two INPUTS are re-bound per call: the image, and the
        # fidelity weight `w` (a 1-element float64 array for this ONNX export).
        # `w` being per-call costs a tiny array, not a binding rebuild, so
        # there is nothing to gain from a session per fidelity value -- that
        # would multiply the ~530 MB per-context engine cost for no speed.
        cf_fidelity = getattr(roop.globals, 'codeformer_fidelity', 0.5)

        def _infer(sess):
            slot = self._graph_slots.get(id(sess)) if self._graph_slots else None
            if slot is not None:
                if slot.w != cf_fidelity:
                    slot.set(self.model_inputs[1].name, np.array([cf_fidelity], dtype=self._w_dtype))
                    slot.w = cf_fidelity
                return [slot.run(x)]
            iob = getattr(sess, '_cached_io_binding', None)
            if iob is None:
                iob = sess.io_binding()
                iob.bind_output(self.model_outputs[0].name, self.devicename)
                sess._cached_io_binding = iob
            iob.bind_cpu_input(self.model_inputs[0].name, x)
            iob.bind_cpu_input(self.model_inputs[1].name,
                               np.array([cf_fidelity], dtype=self._w_dtype))
            sess.run_with_iobinding(iob)
            return iob.copy_outputs_to_cpu()

        # An independent session per worker when pooled, else this class's own
        # lock over the single shared one -- either way exclusive, and no wider
        # than the model call. Input and output NAMES are identical across
        # sessions built from one ONNX, so the cached self.model_inputs/outputs
        # stay valid for any lease.
        with exclusive(self.pool, self._session_lock,
                       self.model_codeformer) as sess:
            ort_outs = _infer(sess)
        # float32 regardless of the model's precision — every step below
        # (clip, rescale, cvtColor) is written for it, and cv2 rejects float16.
        result = np.asarray(ort_outs[0][0], dtype=np.float32)
        del ort_outs

        # np.clip does not remove NaN and uint8(NaN) is 0, so a single
        # overflowed value paints black and a saturated graph paints a black
        # FACE — silently. See enhance_common.is_usable. Especially worth
        # having on the fp16 tier, which is a half-precision graph.
        if not is_usable(result):
            print("[CodeFormer] non-finite output — using unenhanced frame "
                  "(FP16 overflow? try the fp32 tier)")
            return sized(fallback_bgr.astype(np.uint8), input_size)

        # post-process
        hwc = np.ascontiguousarray(result[::-1].transpose(1, 2, 0), dtype=np.float32)
        np.maximum(hwc, -1.0, out=hwc)
        res = cv2.convertScaleAbs(hwc, alpha=127.5, beta=127.5)
        return sized(res, input_size)


    def Release(self):
        # Pool first: it holds the extra sessions AND a reference to the
        # primary one, so dropping the primary while the pool still owns it
        # would leave live TensorRT contexts with no owner to free them.
        if self.pool is not None:
            self.pool.release()
            self.pool = None
        self._graph_slots = {}
        if hasattr(self.model_codeformer, '_cached_io_binding'):
            del self.model_codeformer._cached_io_binding
        del self.model_codeformer
        self.model_codeformer = None
        self._lut = None

