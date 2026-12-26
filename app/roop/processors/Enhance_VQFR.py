import threading

import cv2
import numpy as np
import roop.globals

from roop import session_pool
from roop.precision_policy import providers_for
from roop.processors.enhance_common import exclusive, is_usable, looks_collapsed, sized
from roop.typing import Face, Frame, FaceSet
from roop.utilities import resolve_relative_path


class Enhance_VQFR():
    """VQFR v2 (TencentARC): a vector-quantised FFHQ codebook with a parallel detail decoder."""

    plugin_options: dict = None
    model_vqfr = None
    devicename = None
    pool = None
    _lut = None
    # Guards the single shared session when there is no pool.
    _session_lock = threading.Lock()

    processorname = 'vqfr'
    self_excluding = True       # every session call goes through `exclusive()`
    paints_own_colour = True    # ProcessMgr puts the swap's eye and lid colours back
    type = 'enhance'
    model_template = 'ffhq_512'

    # The export also declares enc_feat, quant_logit and texture_dec, and enc_feat comes FIRST:
    # the picture has to be asked for by name.
    OUTPUT = 'main_dec'
    # 0 = the codebook's own face, 1 = closest to the input. A swap has to keep its identity (1: 26.0 dB
    # to the original on a degraded portrait, 0: 23.0 dB).
    FIDELITY = np.array(1.0, dtype=np.float32)

    def Initialize(self, plugin_options: dict):
        if self.plugin_options is not None and self.plugin_options["devicename"] != plugin_options["devicename"]:
            self.Release()
        self.plugin_options = plugin_options
        if self.model_vqfr is not None:
            return

        self.devicename = plugin_options["devicename"].replace('mps', 'cpu')
        model_path = resolve_relative_path('../models/VQFRv2.onnx')
        from roop.model_integrity import require_admitted_model_file
        require_admitted_model_file(model_path)
        providers, _precision = providers_for('vqfr', roop.globals.execution_providers, model_path)
        from roop.utilities import get_onnx_session_options
        opts = get_onnx_session_options()

        def _build(chain):
            from roop.strict_session import create_strictly_accelerated_session
            return create_strictly_accelerated_session(
                model_path, providers=chain, sess_options=opts, tag='enhancer:vqfr')

        # A TensorRT engine that paints another picture is replaced, and the pool follows the chain that passed.
        from roop import aux_canary
        self.model_vqfr, providers = aux_canary.guarded_build('vqfrv2', model_path, providers, _build)
        if not any('CUDA' in str(p) or 'Tensorrt' in str(p) for p in providers):
            self.devicename = 'cpu'
        self._lut = (np.arange(256, dtype=np.float32) / 127.5) - 1.0

        if session_pool.pooling_enabled():
            n = session_pool.pool_size(model_key='enhancer:vqfr', input_shape=(1, 3, 512, 512))
            cap = plugin_options.get('pool_size')
            if cap:
                n = max(1, min(int(n), int(cap)))
            if n > 1:
                try:
                    sessions = [self.model_vqfr] + [_build(providers) for _ in range(n - 1)]
                    self.pool = session_pool.SessionPool(
                        lambda i: sessions[i], n,
                        model_key='enhancer:vqfr', input_shape=(1, 3, 512, 512))
                except Exception as e:
                    self.pool = None
                    print(f"[VQFR v2] multi-context pool unavailable ({e}); "
                          f"falling back to one session behind the lock")

    def _infer(self, sess, x):
        # io_binding, not sess.run: a CUDA kernel error has to raise here, sess.run retries on the CPU at ~3 s a face.
        iob = sess.io_binding()
        iob.bind_cpu_input('x_lq', x)
        iob.bind_cpu_input('fidelity_ratio', self.FIDELITY)
        iob.bind_output(self.OUTPUT, self.devicename)
        sess.run_with_iobinding(iob)
        return iob.copy_outputs_to_cpu()[0][0]

    def Run(self, source_faceset: FaceSet, target_face: Face, temp_frame: Frame) -> Frame:
        if temp_frame is None or getattr(temp_frame, 'size', 0) == 0:
            return temp_frame, 1
        from roop.smart_restorer_bypass import should_bypass_restorer, apply_dog_unsharp_mask
        bypass = getattr(getattr(roop.globals, 'CFG', None), 'auto_bypass_restorer_native_swap', False)
        if should_bypass_restorer(target_face, getattr(roop.globals, 'swap_model', None), self,
                                  enabled=bypass, max_height_px=320.0):
            return apply_dog_unsharp_mask(temp_frame), 1
        input_size = temp_frame.shape[1]
        src = temp_frame
        if src.shape[:2] != (512, 512):
            src = cv2.resize(src, (512, 512), interpolation=cv2.INTER_CUBIC)

        # uint8 BGR HWC -> float32 RGB CHW in [-1, 1].
        x = self._lut[src.transpose(2, 0, 1)[::-1]][None]
        with exclusive(self.pool, self._session_lock, self.model_vqfr) as sess:
            result = self._infer(sess, x)

        if not is_usable(result):
            print("[VQFR v2] non-finite output — using unenhanced frame")
            return sized(src, input_size)
        hwc = np.ascontiguousarray(result[::-1].transpose(1, 2, 0), dtype=np.float32)
        np.maximum(hwc, -1.0, out=hwc)      # convertScaleAbs folds negatives back up
        res = cv2.convertScaleAbs(hwc, alpha=127.5, beta=127.5)
        if looks_collapsed(res, src):
            print("[VQFR v2] collapsed output — using unenhanced frame")
            return sized(src, input_size)
        return sized(res, input_size)

    def Release(self):
        if self.pool is not None:
            self.pool.release()
            self.pool = None
        self.model_vqfr = None
        self._lut = None
