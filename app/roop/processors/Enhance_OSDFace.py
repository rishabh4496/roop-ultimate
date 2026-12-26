"""OSDFace (one-step diffusion) enhancer - client for app/sidecar_osdface, through KEEP's sidecar plumbing."""
import cv2

from roop.processors.Enhance_KEEP import Enhance_KEEP
from roop.processors.enhance_common import sized


class Enhance_OSDFace(Enhance_KEEP):
    processorname = 'osdface'
    TAG = 'OSDFace'
    SIDECAR = 'sidecar_osdface'
    model_template = 'ffhq_512'
    paints_own_colour = True

    def Run(self, source_faceset, target_face, temp_frame):
        if not self._ready or temp_frame is None or temp_frame.size == 0:
            return temp_frame, 1
        size = temp_frame.shape[1]
        crop = temp_frame if temp_frame.shape[:2] == (512, 512) else cv2.resize(
            temp_frame, (512, 512), interpolation=cv2.INTER_CUBIC)
        out, _scale = super().Run(source_faceset, target_face, crop)
        if out is crop:
            return temp_frame, 1        # the server failed: the face it was handed, at its own size
        return sized(out, size)
