"""Foreground-occlusion masker selection.

OCCLUSION PARSING
-----------------
The occlusion model itself is NOT new code: `Mask_Occluder` already wraps
FaceFusion's `face_occluder.onnx` at 256x256, with this project's provider
policy, download mirror and optional session pool. What was missing is that it
was only reachable as *the* mask engine (or as the opt-in second engine), so on
the shipped default (`mask_engine: RealityUX`, `mask_engine_2: None`) nothing in
the chain was trained to find a hand, a mug or a microphone in front of a face.

So this module does not re-implement inference. It decides, once per run, that
the occluder joins the processor chain, and `ProcessMgr.initialize` applies it.

WHY APPENDING IS THE SUBTRACTION.  Every mask processor blends the swapped crop
back toward the untouched plate wherever its mask says "not face":

    result_1 = plate * m1 + swap * (1 - m1)
    result_2 = plate * m2 + result_1 * (1 - m2)
             = plate * (m2 + m1 * (1 - m2)) + swap * (1 - m1) * (1 - m2)

so with `keep = 1 - m` the chain computes

    keep_blend = keep_face * (1 - m_occlusion)

which is the requested Mask_blend = Mask_face x (1 - Mask_occlusion), exactly.
Running the engines in sequence is the same arithmetic as fusing their masks,
and it reuses the composition path already covered by `test_mask_engine_pair.py`.

"""
import os

# The mask engines that already look for occluding objects. If the user picked
# one of these, injecting the occluder again would run the same class of model
# twice for the same answer.
OCCLUDER_FAMILY = ('mask_occluder', 'mask_xseg3')

# What gets injected when nothing in the chain looks for occluders.
OCCLUSION_ENGINE = 'mask_occluder'


def occlusion_mask_enabled(globals_module=None):
    """Is foreground-occlusion masking on for this run?

    Order: the ROOP_OCCLUSION_MASK env override, then `roop.globals`, then the
    shipped default (on). The env override exists so an A/B can turn it off
    without editing config.yaml -- `tests/config_sync.py` pushes every config
    key onto globals, so a harness that only set the global would have it
    overwritten on the next sync.
    """
    raw = os.environ.get('ROOP_OCCLUSION_MASK')
    if raw is not None:
        return str(raw).strip().lower() not in ('0', 'off', 'false', 'no')
    if globals_module is None:
        import roop.globals as globals_module
    value = getattr(globals_module, 'enable_occlusion_mask', True)
    return True if value is None else bool(value)


def inject_occlusion_engine(processors, enabled=None, globals_module=None):
    """Return (processors, note) with the occluder appended when warranted.

    `processors` is `ProcessOptions.processors` -- an ordered dict whose order
    IS execution order. The occluder goes last so it runs after the configured
    face mask, which is what makes the composition the product documented above.

    Returns the SAME object when nothing changed, so a caller can test identity
    to know whether anything was injected.
    """
    if enabled is None:
        enabled = occlusion_mask_enabled(globals_module)
    if not enabled or not isinstance(processors, dict):
        return processors, ''
    if 'faceswap' not in processors:
        # A mask-only chain (the preview mask editor) has no swap to protect.
        return processors, ''
    if any(key in OCCLUDER_FAMILY for key in processors):
        return processors, ''
    existing = [key for key in processors if key.startswith('mask_')]
    updated = dict(processors)
    updated[OCCLUSION_ENGINE] = {}
    return updated, ("occlusion masking on: appended '%s' (256x256 ONNX) after %s"
                     % (OCCLUSION_ENGINE, existing or 'no face mask'))


