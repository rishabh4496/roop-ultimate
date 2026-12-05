"""CodeFormer exports with the fidelity weight ``w`` as float32 instead of float64.

Both shipped CodeFormer exports (``CodeFormerv0.1.onnx`` and ``codeformer.fp16.onnx``, the latter
also UltraMax's network) declare ``w`` as a float64 scalar whose only consumers are ``Cast`` nodes
(to float32, or to float16). TensorRT has no float64, so ONNX Runtime runs those casts OUTSIDE the
TensorRT engine and hands the engine their result through an intermediate buffer. Two costs follow:

* the model is split between TensorRT and another provider, with a hand-over per call;
* a CUDA graph of the TensorRT part replays the address of the cast output it captured, so a new
  fidelity value never reaches the engine. Measured 2026-12-05 (RTX 4070): the graphed CodeFormer
  ignored a changed ``w`` and moved faces by up to 52/255 (``graph_tune`` now refuses such graphs).

The copy made here declares ``w`` float32 and turns ``Cast(w -> float32)`` into ``Identity``
(a ``Cast(w -> float16)`` stays, and TensorRT runs it). In the float32 export the arithmetic is
unchanged: the value the network saw was already ``float32(w)``. In the float16 export ``w`` now
reaches float16 through float32. For every weight 0.0000-1.0000 in steps of 0.0001 the two
roundings give the same float16 (numpy, 2026-12-05). Every other node, initializer and output is unchanged.

The copy is written once beside the original, in a ``w32`` folder with the SAME file name, so the
file stem that the precision policy, the canaries and the build overrides key on is unchanged.
Callers feed ``w`` with ``fidelity_dtype(session)``.
"""
from __future__ import annotations

import json
import os
import threading

import numpy as np

from roop.degrade import swallowed as _swallowed

_lock = threading.Lock()
_DOUBLE, _FLOAT = 11, 1


def enabled() -> bool:
    """On unless ``ROOP_CODEFORMER_W32=0``."""
    return os.environ.get('ROOP_CODEFORMER_W32', '1').strip().lower() not in ('0', 'off', 'false', 'no')


def _target(model_path: str) -> str:
    d, name = os.path.split(os.path.abspath(model_path))
    return os.path.join(d, 'w32', name)


def convert(model, w_name='w') -> bool:
    """Rewrite ``model`` (an onnx ModelProto) in place. False, unchanged, when ``w`` is not a
    float64 input consumed only by Cast nodes."""
    g = model.graph
    inp = next((i for i in g.input if i.name == w_name), None)
    if inp is None or inp.type.tensor_type.elem_type != _DOUBLE:
        return False
    users = [n for n in g.node if w_name in n.input]
    if not users or any(n.op_type != 'Cast' for n in users):
        return False
    inp.type.tensor_type.elem_type = _FLOAT
    for n in users:
        to = next((a.i for a in n.attribute if a.name == 'to'), None)
        if to == _FLOAT:
            n.op_type = 'Identity'
            del n.attribute[:]
    return True


def model_for(model_path: str) -> str:
    """The float32-``w`` copy of ``model_path`` (built on first use), or ``model_path`` itself when
    the copy cannot be made or is switched off. Never raises."""
    if not enabled():
        return model_path
    try:
        st = os.stat(model_path)
        target = _target(model_path)
        stamp = {'source_size': st.st_size, 'source_mtime': int(st.st_mtime), 'version': 1}
        side = target + '.json'
        with _lock:
            if os.path.isfile(target) and os.path.isfile(side):
                with open(side, encoding='utf-8') as f:
                    if json.load(f) == stamp:
                        return target
            import onnx
            model = onnx.load(model_path)
            if not convert(model):
                return model_path
            os.makedirs(os.path.dirname(target), exist_ok=True)
            tmp = f'{target}.{os.getpid()}.tmp'
            onnx.save(model, tmp)
            os.replace(tmp, target)
            with open(side, 'w', encoding='utf-8') as f:
                json.dump(stamp, f)
            print(f"[CodeFormer] fidelity input made float32: {target}", flush=True)
            return target
    except Exception as exc:
        _swallowed('roop/processors/codeformer_w32.py:model_for', exc, 'original float64-w model')
        return model_path


def fidelity_dtype(session):
    """numpy dtype of the session's fidelity input (its second input)."""
    try:
        t = session.get_inputs()[1].type
    except (AttributeError, IndexError):
        return np.float64
    return np.float32 if t == 'tensor(float)' else np.float16 if t == 'tensor(float16)' else np.float64
