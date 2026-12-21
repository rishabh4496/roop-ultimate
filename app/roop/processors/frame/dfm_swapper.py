"""Stage 3 addendum: DeepFaceLab ``.dfm`` models behind the unified swapper interface.

A ``.dfm`` file is an ONNX graph exported for one target identity: it has no source-embedding input, the
identity is in its weights. This module is a clean-room adapter written from the graph's own interface; no
upstream code is used. What it relies on, and checks at load time instead of assuming:

* one rank-4 float image input (``in_face`` / ``in_face:0`` by name when present), NHWC [1,H,W,3] or NCHW,
  BGR, [0,1];
* optionally a scalar / [1] morph input (``morph_value``), fed the configured morph factor;
* image outputs, identified by name when present (``out_celeb_face``, ``out_celeb_face_mask``,
  ``out_face_mask``), otherwise by shape: the first 3-channel output is the swapped face and the
  single-channel ones are masks.

``FaceSwapInsightFace`` loads a DFM when ``swap_model`` is ``dfm:<file stem>`` for a file under
``models/dfm/``. It publishes the same contract attributes as a table model (size, template, [0,1] range,
no de-normalisation), so ProcessMgr's alignment, Stage 1 tracking, Stage 2 temporal stabilisation, the
Stage 4 mask / colour / grain chain and Stage 5B expression restoration all run on it unchanged: they act
on the crop and the frame, never on the identity input. The DFM's own mask (celeb mask x face mask)
is published through ``take_masks`` like hififace's and HyperSwap's.

The alignment framing a DFM was trained on (DeepFaceLab face type and coverage) is not in the graph. The
default is the arcface_128 template; a sidecar ``<name>.dfm.json`` may set ``{"template": "arcface_128",
"template_scale": 0.85, "morph_factor": 0.75}``. NOT verified against a real DFM model: none was available
when this was written (2026-12-12); the adapter is tested on synthetic graphs with the DFM signature.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

DFM_PREFIX = "dfm:"
DFM_SUBDIR = "dfm"
DEFAULT_MORPH = 0.75


def is_dfm_key(key: Any) -> bool:
    return isinstance(key, str) and key.startswith(DFM_PREFIX) and len(key) > len(DFM_PREFIX)


def dfm_dir(model_dir: str) -> str:
    return os.path.join(model_dir, DFM_SUBDIR)


def rights_qualified() -> bool:
    from roop.artifact_registry import is_admitted
    return is_admitted("user-dfm")


def discover(model_dir: str) -> List[str]:
    """List only DFM models whose exact rights are admitted."""
    if not rights_qualified():
        return []
    d = dfm_dir(model_dir)
    if not os.path.isdir(d):
        return []
    return sorted(DFM_PREFIX + os.path.splitext(f)[0] for f in os.listdir(d)
                  if f.lower().endswith(".dfm") and os.path.isfile(os.path.join(d, f)))


def dfm_path(key: str, model_dir: str) -> str:
    stem = key[len(DFM_PREFIX):]
    if os.path.basename(stem) != stem or stem in ("", ".", ".."):
        raise ValueError(f"DFM name {stem!r} is not a plain file name")
    return os.path.join(dfm_dir(model_dir), stem + ".dfm")


def load_sidecar(path: str) -> Dict[str, Any]:
    side = path + ".json"
    if not os.path.isfile(side):
        return {}
    with open(side, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    return data if isinstance(data, dict) else {}


def _clean(name: str) -> str:
    return name.split(":")[0].lower()


@dataclass(frozen=True)
class DFMSignature:
    image_input: str
    layout: str               # 'NHWC' | 'NCHW'
    size: int
    morph_input: Optional[str]
    morph_dtype: Any
    morph_shape: tuple
    face_output: int          # index of the swapped (celeb) face
    celeb_mask_output: Optional[int]
    face_mask_output: Optional[int]


def _dims(shape: Sequence[Any]) -> List[Optional[int]]:
    return [d if isinstance(d, int) and d > 0 else None for d in shape]


def inspect(inputs: Sequence[Any], outputs: Sequence[Any]) -> DFMSignature:
    """Derive the signature from ORT NodeArg-like objects (``.name``, ``.shape``, ``.type``)."""
    imgs = [i for i in inputs if len(i.shape) == 4]
    if len(imgs) != 1:
        raise ValueError(f"a DFM has one rank-4 image input; this graph has {len(imgs)}")
    img = imgs[0]
    d = _dims(img.shape)
    if d[0] not in (None, 1):
        raise ValueError(f"DFM image input must accept batch 1, got {img.shape}")
    if str(getattr(img, "type", "tensor(float)")) != "tensor(float)":
        raise ValueError(f"DFM image input must be float32, got {getattr(img, 'type', None)}")
    if d[3] == 3:
        layout, hw = "NHWC", d[1:3]
    elif d[1] == 3:
        layout, hw = "NCHW", d[2:4]
    else:
        raise ValueError(f"image input {img.name} {img.shape}: no 3-channel axis")
    if len(hw) != 2 or any(x is None for x in hw) or hw[0] != hw[1]:
        raise ValueError(f"image input {img.name} {img.shape}: square fixed size required")
    size = hw[0]
    morph = [i for i in inputs if i is not img]
    if len(morph) > 1:
        raise ValueError(f"unexpected inputs {[m.name for m in morph]}")
    morph_in = morph[0] if morph else None
    if morph_in is not None and len(morph_in.shape) > 1:
        raise ValueError(f"morph input {morph_in.name} must be a scalar or [1]")
    if morph_in is not None and len(morph_in.shape) == 1 and morph_in.shape[0] not in (None, 1):
        raise ValueError(f"morph input {morph_in.name} must have one value, got {morph_in.shape}")
    if morph_in is not None and str(getattr(morph_in, "type", "tensor(float)")) not in (
            "tensor(float)", "tensor(float16)"):
        raise ValueError(f"morph input {morph_in.name} must be float32 or float16")

    def channels(o):
        od = _dims(o.shape)
        if len(od) != 4:
            return None
        return od[3] if layout == "NHWC" else od[1]

    names = [_clean(o.name) for o in outputs]
    by_name = {n: i for i, n in enumerate(names)}
    face = by_name.get("out_celeb_face")
    celeb_mask = by_name.get("out_celeb_face_mask")
    face_mask = by_name.get("out_face_mask")
    if face is None:
        three = [i for i, o in enumerate(outputs) if channels(o) == 3]
        if not three:
            raise ValueError("no 3-channel image output")
        face = three[0]
        ones = [i for i, o in enumerate(outputs) if channels(o) == 1]
        if celeb_mask is None and ones:
            celeb_mask = ones[-1]
        if face_mask is None and len(ones) > 1:
            face_mask = ones[0]
    if channels(outputs[face]) not in (3, None):
        raise ValueError(f"output {outputs[face].name} is not a 3-channel image")
    face_dims = _dims(outputs[face].shape)
    if len(face_dims) != 4:
        raise ValueError(f"DFM image output must be rank 4, got {outputs[face].shape}")
    face_channel = face_dims[3] if layout == "NHWC" else face_dims[1]
    face_hw = face_dims[1:3] if layout == "NHWC" else face_dims[2:4]
    if face_channel != 3 or face_hw != [size, size] or face_dims[0] not in (None, 1):
        raise ValueError(f"DFM image output must match batch-1 {layout} input size {size}, "
                         f"got {outputs[face].shape}")
    if str(getattr(outputs[face], "type", "tensor(float)")) != "tensor(float)":
        raise ValueError(f"DFM image output must be float32, got {getattr(outputs[face], 'type', None)}")
    for mask_index in (celeb_mask, face_mask):
        if mask_index is None:
            continue
        mask = outputs[mask_index]
        mask_dims = _dims(mask.shape)
        mask_channel = mask_dims[3] if layout == "NHWC" and len(mask_dims) == 4 else (
            mask_dims[1] if layout == "NCHW" and len(mask_dims) == 4 else None)
        mask_hw = mask_dims[1:3] if layout == "NHWC" else mask_dims[2:4]
        if len(mask_dims) != 4 or mask_channel != 1 or mask_hw != [size, size] or mask_dims[0] not in (None, 1):
            raise ValueError(f"DFM mask output must match batch-1 {layout} input size {size}, "
                             f"got {mask.shape}")
        if str(getattr(mask, "type", "tensor(float)")) != "tensor(float)":
            raise ValueError(f"DFM mask output must be float32, got {getattr(mask, 'type', None)}")
    mdtype = np.float32
    if morph_in is not None and "float16" in str(getattr(morph_in, "type", "")):
        mdtype = np.float16
    return DFMSignature(
        image_input=img.name, layout=layout, size=int(size),
        morph_input=None if morph_in is None else morph_in.name, morph_dtype=mdtype,
        morph_shape=() if morph_in is None else tuple(1 for _ in morph_in.shape),
        face_output=face, celeb_mask_output=celeb_mask, face_mask_output=face_mask)


def spec_for(sig: DFMSignature, path: str, sidecar: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """A SWAP_MODELS-shaped entry for the contract (roop/swapper_contract.py)."""
    sidecar = sidecar or {}
    template = str(sidecar.get("template", "arcface_128"))
    scale = float(sidecar.get("template_scale", 1.0))
    if scale != 1.0:
        template = f"{template}@{scale:g}"
    return {
        "file": os.path.basename(path), "url": None, "output_size": sig.size,
        # The adapter converts the pipeline's RGB NCHW [0,1] blob to what the DFM takes, so the blob the
        # pipeline builds is the plain [0,1] one; the output it hands back is RGB [0,1] again.
        "mean": [0.0, 0.0, 0.0], "standard_deviation": [1.0, 1.0, 1.0], "denormalize": False,
        "embedding": "none", "template": template, "batch_capable": False,
        "layout": "NCHW", "color_order": "RGB",
    }


class DFMSwapper:
    """One DFM graph. ``run`` maps the pipeline's blob to the swapped face and its mask."""

    def __init__(self, session, sidecar: Optional[Dict[str, Any]] = None):
        self.session = session
        self.signature = inspect(session.get_inputs(), session.get_outputs())
        sidecar = sidecar or {}
        morph_factor = float(sidecar.get("morph_factor", DEFAULT_MORPH))
        if not np.isfinite(morph_factor):
            raise ValueError("DFM morph_factor must be finite")
        self.morph_factor = float(np.clip(morph_factor, 0.0, 1.0))
        self._names = [o.name for o in session.get_outputs()]

    def feed(self, blob: np.ndarray) -> Dict[str, np.ndarray]:
        """blob: [1,3,H,W] float RGB [0,1] (the pipeline's) -> the DFM's feed."""
        x = np.asarray(blob)
        expected = (1, 3, self.signature.size, self.signature.size)
        if x.dtype != np.float32 or x.shape != expected:
            raise ValueError(f"DFM blob must be float32 {expected}, got {x.dtype} {x.shape}")
        if not np.isfinite(x).all() or np.any((x < 0.0) | (x > 1.0)):
            raise ValueError("DFM blob must contain finite RGB values in [0,1]")
        x = x[:, ::-1]                                                # RGB -> BGR
        if self.signature.layout == "NHWC":
            x = x.transpose(0, 2, 3, 1)
        feed = {self.signature.image_input: np.ascontiguousarray(x)}
        if self.signature.morph_input is not None:
            feed[self.signature.morph_input] = np.full(
                self.signature.morph_shape, self.morph_factor, dtype=self.signature.morph_dtype)
        return feed

    def _as_chw(self, a: np.ndarray, channels: int) -> np.ndarray:
        a = np.asarray(a, dtype=np.float32)
        if a.ndim == 4:
            a = a[0]
        if a.ndim == 2:
            return a[None]
        if self.signature.layout == "NHWC" and a.shape[-1] == channels:
            a = a.transpose(2, 0, 1)
        return a

    def run(self, blob: np.ndarray):
        outs = self.session.run(None, self.feed(blob))
        if len(outs) != len(self._names):
            raise ValueError(f"DFM returned {len(outs)} outputs; session exposes {len(self._names)}")
        raw_face = np.asarray(outs[self.signature.face_output])
        expected_face = ((1, self.signature.size, self.signature.size, 3)
                         if self.signature.layout == "NHWC"
                         else (1, 3, self.signature.size, self.signature.size))
        if raw_face.dtype != np.float32 or raw_face.shape != expected_face:
            raise ValueError(f"DFM face output must be float32 {expected_face}, got {raw_face.dtype} {raw_face.shape}")
        if not np.isfinite(raw_face).all():
            raise ValueError("DFM face output contains NaN or Inf; refusing paste")
        face = self._as_chw(raw_face, 3)[::-1]                           # BGR -> RGB
        face = np.clip(face, 0.0, 1.0)
        mask = None
        parts = [outs[i] for i in (self.signature.celeb_mask_output, self.signature.face_mask_output)
                 if i is not None]
        for m in parts:
            m = np.asarray(m)
            expected_mask = ((1, self.signature.size, self.signature.size, 1)
                             if self.signature.layout == "NHWC"
                             else (1, 1, self.signature.size, self.signature.size))
            if m.dtype != np.float32 or m.shape != expected_mask:
                raise ValueError(f"DFM mask output must be float32 {expected_mask}, got {m.dtype} {m.shape}")
            if not np.isfinite(m).all():
                raise ValueError("DFM mask output contains NaN or Inf; refusing paste")
            m = np.clip(self._as_chw(m, 1)[0], 0.0, 1.0)
            mask = m if mask is None else mask * m
        return np.ascontiguousarray(face, dtype=np.float32), mask
