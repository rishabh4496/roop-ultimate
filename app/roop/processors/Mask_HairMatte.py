"""ROI soft hair-strand alpha matting (MatAnyone-E / MatAnyone 2 + GPU guided-trimap fallback).

Strictly ROI-cropped around the head/hairline/bangs/eyebrow/beard boundary band
(never full-frame 4K matting), gated automatically via `roop.vram_governor`.
Composites target hair over swapped skin in linear premultiplied float alpha
with foreground color decontamination so wispy strands sit over swapped skin
without bright or dark cutout halos.
"""
from __future__ import annotations

import os
import threading
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

import roop.globals
from roop import hdr_color, model_integrity, vram_governor
from roop.degrade import swallowed as _swallowed
from roop.processors.frequency_split import guided_filter as _cpu_guided_filter
from roop.typing import Frame

_MATANYONE_E_FILE = "matanyone_e.pth"
_MATANYONE2_FILE = "matanyone2.safetensors"

_HAIR_CLASSES = (17, 18)                               # BiSeNet: hair (17), hat (18)
_FACE_CORE_CLASSES = (1, 2, 3, 4, 5, 10, 11, 12, 13)   # skin, brows, eyes, nose, mouth
_MIN_HAIR_PX = 16
_MAX_ROI_SIDE = 512
_HIGH_VRAM_GB = 10.0
_MATANYONE2_VRAM_GB = 14.0
_MIN_FREE_MB_FOR_NN = 2048.0


def _norm_mode(mode: Optional[str]) -> str:
    if mode is None:
        mode = getattr(roop.globals, "hair_strand_matting", "auto")
    return str(mode or "auto").strip().lower()


def _matanyone_runtime_available() -> bool:
    try:
        import matanyone_e  # noqa: F401
        return True
    except ImportError:
        return False


def _matanyone2_runtime_available() -> bool:
    try:
        import matanyone2  # noqa: F401
        return True
    except ImportError:
        return False


def _resolve_weights(filename: str) -> Optional[str]:
    models_dir = model_integrity.DEFAULT_MODELS_DIR
    candidate = os.path.join(models_dir, filename)
    if os.path.isfile(candidate):
        return candidate
    return None


def select_matting_backend(
    hair_overlap: bool,
    mode: Optional[str] = None,
    device_id: Optional[int] = None,
    weights_path: Optional[str] = None,
    runtime_available: Optional[bool] = None,
) -> str:
    """Choose `'none' | 'matanyone_e' | 'matanyone2' | 'guided_trimap'` via VRAM governor."""
    m = _norm_mode(mode)
    if m in ("0", "off", "false", "no", "none"):
        return "none"
    if m in ("auto", "guided_trimap", "trimap") and not hair_overlap:
        return "none"
    if m in ("guided_trimap", "trimap"):
        return "guided_trimap"

    dev = int(getattr(roop.globals, "cuda_device_id", 0) or 0) if device_id is None else int(device_id)
    reading = vram_governor.query_vram_mb(dev)
    if reading is None:
        return "guided_trimap"

    free_mb, _used_mb, total_mb = reading
    total_gb = float(total_mb) / 1024.0
    plan = vram_governor.current_plan()
    effective_free_mb = min(float(free_mb), float(plan.headroom_mb)) if plan is not None else float(free_mb)

    env_model = os.environ.get("ROOP_HAIR_MATTING_MODEL", "").strip().lower()
    want_v2 = (m == "matanyone2") or (env_model == "matanyone2")
    if want_v2 and total_gb >= _MATANYONE2_VRAM_GB and effective_free_mb >= _MIN_FREE_MB_FOR_NN:
        w2 = weights_path if (weights_path and os.path.isfile(weights_path)) else _resolve_weights(_MATANYONE2_FILE)
        if w2 and _matanyone2_runtime_available():
            return "matanyone2"

    if total_gb >= _HIGH_VRAM_GB and effective_free_mb >= _MIN_FREE_MB_FOR_NN:
        has_weights = bool(weights_path and os.path.isfile(weights_path)) or (_resolve_weights(_MATANYONE_E_FILE) is not None)
        if has_weights:
            has_runtime = _matanyone_runtime_available() if runtime_available is None else bool(runtime_available)
            if has_runtime:
                return "matanyone_e"
    return "guided_trimap"


def _fit_2d(arr: np.ndarray, shape: Tuple[int, int], interp: int) -> np.ndarray:
    a = np.squeeze(np.asarray(arr))
    if a.ndim == 3:
        a = a[..., 0]
    if a.shape[:2] != shape:
        a = cv2.resize(a, (shape[1], shape[0]), interpolation=interp)
    return a


def _hair_face_masks(
    shape: Tuple[int, int],
    labels: Optional[np.ndarray] = None,
    xseg_keep: Optional[np.ndarray] = None,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    """Return `(hair_prob, face_prob, band_mask)` at `shape`, or `(None, None, None)`."""
    h, w = int(shape[0]), int(shape[1])
    if h < 8 or w < 8:
        return None, None, None

    hair_prob = None
    face_prob = None
    if labels is not None:
        lbl = _fit_2d(labels, (h, w), cv2.INTER_NEAREST)
        hair_bin = np.isin(lbl, _HAIR_CLASSES)
        face_bin = np.isin(lbl, _FACE_CORE_CLASSES)
        if int(hair_bin.sum()) >= _MIN_HAIR_PX and int(face_bin.sum()) >= _MIN_HAIR_PX:
            hair_prob = hair_bin.astype(np.float32)
            face_prob = face_bin.astype(np.float32)

    xseg_f = None
    if xseg_keep is not None:
        xseg_f = np.clip(_fit_2d(xseg_keep, (h, w), cv2.INTER_LINEAR).astype(np.float32), 0.0, 1.0)
        if hair_prob is None:
            hair_bin = xseg_f > 0.5
            face_bin = xseg_f < 0.5
            if int(hair_bin.sum()) < _MIN_HAIR_PX or int(face_bin.sum()) < _MIN_HAIR_PX:
                return None, None, None
            hair_prob = xseg_f
            face_prob = 1.0 - xseg_f

    if hair_prob is None or face_prob is None:
        return None, None, None

    r = max(3, int(round(min(h, w) * 0.035)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    h_u8 = (hair_prob > 0.5).astype(np.uint8)
    f_u8 = (face_prob > 0.5).astype(np.uint8)
    band = (cv2.dilate(h_u8, k) > 0) & (cv2.dilate(f_u8, k) > 0)
    if xseg_f is not None:
        soft_band = (xseg_f > 0.05) & (xseg_f < 0.95)
        band = band | (soft_band & (cv2.dilate(h_u8, k) > 0))
    if int(band.sum()) < 8:
        return None, None, None
    return hair_prob, face_prob, band


def detect_hair_overlap(
    labels: Optional[np.ndarray] = None,
    xseg_keep: Optional[np.ndarray] = None,
    shape: Optional[Tuple[int, int]] = None,
) -> bool:
    """Fast check whether hair overlaps the face/brow/beard boundary."""
    if labels is None and xseg_keep is None:
        return False
    if shape is None:
        ref = labels if labels is not None else xseg_keep
        shape = ref.shape[:2]
    _, _, band = _hair_face_masks(shape, labels=labels, xseg_keep=xseg_keep)
    return band is not None


def compute_hairline_roi(
    shape: Tuple[int, int],
    labels: Optional[np.ndarray] = None,
    xseg_keep: Optional[np.ndarray] = None,
    pad: Optional[int] = None,
) -> Optional[Tuple[int, int, int, int]]:
    """Padded `(x0, y0, x1, y1)` ROI tightly bounding the hairline/beard boundary band."""
    h, w = int(shape[0]), int(shape[1])
    _, _, band = _hair_face_masks((h, w), labels=labels, xseg_keep=xseg_keep)
    if band is None:
        return None
    ys, xs = np.nonzero(band)
    p = max(8, int(round(min(h, w) * 0.05))) if pad is None else max(0, int(pad))
    x0 = max(0, int(xs.min()) - p)
    y0 = max(0, int(ys.min()) - p)
    x1 = min(w, int(xs.max()) + 1 + p)
    y1 = min(h, int(ys.max()) + 1 + p)
    if (x1 - x0) < 8 or (y1 - y0) < 8:
        return None
    return x0, y0, x1, y1


def build_hair_trimap(
    roi_shape: Tuple[int, int],
    labels_roi: Optional[np.ndarray] = None,
    xseg_roi: Optional[np.ndarray] = None,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Return `(fg_hair, bg_face, unknown_band, seed_alpha)` inside one ROI."""
    hair_prob, face_prob, band = _hair_face_masks(roi_shape, labels=labels_roi, xseg_keep=xseg_roi)
    if band is None:
        return None
    fg = (hair_prob > 0.5) & (~band)
    bg = (face_prob > 0.5) & (~band)
    seed = np.where(fg, 1.0, np.where(bg, 0.0, 0.5)).astype(np.float32)
    return fg, bg, band, seed


def _guided_filter_roi(
    image: np.ndarray,
    guide: np.ndarray,
    passes,
) -> np.ndarray:
    """Run the ROI filters on one device, returning only the final matte to the compositor."""
    try:
        import torch
        import torch.nn.functional as F
        if torch.cuda.is_available():
            dev = torch.device("cuda", int(getattr(roop.globals, "cuda_device_id", 0) or 0))
            img_t = torch.from_numpy(np.ascontiguousarray(image, np.float32)).to(dev)[None, None]
            g_t = torch.from_numpy(np.ascontiguousarray(guide, np.float32)).to(dev)[None, None]
            for radius, eps in passes:
                r = max(1, int(radius))
                k = 2 * r + 1

                def _box(x: "torch.Tensor") -> "torch.Tensor":
                    xp = F.pad(x, (r, r, r, r), mode="reflect")
                    return F.avg_pool2d(xp, kernel_size=k, stride=1)

                mean_g = _box(g_t)
                var_g = torch.clamp(_box(g_t * g_t) - mean_g * mean_g, min=0.0)
                mean_i = _box(img_t)
                cov = _box(g_t * img_t) - mean_g * mean_i
                a = cov / (var_g + float(eps) + 1e-6)
                b = mean_i - a * mean_g
                img_t = (_box(a) * g_t + _box(b)).clamp(0.0, 1.0)
            return img_t[0, 0].detach().cpu().numpy()
    except Exception as exc:
        _swallowed("Mask_HairMatte.guided_filter_roi", exc, "CPU guided filter fallback")
    for radius, eps in passes:
        image = np.clip(_cpu_guided_filter(image, radius=radius, eps=eps, guide=guide), 0.0, 1.0)
    return image


def _guided_trimap_matte(
    roi_bgr: np.ndarray,
    fg: np.ndarray,
    bg: np.ndarray,
    unknown: np.ndarray,
    seed: np.ndarray,
) -> np.ndarray:
    """Produce continuous `(0, 1)` strand alpha in the ROI boundary band via guided matting."""
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    r_coarse = max(3, int(round(min(roi_bgr.shape[:2]) * 0.045)))
    r_fine = max(2, r_coarse // 2)
    q_fine = _guided_filter_roi(seed, gray, ((r_coarse, 1.5e-3), (r_fine, 5e-4)))
    # Local linear contrast stretch along strands inside the unknown band.
    alpha = np.where(fg, 1.0, np.where(bg, 0.0, q_fine)).astype(np.float32)
    if np.any(unknown):
        band_vals = alpha[unknown]
        # Preserve soft fractional transitions without collapsing to binary.
        alpha[unknown] = np.clip(band_vals, 0.0, 1.0)
    return np.clip(alpha, 0.0, 1.0).astype(np.float32)


def composite_hair_over_skin(
    swapped_bgr: np.ndarray,
    target_bgr: np.ndarray,
    hair_alpha: Optional[np.ndarray],
    roi_box: Optional[Tuple[int, int, int, int]] = None,
    headroom: float = 1.0,
) -> np.ndarray:
    """Composite target hair over swapped skin in linear premultiplied float alpha.

    Uses foreground color decontamination inside `(0, 1)` hair-strand pixels so
    wispy semi-transparent strands sit cleanly over swapped skin with zero
    bright/dark cutout halos.
    """
    if hair_alpha is None or swapped_bgr is None or target_bgr is None:
        return swapped_bgr
    h, w = swapped_bgr.shape[:2]
    if roi_box is not None:
        x0, y0, x1, y1 = [int(v) for v in roi_box]
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(w, x1), min(h, y1)
        if x1 <= x0 or y1 <= y0:
            return swapped_bgr
        out = swapped_bgr.copy()
        out[y0:y1, x0:x1] = composite_hair_over_skin(
            swapped_bgr[y0:y1, x0:x1], target_bgr[y0:y1, x0:x1],
            hair_alpha, roi_box=None, headroom=headroom)
        return out

    alpha = np.clip(np.squeeze(np.asarray(hair_alpha, dtype=np.float32)), 0.0, 1.0)
    if alpha.shape[:2] != (h, w):
        alpha = cv2.resize(alpha, (w, h), interpolation=cv2.INTER_LINEAR)
    if float(alpha.max()) <= 1e-4:
        return swapped_bgr

    tgt = target_bgr if target_bgr.shape[:2] == (h, w) else cv2.resize(
        target_bgr, (w, h), interpolation=cv2.INTER_LINEAR)
    fg_lin = hdr_color.view_to_linear(tgt, headroom).astype(np.float32)
    bg_lin = hdr_color.view_to_linear(swapped_bgr, headroom).astype(np.float32)

    # Decontaminate original forehead background bleed on semi-transparent strand pixels.
    semi = (alpha > 0.02) & (alpha < 0.96)
    if np.any(semi):
        def_bg = (alpha < 0.15).astype(np.float32)
        sigma = max(2.0, min(h, w) * 0.03)
        bg_w = cv2.GaussianBlur(def_bg, (0, 0), sigma)
        local_bg = cv2.GaussianBlur(fg_lin * def_bg[..., None], (0, 0), sigma)
        valid_bg = semi & (bg_w > 0.05)
        if np.any(valid_bg):
            est_bg = local_bg / np.maximum(bg_w[..., None], 1e-4)
            a3_safe = np.maximum(alpha[..., None], 0.18)
            decontam = np.clip((fg_lin - (1.0 - alpha[..., None]) * est_bg) / a3_safe,
                               0.0, max(1.0, float(headroom)))
            blend_w = np.where(valid_bg, 1.0 - np.clip((alpha - 0.5) / 0.46, 0.0, 1.0), 0.0)[..., None]
            fg_lin = fg_lin * (1.0 - blend_w) + decontam * blend_w

    a3 = alpha[..., None]
    fg_premul = fg_lin * a3
    out_lin = fg_premul + bg_lin * (1.0 - a3)
    out_view = hdr_color.linear_to_view(out_lin, headroom)
    return np.clip(np.rint(out_view), 0, 255).astype(np.uint8)


class _TrackHairMemory:
    """Sparse per-track temporal memory, flushed on scene_detector cuts."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._tracks: Dict[Any, Dict[str, Any]] = {}

    def get(self, track_id: Any) -> Optional[Dict[str, Any]]:
        if track_id is None:
            return None
        with self._lock:
            return self._tracks.get(track_id)

    def put(self, track_id: Any, state: Dict[str, Any]) -> None:
        if track_id is None:
            return
        with self._lock:
            if len(self._tracks) > 64:
                self._tracks.clear()
            self._tracks[track_id] = state

    def reset(self, track_id: Any = None) -> None:
        with self._lock:
            if track_id is None:
                for st in self._tracks.values():
                    core = st.get("core")
                    if core is not None and hasattr(core, "clear_memory"):
                        try:
                            core.clear_memory()
                        except Exception as exc:
                            _swallowed("Mask_HairMatte.reset_core", exc)
                self._tracks.clear()
            else:
                st = self._tracks.pop(track_id, None)
                if st and st.get("core") is not None and hasattr(st["core"], "clear_memory"):
                    try:
                        st["core"].clear_memory()
                    except Exception as exc:
                        _swallowed("Mask_HairMatte.reset_track_core", exc)


class Mask_HairMatte:
    """ROI hair-strand alpha matte processor (`MatAnyone-E` / GPU guided-trimap fallback)."""

    plugin_options: dict = None
    processorname = "mask_hairmatte"
    type = "mask"

    def __init__(self) -> None:
        self._memory = _TrackHairMemory()
        self._model_lock = threading.Lock()
        self._matanyone_net = None
        self._matanyone_kind: Optional[str] = None
        self._weights_path: Optional[str] = None

    def Initialize(self, plugin_options: dict) -> None:
        self.plugin_options = plugin_options
        # Try non-blocking optional integrity verification when weights already exist;
        # download occurs cleanly on explicit provisioning or first high-VRAM init.
        self._weights_path = _resolve_weights(_MATANYONE_E_FILE)

    def reset_temporal_memory(self, track_id: Any = None) -> None:
        """Reset sparse temporal memory (called on `scene_detector.py` cuts)."""
        self._memory.reset(track_id)

    def _ensure_matanyone_model(self, kind: str) -> Optional[Any]:
        with self._model_lock:
            if self._matanyone_net is not None and self._matanyone_kind == kind:
                return self._matanyone_net
            try:
                import torch
                if kind == "matanyone2":
                    from matanyone2 import MatAnyone2
                    net = MatAnyone2.from_pretrained("PeiqingYang/MatAnyone2")
                else:
                    from hydra import compose, initialize_config_dir
                    from matanyone_e import __file__ as package_file
                    from matanyone_e.model.matanyone_e import MatAnyoneE

                    w = self._weights_path or model_integrity.ensure_optional_model(_MATANYONE_E_FILE, download=True)
                    if not w or not os.path.isfile(w):
                        return None
                    self._weights_path = w
                    dev = torch.device("cuda", int(getattr(roop.globals, "cuda_device_id", 0) or 0))
                    # Scope Hydra initialization so later jobs can load the model again.
                    config_dir = os.path.join(os.path.dirname(package_file), "config")
                    with initialize_config_dir(version_base="1.3", config_dir=config_dir):
                        cfg = compose(config_name="eval_matanyone_config")
                    net = MatAnyoneE(cfg, single_object=True)
                    net.load_state_dict(torch.load(w, map_location="cpu", weights_only=True), strict=True)
                    net.to(dev)
                net.eval()
                self._matanyone_net = net
                self._matanyone_kind = kind
                return net
            except Exception as exc:
                _swallowed("Mask_HairMatte._ensure_matanyone_model", exc, "falling back to guided_trimap")
                return None

    def _run_matanyone_roi(
        self,
        kind: str,
        roi_bgr: np.ndarray,
        seed_alpha: np.ndarray,
        track_id: Any,
        frame_idx: Optional[int],
    ) -> Optional[np.ndarray]:
        net = self._ensure_matanyone_model(kind)
        if net is None:
            return None
        try:
            import torch
            is_video = (frame_idx is not None) and (track_id is not None)
            state = self._memory.get(track_id) if is_video else None
            need_seed = (
                state is None
                or state.get("core") is None
                or state.get("kind") != kind
                or (frame_idx is not None and state.get("last_frame", -10) > int(frame_idx))
                or (frame_idx is not None and int(frame_idx) - int(state.get("last_frame", int(frame_idx))) > 8)
            )
            if need_seed:
                if kind == "matanyone2":
                    from matanyone2 import InferenceCore
                    core = InferenceCore(net, cfg=getattr(net, "cfg", None))
                else:
                    from matanyone_e.inference.inference_core import InferenceCore
                    core = InferenceCore(net, device=next(net.parameters()).device)
            else:
                core = state["core"]

            rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            img_t = torch.from_numpy(np.transpose(rgb, (2, 0, 1))).to(core.device)
            with torch.inference_mode(), torch.amp.autocast(
                    "cuda", dtype=torch.float16, enabled=torch.device(core.device).type == "cuda"):
                if need_seed:
                    mask_t = torch.from_numpy((seed_alpha > 0.5).astype(np.float32) * 255.0).to(core.device)
                    core.step(img_t, mask_t, objects=[1])
                    prob = core.step(img_t, first_frame_pred=True)
                else:
                    prob = core.step(img_t)
                matte = core.output_prob_to_mask(prob)
            alpha = matte.detach().float().cpu().numpy().squeeze()
            if alpha.ndim != 2 or not np.isfinite(alpha).all():
                raise ValueError("matting model returned invalid alpha")
            alpha = np.clip(alpha, 0.0, 1.0)
            if alpha.shape[:2] != roi_bgr.shape[:2]:
                alpha = cv2.resize(alpha, (roi_bgr.shape[1], roi_bgr.shape[0]), interpolation=cv2.INTER_LINEAR)
            if is_video:
                self._memory.put(track_id, {"core": core, "kind": kind, "last_frame": int(frame_idx)})
            return alpha
        except Exception as exc:
            if frame_idx is not None and track_id is not None:
                self.reset_temporal_memory(track_id)
            _swallowed("Mask_HairMatte._run_matanyone_roi", exc, "falling back to guided_trimap")
            return None

    def compute_roi_alpha(
        self,
        plate_crop: np.ndarray,
        labels: Optional[np.ndarray] = None,
        xseg_keep: Optional[np.ndarray] = None,
        *,
        track_id: Any = None,
        frame_idx: Optional[int] = None,
        mode: Optional[str] = None,
        cut: bool = False,
    ) -> Tuple[Optional[np.ndarray], Optional[Tuple[int, int, int, int]], str]:
        """Compute ROI-only hair-strand alpha `[0, 1]` (`1` = target hair, `0` = swapped skin).

        Returns `(alpha_roi, (x0, y0, x1, y1), backend_used)`. Returns `(None, None, 'none')`
        when disabled or when no hair/face overlap is detected.
        """
        if cut:
            self.reset_temporal_memory(track_id)
        if plate_crop is None or getattr(plate_crop, "size", 0) == 0:
            return None, None, "none"

        h, w = plate_crop.shape[:2]
        roi = compute_hairline_roi((h, w), labels=labels, xseg_keep=xseg_keep)
        backend = select_matting_backend(
            hair_overlap=(roi is not None), mode=mode, weights_path=self._weights_path)
        if backend == "none" or roi is None:
            return None, None, "none"

        x0, y0, x1, y1 = roi
        roi_bgr = plate_crop[y0:y1, x0:x1]
        rh, rw = roi_bgr.shape[:2]
        # Bound internal matting resolution on large inputs (never full-frame 4K).
        scale = min(1.0, float(_MAX_ROI_SIDE) / float(max(rh, rw)))
        if scale < 1.0:
            wh = (max(8, int(round(rw * scale))), max(8, int(round(rh * scale))))
            work_bgr = cv2.resize(roi_bgr, wh, interpolation=cv2.INTER_AREA)
        else:
            work_bgr = roi_bgr
        wh_shape = work_bgr.shape[:2]

        lbl_roi = None
        if labels is not None:
            lbl_full = _fit_2d(labels, (h, w), cv2.INTER_NEAREST)
            lbl_roi = lbl_full[y0:y1, x0:x1]
            if lbl_roi.shape[:2] != wh_shape:
                lbl_roi = cv2.resize(lbl_roi, (wh_shape[1], wh_shape[0]), interpolation=cv2.INTER_NEAREST)

        xseg_roi = None
        if xseg_keep is not None:
            xseg_full = _fit_2d(xseg_keep, (h, w), cv2.INTER_LINEAR)
            xseg_roi = xseg_full[y0:y1, x0:x1]
            if xseg_roi.shape[:2] != wh_shape:
                xseg_roi = cv2.resize(xseg_roi, (wh_shape[1], wh_shape[0]), interpolation=cv2.INTER_LINEAR)

        trimap = build_hair_trimap(wh_shape, labels_roi=lbl_roi, xseg_roi=xseg_roi)
        if trimap is None:
            return None, None, "none"
        fg, bg, unknown, seed = trimap

        alpha_work = None
        used_backend = backend
        if backend in ("matanyone_e", "matanyone2"):
            alpha_work = self._run_matanyone_roi(backend, work_bgr, seed, track_id, frame_idx)
            if alpha_work is None:
                used_backend = "guided_trimap"

        if alpha_work is None:
            alpha_work = _guided_trimap_matte(work_bgr, fg, bg, unknown, seed)
            used_backend = "guided_trimap"

        alpha_roi = (cv2.resize(alpha_work, (rw, rh), interpolation=cv2.INTER_LINEAR)
                     if alpha_work.shape[:2] != (rh, rw) else alpha_work)
        alpha_roi = np.clip(alpha_roi, 0.0, 1.0).astype(np.float32)

        # Sparse temporal stabilization on video frames (Single Image mode when frame_idx is None).
        if used_backend == "guided_trimap" and frame_idx is not None and track_id is not None:
            prev = self._memory.get(track_id)
            luma = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
            if (prev is not None
                    and prev.get("kind") == "guided_trimap"
                    and prev.get("last_frame") is not None
                    and 0 < int(frame_idx) - int(prev["last_frame"]) <= 3
                    and prev.get("alpha") is not None
                    and prev["alpha"].shape == alpha_roi.shape
                    and prev.get("luma") is not None):
                diff = np.abs(luma - prev["luma"])
                stable = diff < 0.08
                alpha_roi = np.where(stable, 0.75 * alpha_roi + 0.25 * prev["alpha"], alpha_roi).astype(np.float32)
            self._memory.put(track_id, {
                "kind": "guided_trimap",
                "last_frame": int(frame_idx),
                "alpha": alpha_roi.copy(),
                "luma": luma,
            })

        return alpha_roi, (x0, y0, x1, y1), used_backend

    def Run(
        self,
        img1: Frame,
        keywords: str = "",
        *,
        labels: Optional[np.ndarray] = None,
        xseg_keep: Optional[np.ndarray] = None,
        track_id: Any = None,
        frame_idx: Optional[int] = None,
    ) -> Frame:
        """Mask processor interface returning full-crop float32 mask (`1.0` = keep original hair)."""
        if img1 is None or getattr(img1, "size", 0) == 0:
            return np.zeros((1, 1), dtype=np.float32)
        alpha_roi, roi_box, _ = self.compute_roi_alpha(
            img1, labels=labels, xseg_keep=xseg_keep, track_id=track_id, frame_idx=frame_idx)
        out = np.zeros(img1.shape[:2], dtype=np.float32)
        if alpha_roi is not None and roi_box is not None:
            x0, y0, x1, y1 = roi_box
            out[y0:y1, x0:x1] = alpha_roi
        return out

    def Release(self) -> None:
        self._memory.reset()
        with self._model_lock:
            self._matanyone_net = None
            self._matanyone_kind = None


def apply_hair_matting_crop(
    swapped_bgr: np.ndarray,
    plate_bgr: np.ndarray,
    *,
    labels: Optional[np.ndarray] = None,
    xseg_keep: Optional[np.ndarray] = None,
    matte_engine: Optional[Mask_HairMatte] = None,
    track_id: Any = None,
    frame_idx: Optional[int] = None,
    mode: Optional[str] = None,
    headroom: float = 1.0,
    cut: bool = False,
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[Tuple[int, int, int, int]]]:
    """Run ROI hair matting and composite target hair over swapped skin in linear premul alpha."""
    if _norm_mode(mode) in ("0", "off", "false", "no", "none"):
        return swapped_bgr, None, None
    engine = matte_engine or Mask_HairMatte()
    alpha_roi, roi_box, _ = engine.compute_roi_alpha(
        plate_bgr, labels=labels, xseg_keep=xseg_keep,
        track_id=track_id, frame_idx=frame_idx, mode=mode, cut=cut)
    if alpha_roi is None or roi_box is None:
        return swapped_bgr, None, None
    composited = composite_hair_over_skin(
        swapped_bgr, plate_bgr, alpha_roi, roi_box=roi_box, headroom=headroom)
    return composited, alpha_roi, roi_box
