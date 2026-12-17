"""Preview diagnostics: the mattes and the identity decision the preview swap ACTUALLY used.

React UI 2.0's Diagnostic View (Stage 6) asks `/api/preview` for `diagnostics: true` and reads the answer from `preview_diagnostics`
(the response's `diagnostics` key is the selection echo's, api.py `_selection_response_fields`). The API then
installs a `DiagnosticSink` on `roop.globals.preview_diagnostics` for the length of that one
`live_swap`, and `ProcessMgr.process_face` records each face it paints into it, at the point the
paste reads the matte. Nothing is recomputed afterwards, so the overlay cannot disagree with the
pixels: what is green is what was pasted.

The sink is None everywhere else (renders, ordinary previews), so the hook in `process_face` is one
attribute read per face.

Layers, all in the Stage 4 256-pixel aligned grid (`roop.mask_engine.SIZE`), warped back to the frame:

- ``alpha``    the final swap weight the compositor used: Stage 4's ``final_alpha`` (XSeg visibility
  x BiSeNet semantic x landmark boundary), times the keep layer, with roto inclusions and the manual
  brush already applied. Drawn GREEN.
- ``carve``    where XSeg's occlusion took face away inside the boundary: ``boundary * (1 - xseg)``.
  Drawn RED.
- ``preserve`` where the parser kept plate regions (hair / glasses / inner mouth ...) inside the
  boundary: ``boundary * (1 - semantic)``. Drawn BLUE.
- ``brush``    the manual paint / erase canvas (keep-original weight). Drawn YELLOW.

Only the hybrid compositor (RealityUX with ``compositing_mode`` != ``legacy``) builds these layers;
faces painted by another mask path are still reported for the HUD, with ``layers: false``.
"""
from __future__ import annotations

import base64
from dataclasses import dataclass, field
from typing import Any, List, Optional

import numpy as np

#: (B, G, R) per layer, as cv2 draws; alpha comes from the layer weight.
COLORS = {
    'alpha': (0, 200, 0),
    'carve': (0, 0, 230),
    'preserve': (230, 60, 0),
    'brush': (0, 220, 255),
    'silhouette': (220, 255, 0),          # cyan/emerald 3D silhouette contour
    'self_occlusion': (180, 40, 255),     # magenta/crimson self-occlusion heatmap
    'hair_matte': (245, 110, 210),        # violet soft hair alpha matte
    'flow_disocclusion': (0, 150, 255),   # amber flow disocclusion map
    'overlap_ownership': (60, 220, 110),  # emerald default face territory
}
#: Distinct per-face palette for overlap_ownership when multiple faces interact.
OVERLAP_PALETTE = (
    (60, 220, 110),
    (255, 150, 50),
    (80, 170, 255),
    (220, 90, 240),
    (0, 220, 240),
)
#: Opacity a fully weighted pixel gets in the overlay PNG.
LAYER_OPACITY = {
    'alpha': 0.45, 'carve': 0.85, 'preserve': 0.85, 'brush': 0.85,
    'silhouette': 0.85, 'self_occlusion': 0.75, 'hair_matte': 0.80,
    'flow_disocclusion': 0.80, 'overlap_ownership': 0.55,
}
DIAGNOSTIC_MODES = (
    'off', 'matte', 'silhouette', 'self_occlusion',
    'hair_matte', 'flow_disocclusion', 'overlap_ownership',
)

LOCK_ACQUIRED = 'ACQUIRED'
LOCK_HELD = 'HELD'
LOCK_GRACE = 'GRACE'
LOCK_OUT = 'OUT'
LOCK_UNGATED = 'UNGATED'
LOCK_NOT_SWAPPED = 'NOT_SWAPPED'


@dataclass
class FaceRecord:
    source_index: int
    bbox: List[float]
    kps_used: Optional[List[List[float]]]
    track_id: Optional[int]
    distance: Optional[float]                    # the identity gate's distance (None: no gate / unknown)
    source_distance: Optional[float]             # cosine distance to the source face (information only)
    gated: bool
    synthetic: bool
    rotated: bool
    matrix: Optional[np.ndarray] = None          # frame -> 256 grid
    layers: dict = field(default_factory=dict)  # name -> float32 (256, 256)


class DiagnosticSink:
    def __init__(self, mode: str = 'off'):
        self.faces: List[FaceRecord] = []
        self.mode: str = str(mode or 'off').strip().lower()

    def record(self, *, source_index, target_face, source_embedding, matrix=None,
               bundle=None, alpha=None, brush=None, rotation_action=None,
               gate_distance=None, gated=False,
               geometry=None, hair_alpha=None, crop_shape=None,
               flow_disocclusion=None, overlap_mask=None):
        """Called by ProcessMgr.process_face once per painted face. Never raises."""
        try:
            from roop.identity_manager import cosine_distance
            emb = getattr(target_face, 'embedding', None)
            src_dist = (cosine_distance(emb, source_embedding)
                        if emb is not None and source_embedding is not None else None)
            kps = getattr(target_face, 'kps', None)
            get = target_face.get if isinstance(target_face, dict) else (lambda k, d=None: d)
            tid = get('_track_id')
            if tid is None:
                tid = get('_stage2_track')
            synthetic = bool(get('_interpolated') or get('_coasted') or get('_occlusion_carry'))
            rec = FaceRecord(
                source_index=int(source_index),
                bbox=[float(v) for v in np.asarray(target_face.bbox).reshape(-1)[:4]],
                kps_used=np.asarray(kps, dtype=float).reshape(-1, 2).tolist() if kps is not None else None,
                track_id=int(tid) if tid is not None else None,
                distance=None if gate_distance is None else float(gate_distance),
                source_distance=src_dist,
                gated=bool(gated),
                synthetic=synthetic,
                rotated=rotation_action is not None,
            )
            if matrix is not None and rotation_action is None:
                from roop.mask_engine import SIZE as _S4, fit_mask
                rec.matrix = np.asarray(matrix, dtype=np.float64)
                if bundle is not None:
                    boundary = bundle.boundary
                    rec.layers = {
                        'alpha': fit_mask(alpha if alpha is not None else bundle.final_alpha),
                        'carve': np.clip(boundary * (1.0 - bundle.xseg), 0.0, 1.0),
                        'preserve': np.clip(boundary * (1.0 - bundle.semantic), 0.0, 1.0),
                    }
                    if brush is not None:
                        rec.layers['brush'] = fit_mask(brush)
                if geometry is not None:
                    sil = getattr(geometry, 'silhouette_mask', None)
                    if sil is not None:
                        sil_f = fit_mask((np.asarray(sil, np.float32) > 0).astype(np.float32))
                        # Extract crisp contour ring + gentle interior fill for silhouette visibility
                        padded = np.pad(sil_f > 0.5, 2, mode='constant')
                        edge = (
                            padded[2:-2, 2:-2]
                            & ~(padded[:-4, 2:-2] & padded[4:, 2:-2] & padded[2:-2, :-4] & padded[2:-2, 4:])
                        )
                        rec.layers['silhouette'] = np.where(edge, 1.0, sil_f * 0.18).astype(np.float32)
                    occ = getattr(geometry, 'self_occlusion_mask', None)
                    if occ is not None:
                        rec.layers['self_occlusion'] = np.clip(fit_mask(occ), 0.0, 1.0)
                if hair_alpha is not None and isinstance(hair_alpha, (tuple, list)) and len(hair_alpha) == 2:
                    ha_roi, ha_box = hair_alpha
                    if ha_roi is not None and ha_box is not None:
                        import cv2
                        ch, cw = (crop_shape[:2] if crop_shape else (_S4, _S4))
                        x0 = max(0, int(round(ha_box[0] * _S4 / float(max(1, cw)))))
                        y0 = max(0, int(round(ha_box[1] * _S4 / float(max(1, ch)))))
                        x1 = min(_S4, int(round(ha_box[2] * _S4 / float(max(1, cw)))))
                        y1 = min(_S4, int(round(ha_box[3] * _S4 / float(max(1, ch)))))
                        if x1 > x0 and y1 > y0:
                            hm = np.zeros((_S4, _S4), np.float32)
                            resized = cv2.resize(np.asarray(ha_roi, np.float32), (x1 - x0, y1 - y0),
                                                 interpolation=cv2.INTER_LINEAR)
                            hm[y0:y1, x0:x1] = np.clip(1.0 - resized, 0.0, 1.0)
                            rec.layers['hair_matte'] = hm
                if flow_disocclusion is not None:
                    rec.layers['flow_disocclusion'] = np.clip(fit_mask(flow_disocclusion), 0.0, 1.0)
                elif bundle is not None:
                    rec.layers['flow_disocclusion'] = np.clip(
                        bundle.boundary * (1.0 - np.minimum(bundle.xseg, bundle.semantic)), 0.0, 1.0)
                if overlap_mask is not None:
                    rec.layers['overlap_ownership'] = np.clip(fit_mask(overlap_mask), 0.0, 1.0)
                elif bundle is not None:
                    rec.layers['overlap_ownership'] = np.clip(fit_mask(bundle.boundary), 0.0, 1.0)
            self.faces.append(rec)
        except Exception as exc:  # a diagnostic must never break the swap it watches
            print(f"[Diagnostics] face record skipped: {type(exc).__name__}: {exc}", flush=True)


def source_embedding(faceset) -> Optional[np.ndarray]:
    """The identity a FaceSet is matched by: its mean, else its first face."""
    if faceset is None:
        return None
    emb = getattr(faceset, 'mean_embedding', None)
    if emb is not None:
        return emb
    faces = getattr(faceset, 'faces', None) or []
    return getattr(faces[0], 'embedding', None) if faces else None


def _layers_for_mode(mode: Optional[str]) -> tuple:
    m = str(mode or 'matte').strip().lower()
    if m in ('silhouette', 'self_occlusion', 'hair_matte', 'flow_disocclusion', 'overlap_ownership'):
        return (m,)
    if m == 'all':
        return ('alpha', 'preserve', 'carve', 'brush', 'silhouette', 'hair_matte')
    return ('alpha', 'preserve', 'carve', 'brush')


def overlay_rgba(sink: DiagnosticSink, frame_shape, mode: Optional[str] = None) -> Optional[np.ndarray]:
    """BGRA uint8 frame-size overlay of every recorded face's layers; None when no face has layers."""
    import cv2

    active_mode = (mode if mode is not None else getattr(sink, 'mode', 'matte')) or 'matte'
    if str(active_mode).strip().lower() == 'off' and mode is not None:
        return None
    layer_names = _layers_for_mode('matte' if str(active_mode).strip().lower() == 'off' else active_mode)
    h, w = int(frame_shape[0]), int(frame_shape[1])
    acc = np.zeros((h, w, 3), np.float32)
    opacity = np.zeros((h, w), np.float32)
    drew = False
    # Green under the rest, so a carve or a preserved region reads on top of the swap area.
    for name in layer_names:
        for face_idx, rec in enumerate(sink.faces):
            layer = rec.layers.get(name)
            if layer is None or rec.matrix is None:
                continue
            inv = cv2.invertAffineTransform(rec.matrix)
            full = cv2.warpAffine(layer.astype(np.float32), inv, (w, h), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            a = np.clip(full, 0.0, 1.0) * LAYER_OPACITY[name]
            if not np.any(a > 0.004):
                continue
            drew = True
            bgr_color = (
                OVERLAP_PALETTE[face_idx % len(OVERLAP_PALETTE)]
                if name == 'overlap_ownership' else COLORS[name]
            )
            color = np.asarray(bgr_color, np.float32)
            acc = acc * (1.0 - a[..., None]) + color * a[..., None]
            opacity = opacity + a * (1.0 - opacity)
    if not drew:
        return None
    safe = np.maximum(opacity, 1e-6)[..., None]
    bgr = np.where(opacity[..., None] > 0, acc / safe, 0.0)
    out = np.dstack([np.clip(bgr, 0, 255), np.clip(opacity * 255.0, 0, 255)]).astype(np.uint8)
    return out


def overlay_dataurl(sink: DiagnosticSink, frame_shape, mode: Optional[str] = None) -> Optional[str]:
    import cv2

    img = overlay_rgba(sink, frame_shape, mode=mode)
    if img is None:
        return None
    ok, buf = cv2.imencode('.png', img)
    if not ok:
        return None
    return 'data:image/png;base64,' + base64.b64encode(buf.tobytes()).decode('ascii')


def lock_state(distance, acquire, hold, synthetic=False, gated=True) -> str:
    """The identity gate's verdict for a painted face, in the gate's own distances.

    The distance is the GATE's: the face against the closest captured angle of the selected
    person bound to its source (not against the source photo, which is another person).
    ACQUIRED: within the match threshold (`max_face_distance`); HELD: past it but within the
    hold distance a bound track keeps (`track_hold_distance`); GRACE: a gap-filled / coasted /
    occlusion-carried face, painted on its track's custody rather than its own embedding;
    UNGATED: a mode with no identity gate (all faces / all input); OUT: gated but past both
    (painted by the track's custody), or the distance was not computable.
    """
    if synthetic:
        return LOCK_GRACE
    if not gated:
        return LOCK_UNGATED
    if distance is None:
        return LOCK_OUT
    if distance <= float(acquire):
        return LOCK_ACQUIRED
    if float(hold) > float(acquire) and distance <= float(hold):
        return LOCK_HELD
    return LOCK_OUT


def _iou(a, b) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    iw = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    ih = max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    union = max(1e-6, (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter)
    return inter / union


def hud(sink: DiagnosticSink, detected_boxes, detected_kps, person_ids, *, acquire, hold) -> list:
    """One HUD row per DETECTED face (painted or not), in the preview's face order."""
    rows = []
    used = set()
    for i, box in enumerate(detected_boxes or []):
        best, best_iou = None, 0.3
        for j, rec in enumerate(sink.faces):
            if j in used:
                continue
            v = _iou([float(x) for x in box], rec.bbox)
            if v > best_iou:
                best, best_iou = j, v
        raw = detected_kps[i] if detected_kps and i < len(detected_kps) else None
        pid = person_ids[i] if person_ids and i < len(person_ids) else None
        if best is None:
            rows.append({
                'face': i, 'bbox': [float(x) for x in box], 'person_id': pid, 'track_id': None,
                'source_index': None, 'distance': None, 'similarity': None,
                'lock': LOCK_NOT_SWAPPED, 'pose': None, 'kps_raw': raw, 'kps_used': None,
                'layers': False,
            })
            continue
        used.add(best)
        rec = sink.faces[best]
        rows.append({
            'face': i, 'bbox': rec.bbox, 'person_id': pid, 'track_id': rec.track_id,
            'source_index': rec.source_index,
            'distance': None if rec.distance is None else round(rec.distance, 4),
            'similarity': None if rec.distance is None else round(1.0 - rec.distance, 4),
            'source_similarity': None if rec.source_distance is None else round(1.0 - rec.source_distance, 4),
            'gated': rec.gated,
            'lock': lock_state(rec.distance, acquire, hold, rec.synthetic, rec.gated),
            'pose': None, 'kps_raw': raw, 'kps_used': rec.kps_used,
            'layers': bool(rec.layers), 'rotated': rec.rotated,
        })
    return rows


def _pose(p) -> Optional[List[float]]:
    if p is None:
        return None
    return [round(float(v), 1) for v in list(p)[:3]]


def collect(sink: DiagnosticSink, frame_shape, detected_boxes, detected_kps, person_ids,
            *, acquire, hold, mode: Optional[str] = None) -> dict:
    active_mode = (mode if mode is not None else getattr(sink, 'mode', 'matte')) or 'matte'
    return {
        'overlay_mode': str(active_mode).strip().lower(),
        'mask_overlay': overlay_dataurl(sink, frame_shape, mode=mode),
        'faces': hud(sink, detected_boxes, detected_kps, person_ids, acquire=acquire, hold=hold),
        'thresholds': {'acquire': float(acquire), 'hold': float(hold)},
        'colors': {
            'swap': 'green', 'xseg_carve': 'red', 'parser_preserve': 'blue', 'brush': 'yellow',
            'silhouette': 'cyan', 'self_occlusion': 'magenta', 'hair_matte': 'violet',
            'flow_disocclusion': 'amber', 'overlap_ownership': 'emerald',
        },
        'execution': execution(),
    }


def execution() -> dict:
    """What runs the networks: the admitted provider, and the GPU-path fallbacks recorded in this process."""
    from roop.runtime_state import _active_provider, _fallback_events, _provider_downgrades

    events = _fallback_events()
    count = events.get('gpu_path_count')
    downgrades = _provider_downgrades()
    return {
        'provider': _active_provider(),
        'downgrades': len(downgrades),
        'last_downgrade': downgrades[-1] if downgrades else None,
        'fallbacks': count if isinstance(count, int) else None,
    }


def begin(mode: str = 'off') -> DiagnosticSink:
    import roop.globals as g
    sink = DiagnosticSink(mode=mode)
    g.preview_diagnostics = sink
    return sink


def end() -> None:
    import roop.globals as g
    g.preview_diagnostics = None


def active() -> Any:
    import roop.globals as g
    return getattr(g, 'preview_diagnostics', None)
