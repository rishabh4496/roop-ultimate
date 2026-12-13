"""Stage 5B: region-controlled LivePortrait expression restorer and its place in the restorer chain.

`Expression_LivePortrait` owns the five networks. This module owns what is asked of them and when:

* **Per-region transfer.** LivePortrait's 21 implicit keypoints are not semantic, but a perturbation probe
  (each keypoint's expression nudged 0.03 in x and y, the 512 render diffed; two real crops, 2026-12-14) puts
  them here in the 256 arcface crop: 11/13/15/16 on the eyes (y 0.36-0.44), 1/2 on the brows (y 0.26-0.35),
  14/17/19/20 on the mouth (y 0.63-0.79), 0/3/4/9/10 on the forehead, temples and cheeks. 18 (filed under eyes
  by LivePortrait's own eye retargeting) moves the mouth corner area slightly, 6 and 12 move almost nothing.
  Eyes and lips keep LivePortrait's own index sets (`EYE_INDICES`, `LIP_INDICES`) so the eye MLP and the old
  `region` control mean what they meant; BROWS = (1, 2) is new.

  For each region the expression delta `exp_target - exp_swap` is scaled by `neutral * factor`; every keypoint
  outside the three regions gets 0, so the face contour, nose and jaw keep the swap's (= the source's) shape.
  That is the difference from the old `expression_restore_strength` 'all', which moved every keypoint and cost
  identity (0.596 -> 0.49 measured 2026-09-25).

* **Relative position anchoring** (`relative_*`, OFF by default -- measured worse). The idea: the motion
  extractor runs on two different faces (the target and the swap), and part of their difference may be common to
  every keypoint (a pose / scale misread) which, transferred into the mouth's keypoints, would slide the mouth.
  With anchoring a region's delta is taken relative to the median delta of the ANCHOR keypoints (0, 3, 4, 9, 10:
  forehead, temples, cheeks). On the 5B gate clip (tools/stage5b_expression_gate.py, 709 graded faces) it made
  every mouth number WORSE: mouth position error 2.04 -> 2.96 px, frame-to-frame mouth slide 0.258 -> 0.343,
  flicker index 1.575 -> 1.646, lip-opening correlation 0.805 -> 0.788. The anchors are not still: cheeks and
  temples move with a smile, so subtracting them puts the opposite motion into the mouth. Kept as a control.

* **No stitching.** LivePortrait's stitching module re-seats a face whose POSE changed; here source and driver
  are the same frame at the same pose. A zero-change pass with stitching moved the mouth 1.09 px and the eyes
  0.96 px (224 crop, 178 faces), without it 0.06 / 0.05 px, so the region restorer never stitches.

* **Region composite** (`composite_mask`). LivePortrait re-renders the whole face through a 256 generator. The
  render is kept only over the regions the config moves (eyes; brows; mouth + jaw, feathered); everywhere else
  the crop it was handed stays as it was.

* **Eye retargeting / normalisation** (`retarget_eyes`, `normalize_eyes`). Retargeting runs LivePortrait's
  eyelid MLP toward the target's measured lid opening (the existing blink sync). Normalisation clamps that
  target opening: at or above `eyes_threshold` (an open eye) it is capped at `max_open_ratio`, so a wide-eyed
  target or a landmark misread cannot drive the swap bug-eyed; below the threshold (a blink or a squint) it
  passes unchanged, so blinks still close. Normalisation needs the MLP, so it turns retargeting on.

* **Temporal smoothing** (`smooth`). The delta that moves pixels (`x_d - x_s`) is filtered per track with the
  same `one_euro.OneEuroFilter` Stage 2 uses for landmarks, in the delta's own units. A frame gap or a scene cut
  resets the track, so the filter never blends two shots and preview (single frames) is unfiltered.

* **Chain position** (`expression_pipeline_position`): `beginning` (swap -> expression -> R1 -> R2; the
  default, measured), `after_first_restorer` (swap -> R1 -> expression -> R2) or `after_second_restorer`
  (swap -> R1 -> R2 -> expression). `chain_slot` turns that into the restorer index the expression step runs
  before; when no restorer follows it, it runs after the temporal stabilisers, where the single-restorer
  pipeline has always run it. `beginning` won on the gate with one restorer (GPEN 256) AND with two (GPEN 256 +
  Restore Ultra): identity 0.623 vs 0.586 (one restorer, vs after it) and 0.631 vs 0.593 (two, vs
  after_first_restorer), lid error 0.047 vs 0.056 / 0.068, mouth position 1.62 vs 2.03 / 1.39 vs 1.99 px; a
  restorer that runs after the edit re-details the eyes and mouth LivePortrait rendered at 256.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, replace
from typing import Dict, Optional, Tuple

import numpy as np

from roop.one_euro import OneEuroFilter

EYES = (11, 13, 15, 16, 18)            # == Expression_LivePortrait.EYE_INDICES
LIPS = (6, 12, 14, 17, 19, 20)         # == Expression_LivePortrait.LIP_INDICES
BROWS = (1, 2)
ANCHORS = (0, 3, 4, 9, 10)

POSITIONS = ('beginning', 'after_first_restorer', 'after_second_restorer')
DEFAULT_POSITION = 'beginning'

# One-Euro in the delta's own units (LivePortrait keypoint space, ~1e-2 per frame for a blink). min_cutoff in
# cycles per FRAME: 0.25 -> alpha 0.61 at rest (mild); beta 40 -> a 0.02/frame move (a fast blink) lifts the
# cutoff to 1.05 (alpha 0.87), so real motion passes with < 1 frame of lag. Env overrides are A/B levers.
SMOOTH_MIN_CUTOFF = 0.25
SMOOTH_BETA = 40.0

_FACTOR_RANGE = (0.0, 3.0)


def _num(v, default):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return float(default)
    return float(default) if not np.isfinite(f) else f


def _clamp(v, default, lo, hi):
    return float(min(hi, max(lo, _num(v, default))))


def _flag(v, default):
    if v is None:
        return bool(default)
    if isinstance(v, str):
        return v.strip().lower() in ('1', 'true', 'yes', 'on')
    return bool(v)


@dataclass(frozen=True)
class ExpressionConfig:
    enabled: bool = False
    eyes: float = 1.0
    brows: float = 0.75
    lips: float = 1.0
    neutral: float = 1.10
    relative_eyes: bool = False
    relative_brows: bool = False
    relative_lips: bool = False
    retarget_eyes: bool = False
    normalize_eyes: bool = False
    eyes_threshold: float = 0.40
    max_open_ratio: float = 0.45
    smooth: bool = True
    position: str = DEFAULT_POSITION

    # settings / roop.globals key -> field
    KEYS = {
        'expression_restorer': 'enabled',
        'expression_eyes_factor': 'eyes',
        'expression_brows_factor': 'brows',
        'expression_lips_factor': 'lips',
        'expression_neutral_factor': 'neutral',
        'expression_relative_eyes': 'relative_eyes',
        'expression_relative_brows': 'relative_brows',
        'expression_relative_lips': 'relative_lips',
        'expression_retarget_eyes': 'retarget_eyes',
        'expression_normalize_eyes': 'normalize_eyes',
        'expression_eyes_threshold': 'eyes_threshold',
        'expression_max_open_ratio': 'max_open_ratio',
        'expression_smooth_keypoints': 'smooth',
        'expression_pipeline_position': 'position',
    }

    @classmethod
    def from_source(cls, source) -> 'ExpressionConfig':
        """Read `source.<key>` for every key in KEYS (roop.globals, a Settings object, a namespace) or
        `source[key]` for a mapping; anything missing or malformed takes the default. Values are clamped."""
        d = cls()
        get = (source.get if isinstance(source, dict)
               else (lambda k, default=None: getattr(source, k, default)))
        vals = {}
        for key, field in cls.KEYS.items():
            raw = get(key, None)
            cur = getattr(d, field)
            if field == 'position':
                vals[field] = raw if raw in POSITIONS else DEFAULT_POSITION
            elif isinstance(cur, bool):
                vals[field] = _flag(raw, cur)
            elif field in ('eyes', 'brows', 'lips'):
                vals[field] = _clamp(raw, cur, *_FACTOR_RANGE)
            elif field == 'neutral':
                vals[field] = _clamp(raw, cur, 0.0, 3.0)
            else:                                        # eyes_threshold, max_open_ratio: lid ratios
                vals[field] = _clamp(raw, cur, 0.05, 1.0)
        return replace(d, **vals)

    @property
    def eye_weight(self) -> float:
        return self.neutral * self.eyes

    @property
    def needs_eye_mlp(self) -> bool:
        return self.retarget_eyes or self.normalize_eyes

    @property
    def active(self) -> bool:
        return self.enabled and (self.neutral * max(self.eyes, self.brows, self.lips) > 0.0
                                 or self.needs_eye_mlp)

    def regions(self):
        return ((EYES, self.eyes, self.relative_eyes),
                (BROWS, self.brows, self.relative_brows),
                (LIPS, self.lips, self.relative_lips))


def region_delta(exp_swap, exp_target, cfg: ExpressionConfig) -> np.ndarray:
    """The expression delta to add to the swap's keypoints, (1, n, 3) float32 in LivePortrait units.

    Per region: `neutral * factor * (exp_target - exp_swap)`, minus the anchors' median delta when that
    region is relative. Keypoints outside every region get 0."""
    s = np.asarray(exp_swap, np.float32).reshape(1, -1, 3)
    t = np.asarray(exp_target, np.float32).reshape(1, -1, 3)
    raw = (t - s)[0]
    n = raw.shape[0]
    anchors = [i for i in ANCHORS if i < n]
    common = np.median(raw[anchors], axis=0) if anchors else np.zeros(3, np.float32)
    out = np.zeros_like(raw)
    for idx, factor, relative in cfg.regions():
        w = cfg.neutral * factor
        if w == 0.0:
            continue
        idx = [i for i in idx if i < n]
        out[idx] = w * (raw[idx] - (common if relative else 0.0))
    return out[None].astype(np.float32)


def normalize_eye_ratio(ratio, threshold: float, max_open: float) -> np.ndarray:
    """Open eyes (ratio >= threshold) capped at `max_open`; blinks and squints (below threshold) unchanged."""
    r = np.asarray(ratio, np.float32)
    return np.where(r >= threshold, np.minimum(r, max(max_open, threshold)), r).astype(np.float32)


class DeltaSmoother:
    """Per-track One-Euro over the keypoint delta. Not thread-safe by design: one per render block / thread
    (the ProcessMgr keeps it in its thread-local state, like the Stage 2 stabiliser)."""

    def __init__(self, min_cutoff: Optional[float] = None, beta: Optional[float] = None, max_gap: int = 1):
        self.min_cutoff = _num(os.environ.get('ROOP_EXPR_SMOOTH_MIN_CUTOFF'), SMOOTH_MIN_CUTOFF) \
            if min_cutoff is None else float(min_cutoff)
        self.beta = _num(os.environ.get('ROOP_EXPR_SMOOTH_BETA'), SMOOTH_BETA) if beta is None else float(beta)
        self.max_gap = int(max_gap)
        self._tracks: Dict[object, Tuple[OneEuroFilter, int]] = {}
        self.stats = {'filtered': 0, 'seeded': 0}

    def __call__(self, track, frame_index, delta):
        if track is None or frame_index is None:
            return delta
        t = int(frame_index)
        entry = self._tracks.get(track)
        if entry is None or not (0 < t - entry[1] <= self.max_gap):
            f = OneEuroFilter(self.min_cutoff, self.beta, 1.0)
            self.stats['seeded'] += 1
        else:
            f = entry[0]
            self.stats['filtered'] += 1
        out = f(np.asarray(delta, np.float64), float(t)).astype(np.float32)
        self._tracks[track] = (f, t)
        return out

    def flush_state(self):
        self._tracks.clear()

    def reset(self):
        self._tracks.clear()
        self.stats = {'filtered': 0, 'seeded': 0}


class ExpressionPlan:
    """What `Expression_LivePortrait.infer(plan=...)` asks of one face: the region delta (smoothed when a
    smoother, track and frame are given) and, when the eye MLP runs, the lid opening to drive it to."""

    def __init__(self, cfg: ExpressionConfig, smoother: Optional[DeltaSmoother] = None,
                 track=None, frame_index=None):
        self.cfg = cfg
        self.smoother = smoother if cfg.smooth else None
        self.track = track
        self.frame_index = frame_index

    @property
    def needs_eye_mlp(self) -> bool:
        return self.cfg.needs_eye_mlp

    @property
    def eye_weight(self) -> float:
        return self.cfg.eye_weight

    def delta(self, exp_swap, exp_target) -> np.ndarray:
        d = region_delta(exp_swap, exp_target, self.cfg)
        if self.smoother is not None:
            d = self.smoother(self.track, self.frame_index, d)
        return d

    def target_ratio(self, ratio) -> np.ndarray:
        if self.cfg.normalize_eyes:
            return normalize_eye_ratio(ratio, self.cfg.eyes_threshold, self.cfg.max_open_ratio)
        return np.asarray(ratio, np.float32)


# Where the LivePortrait render is kept (composite_mask), as fractions of the eye distance d in the crop.
EYE_AXES = (0.40, 0.27)            # per eye: half-width, half-height
BROW_LIFT, BROW_AXES = 0.30, (0.42, 0.20)   # per brow: centre above the eye, half-axes
MOUTH_DROP, MOUTH_PAD, MOUTH_HALF_HEIGHT = 0.12, 0.30, 0.52  # mouth + jaw: centre below the corners
COMPOSITE_FEATHER = 0.10


def composite_mask(shape, kps_crop, cfg: ExpressionConfig) -> Optional[np.ndarray]:
    """(H, W, 1) float32 in [0, 1]: where the LivePortrait render replaces the crop. 1 over the regions the
    config moves (eyes; brows; mouth + jaw), feathered, 0 elsewhere -- everywhere else the crop the restorer
    was handed is kept as it was, because LivePortrait re-renders the WHOLE face through a 256 generator and
    that re-render alone (no expression change) costs identity and texture. None when the five keypoints are
    unusable: the caller then keeps the full render (the pre-mask behaviour), never a guessed region."""
    import math
    import cv2
    k = np.asarray(kps_crop, np.float64).reshape(-1, 2) if kps_crop is not None else None
    if k is None or k.shape[0] < 5 or not np.all(np.isfinite(k[:5])):
        return None
    h, w = int(shape[0]), int(shape[1])
    s = 4.0
    hs, ws = max(1, int(round(h / s))), max(1, int(round(w / s)))
    le, re, _nose, lm, rm = (k[i] / s for i in range(5))
    d = float(np.hypot(*(re - le)))
    if d < 1.0:
        return None
    ang = math.atan2(re[1] - le[1], re[0] - le[0])
    up = np.array([math.sin(ang), -math.cos(ang)])          # perpendicular to the eye line, toward the brows
    m = np.zeros((hs, ws), np.float32)

    def ellipse(c, ax, ay):
        cv2.ellipse(m, (int(round(c[0] * 16)), int(round(c[1] * 16))),
                    (max(1, int(round(ax * d * 16))), max(1, int(round(ay * d * 16)))),
                    math.degrees(ang), 0, 360, 1.0, -1, cv2.LINE_AA, 4)
    if cfg.eyes > 0.0 or cfg.needs_eye_mlp:
        for e in (le, re):
            ellipse(e, *EYE_AXES)
    if cfg.brows > 0.0:
        for e in (le, re):
            ellipse(e + up * BROW_LIFT * d, *BROW_AXES)
    if cfg.lips > 0.0:
        mc = (lm + rm) / 2.0 - up * MOUTH_DROP * d
        half = float(np.hypot(*(rm - lm))) / 2.0 / d + MOUTH_PAD
        ellipse(mc, half, MOUTH_HALF_HEIGHT)
    m = cv2.GaussianBlur(m, (0, 0), max(0.5, COMPOSITE_FEATHER * d))
    m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(m, 0.0, 1.0)[:, :, None]


def composite(render, crop, kps_crop, cfg: ExpressionConfig):
    """`crop + mask * (render - crop)` as uint8 (see composite_mask); `render` itself when no mask."""
    if render is None or crop is None or render is crop:
        return render
    mask = composite_mask(crop.shape, kps_crop, cfg)
    if mask is None or render.shape != crop.shape:
        return render
    base = crop.astype(np.float32)
    return np.clip(base + mask * (render.astype(np.float32) - base) + 0.5, 0, 255).astype(np.uint8)


def chain_slot(position: str, n_restorers: int) -> Optional[int]:
    """Index of the restorer the expression step runs BEFORE, or None when no restorer follows it (it then
    runs after the temporal stabilisers, as the single-restorer pipeline always has)."""
    k = {'beginning': 0, 'after_first_restorer': 1, 'after_second_restorer': 2}.get(position, 1)
    return k if k < int(n_restorers) else None


def config() -> ExpressionConfig:
    """The live config from roop.globals."""
    import roop.globals as G
    return ExpressionConfig.from_source(G)
