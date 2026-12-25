"""What the DETECTOR and the RECOGNISER do when two faces touch.

Two separate failures, both visible only while two people are close enough to
interact, both measured on `<MEDIA_DIR>/sample1.mp4` (two heads that
meet in profile and kiss). `roop/face_overlap.py` is the third member of the
family and handles the one that comes after — who owns a pixel once both faces
have been swapped.

──────────────────────────────────────────────────────────────────────────────
1. THE JUNCTION IS DETECTED AS A THIRD FACE  (`merged_indices`)

Where two faces meet, the detector regularly fires a third box straddling the
join: the left person's mouth and chin plus the right person's nose and mouth,
which really does look like one frontal face. On the measured clip it appears
on 346 of the 1074 frames where two faces are visible, and at det_score up to
0.99 — it is not a weak detection that a confidence floor would remove.

NMS cannot: `roop/nms.py` deliberately protects boxes that overlap but are not
concentric, because that is exactly what two touching faces look like, and the
merged box is offset from both of its parents.

Nothing downstream survives it either. The phantom gets a track of its own, its
embedding is a chimera of two people so it lands wherever it likes among the
identity gates, it competes for a source (one source per frame, so it can take
the real face's), it competes for pixel ownership in face_overlap, and it comes
and goes frame to frame — which is a flicker on BOTH real faces.

What it IS, geometrically, is a box that lies BETWEEN two other detections and
is almost entirely covered by them. A real face in a row of faces is not: its
neighbours sit to one side of it and leave most of it uncovered. That is the
whole rule, plus a size floor so a small face genuinely standing between two
nearer ones is not mistaken for a junction.

──────────────────────────────────────────────────────────────────────────────
2. THE RECOGNITION CROP CONTAINS THE OTHER PERSON  (`crop_contamination`)

The embedding is not read off the detection box. ArcFace fits the 5 keypoints
to a frontal template, and for a near-profile face the two eyes are only a few
pixels apart, so that fit resolves to a wide, rotated crop reaching well past
the nose — about 1.7 box widths on the measured clip. While the faces are apart
that extra area is background and harmless. Once they touch it is the other
person, and the two crops converge onto very nearly the SAME picture.

The identities then converge with them. Measured, distance from each face to
its own reference against the fraction of its crop covered by the other face:

    crop covered   n     d(own)   d(other)   read as the wrong person
      0.0 - 0.2    27     0.05      1.06      0 %
      0.2 - 0.3    33     0.43      1.02      0 %
      0.3 - 0.4    43     0.40      0.99      2 %
      0.4 - 0.6    83     0.63      0.92     14 %

Past ~0.4 the mean distance to the RIGHT person is over the 0.6 gate the track
assignment uses, and one face in seven is closer to the other person than to
itself. That single number explains all three reported symptoms: the swap
refused (over threshold), the swap applied from the wrong faceset (the other
person is nearer), and the track broken into fragments and left with no source
at all (association is embedding-gated, so contamination splits a person into
two tracks and the fragment's mean is built from the frames that split it).

Masking the neighbour out before recognition was tried and is NOT the fix: a
flat fill inside the crop destroys the embedding outright (d(own) 0.18 -> 0.74
on frames where the plain crop was still correct). The pixels cannot be removed
because they are inside the face's own aligned crop.

So the embedding is not repaired, it is DISBELIEVED. `crop_contamination`
returns the fraction per face; callers that decide identity from it — track
association, the track's mean, the per-frame matcher — skip a face whose crop
is mostly somebody else and fall back to position, which is the evidence that
survives contact. This is the same reasoning `_stitch_tracks` already uses when
appearance collapses on a turned head.
"""
from roop.degrade import swallowed as _swallowed

import os

import cv2
import numpy as np


def _env_float(name, default):
    try:
        v = float(os.environ.get(name, ''))
    except ValueError:
        return default
    return v


# ── 1. merged ("junction") detections ────────────────────────────────────────

# Master switch: ROOP_FACE_MERGE=0 keeps every detection, as before.
MERGE_SUPPRESS = os.environ.get('ROOP_FACE_MERGE', '1') != '0'

# Fraction of the candidate's own area that its two neighbours must cover
# between them. The merged box is by construction made OF the two faces, so it
# measures high; a real face has at least the far side of its own head showing.
MERGE_COVER = _env_float('ROOP_FACE_MERGE_COVER', 0.80)

# Minimum overlap with EACH neighbour, as a fraction of the candidate's area.
# Without it a box merely enclosed by one large neighbour would qualify.
MERGE_EACH = _env_float('ROOP_FACE_MERGE_EACH', 0.15)

# Size floor against the smaller neighbour. A junction box spans two faces and
# is never much smaller than either; a distant head framed between two nearer
# ones is, and this is what keeps it.
MERGE_SIZE = _env_float('ROOP_FACE_MERGE_SIZE', 0.60)

# The two neighbours must be two different faces rather than one face detected
# twice. Same measurement, and deliberately the same value, as
# face_overlap._DUP_CONCENTRIC: centre separation over the smaller radius.
MERGE_PAIR_SEP = _env_float('ROOP_FACE_MERGE_PAIR_SEP', 0.35)

# How far along the a->b axis the candidate's centre must sit to count as
# "between" them. 0.15..0.85 excludes a box sitting on top of either end.
MERGE_BETWEEN = _env_float('ROOP_FACE_MERGE_BETWEEN', 0.15)

# A profile-view "kiss" can leave the two real face boxes with a small real
# gap between them (measured on baseline_double/d2.mp4, frame 1214: a 17.8px
# gap on ~54px-radius boxes) rather than touching or overlapping. The
# junction that bridges that gap is still a junction, but union-coverage
# alone cannot see it: the middle of the gap belongs to neither parent.
# Capped as a fraction of the smaller face's radius so this never reaches
# out to genuinely distant faces (see
# test_small_distant_face_between_two_near_ones_survives, whose gap is a
# full face-width -- 2.0 radii -- and must stay refused).
#
# 0.4 -> 0.6 on 2026-09-21, from a census of every 3-detection frame of
# double/d6.mp4 (two heads lying face to face, 4K): 41 frames, the middle box
# a junction on all 41 (score 0.52-0.93, interocular 0.16-0.32 of its width
# against ~0.45 for a real face). 36 were dropped; the 5 that survived sat at
# a gap of 0.42-0.48 radii with raw cover 0.76-0.78, i.e. the gap between the
# two heads was a little wider than the cap and the middle of it belonged to
# neither parent. Each survivor cost the upright neighbour its swap ("crop
# shared with the face beside it", 0.43 of its crop under the phantom's box)
# and, in the tracking scan, took over the inverted head's track id, which is
# how a 31-frame third track with no source was born at frame 179.
MERGE_BRIDGE_GAP = _env_float('ROOP_FACE_MERGE_BRIDGE_GAP', 0.6)

# ...and the gap may be at most this fraction of the CANDIDATE's smaller side.
# The radius cap alone cannot tell a junction from a real third head in an
# overlapping row (test_three_overlapping_faces_in_a_row_survive: gap 0.6
# radii, which the wider cap above would bridge and then drop). What does tell
# them apart is what the candidate is made of: a junction is built from the
# two faces, so the gap it spans is small next to it -- 0.19-0.21 of its width
# on d6, 0.28 on the d2 fixture -- while a real head between two others is
# mostly gap (0.43 in that test). Two conditions, each with a wide margin,
# instead of one threshold sitting 4% from the measured population.
MERGE_BRIDGE_SPAN = _env_float('ROOP_FACE_MERGE_BRIDGE_SPAN', 0.35)


def _centre(b):
    return ((b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5)


def _radius(b):
    return 0.5 * max(b[2] - b[0], b[3] - b[1])


def _inter_area(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return float(w * h) if (w > 0 and h > 0) else 0.0


def _area(b):
    return max(1e-6, float((b[2] - b[0]) * (b[3] - b[1])))


def _union_cover(m, a, b):
    """Fraction of box `m` covered by `a` union `b`.

    Inclusion-exclusion rather than a raster: the union of two rectangles
    clipped to a third is exact in closed form, and the raster version of this
    was the expensive part of the first cut.
    """
    ia, ib = _inter_area(m, a), _inter_area(m, b)
    if ia <= 0.0 and ib <= 0.0:
        return 0.0
    # Overlap of a and b, itself clipped to m.
    ab = (max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]))
    iab = _inter_area(m, ab) if (ab[2] > ab[0] and ab[3] > ab[1]) else 0.0
    return (ia + ib - iab) / _area(m)


def _between(m, a, b):
    """Does m's centre lie between a's and b's, along the a->b axis?

    The geometric content of "straddles the junction". Two faces adjacent to a
    third both sit on the SAME side of it and fail this; the parents of a merged
    box sit one on each side by construction.
    """
    ca, cb, cm = _centre(a), _centre(b), _centre(m)
    vx, vy = cb[0] - ca[0], cb[1] - ca[1]
    n2 = vx * vx + vy * vy
    if n2 < 1e-9:
        return False
    t = ((cm[0] - ca[0]) * vx + (cm[1] - ca[1]) * vy) / n2
    return MERGE_BETWEEN < t < (1.0 - MERGE_BETWEEN)


def _min_side(b):
    return min(b[2] - b[0], b[3] - b[1])


def _edge_gap(a, b):
    """Shortest distance between two axis-aligned boxes; 0 if they touch or
    overlap on both axes."""
    dx = max(a[0] - b[2], b[0] - a[2], 0.0)
    dy = max(a[1] - b[3], b[1] - a[3], 0.0)
    return float(np.hypot(dx, dy))


def _bridged(a, b, m=None):
    """`a`, `b` grown toward each other just enough to close a small real
    gap, for the coverage check only -- see MERGE_BRIDGE_GAP and, when the
    candidate `m` is given, MERGE_BRIDGE_SPAN."""
    gap = _edge_gap(a, b)
    if gap <= 0.0:
        return a, b
    if gap > MERGE_BRIDGE_GAP * min(_radius(a), _radius(b)):
        return a, b
    if m is not None and gap > MERGE_BRIDGE_SPAN * _min_side(m):
        return a, b
    pad = gap * 0.5 + 1.0
    return ((a[0] - pad, a[1] - pad, a[2] + pad, a[3] + pad),
            (b[0] - pad, b[1] - pad, b[2] + pad, b[3] + pad))


def merged_indices(boxes):
    """Indices of `boxes` that are the junction of two of the others.

    `boxes` is any sequence of (x0, y0, x1, y1). Pure geometry — no models, no
    frame — so the rule can be pinned in a unit test against hand-built
    layouts, which is the only way to check the cases the sample clip does not
    contain (three faces in a row, a small face between two large ones).
    """
    n = len(boxes)
    if n < 3 or not MERGE_SUPPRESS:
        return []
    boxes = [tuple(float(v) for v in b) for b in boxes]
    out = []
    for k in range(n):
        m = boxes[k]
        ma = _area(m)
        hit = False
        for i in range(n):
            if i == k or hit:
                continue
            for j in range(i + 1, n):
                if j == k:
                    continue
                a, b = boxes[i], boxes[j]
                # Two different faces, not one face detected twice.
                ca, cb = _centre(a), _centre(b)
                sep = float(np.hypot(ca[0] - cb[0], ca[1] - cb[1]))
                if sep <= MERGE_PAIR_SEP * min(_radius(a), _radius(b)):
                    continue
                if not _between(m, a, b):
                    continue
                if _inter_area(m, a) / ma < MERGE_EACH:
                    continue
                if _inter_area(m, b) / ma < MERGE_EACH:
                    continue
                if _min_side(m) < MERGE_SIZE * min(_min_side(a), _min_side(b)):
                    continue
                ba, bb = _bridged(a, b, m)
                if _union_cover(m, ba, bb) < MERGE_COVER:
                    continue
                out.append(k)
                hit = True
                break
    return out


def suppress_merged(faces):
    """Drop detections that are the junction of two other faces.

    Returns the surviving list (the same objects, order preserved) and the
    number removed. A face without a usable bbox is never dropped.
    """
    if not MERGE_SUPPRESS or len(faces) < 3:
        return faces, 0
    try:
        boxes = [tuple(float(v) for v in f.bbox) for f in faces]
    except Exception as _degrade_error:
        _swallowed("roop/face_contact.py:259", _degrade_error, "fallback continued")
        return faces, 0
    drop = set(merged_indices(boxes))
    if not drop:
        return faces, 0
    return [f for i, f in enumerate(faces) if i not in drop], len(drop)


# ── 2. contaminated recognition crops ────────────────────────────────────────

# The ArcFace destination template, verbatim from insightface's face_align, so
# the quad computed here is the crop the recogniser actually took rather than an
# approximation of it. Copied rather than imported: this module must stay
# importable (and testable) without the model stack.
_ARCFACE_DST = np.array([[38.2946, 51.6963], [73.5318, 51.5014],
                         [56.0252, 71.7366], [41.5493, 92.3655],
                         [70.7299, 92.2041]], dtype=np.float64)

# Fraction of a face's recognition crop that another face may cover before the
# embedding stops being used to decide identity. The knee in the measured table
# in the module docstring is at 0.4 — that is where mean d(own) crosses the 0.6
# track-assignment gate — and 0.35 leaves a little room below it.
# ROOP_EMB_CONTAM=0 disables the whole mechanism.
CONTAM_MAX = _env_float('ROOP_EMB_CONTAM', 0.35)

# Scale factor for the neighbour's core facial feature region in template space
# (scaled around template center 56, 56) when testing overlap against a subject's
# crop quad. ArcFace's 112x112 template contains generous margin padding around
# the 5 landmarks (landmarks occupy ~35px horizontal span, center ~40px). Full
# quad-vs-quad (scale=1.0) over-measures background padding as contamination (~90%
# false dirty), while axis-aligned detection box alone under-measures angled profile
# kisses (~24-28% measured vs >45% actual corruption). A core region scale of ~0.65-0.70
# captures the neighbour's active facial features (mouth/lips/nose) without the
# surrounding padding space.
CONTAM_CORE_SCALE = _env_float('ROOP_EMB_CONTAM_CORE', 0.65)


def _crop_quad(kps, size=112.0, scale=1.0):
    """The four corners of the ArcFace crop (or scaled core region), in frame coordinates.

    A least-squares SIMILARITY fit (rotation, uniform scale, translation) of the
    5 keypoints onto the template — the same estimator skimage's
    SimilarityTransform uses, written out here so this module does not need
    skimage and so the maths is visible: the whole point of the function is that
    for a profile face this transform resolves to something much larger than the
    detection box, and that is worth being able to read.

    When `scale` < 1.0, scales the template quad around its center (size/2, size/2)
    to yield the core facial feature region without the outer template padding.
    """
    try:
        src = np.asarray(kps, dtype=np.float64).reshape(5, 2)
    except (TypeError, ValueError):
        return None
    dst = _ARCFACE_DST * (size / 112.0)
    sm, dm = src.mean(axis=0), dst.mean(axis=0)
    sc, dc = src - sm, dst - dm
    var = float((sc ** 2).sum())
    if var < 1e-9:
        return None
    # Umeyama for the 2-D similarity case: the optimal rotation comes from the
    # cross-covariance, the scale from the ratio of variances.
    cov = dc.T @ sc / 5.0
    u, s, vt = np.linalg.svd(cov)
    d = np.array([1.0, 1.0])
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        d[1] = -1.0
    r = u @ np.diag(d) @ vt
    scale_fit = float(s @ d) / (var / 5.0)
    if not np.isfinite(scale_fit) or scale_fit < 1e-9:
        return None
    # Forward transform maps frame -> crop; we want the crop's corners in the
    # frame, so invert it.
    a = scale_fit * r
    t = dm - a @ sm
    inv = np.linalg.inv(a)
    if scale >= 1.0:
        corners = np.array([[0.0, 0.0], [size, 0.0], [size, size], [0.0, size]])
    else:
        c0 = size * 0.5 * (1.0 - scale)
        c1 = size * 0.5 * (1.0 + scale)
        corners = np.array([[c0, c0], [c1, c0], [c1, c1], [c0, c1]])
    return ((corners - t) @ inv.T).astype(np.float32)


def _fit_reflected(kps):
    """Does fitting these keypoints to the template need a reflection?

    The detector labels the eyes by IMAGE side, so on a head rolled past ~90
    degrees the pair is mirrored relative to the template and only a reflected
    similarity fits. `_crop_quad` (like insightface) can only return a proper
    rotation, so what it returns for such a face is a degenerate fit whose
    scale has collapsed: a "crop" several face widths wide that is not a place
    on the frame. The recogniser's own crop is equally broken there, which is
    what `face_util._upright_remeasure` exists to fix; this is the check that
    keeps the broken geometry from being used AGAINST a neighbour when that
    step has not run.
    """
    try:
        src = np.asarray(kps, dtype=np.float64).reshape(5, 2)
    except (TypeError, ValueError):
        return False
    sc = src - src.mean(axis=0)
    dc = _ARCFACE_DST - _ARCFACE_DST.mean(axis=0)
    cov = dc.T @ sc / 5.0
    return bool(np.linalg.det(cov) < 0)


def _quad_box_overlap(quad, box):
    """Fraction of `quad`'s area covered by axis-aligned `box`."""
    rect = np.array([[box[0], box[1]], [box[2], box[1]],
                     [box[2], box[3]], [box[0], box[3]]], dtype=np.float32)
    try:
        inter, _ = cv2.intersectConvexConvex(quad, rect, True)
    except Exception as _degrade_error:
        _swallowed("roop/face_contact.py:347", _degrade_error, "fallback continued")
        return 0.0
    area = float(cv2.contourArea(quad))
    return float(inter) / area if area > 1e-6 else 0.0


def _quad_quad_overlap(quad_i, quad_j):
    """Fraction of `quad_i`'s area covered by oriented convex `quad_j`."""
    try:
        inter, _ = cv2.intersectConvexConvex(quad_i, quad_j, True)
    except Exception as _degrade_error:
        _swallowed("roop/face_contact.py:357", _degrade_error, "fallback continued")
        return 0.0
    area = float(cv2.contourArea(quad_i))
    return float(inter) / area if area > 1e-6 else 0.0


def crop_contamination(faces):
    """Per face, the largest fraction of its recognition crop owned by another.

    Returns a list of floats, one per face, 0.0 when nothing overlaps or the
    geometry could not be built. Cheap: a 2x2 solve and convex-polygon
    intersections per pair, only for pairs whose bboxes are nearby.

    Measures subject face `i`'s full ArcFace recognition crop quad against both
    the neighbour's axis-aligned detection box `box[j]` and the neighbour's
    core facial feature region `core_quad[j]` (scaled by CONTAM_CORE_SCALE).
    This bridges the gap between axis-aligned box alone (which under-measures
    angled/profile kissing faces where mouth/lips extend outside the bbox) and
    full quad-vs-quad (which over-measures by including the generous ArcFace
    template padding).
    """
    n = len(faces)
    if n < 2:
        return [0.0] * n
    quads, core_quads, boxes = [], [], []
    for f in faces:
        try:
            boxes.append(tuple(float(v) for v in f.bbox))
        except Exception as _degrade_error:
            _swallowed("roop/face_contact.py:385", _degrade_error, "fallback continued")
            boxes.append(None)
        kps = getattr(f, 'kps', None)
        if kps is not None:
            quads.append(_crop_quad(kps, scale=1.0))
            # A neighbour whose fit is reflected has no core region to speak
            # of (see _fit_reflected); its detection box, which is real
            # geometry, still counts against the subject below.
            core_quads.append(_crop_quad(kps, scale=CONTAM_CORE_SCALE)
                              if CONTAM_CORE_SCALE > 0 and not _fit_reflected(kps) else None)
        else:
            quads.append(None)
            core_quads.append(None)
    out = [0.0] * n
    for i in range(n):
        if quads[i] is None:
            if boxes[i] is not None:
                for j in range(n):
                    if i == j or boxes[j] is None:
                        continue
                    ia = _inter_area(boxes[i], boxes[j])
                    ba = _area(boxes[i])
                    out[i] = max(out[i], float(ia / ba) if ba > 0 else 0.0)
            continue
        for j in range(n):
            if i == j:
                continue
            o_box = _quad_box_overlap(quads[i], boxes[j]) if boxes[j] is not None else 0.0
            o_core = _quad_quad_overlap(quads[i], core_quads[j]) if core_quads[j] is not None else 0.0
            out[i] = max(out[i], o_box, o_core)
    return out


def stamp_contamination(faces):
    """Tag each face with how much of its recognition crop belongs to somebody
    else, from the keypoints it carries NOW.

    Call this on the keypoints the recogniser actually cropped with. In
    face_util that is AFTER `_upright_remeasure`, not before: an inverted face
    (one person lying across the other, d6.mp4) comes out of the raw detector
    with its eyes labelled by IMAGE side, so fitting them to the ArcFace
    template needs a reflection. The similarity fit only allows a proper
    rotation, its scale collapses, and the "crop" balloons to ~5 face widths
    (measured: a 1200px face read as a 5800px quad). Stamped at that moment the
    UPRIGHT neighbour reads 0.63-0.71 covered by a crop that does not exist,
    and is refused as "crop shared with the face beside it" on the frames the
    remeasure would have fixed a step later — an intermittent refusal, which is
    exactly the two-person flicker. Re-detected upright, the same face's quad
    is 1.4 widths and the neighbour reads 0.07.
    """
    if faces and CONTAM_MAX > 0:
        for f, c in zip(faces, crop_contamination(faces)):
            try:
                f['_emb_contam'] = float(c)
            except Exception as _degrade_error:
                _swallowed("roop/face_contact.py:420", _degrade_error, "fallback continued")
                pass
    return faces


def stamp_occlusion(faces, depth_map=None, occ_fg_mask=None):
    """Tag each face with `depth_value` (median of `depth_map` over what is seen of it, larger = nearer) and
    `occlusion_ratio` (share of it under `occ_fg_mask`). Both pictures are frame-sized; an absent one sets nothing.

    Read by `face_overlap.build_regions` and `depth_order.DepthOrderEstimator`."""
    for face in faces or ():
        try:
            x0, y0, x1, y1 = (float(v) for v in face.bbox)
            height, width = (depth_map if depth_map is not None else occ_fg_mask).shape[:2]
            left, top = max(0, int(x0)), max(0, int(y0))
            right, bottom = min(width, int(np.ceil(x1))), min(height, int(np.ceil(y1)))
            if right <= left or bottom <= top:
                continue
            inner = np.zeros((bottom - top, right - left), np.uint8)
            cv2.ellipse(inner, (int((x0 + x1) / 2) - left, int((y0 + y1) / 2) - top),
                        (max(1, int((x1 - x0) / 2)), max(1, int((y1 - y0) / 2))), 0, 0, 360, 1, -1)
            seen = inner > 0
            if occ_fg_mask is not None:
                covered = occ_fg_mask[top:bottom, left:right] > 0.5
                face['occlusion_ratio'] = float(covered[seen].mean()) if seen.any() else 0.0
                seen &= ~covered
            if depth_map is not None and seen.any():
                face['depth_value'] = float(np.median(depth_map[top:bottom, left:right][seen]))
        except Exception as _degrade_error:
            _swallowed("roop/face_contact.py:stamp_occlusion", _degrade_error, "fallback continued")
    return faces


def annotate(faces):
    """Suppress junction detections, then tag what is left with how much of each
    recognition crop belongs to somebody else.

    Called once per detection, so every consumer downstream — the tracking scan,
    the identity-lock matcher, the per-frame matcher — reads the same verdict
    instead of each re-deriving it from a different subset of the faces.

    face_util's detection path calls the two halves separately, because the
    junction suppression has to run before the orientation probe (a phantom
    must not be measured) while the contamination stamp has to wait for
    `_upright_remeasure` (see `stamp_contamination`). This combined form stays
    for callers that hold a final face list.
    """
    faces, dropped = suppress_merged(faces)
    stamp_contamination(faces)
    return faces, dropped


def unreliable(face):
    """Is this face's embedding too contaminated to decide identity with?"""
    if CONTAM_MAX <= 0:
        return False
    try:
        return float(face.get('_emb_contam', 0.0)) >= CONTAM_MAX
    except Exception as _degrade_error:
        _swallowed("roop/face_contact.py:431", _degrade_error, "fallback continued")
        return False


# ── 3. contact enter/exit hysteresis, timed in PTS seconds ───────────────────

def contact_closeness(a, b, scale):
    """Closeness in (0, 1]: 1 when the boxes touch, falling with the gap in face scales.

    The gap is the min nonnegative edge gap (`_edge_gap`) over the calibrated
    face `scale`; overlap is not measured here.
    """
    if not (np.isfinite(scale) and scale > 0):
        raise ValueError("face scale must be finite and > 0")
    a = np.asarray(a, dtype=np.float64).reshape(4)
    b = np.asarray(b, dtype=np.float64).reshape(4)
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("boxes must be finite")
    return 1.0 / (1.0 + _edge_gap(a, b) / float(scale))


class ContactHysteresis:
    """Contact on/off from a closeness signal, with hysteresis and a seconds cooldown.

    Enters contact at closeness >= enter, leaves at closeness <= exit (enter > exit),
    and changes state at most once per `cooldown_s` of PTS time. Time is passed in,
    never read from the wall clock, so the result does not depend on frame rate.
    """

    def __init__(self, enter, exit, cooldown_s):
        if not (np.isfinite(enter) and np.isfinite(exit) and 0.0 <= exit < enter <= 1.0):
            raise ValueError("need finite 0 <= exit < enter <= 1")
        if not (np.isfinite(cooldown_s) and cooldown_s >= 0.0):
            raise ValueError("cooldown_s must be finite and >= 0")
        self.enter, self.exit, self.cooldown_s = float(enter), float(exit), float(cooldown_s)
        self.in_contact = False
        self._last_seen = None
        self._last_switch = None

    def update(self, closeness, pts_s):
        if not (np.isfinite(closeness) and np.isfinite(pts_s)):
            raise ValueError("closeness and pts_s must be finite")
        if self._last_seen is not None and pts_s < self._last_seen:
            raise ValueError("pts_s must not decrease")
        self._last_seen = pts_s
        if self._last_switch is not None and pts_s - self._last_switch < self.cooldown_s:
            return self.in_contact
        if not self.in_contact and closeness >= self.enter:
            target = True
        elif self.in_contact and closeness <= self.exit:
            target = False
        else:
            return self.in_contact
        self.in_contact = target
        self._last_switch = pts_s
        return self.in_contact


# ── which of two touching people is nearer ──────────────────────────────────────────────────────────
CLEAR_SHARE = 0.2            # of the pixels both faces reach, how many more one must own. Cheek to cheek it is under 0.15
CLEAR_POINTS = 0.25          # how much more of one face's tracked points must be visible
ORDER_WINDOW = 5             # frames that vote


def front_order(share, visible, size):
    """Is the first of two people in front, per frame of one contact. NaN = not known.

    `share`: -1 to 1, who owns the pixels where the two faces meet (the first: above 0). `visible`: the visible share
    of the first one's tracked points minus the second one's; whose points vanish at the contact is behind. Where
    neither is clear the last clear answer holds, also backwards at the start. `size`: log2 of the first face's area
    over the second one's, for a contact that is never clear."""
    share, visible, size = (np.asarray(v, float) for v in (share, visible, size))
    vote = np.where(np.abs(np.nan_to_num(share)) > CLEAR_SHARE, np.sign(np.nan_to_num(share)),
                    np.where(np.abs(np.nan_to_num(visible)) > CLEAR_POINTS, np.sign(np.nan_to_num(visible)), 0.0))
    clear = np.flatnonzero(vote)
    if not len(clear):
        return np.full(len(vote), bool(np.nanmedian(size) >= 0) if np.isfinite(size).any() else True)
    held = vote[clear[np.maximum(np.searchsorted(clear, np.arange(len(vote)), side="right") - 1, 0)]]
    half = ORDER_WINDOW // 2
    return np.convolve(np.pad(held, half, mode="edge"), np.ones(ORDER_WINDOW), mode="valid") > 0
