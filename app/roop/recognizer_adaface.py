"""AdaFace — a SECOND, matching-only face recogniser.

Why a second one rather than replacing the first:
  buffalo_l's w600k embedding is not just used to decide who is who — it is fed
  straight into inswapper as the identity vector. Changing that recogniser
  changes swap OUTPUT. So w600k stays exactly where it is, and AdaFace is used
  only to answer "is this the same person", which is the question the pipeline
  was getting wrong.

Why AdaFace:
  ArcFace-family embeddings degrade on precisely the frames this pipeline
  struggles with — profile, motion blur, low light. Same-person distance climbs
  into the range where different people live, so NO threshold separates them:
  tighten it and hard frames of the right person drop out, loosen it and
  bystanders get swapped. AdaFace (CVPR 2022) attacks that directly with a
  quality-adaptive margin, reporting 11%/9% error reduction on IJB-B/IJB-C and
  +3.5% average on the low-quality IJB-S / TinyFace benchmarks, with notably
  fewer false positives than ArcFace. A wider same/different gap is what makes a
  strict threshold survivable.

IMPORTANT — both recognisers use cosine distance, but the calibrated distance
scale is NOT interchangeable between w600k and AdaFace.
  Do not reuse max_face_distance here. AdaFace has its own threshold
  (ROOP_ADAFACE_DIST) and it must be calibrated on real footage before use, which
  is what tools/calibrate_identity.py is for. Because of that this module is OFF
  by default: enabling it with an unmeasured threshold would just trade one
  badly-tuned gate for another.

Distance units in this module are cosine distance: 0.0 means identical and
larger values are less similar. A run has exactly one active identity metric;
an unavailable AdaFace embedding is a non-match in an AdaFace run, never a
silent w600k comparison.

Mixing metrics is worse than either one, so callers must use identity_distance()
for ALL captured-target identity comparisons in a run or none — temporal
association may use w600k as a separate continuity signal.
"""
from roop.degrade import swallowed as _swallowed

import contextlib
import os
import threading

import cv2
import numpy as np
import onnxruntime

import roop.globals
from roop.utilities import resolve_relative_path, conditional_download, compute_cosine_distance
from roop.precision_policy import providers_for


MODEL_FILE = 'adaface_ir101.onnx'
# ir101 trained on WebFace4M, exported to ONNX. The 4M variant is used rather
# than 12M because the 12M weights are explicitly non-commercial.
MODEL_URL = ('https://huggingface.co/Evn9172/cvlface_adaface_ir101_webface4m_onnx'
             '/resolve/main/adaface_ir101.onnx')

# Verified against the downloaded graph: input 'input' [batch,3,112,112] float32,
# output 'embedding' [batch,512] (unnormalised — AdaFace's feature norm carries
# its quality signal, so normalise only for the cosine comparison).
INPUT_SIZE = 112
OUTPUT_DIM = 512
ALIGN_MODE = 'arcface_112_v2'

_ENABLED = os.environ.get('ROOP_ADAFACE', '').strip().lower() in ('1', 'true', 'on')
# Separate from max_face_distance ON PURPOSE — different metric, different scale.
DIST_THRESHOLD = float(os.environ.get('ROOP_ADAFACE_DIST', '0.5'))

_session = None
_lock = threading.Lock()
_run_active = False          # set by begin_run(); all-or-nothing per run
_CROP_KEY = '_src_crop_arcface_112_v2'
_REC_CROP_KEY = '_rec_crop_arcface_112_v2'      # == face_util.REC_CROP_KEY
_EMB_KEY = '_adaface_embedding'


def enabled() -> bool:
    return _ENABLED


# What detection does with the detector-keypoint crop (face_util._stash_recognition_crops) while a render runs.
# Outside a render ("keep") the crop is kept: target capture needs it for begin_run, and the face bank and clustering
# read it. Inside a render the run has already decided (begin_run, called by ProcessMgr.initialize before Stage 1):
#   "skip"  - the run matches on w600k, so nothing reads the crop. Stage 2 keeps every observed face for the whole clip
#             and a crop is 37.6 KB: 2.55 GB of a 2.8 GB Stage 2 hand-off on a 49k-frame two-person clip, all of it
#             unread, and written to the stage cache too.
#   "embed" - the run matches on AdaFace: embed now, from the same crop Stage 3 would have embedded, and let
#             face_embedding drop it (2 KB instead of 37.6 KB per face from the moment the face is detected).
_render_modes = []
_render_lock = threading.Lock()


def crop_policy() -> str:
    """"keep", "skip" or "embed" (see above). "keep" unless a render is running."""
    if not enabled():
        return "skip"
    with _render_lock:
        return _render_modes[-1] if _render_modes else "keep"


@contextlib.contextmanager
def render_scope():
    """The extent of one render (ProcessMgr.run_batch_inmem): the crop policy follows this run's decision."""
    mode = "embed" if _run_active else "skip"
    with _render_lock:
        _render_modes.append(mode)
    try:
        yield mode
    finally:
        with _render_lock:
            _render_modes.remove(mode)


def _model_path():
    return resolve_relative_path(f'../models/{MODEL_FILE}')


def download():
    """Fetch only a rights-admitted, pinned AdaFace model if it is missing."""
    from roop.recognition_registry import model_status, resolve_model_path

    models_dir = os.path.dirname(_model_path())
    status = model_status('adaface', models_dir)
    if status['status'] == 'ready':
        return True
    if status['status'] != 'missing':
        raise RuntimeError(f"AdaFace model is unavailable: {status['reason']}")
    conditional_download(models_dir, [MODEL_URL])
    resolve_model_path('adaface', models_dir)
    return True


def _get_session():
    global _session
    if _session is None:
        with _lock:
            if _session is None:
                from roop.recognition_registry import get_model_spec, model_status, resolve_model_path

                spec = get_model_spec('adaface')
                expected_mean = (127.5, 127.5, 127.5)
                if (spec.input_size != (INPUT_SIZE, INPUT_SIZE)
                        or spec.color_space != 'BGR'
                        or spec.mean != expected_mean or spec.std != expected_mean
                        or spec.alignment_mode != ALIGN_MODE or spec.output_dim != OUTPUT_DIM):
                    raise RuntimeError('AdaFace runtime preprocessing does not match its registered model contract')
                path = _model_path()
                models_dir = os.path.dirname(path)
                status = model_status('adaface', models_dir)
                if status['status'] == 'missing':
                    download()
                elif status['status'] != 'ready':
                    raise RuntimeError(f"AdaFace model is unavailable: {status['reason']}")
                try:
                    path = resolve_model_path('adaface', models_dir)
                except RuntimeError as exc:
                    raise RuntimeError(f"AdaFace model is unavailable: {exc}") from exc
                if not os.path.exists(path):
                    raise FileNotFoundError(f'AdaFace model missing: {path}')
                from roop.model_integrity import require_admitted_model_file
                path = require_admitted_model_file(path)
                from roop.utilities import get_onnx_session_options
                providers, _precision = providers_for(
                    'recognition:adaface', roop.globals.execution_providers, path)
                from roop.strict_session import create_strictly_accelerated_session
                _session = create_strictly_accelerated_session(
                    path, providers=providers, tag='recognition:adaface')
    return _session


def embed_crop(crop_bgr):
    """512-d AdaFace embedding for an already-aligned 112x112 BGR crop.

    Preprocessing follows the reference implementation: BGR, scaled to [-1,1]
    via (x/255 - 0.5)/0.5, NCHW. Our frames are already BGR (cv2), so unlike the
    reference's PIL path there is no channel reversal to undo here.
    """
    if crop_bgr is None:
        return None
    if crop_bgr.shape[0] != INPUT_SIZE or crop_bgr.shape[1] != INPUT_SIZE:
        crop_bgr = cv2.resize(crop_bgr, (INPUT_SIZE, INPUT_SIZE),
                              interpolation=cv2.INTER_AREA)
    x = crop_bgr.astype(np.float32) / 255.0
    x = (x - 0.5) / 0.5
    x = np.expand_dims(x.transpose(2, 0, 1), axis=0)
    sess = _get_session()
    out = sess.run(None, {sess.get_inputs()[0].name: x})[0]
    embedding = np.asarray(out[0], dtype=np.float32)
    if embedding.shape != (OUTPUT_DIM,):
        raise RuntimeError(f'AdaFace output must have shape ({OUTPUT_DIM},), got {embedding.shape}')
    return embedding


def face_embedding(face, frame=None):
    """AdaFace embedding for a Face, cached on the object.

    Prefers the 112 crop already cached by _attach_source_crops; otherwise
    aligns from `frame` using the face's kps. Returns None when neither is
    available — callers must treat that as "cannot use AdaFace".
    """
    if face is None:
        return None
    cached = None
    try:
        cached = face[_EMB_KEY]
    except (KeyError, TypeError, IndexError):
        cached = getattr(face, _EMB_KEY, None)
    if cached is not None:
        return cached

    crop = None
    # The crop built from the detector's own keypoints (face_util._stash_recognition_crops) beats the one built
    # from the refined keypoints: it is the alignment the recognisers were trained for.
    for key in (_REC_CROP_KEY, _CROP_KEY):
        try:
            crop = face[key]
        except (KeyError, TypeError, IndexError):
            crop = getattr(face, key, None)
        if crop is not None:
            break

    if crop is None and frame is not None:
        kps = getattr(face, 'kps', None)
        if kps is None:
            try:
                kps = face['kps']
            except Exception as _degrade_error:
                _swallowed("roop/recognizer_adaface.py:147", _degrade_error, "fallback continued")
                kps = None
        if kps is not None:
            from roop.face_util import align_crop
            crop, _ = align_crop(frame, kps, INPUT_SIZE, mode=ALIGN_MODE)

    if crop is None:
        return None

    try:
        emb = embed_crop(crop)
    except Exception as e:
        print(f'[AdaFace] embedding failed ({e}); this face is unavailable '
              'for an AdaFace identity decision')
        return None

    # insightface's Face is a dict subclass; setting a new KEY is fine, whereas
    # assigning some attributes (normed_embedding) raises. See face gotchas.
    try:
        face[_EMB_KEY] = emb
    except Exception as _degrade_error:
        _swallowed("roop/recognizer_adaface.py:166", _degrade_error, "fallback continued")
        try:
            setattr(face, _EMB_KEY, emb)
        except Exception as _degrade_error:
            _swallowed("roop/recognizer_adaface.py:169", _degrade_error, "fallback continued")
            pass
    # The detector-keypoint crop is 37 KB and the embedding now stands in for it. The pre-pass keeps every
    # observed face for the whole clip, so leaving one per face would add ~2 GB on a 27k-frame two-person clip.
    # Only dropped once the embedding is cached on the face (otherwise a later call could not rebuild it).
    try:
        if face.get(_EMB_KEY) is not None:
            face.pop(_REC_CROP_KEY, None)
    except Exception as _degrade_error:
        _swallowed("roop/recognizer_adaface.py:release_rec_crop", _degrade_error, "crop kept")
    return emb


def begin_run(target_faces) -> bool:
    """Decide once per run whether AdaFace is usable, and warm every target face.

    All-or-nothing: if even one captured target face cannot be embedded, the whole
    run stays on w600k. Half the comparisons on one metric and half on another,
    judged against a single threshold, is worse than consistently using the weaker
    metric.
    """
    global _run_active
    _run_active = False
    if not _ENABLED:
        return False
    if not target_faces:
        return False
    try:
        download()
        for f in target_faces:
            if face_embedding(f) is None:
                print('[AdaFace] a captured target face has no aligned crop; '
                      'staying on w600k for this run (re-capture the target '
                      'faces to enable AdaFace matching).')
                return False
        _run_active = True
        print(f'[AdaFace] identity matching ACTIVE for {len(target_faces)} target '
              f'face(s) (threshold {DIST_THRESHOLD}). Swap identity is unchanged — '
              f'w600k still feeds the swapper.')
        return True
    except Exception as e:
        print(f'[AdaFace] unavailable ({e}); staying on w600k')
        return False


def ready() -> bool:
    return _run_active


def metric_name() -> str:
    """Return the recogniser that owns identity decisions for this run."""
    return 'adaface' if _run_active else 'w600k'


def identity_distance(target_face, probe_face, frame=None):
    """Cosine distance between two faces for IDENTITY decisions only.

    Uses AdaFace for both sides when the run activated it. If either side cannot
    produce an AdaFace embedding, returns ``None`` rather than comparing one
    side with AdaFace and the other with w600k. When AdaFace is inactive, both
    sides use the w600k embedding. Returns None when the active metric is not
    computable.
    """
    if _run_active:
        a = face_embedding(target_face)
        b = face_embedding(probe_face, frame)
        if a is None or b is None:
            return None
        return float(compute_cosine_distance(a, b))

    a = getattr(target_face, 'embedding', None)
    b = getattr(probe_face, 'embedding', None)
    if a is None or b is None:
        return None
    return float(compute_cosine_distance(a, b))


def best_identity_match(reference_faces, probe_face, frame=None):
    """Return ``(reference_index, distance)`` for the closest reference angle.

    The caller supplies only the captured angles belonging to one target
    person. This preserves multi-angle pooling while making the active metric
    and the ``min`` direction explicit in one place.
    """
    best_index, best_distance = None, None
    for index, reference in enumerate(reference_faces or []):
        distance = identity_distance(reference, probe_face, frame)
        if distance is None:
            continue
        if best_distance is None or distance < best_distance:
            best_index, best_distance = index, float(distance)
    return best_index, best_distance


def identity_diagnostic(target_person, detected_face, best_reference_angle,
                        distance, threshold, eligible):
    """Format the stable per-comparison identity diagnostic line."""
    distance_text = 'none' if distance is None else f'{float(distance):.3f}'
    reference_text = ('none' if best_reference_angle is None
                      else str(int(best_reference_angle)))
    return (
        f'target_person={int(target_person)} '
        f'detected_face={int(detected_face)} '
        f'best_reference_angle={reference_text} '
        f'identity_distance={distance_text} '
        f'threshold={float(threshold):.3f} '
        f'eligible={str(bool(eligible)).lower()}'
    )


def active_threshold(w600k_threshold):
    """The gate to compare identity_distance() against.

    AdaFace distances are on their own scale, so reusing max_face_distance would
    be meaningless — return the calibrated AdaFace threshold when it is driving.
    Both branches use the same lower-is-better rule: ``distance <= threshold``.
    """
    return DIST_THRESHOLD if _run_active else w600k_threshold


def scale(value, w600k_threshold):
    """Rescale a w600k-tuned constant onto the AdaFace distance scale.

    The veto constants (ROOP_TRACK_VETO and friends) were measured against w600k
    and encode a RELATIONSHIP to the match threshold — the veto is deliberately
    looser so a hard frame of the right person still swaps. Switching recogniser
    changes the absolute numbers but should preserve that relationship, so each
    constant keeps its ratio to the threshold rather than needing its own
    separately calibrated knob.

    A no-op whenever AdaFace is not driving, so the w600k path is untouched.
    """
    if not _run_active or not w600k_threshold:
        return value
    return value * (DIST_THRESHOLD / float(w600k_threshold))
