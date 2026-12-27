from contextlib import nullcontext
from roop.degrade import swallowed as _swallowed
from roop.gpu_recovery import is_fatal_cuda_error
import os
import threading
import time

import roop.globals
import cv2
import math
import numpy as np
import onnx
import onnxruntime

from roop.typing import Face, Frame
from roop.utilities import (resolve_relative_path, conditional_download,
                            CudaOrtIOBinding, cuda_warp_affine,
                            get_onnx_session_options)
from roop import backend_manager, session_pool, baseline_probe
from roop import swap_canary as _canary_mod
from roop.precision_policy import providers_for


# ── Per-model swap contract ───────────────────────────────────────────────────
# Every swapper here consumes the buffalo_l / w600k_r50 ArcFace identity
# embedding, but each differs in resolution, alignment template, input
# normalization, identity projection and output range. ProcessMgr reads the
# published attributes (model_output_size / model_mean / model_standard_deviation
# / model_denormalize / model_template) to drive align/normalize. Model files
# download lazily into app/models/ on the first run that selects them.
#
# "embedding" selects how the 512-d identity vector is prepared (specs match
# FaceFusion's prepare_source_embedding):
#   normed_emap    — normed_embedding @ emap, re-normalized (inswapper family)
#   normed         — normed_embedding used directly (hyperswap)
#   converted_raw  — RAW embedding through the crossface converter, no norm (ghost)
#   converted_norm — RAW embedding through the converter, then normalized
#   cscs_dual      — CSCS's OWN recognizer plus its id adapter, summed. Not a
#                    crossface conversion of buffalo_l's vector: these two nets
#                    take an IMAGE (the ffhq-aligned source crop at 112) and
#                    produce their own 512-d spaces, which CSCS was trained on.
#                    (simswap / hififace)
# "template" is the 5-point alignment the model was trained on ('arcface' =
# the existing insightface alignment; others live in face_util.WARP_TEMPLATES).
_FF30 = "https://huggingface.co/facefusion/models-3.0.0/resolve/main/"
_FF31 = "https://huggingface.co/facefusion/models-3.1.0/resolve/main/"
_FF33 = "https://huggingface.co/facefusion/models-3.3.0/resolve/main/"
_FF34 = "https://huggingface.co/facefusion/models-3.4.0/resolve/main/"
# VisoMaster's asset release (GPL-3.0 project; see NOTICE.md).
_VISO = "https://github.com/visomaster/visomaster-assets/releases/download/v0.1.0/"

SWAP_MODELS = {
    # inswapper_128 — the original. arcface align, [0,1] input, identity =
    # normed_embedding @ emap, [0,1] output.
    "inswapper": {
        "file": "inswapper_128.onnx",
        "url": "https://huggingface.co/CountFloyd/deepfake/resolve/main/inswapper_128.onnx",
        "output_size": 128,
        # The public export is fixed at B=1. `_relax_batch_dim` can rewrite the
        # graph declaration, but the shipped TensorRT/ORT graph still rejects
        # B>1 with "Requested shape:{4,3,128,128}". Use the proven sequential
        # path so preview and render never lose a face to a doomed batch call.
        "batch_capable": False,
        "mean": [0.0, 0.0, 0.0],
        "standard_deviation": [1.0, 1.0, 1.0],
        "denormalize": False,
        "embedding": "normed_emap",
        "template": "arcface",
    },
    # ReSwapper 256 — open reproduction of inswapper at 2x resolution. Same
    # identity pipeline (emap), near drop-in.
    "reswapper": {
        "file": "reswapper_256.onnx",
        "url": "https://huggingface.co/netrunner-exe/Insight-Swap-models-onnx/resolve/main/reswapper_256.onnx",
        "output_size": 256,
        "mean": [0.0, 0.0, 0.0],
        "standard_deviation": [1.0, 1.0, 1.0],
        "denormalize": False,
        "embedding": "normed_emap",
        "template": "arcface",
    },
    # HyperSwap 1a/1b/1c (FaceFusion) — 256px. [-1,1] input (mean/std 0.5),
    # identity = normed_embedding directly (NO emap), de-normalized output.
    # The model emits (image, mask); we use the image output. The three
    # checkpoints trade identity likeness vs blending differently — offered
    # side by side for A/B.
    "hyperswap": {
        "file": "hyperswap_1a_256.onnx",
        "url": _FF33 + "hyperswap_1a_256.onnx",
        "output_size": 256,
        "mean": [0.5, 0.5, 0.5],
        "standard_deviation": [0.5, 0.5, 0.5],
        "denormalize": True,
        "embedding": "normed",
        "template": "arcface",
    },
    "hyperswap_1b": {
        "file": "hyperswap_1b_256.onnx",
        "url": _FF33 + "hyperswap_1b_256.onnx",
        "output_size": 256,
        "mean": [0.5, 0.5, 0.5],
        "standard_deviation": [0.5, 0.5, 0.5],
        "denormalize": True,
        "embedding": "normed",
        "template": "arcface",
    },
    "hyperswap_1c": {
        "file": "hyperswap_1c_256.onnx",
        "url": _FF33 + "hyperswap_1c_256.onnx",
        "output_size": 256,
        "mean": [0.5, 0.5, 0.5],
        "standard_deviation": [0.5, 0.5, 0.5],
        "denormalize": True,
        "embedding": "normed",
        "template": "arcface",
    },
    "reswapper_128": {
        "file": "reswapper_128.onnx",
        "url": "https://huggingface.co/netrunner-exe/Insight-Swap-models-onnx/resolve/main/reswapper_128.onnx",
        "output_size": 128,
        "mean": [0.0, 0.0, 0.0],
        "standard_deviation": [1.0, 1.0, 1.0],
        "denormalize": False,
        "embedding": "normed_emap",
        "template": "arcface",
    },
    "reswapper_256": {
        "file": "reswapper_256.onnx",
        "url": "https://huggingface.co/netrunner-exe/Insight-Swap-models-onnx/resolve/main/reswapper_256.onnx",
        "output_size": 256,
        "mean": [0.0, 0.0, 0.0],
        "standard_deviation": [1.0, 1.0, 1.0],
        "denormalize": False,
        "embedding": "normed_emap",
        "template": "arcface",
    },
    "hyperswap_1a_256": {
        "file": "hyperswap_1a_256.onnx",
        "url": _FF33 + "hyperswap_1a_256.onnx",
        "output_size": 256,
        "mean": [0.5, 0.5, 0.5],
        "standard_deviation": [0.5, 0.5, 0.5],
        "denormalize": True,
        "embedding": "normed",
        "template": "arcface",
    },
    "hyperswap_1b_256": {
        "file": "hyperswap_1b_256.onnx",
        "url": _FF33 + "hyperswap_1b_256.onnx",
        "output_size": 256,
        "mean": [0.5, 0.5, 0.5],
        "standard_deviation": [0.5, 0.5, 0.5],
        "denormalize": True,
        "embedding": "normed",
        "template": "arcface",
    },
    "hyperswap_1c_256": {
        "file": "hyperswap_1c_256.onnx",
        "url": _FF33 + "hyperswap_1c_256.onnx",
        "output_size": 256,
        "mean": [0.5, 0.5, 0.5],
        "standard_deviation": [0.5, 0.5, 0.5],
        "denormalize": True,
        "embedding": "normed",
        "template": "arcface",
    },
    "hyperswap_256": {
        "file": "hyperswap_1a_256.onnx",
        "url": _FF33 + "hyperswap_1a_256.onnx",
        "output_size": 256,
        "mean": [0.5, 0.5, 0.5],
        "standard_deviation": [0.5, 0.5, 0.5],
        "denormalize": True,
        "embedding": "normed",
        "template": "arcface",
    },
    "hyperswap_512": {
        "file": "hyperswap_1a_512.onnx",
        "url": _FF33 + "hyperswap_1a_512.onnx",
        "output_size": 512,
        "mean": [0.5, 0.5, 0.5],
        "standard_deviation": [0.5, 0.5, 0.5],
        "denormalize": True,
        "embedding": "normed",
        "template": "arcface",
    },
    "hyperswap_1a_512": {
        "file": "hyperswap_1a_512.onnx",
        "url": _FF33 + "hyperswap_1a_512.onnx",
        "output_size": 512,
        "mean": [0.5, 0.5, 0.5],
        "standard_deviation": [0.5, 0.5, 0.5],
        "denormalize": True,
        "embedding": "normed",
        "template": "arcface",
    },
    "hyperswap_1b_512": {
        "file": "hyperswap_1b_512.onnx",
        "url": _FF33 + "hyperswap_1b_512.onnx",
        "output_size": 512,
        "mean": [0.5, 0.5, 0.5],
        "standard_deviation": [0.5, 0.5, 0.5],
        "denormalize": True,
        "embedding": "normed",
        "template": "arcface",
    },
    "hyperswap_1c_512": {
        "file": "hyperswap_1c_512.onnx",
        "url": _FF33 + "hyperswap_1c_512.onnx",
        "output_size": 512,
        "mean": [0.5, 0.5, 0.5],
        "standard_deviation": [0.5, 0.5, 0.5],
        "denormalize": True,
        "embedding": "normed",
        "template": "arcface",
    },
    "alpha_256": {
        "file": "alpha_256.onnx",
        "url": _FF33 + "alpha_256.onnx",
        "output_size": 256,
        "mean": [0.5, 0.5, 0.5],
        "standard_deviation": [0.5, 0.5, 0.5],
        "denormalize": True,
        "embedding": "normed",
        "template": "arcface",
    },
    "alphaface_256": {
        "file": "alpha_256.onnx",
        "url": _FF33 + "alpha_256.onnx",
        "output_size": 256,
        "mean": [0.5, 0.5, 0.5],
        "standard_deviation": [0.5, 0.5, 0.5],
        "denormalize": True,
        "embedding": "normed",
        "template": "arcface",
    },
    # Ghost 1/2/3 (sberbank GHOST, FaceFusion export) — 256px, arcface_112_v1
    # alignment, [-1,1] in/out, identity = RAW embedding through the crossface
    # converter (un-normalized). Different generator depths; 3 = newest.
    "ghost_1": {
        "file": "ghost_1_256.onnx",
        "url": _FF30 + "ghost_1_256.onnx",
        "output_size": 256,
        "mean": [0.5, 0.5, 0.5],
        "standard_deviation": [0.5, 0.5, 0.5],
        "denormalize": True,
        "embedding": "converted_raw",
        "template": "arcface_112_v1",
        "converter_file": "crossface_ghost.onnx",
        "converter_url": _FF34 + "crossface_ghost.onnx",
    },
    "ghost_2": {
        "file": "ghost_2_256.onnx",
        "url": _FF30 + "ghost_2_256.onnx",
        "output_size": 256,
        "mean": [0.5, 0.5, 0.5],
        "standard_deviation": [0.5, 0.5, 0.5],
        "denormalize": True,
        "embedding": "converted_raw",
        "template": "arcface_112_v1",
        "converter_file": "crossface_ghost.onnx",
        "converter_url": _FF34 + "crossface_ghost.onnx",
    },
    "ghost_3": {
        "file": "ghost_3_256.onnx",
        "url": _FF30 + "ghost_3_256.onnx",
        "output_size": 256,
        "mean": [0.5, 0.5, 0.5],
        "standard_deviation": [0.5, 0.5, 0.5],
        "denormalize": True,
        "embedding": "converted_raw",
        "template": "arcface_112_v1",
        "converter_file": "crossface_ghost.onnx",
        "converter_url": _FF34 + "crossface_ghost.onnx",
    },
    # SimSwap 256 — arcface_112_v1 alignment, ImageNet mean/std input, [0,1]
    # output (no denorm), identity = converted + normalized embedding.
    "simswap": {
        "file": "simswap_256.onnx",
        "url": _FF30 + "simswap_256.onnx",
        "output_size": 256,
        "mean": [0.485, 0.456, 0.406],
        "standard_deviation": [0.229, 0.224, 0.225],
        "denormalize": False,
        "embedding": "converted_norm",
        "template": "arcface_112_v1",
        "converter_file": "crossface_simswap.onnx",
        "converter_url": _FF34 + "crossface_simswap.onnx",
    },
    # SimSwap 512 (unofficial) — native 512px decoder, plain [0,1] in/out.
    "simswap_512": {
        "file": "simswap_unofficial_512.onnx",
        "url": _FF30 + "simswap_unofficial_512.onnx",
        "output_size": 512,
        "mean": [0.0, 0.0, 0.0],
        "standard_deviation": [1.0, 1.0, 1.0],
        "denormalize": False,
        "embedding": "converted_norm",
        "template": "arcface_112_v1",
        "converter_file": "crossface_simswap.onnx",
        "converter_url": _FF34 + "crossface_simswap.onnx",
    },
    # BlendSwap 256 — image-source swapper (NOT embedding-based). The source is
    # an aligned face IMAGE crop (arcface_112_v2 @ 112), the target crop uses
    # the ffhq_512 template. [0,1] in/out. Model inputs named 'source'/'target'.
    "blendswap": {
        "file": "blendswap_256.onnx",
        "url": _FF30 + "blendswap_256.onnx",
        "output_size": 256,
        "mean": [0.0, 0.0, 0.0],
        "standard_deviation": [1.0, 1.0, 1.0],
        "denormalize": False,
        "embedding": "image",
        "template": "ffhq_512",
        "source_crop_key": "_src_crop_arcface_112_v2",
    },
    # UniFace 256 — image-source swapper. Source = ffhq_512 @ 256 image crop,
    # target = ffhq_512 template, [-1,1] in, de-normalized out.
    "uniface": {
        "file": "uniface_256.onnx",
        "url": _FF30 + "uniface_256.onnx",
        "output_size": 256,
        "mean": [0.5, 0.5, 0.5],
        "standard_deviation": [0.5, 0.5, 0.5],
        "denormalize": True,
        "embedding": "image",
        "template": "ffhq_512",
        "source_crop_key": "_src_crop_ffhq_256",
    },
    # HifiFace (unofficial) — 256px, mtcnn_512 alignment, [-1,1] in/out,
    # identity = converted + normalized embedding.
    "hififace": {
        "file": "hififace_unofficial_256.onnx",
        "url": _FF31 + "hififace_unofficial_256.onnx",
        "output_size": 256,
        "mean": [0.5, 0.5, 0.5],
        "standard_deviation": [0.5, 0.5, 0.5],
        "denormalize": True,
        "embedding": "converted_norm",
        "template": "mtcnn_512",
        "converter_file": "crossface_hififace.onnx",
        "converter_url": _FF34 + "crossface_hififace.onnx",
        # See "verify_tol" below. hififace's clean swaps sit further from the
        # outcome guard's threshold than any other model's here, so it can
        # afford a tighter one.
        "verify_tol": 0.65,
    },
    # InStyleSwapper256 A/B/C (VisoMaster) — inswapper architecture at 256 with
    # its own emap, so the identity path is the plain inswapper one. Three
    # checkpoints trained differently; offered side by side like hyperswap's.
    #
    # BOTH of the non-obvious values here were MEASURED, not read off a doc:
    #   * normalization — [0,1] in / no denorm. The [-1,1] arms return NaN, so
    #     this is not a preference, it is the only one that runs.
    #   * template — ffhq_512, NOT the arcface the upstream docs imply. Scored by
    #     identity transfer (cosine of the re-detected output against the source
    #     minus against the target), which is comparable across templates where a
    #     self-swap MAE is not: a different template is a different crop, so MAE
    #     compares two arms against two different references.
    #         reswapper (control, known arcface)  arcface +0.4243  ffhq +0.3819
    #         InStyle A                           arcface +0.6309  ffhq +0.6803
    #         InStyle B                           arcface +0.5804  ffhq +0.6522
    #         InStyle C                           arcface +0.6008  ffhq +0.6584
    #     The control lands on its own known-correct template, which is what
    #     makes the other three rows worth anything. n=3 pairs, single frames —
    #     enough to pick the template, NOT a quality claim against other models.
    #
    # MEASURED ON VIDEO AND IT LOSES — shared numbers in the CSCS note below.
    # On d2, counterbalanced, InStyleSwapper A is worse than realswap on both
    # people (paired t=+17.8 and +31.5). Note how badly the still-image probe
    # above predicted that: 0.81-0.83 identity SIMILARITY on frontal faceset
    # stills (~0.18 distance) became 0.4177 on real video, level with realswap's
    # 0.4052. Stills were fine for choosing an alignment template and worthless
    # for ranking quality.
    "instyleswapper_a": {
        "file": "InStyleSwapper256_Version_A.fp16.onnx",
        "url": _VISO + "InStyleSwapper256_Version_A.fp16.onnx",
        "output_size": 256,
        "mean": [0.0, 0.0, 0.0],
        "standard_deviation": [1.0, 1.0, 1.0],
        "denormalize": False,
        "embedding": "normed_emap",
        "template": "ffhq_512",
    },
    "instyleswapper_b": {
        "file": "InStyleSwapper256_Version_B.fp16.onnx",
        "url": _VISO + "InStyleSwapper256_Version_B.fp16.onnx",
        "output_size": 256,
        "mean": [0.0, 0.0, 0.0],
        "standard_deviation": [1.0, 1.0, 1.0],
        "denormalize": False,
        "embedding": "normed_emap",
        "template": "ffhq_512",
    },
    "instyleswapper_c": {
        "file": "InStyleSwapper256_Version_C.fp16.onnx",
        "url": _VISO + "InStyleSwapper256_Version_C.fp16.onnx",
        "output_size": 256,
        "mean": [0.0, 0.0, 0.0],
        "standard_deviation": [1.0, 1.0, 1.0],
        "denormalize": False,
        "embedding": "normed_emap",
        "template": "ffhq_512",
    },
    # CSCS (VisoMaster) — ffhq alignment, [-1,1] in/out, and the reason it is
    # here: it does NOT reuse buffalo_l's embedding. It ships its own recognizer
    # AND an id adapter, both taking the 112 ffhq source crop, and SUMS the two
    # L2-normalized results. Upstream describes that as being aimed at difficult
    # head poses, which is this project's standing open problem — but that is
    # their claim, unmeasured here. It is offered, not defaulted.
    #
    # Costs 1.26 GB across three files, which is why it is worth knowing it is
    # opt-in: on a 6GB card that is a real fraction of the budget.
    #
    # ── MEASURED 2026-08-24, AND THE CLAIM DOES NOT HOLD HERE ────────────────
    # d2.mp4 (2268 frames, person_a+person_c), counterbalanced A/B/C then C/B/A, all
    # six arms on the live production stack (RealityUX, GPEN Realistic, tensorrt,
    # 20 threads). `own` = cosine DISTANCE from the rendered face to the faceset
    # that was applied, judged by buffalo_l re-detecting the output. LOWER WINS.
    #
    #     model              person_a    person_c      both
    #     realswap           1.0017    0.4052    0.7896
    #     cscs               1.0175    0.6993    0.9850
    #     instyleswapper_a   1.0181    0.4177    0.9760
    #
    # Forward and reverse agreed to three decimals on every arm, so position did
    # not move identity (the engine-build penalty is a SPEED effect). Paired per
    # (frame, person), cscs is worse by +0.1018 on person_a (t=+38) and +0.2902 on
    # person_c (t=+125), winning only 5.6% of person_c's rows.
    #
    # THE STRUCTURAL FINDING, which outlives the ranking: all three models score
    # ~1.00 on person_a, the profile-limited person, and the swap rate was
    # IDENTICAL at 52.1% / 94.8% across all six arms — because the assign and
    # verify gates sit UPSTREAM of the swapper. A swap model cannot rescue a
    # track that never bound a source, so "best for challenging angles" is not a
    # property any swapper can deliver here. Same conclusion the 2026-08-23 duo
    # work reached from the other direction: the limiter is intake, not the net.
    #
    # Kept as options, NOT defaulted. Do not re-benchmark them hoping for a
    # different answer without first changing the intake path.
    "cscs": {
        "file": "cscs_256.onnx",
        "url": _VISO + "cscs_256.onnx",
        "output_size": 256,
        "mean": [0.5, 0.5, 0.5],
        "standard_deviation": [0.5, 0.5, 0.5],
        "denormalize": True,
        "embedding": "cscs_dual",
        "template": "ffhq_512",
        "recognizer_file": "cscs_arcface_model.onnx",
        "recognizer_url": _VISO + "cscs_arcface_model.onnx",
        "id_adapter_file": "cscs_id_adapter.onnx",
        "id_adapter_url": _VISO + "cscs_id_adapter.onnx",
        "source_crop_key": "_src_crop_ffhq_112",
    },
    # RealSwap — hyperswap and hififace as ONE swapper. `secondary` names a
    # second model from this same table; the processor loads both and mixes
    # their outputs (see _mix_outputs). The published contract is the PRIMARY's,
    # so ProcessMgr aligns, normalizes and de-normalizes exactly as it would for
    # hyperswap alone, and the secondary is re-warped into that crop space
    # internally. The pairing is cheap precisely because these two agree on
    # everything but alignment and identity projection: both are 256px, both
    # take [-1,1] in and out, and both emit their own face mask.
    "realswap": {
        "file": "hyperswap_1a_256.onnx",
        "url": _FF33 + "hyperswap_1a_256.onnx",
        "output_size": 256,
        "mean": [0.5, 0.5, 0.5],
        "standard_deviation": [0.5, 0.5, 0.5],
        "denormalize": True,
        "embedding": "normed",
        "template": "arcface",
        "secondary": "hififace",
    },
}


# ── Per-model outcome-guard tolerance ────────────────────────────────────────
# face_util.swap_moved_the_face rejects a swap that put the face somewhere the
# plate's face was not, by measuring keypoint displacement in interocular units.
# Its threshold (face_util.SWAP_MOVED_TOL = 1.0) is one number for every model,
# and that is one number too few: how far a CLEAN swap moves the keypoints is a
# property of the swapper. Measured over a 107-frame full-turn sweep, with the
# guard disabled so every frame's reading survives:
#
#                    clean swaps          frames the swap wrecks
#   hififace         max 0.42             from 0.61
#   hyperswap        max 0.79             from 0.79
#   inswapper        max 0.79             from 0.60   (distributions OVERLAP)
#
# hififace's clean band stops at 0.42 where the others run to 0.79, so 1.0 sits
# 2.4x above its worst honest frame and lets three wrecked ones through.
# hyperswap and inswapper are left alone deliberately: hyperswap's two bands are
# 0.004 apart and inswapper's overlap outright, so no threshold separates them
# and lowering either would start discarding real profiles to catch nothing.
#
# 0.65 is not a clean separator either — inside hififace's own band the readings
# interleave (0.61 wrecked, 0.71 clean, 0.88 wrecked) — so it is a stated trade,
# not a fitted boundary: it discards two frames that paint a face onto the back
# of a turned head, and costs one legitimate 88-degree profile, which reverts to
# the plate. That is the same trade the guard itself was introduced under.
#
# CALIBRATED ON ONE CLIP (a synthetic head, one source identity, 3 frames in the
# decision band). Re-measure on real footage before trusting the exact value;
# the mechanism is the durable part, the constant is not.
def verify_tol_for(swap_processor):
    """The outcome guard's tolerance for the loaded swap model, or None to use
    the global default. Reads the published attribute rather than the spec so a
    processor that never loaded a model cannot force a threshold."""
    return getattr(swap_processor, 'model_verify_tol', None)


# Batch the desktop profile by default, while retaining an explicit override
# and the conservative batch-1 laptop profile.  The transformed RealSwap graph
# is measured safe at B=8 on the 12 GB RTX 4070; B=4 is the normal cap so the
# rest of the pipeline still has room for detection, GPEN, and UltraMax.
def batch_swap_enabled() -> bool:
    configured = os.environ.get('ROOP_BATCH_SWAP')
    if configured is not None:
        return configured.strip().lower() in ('1', 'true', 'yes', 'on')
    try:
        import torch
        return (torch.cuda.is_available() and
                torch.cuda.get_device_properties(0).total_memory >= 10 * 1024 ** 3)
    except Exception as _degrade_error:
        _swallowed("roop/processors/FaceSwapInsightFace.py:428", _degrade_error, "fallback continued")
        return False


_BATCH_SWAP = batch_swap_enabled()


def _relax_batch_dim(model):
    """Make an exported swap graph genuinely batch-dynamic.

    Setting only the public input/output dimensions is not enough for the
    HyperSwap export used by RealSwap.  Its generator contains Constant ->
    Reshape nodes such as ``[1, 1024, 1, 1]``.  Those constants collapse an
    otherwise dynamic batch into the channel axis, so the next convolution sees
    ``B * C`` channels (4096 at B=8) and fails.  In ONNX Reshape, a zero means
    "copy the input dimension at this position".  Replacing *only the leading
    batch axis of shapes consumed by Reshape nodes preserves every spatial and
    channel dimension while carrying the actual batch through the graph.
    """
    # Some older exporters (notably GPEN) also list initializers as graph
    # inputs.  They are weights, not runtime tensors, and assigning them a
    # symbolic leading dimension corrupts the graph's declared convolution
    # shapes.  Only genuine runtime inputs participate in batching.
    initializer_names = {initializer.name for initializer in model.graph.initializer}
    for t in list(model.graph.input) + list(model.graph.output):
        if t.name in initializer_names:
            continue
        dims = t.type.tensor_type.shape.dim
        if len(dims):
            dims[0].dim_param = 'N'
            dims[0].ClearField('dim_value')

    constants = {
        node.output[0]: node for node in model.graph.node
        if node.op_type == 'Constant' and node.output and node.attribute
    }
    for node in model.graph.node:
        if node.op_type != 'Reshape' or len(node.input) < 2:
            continue
        constant = constants.get(node.input[1])
        if constant is None:
            continue
        tensor_attr = next((attr for attr in constant.attribute
                            if attr.name == 'value' and attr.HasField('t')),
                           None)
        if tensor_attr is None:
            continue
        shape = onnx.numpy_helper.to_array(tensor_attr.t)
        if shape.ndim != 1 or shape.size < 2 or int(shape[0]) != 1:
            continue
        dynamic_shape = np.array(shape, copy=True)
        dynamic_shape[0] = 0  # ONNX Reshape: copy input dimension zero.
        tensor_attr.t.CopyFrom(onnx.numpy_helper.from_array(
            dynamic_shape, tensor_attr.t.name))


def _freeze_convtranspose_reshape(model):
    """Mutate `model` in place so TensorRT can build its ConvTranspose layers.

    GHOST's generator reshapes the identity vector with a [1,-1,1,1] target and
    feeds it straight into a ConvTranspose. onnxruntime resolves the -1 to 512,
    but TensorRT keeps that inferred channel dimension dynamic and refuses to
    build the deconvolution ('IDeconvolutionLayer number of channels in `input`
    tensor must not be dynamic' → INVALID_NODE). Bake the -1 into its
    statically-inferable value for any Reshape feeding a ConvTranspose. This is
    numerically a no-op — the graph inputs are fixed-shape, so every internal
    shape is already static — verified bit-identical on CPU. Returns True if it
    changed anything (inswapper and the other emap swappers match nothing)."""
    try:
        inferred = onnx.shape_inference.infer_shapes(model)
    except Exception as _degrade_error:
        _swallowed("roop/processors/FaceSwapInsightFace.py:498", _degrade_error, "fallback continued")
        return False
    static_shapes = {}
    for vi in (list(inferred.graph.value_info) + list(inferred.graph.input)
               + list(inferred.graph.output)):
        dims = vi.type.tensor_type.shape.dim
        static_shapes[vi.name] = [
            (d.dim_value if (d.dim_param == '' and d.dim_value > 0) else None)
            for d in dims]
    convt_inputs = {n.input[0] for n in model.graph.node
                    if n.op_type == 'ConvTranspose' and n.input}
    inits = {i.name: i for i in model.graph.initializer}
    changed = False
    for node in model.graph.node:
        if node.op_type != 'Reshape' or node.output[0] not in convt_inputs:
            continue
        out_shape = static_shapes.get(node.output[0])
        if not out_shape or any(v is None for v in out_shape):
            continue
        shape_init = inits.get(node.input[1])
        if shape_init is None:
            continue
        arr = onnx.numpy_helper.to_array(shape_init)
        if -1 not in arr.tolist() or len(arr) != len(out_shape):
            continue
        shape_init.CopyFrom(onnx.numpy_helper.from_array(
            np.array(out_shape, dtype=arr.dtype), shape_init.name))
        changed = True
    return changed


def _profile_swap_batch(providers, model):
    """Use one cache-keyed TensorRT profile for the normal 1..8 swap range."""
    try:
        max_batch = int(os.environ.get('ROOP_BATCH_SWAP_MAX', '8'))
    except (TypeError, ValueError):
        max_batch = 8
    # Keep larger explicit batch settings on their existing path. They can need
    # a larger activation profile and should not silently reserve more VRAM.
    if not 2 <= max_batch <= 8:
        return providers
    initializers = {value.name for value in model.graph.initializer}
    input_shapes = {}
    for value in model.graph.input:
        if value.name in initializers:
            continue
        dims = []
        for dim in value.type.tensor_type.shape.dim:
            dims.append(int(dim.dim_value) if dim.HasField('dim_value') and dim.dim_value > 0
                        else None)
        input_shapes[value.name] = tuple(dims)
    from roop.trt_shape_profile import apply_swap_batch_profile
    return apply_swap_batch_profile(providers, input_shapes, max_batch=max_batch)


def _swap_providers(providers, model_key='face_swap', model_path=None):
    """Apply the configured TensorRT precision to the RealSwap session.

    ``mixed`` is intentionally allowed to reach RealSwap: TensorRT may keep
    numerically sensitive layers in FP32 while using FP16 kernels elsewhere.
    The old unconditional FP32 override hid the configured mixed mode and made
    it impossible to benchmark the real application.  Set ``ROOP_SWAP_FP32=1``
    for the known overflow-safe override; ``ROOP_SWAP_FP16=1`` remains as a
    backwards-compatible alias meaning "do not force FP32".
    """
    if os.environ.get('ROOP_SWAP_FP16', '0') == '1':
        return providers
    cfg = getattr(roop.globals, 'CFG', None)
    precision = str(getattr(cfg, 'trt_precision', 'mixed') or 'mixed').lower()
    force_fp32 = os.environ.get('ROOP_SWAP_FP32', '0') == '1' or precision == 'fp32'
    if not force_fp32:
        selected, decision = providers_for(
            model_key, providers, model_path, requested=precision)
        print(f"[RealSwap] TensorRT precision={decision.effective}; "
              f"policy={decision.model}; preserving guarded precision", flush=True)
        return selected
    return _force_fp32_providers(providers)


def _force_fp32_providers(providers):
    """The provider list with the TensorRT entry switched to an FP32 engine.

    Shared by the ``ROOP_SWAP_FP32`` / ``trt_precision=fp32`` override above and
    by the startup canary's fallback (``FaceSwapInsightFace._canary_gate``).
    """
    patched = []
    for p in providers:
        if isinstance(p, (tuple, list)) and len(p) == 2 and 'tensorrt' in str(p[0]).lower():
            name, opts = p[0], dict(p[1])
            opts['trt_fp16_enable'] = False
            # Separate engine cache so the FP32 swap engine never collides with
            # the FP16 engines TensorRT builds for the other models.
            cache = opts.get('trt_engine_cache_path')
            if cache and not str(cache).endswith('_swap_fp32'):
                fp32_cache = cache + '_swap_fp32'
                os.makedirs(fp32_cache, exist_ok=True)
                opts['trt_engine_cache_path'] = fp32_cache
            patched.append((name, opts))
        else:
            patched.append(p)
    return patched


def pose_embedding_for_target(source_faceset, target_face):
    """The unit identity vector for this target's head pose from a folder-upload bank or V2 pose cell.

    None means the set has neither, and the canonical source face is used. A tracked target is also
    tagged with its (segment, track) key so per-track temporal state does not cross queue slices."""
    if source_faceset is None:
        return None

    def read(name):
        return target_face.get(name) if isinstance(target_face, dict) else getattr(target_face, name, None)

    def number(name):
        try:
            return float(read(name) or 0.0)
        except (TypeError, ValueError):
            return 0.0

    track = read("_track_id")
    if track is not None:
        segment = int(getattr(getattr(roop.globals, "_segment_spec", None), "index", 0) or 0)
        key = (segment, int(track))
        for name, value in (("_segment_id", segment), ("_track_key", key)):
            if isinstance(target_face, dict):
                target_face[name] = value
            else:
                setattr(target_face, name, value)

    pose = (number("_adaptive_yaw"), number("_adaptive_pitch"))
    metadata = getattr(source_faceset, "faceset_metadata", None) or {}
    archive_format = (getattr(source_faceset, "archive_format", None)
                      or metadata.get("_archive_format"))
    views = max(len(getattr(source_faceset, "face_metadata", None) or []),
                len(getattr(source_faceset, "faces", None) or []))
    if (archive_format == "roop.fsz3d" and views > 1
            and bool(getattr(roop.globals, "occlusion_pose_emb_interp", True))):
        interpolate = getattr(source_faceset, "get_pose_matched_embedding", None)
        if callable(interpolate):
            try:
                vector = interpolate(pose[0], pose[1], device="cpu", smooth=True)
            except TypeError:
                try:
                    vector = interpolate(pose[0], pose[1], device="cpu")
                except TypeError:
                    vector = interpolate(pose[0], pose[1])
            except Exception as _degrade_error:
                _swallowed("roop/processors/FaceSwapInsightFace.py:pose_interp", _degrade_error,
                            "existing pose-cell selection continued")
                vector = None
            if vector is not None:
                try:
                    vector = np.asarray(vector, dtype=np.float32).reshape(-1)
                    norm = float(np.linalg.norm(vector))
                    if vector.size and np.isfinite(vector).all() and math.isfinite(norm) and norm > 1e-6:
                        return vector / norm
                except (TypeError, ValueError):
                    pass
    bank = getattr(source_faceset, "reference_embedding_for_pose", None)
    vector = bank(pose) if bank is not None else None
    if vector is None and (getattr(source_faceset, "pose_bins", None)
                           or getattr(source_faceset, "format_version", 1) >= 2):
        vector = source_faceset.pose_bin_embedding(pose)
    if vector is None:
        return None
    vector = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(vector))
    return vector / norm if math.isfinite(norm) and norm > 1e-6 else None


class FaceSwapInsightFace():
    processorname = 'faceswap'
    type = 'swap'

    # (size, template) -> feathered eye-band mask. Face-independent (the crop is
    # the template), so it is built once for the whole run.
    _EYE_MASK_CACHE = {}
    _LIP_MASK_CACHE = {}

    def __init__(self):
        self.plugin_options = None
        self.model_swap_insightface = None
        self.emap = None
        self.converter = None            # crossface embedding converter session
        self.converter_input = "input"
        self.embedding_mode = "normed_emap"
        self.source_crop_key = None      # image-source models: which pre-warped crop
        self.image_input_name = "target"
        self.embed_input_name = "source"
        self.loaded_model_key = None
        self.devicename = None
        self.pool = None        # SessionPool of extra sessions (TRT multi-context)
        self._swap_providers = None   # providers used to build the swap session(s)
        self._model_arg = None        # onnx path or serialized bytes handed to ORT
        self._trt_disabled = False    # set once we fall back off TensorRT for this model
        self._rebuild_failed = False  # True if CUDA/strict rebuild failed (prevents loops)
        self._rebuild_lock = threading.Lock()
        self._batch_unsupported = False   # set once RunBatch/RunBatchMulti fail for this model
        # Session id -> persistent CUDA input/output allocations.  A pool owns
        # independent TensorRT contexts, therefore each session needs its own
        # binding and must never borrow another session's output pointer.
        self._io_bindings = {}
        self._graph_slots = {}          # id(session) -> graph_tune.FixedIOSlot
        # Native TensorRT INT8/FP8/FP16 engine (roop.trt_quant), used in place
        # of the ORT session for batch-1 calls when `swap_quantization` is on.
        self._native = None
        self._native_tier = None
        self._native_order = None
        # Contract consumed by ProcessMgr — defaults match inswapper_128.
        self.model_output_size = 128
        self.model_mean = [0.0, 0.0, 0.0]
        self.model_standard_deviation = [1.0, 1.0, 1.0]
        self.model_denormalize = False
        self.model_template = "arcface"
        self.model_contract = None
        # A DeepFaceLab .dfm model in place of the ONNX swap net (Stage 3
        # addendum, processors/frame/dfm_swapper.py). None for every table model.
        self._dfm = None
        # Outcome-guard tolerance for this model; None = face_util's default.
        # See verify_tol_for / SWAP_MODELS above.
        self.model_verify_tol = None
        # Some swappers emit their own face mask as a SECOND graph output —
        # hififace and hyperswap both do. It says where the net actually
        # synthesised a face, which the paste matte cannot know: the matte is an
        # ellipse intersected with a landmark hull whose forehead extension runs
        # 60% above the brows and therefore into the HAIR. Measured against the
        # model's own verdict, 15-27% of the matte is territory hififace says is
        # not face on a frontal head, and 31% on a profile.
        #
        # The mask lands here, per thread, because the swap runs on N workers and
        # `Run` cannot change its return type without touching every caller
        # (RunBatch, RunBatchMulti, swap_batcher, ProcessMgr). ProcessMgr reads it
        # immediately after its own Run call, on the same thread.
        self.model_has_mask = False
        self._mask_tls = threading.local()
        # The ORIGINAL frame and the primary's crop affine, published per-thread
        # by ProcessMgr for the face about to be swapped. Only realswap reads it,
        # to crop its secondary net straight from the plate instead of from the
        # primary's already-resampled crop. None means "not available for this
        # face" and the derived-crop path is taken instead.
        self._plate_tls = threading.local()
        # How each composited face got its secondary crop. See mix_summary.
        self._plate_crops = 0
        self._derived_crops = 0
        # A second swapper this one routes to (RealSwap). None for every
        # single-net model, which is every model but `realswap`.
        self.secondary = None
        self.secondary_template = None
        # {track_id: routed_to_secondary}. Shared by every worker thread, hence
        # the lock: the routing latch is a property of the TRACK, so the frames
        # of one track are read and written from whichever workers happen to
        # take them.
        self._route_latch = {}
        self._route_lock = threading.Lock()
        # How much of a run actually used the second net. Without this a clean
        # result on real footage is ambiguous — "the second net helped" and "the
        # second net never ran" look identical from the audit.
        self._mixed_faces = 0
        self._seen_faces = 0
        self._lateral_skips = 0

    def Initialize(self, plugin_options: dict):
        if self.plugin_options is not None:
            if self.plugin_options["devicename"] != plugin_options["devicename"]:
                self.Release()

        self.plugin_options = plugin_options

        # Every run, not just the runs that load a model: track ids restart per
        # video, and the model is already loaded on the second one, so clearing
        # this inside the load block below would leave the previous clip's
        # latches deciding the opening frames of the next.
        with self._route_lock:
            self._route_latch.clear()
            self._mixed_faces = 0
            self._seen_faces = 0
            self._lateral_skips = 0

        # The rights overlay does not qualify the dynamic user-DFM class, so it
        # stays blocked until an exact artifact grant and identity are recorded.
        from roop.processors.frame import dfm_swapper
        requested = plugin_options.get("swap_model", "inswapper")
        if dfm_swapper.is_dfm_key(requested):
            if not dfm_swapper.rights_qualified():
                raise ValueError("DFM blocked: exact artifact rights are not qualified")
            self._initialize_dfm(requested, plugin_options)
            return

        from roop.processors.frame.model_registry import resolve_swap_model_key
        swap_model = resolve_swap_model_key(requested, SWAP_MODELS)
        spec = SWAP_MODELS[swap_model]

        # Reload when the user switched to a different swap model.
        if self.model_swap_insightface is not None and self.loaded_model_key != swap_model:
            self.Release()

        if self.model_swap_insightface is None:
            model_dir = resolve_relative_path('../models')
            conditional_download(model_dir, [spec["url"]])
            model_path = os.path.join(model_dir, spec["file"])

            self.embedding_mode = spec.get("embedding", "normed_emap")
            self.source_crop_key = spec.get("source_crop_key")
            # One parse serves the emap lookup now and the graph transforms below.
            _model, self.emap = self._parse_swap_model(
                model_path, self.embedding_mode == "normed_emap")

            # crossface embedding converter (ghost / simswap / hififace): a tiny
            # MLP that maps the buffalo_l ArcFace embedding into the identity
            # space the swap net was trained with. CPU is plenty for it — the
            # result is cached per source face, so it runs once per face per
            # model, not per frame.
            from roop.utilities import get_onnx_session_options
            _sess_opts = get_onnx_session_options()
            if spec.get("converter_url"):
                conditional_download(model_dir, [spec["converter_url"]])
                self.converter = onnxruntime.InferenceSession(
                    os.path.join(model_dir, spec["converter_file"]),
                    _sess_opts, providers=["CPUExecutionProvider"])
                self.converter_input = self.converter.get_inputs()[0].name
            else:
                self.converter = None

            # CSCS's own identity pair. Separate from `converter` on purpose:
            # a crossface converter maps an EMBEDDING we already have, these two
            # take an IMAGE and produce the space CSCS was trained on. CPU is
            # plenty — the result is cached per source face, so they run once per
            # face per model, not per frame.
            if spec.get("recognizer_url"):
                conditional_download(model_dir, [spec["recognizer_url"],
                                                 spec["id_adapter_url"]])
                self.cscs_rec = onnxruntime.InferenceSession(
                    os.path.join(model_dir, spec["recognizer_file"]),
                    _sess_opts, providers=["CPUExecutionProvider"])
                self.cscs_id = onnxruntime.InferenceSession(
                    os.path.join(model_dir, spec["id_adapter_file"]),
                    _sess_opts, providers=["CPUExecutionProvider"])
            else:
                self.cscs_rec = None
                self.cscs_id = None

            self.devicename = plugin_options["devicename"].replace('mps', 'cpu')

            swap_providers = _swap_providers(
                roop.globals.execution_providers,
                model_key=f'face_swap:{swap_model}', model_path=model_path)
            # Load once and apply the transforms this session needs. Freezing the
            # ConvTranspose reshape channel makes TensorRT-incompatible exports
            # (GHOST) buildable; batch relaxation is opt-in. If neither applies we
            # hand onnxruntime the path so it can memory-map the file directly.
            model_arg = model_path
            _changed = _freeze_convtranspose_reshape(_model)
            if _BATCH_SWAP:
                _relax_batch_dim(_model)
                _changed = True
            if _changed:
                model_arg = _model.SerializeToString()
            if _BATCH_SWAP:
                swap_providers = _profile_swap_batch(swap_providers, _model)

            # Remember what we built with so a run-time TensorRT failure can
            # rebuild this exact model on CUDA/CPU (see _rebuild_without_trt).
            self._swap_providers = swap_providers
            self._model_arg = model_arg
            self._trt_disabled = False
            self._rebuild_failed = False
            self._batch_unsupported = not spec.get("batch_capable", True)

            def _build(_i=0):
                from roop.strict_session import create_strictly_accelerated_session
                sess = create_strictly_accelerated_session(
                    model_arg, providers=swap_providers, tag=f'swapper:{swap_model}')
                baseline_probe.log_session(f'swapper:{swap_model}', sess,
                                           swap_providers, model_file=model_path)
                return sess

            self.model_swap_insightface = _build()

            # Assert the provider actually registered, then pay TensorRT's
            # first-inference engine build on a dummy tensor rather than on
            # frame 0 of the render. See roop/predictor.py for why a built
            # session is not evidence the requested provider is running.
            from roop import predictor
            predictor.verify_and_warmup(
                self.model_swap_insightface, swap_providers,
                f"swapper:{swap_model}",
                default_hw=(spec["output_size"],))

            # A TensorRT FP16/mixed swapper engine can build, warm up and run at
            # full speed while emitting the wrong picture (see roop/swap_canary).
            self._canary_gate(swap_model, spec)
            # `_build` (pool extras) closes over this name: after a fallback the
            # extras must be built on the providers the primary now runs on, not
            # on the TensorRT FP16 ones the canary just rejected.
            swap_providers = (
                [p for p in swap_providers if not self._is_trt(p)]
                if self._trt_disabled else self._swap_providers)

            # Resolve input tensor names by rank instead of assuming names:
            # rank-4 = the image (NCHW), rank-2 = the identity embedding.
            for inp in self.model_swap_insightface.get_inputs():
                rank = len(inp.shape)
                if rank == 4:
                    self.image_input_name = inp.name
                elif rank == 2:
                    self.embed_input_name = inp.name
            # Image-source models (BlendSwap/UniFace) have TWO rank-4 inputs, so
            # rank alone can't tell target from source — resolve by the names the
            # models expose ('target' / 'source').
            if self.embedding_mode == "image":
                names = [inp.name for inp in self.model_swap_insightface.get_inputs()]
                self.image_input_name = "target" if "target" in names else self.image_input_name
                self.embed_input_name = "source" if "source" in names else self.embed_input_name

            # CUDA graph for the single-face path, auto-tuned once per GPU
            # (processors/graph_tune.py). Only for a batch-1 session: a
            # batch-dynamic one (ROOP_BATCH_SWAP, cards >= 10 GB) is fed batches
            # of 1-8 by the cross-frame batcher, and a graph replays one shape.
            self._graph_slots = {}
            if not _BATCH_SWAP and not self._trt_disabled:
                swap_providers = self._attach_swap_graph(
                    swap_model, model_path, spec, swap_providers)

            # Optional TensorRT multi-context pool: the primary session plus
            # (N-1) independent extras so up to N worker threads can swap
            # concurrently instead of serialising behind the global GPU lock.
            if session_pool.pooling_enabled():
                n = session_pool.pool_size(
                    model_key=f"swapper:{swap_model}",
                    input_shape=(1, 3, spec["output_size"], spec["output_size"]))
                extras = [_build(i) for i in range(n - 1)]
                if self._graph_slots:
                    extras = [self._graph_or_plain(e, swap_model) for e in extras]
                self.pool = session_pool.SessionPool(
                    lambda i, _e=([self.model_swap_insightface] + extras): _e[i], n,
                    model_key=f"swapper:{swap_model}",
                    input_shape=(1, 3, spec["output_size"], spec["output_size"]))

            try:
                from roop.model_lifecycle import register_model_lifecycle, format_shape_from_session
                act_p = self.model_swap_insightface.get_providers()[0]
                in_shape = format_shape_from_session(self.model_swap_insightface)
                register_model_lifecycle(
                    model=f"faceswap:{swap_model}",
                    device=self.devicename,
                    provider=act_p,
                    # What the providers actually ask for. This used to say
                    # "fp32" for every inswapper while production ran it mixed.
                    precision=("mixed" if ("inswapper" not in swap_model
                                           or _canary_mod.trt_fp16_active(self._swap_providers))
                               else "fp32"),
                    input_shape=in_shape,
                    engine_cache="ENABLED" if "tensorrt" in act_p.lower() else f"N/A ({act_p})",
                    vram_cost="pooled" if self.pool is not None else "shared",
                    init_time="initialized",
                    session_id=id(self.model_swap_insightface),
                )
            except Exception as _reg_err:
                _swallowed("roop/processors/FaceSwapInsightFace.py:runtime_state_register", _reg_err)

            self._load_quantized(model_path, swap_model)

            # Publish the per-model contract ProcessMgr reads.
            self.model_output_size = spec["output_size"]
            self.model_mean = spec["mean"]
            self.model_standard_deviation = spec["standard_deviation"]
            self.model_denormalize = spec["denormalize"]
            self.model_template = spec.get("template", "arcface")
            # Stage 3: the same facts as one frozen, explicit contract
            # (roop/swapper_contract.py). `model_template` stays the table's
            # value, so every existing template comparison is unchanged; the
            # contract names the canonical template it resolves to.
            from roop.swapper_contract import contract_for
            self.model_contract = contract_for(swap_model, spec)
            # Absent for every model but hififace, which is the point: a model
            # without a measured value keeps face_util's shared default rather
            # than inheriting whichever one was loaded before it.
            self.model_verify_tol = spec.get("verify_tol")
            # Read from the GRAPH, not from the spec table: whether a net emits a
            # mask is a property of the file, and a hand-kept flag would be one
            # more thing to get wrong when a model is added.
            #
            # COUNTING the outputs is not enough, and CSCS is why: its export
            # leaks nine internal attribute tensors alongside the image, the
            # first of which is (1, 1024, 2, 2). Under a count test that reads as
            # "has a mask" and the pipeline then composites a 1024-channel
            # feature map. A mask is a SINGLE-CHANNEL map the size of the output,
            # so ask for that shape.
            self.model_has_mask = self._graph_emits_mask(
                self.model_swap_insightface, spec["output_size"])
            self.loaded_model_key = swap_model

            # ── RealSwap's second net ────────────────────────────────────────
            # Loaded through this same class rather than a bespoke loader, so it
            # inherits the TensorRT fallback, the session pool, the crossface
            # converter and the mask stashing without any of it being written
            # twice. The nested instance's own spec has no "secondary", so this
            # cannot recurse.
            secondary_key = spec.get("secondary")
            if secondary_key and secondary_key in SWAP_MODELS:
                sub = FaceSwapInsightFace()
                sub_options = dict(plugin_options)
                sub_options["swap_model"] = secondary_key
                self.secondary = sub           # before it loads, so Release() frees a half-loaded one too
                try:
                    sub.Initialize(sub_options)
                except Exception:
                    # Left loaded, the retry would find this key "ready" and render with one net only.
                    self.Release()
                    raise
                self.secondary_template = SWAP_MODELS[secondary_key].get(
                    "template", "arcface")
                # Both branches are batch-capable when ROOP_BATCH_SWAP is on.
                # `_relax_batch_dim` also patches HyperSwap's internal
                # Constant->Reshape batch axes; merely relaxing its public I/O
                # dimensions is insufficient.  RunBatchMulti keeps the two
                # nets' results indexed together before applying the existing
                # per-face affine and eyelid-band composite.
                self._batch_unsupported = not spec.get("batch_capable", True)

    def _initialize_dfm(self, key, plugin_options):
        """Load a ``.dfm`` (models/dfm/<name>.dfm) and publish its contract.

        The swap net is the DFM graph; nothing else in the pipeline changes. Its
        session is built on the same providers as a table model's, so TensorRT
        builds go through strict_session and inherit the runtime NaN/Inf guard;
        if the TensorRT build fails it is retried, loudly, on the chain without TensorRT.
        """
        from roop.processors.frame import dfm_swapper
        from roop.swapper_contract import contract_for
        if self.model_swap_insightface is not None and self.loaded_model_key != key:
            self.Release()
        if self._dfm is not None and self.loaded_model_key == key:
            return
        model_dir = resolve_relative_path('../models')
        path = dfm_swapper.dfm_path(key, model_dir)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"DFM model file not found: {path}")
        from roop.model_integrity import DownloadError, require_admitted_model_file
        try:
            require_admitted_model_file(path)
        except DownloadError as exc:
            raise ValueError(f"DFM model {key!r} is not admitted with verified bytes") from exc
        sidecar = dfm_swapper.load_sidecar(path)
        self.devicename = plugin_options["devicename"].replace('mps', 'cpu')
        providers = _swap_providers(roop.globals.execution_providers,
                                    model_key=f'face_swap:{key}', model_path=path)
        from roop.strict_session import create_strictly_accelerated_session
        try:
            session = create_strictly_accelerated_session(path, providers=providers, tag=f'swapper:{key}')
        except Exception as exc:
            fallback = [p for p in providers if not self._is_trt(p)]
            if not fallback:
                raise
            print(f"[FaceSwap] DFM {key}: accelerated session failed ({type(exc).__name__}: {exc}); "
                  f"retrying on {[p if isinstance(p, str) else p[0] for p in fallback]}")
            require_admitted_model_file(path)
            session = create_strictly_accelerated_session(path, providers=fallback, tag=f'swapper:{key}')
            self._trt_disabled = True
        self._dfm = dfm_swapper.DFMSwapper(session, sidecar)
        spec = dfm_swapper.spec_for(self._dfm.signature, path, sidecar)
        self.model_swap_insightface = session
        self.embedding_mode = "none"
        self.source_crop_key = None
        self.emap = None
        self.converter = None
        self.model_output_size = spec["output_size"]
        self.model_mean = spec["mean"]
        self.model_standard_deviation = spec["standard_deviation"]
        self.model_denormalize = False
        self.model_template = spec["template"]
        self.model_contract = contract_for(key, spec)
        self.model_verify_tol = None
        self.model_has_mask = (self._dfm.signature.celeb_mask_output is not None
                               or self._dfm.signature.face_mask_output is not None)
        self._batch_unsupported = True
        self.loaded_model_key = key
        print(f"[FaceSwap] DFM {key}: {self._dfm.signature.size}px {self._dfm.signature.layout}, "
              f"morph {self._dfm.morph_factor if self._dfm.signature.morph_input else 'n/a'}, "
              f"template {self.model_template}, mask {'yes' if self.model_has_mask else 'no'}")

    @staticmethod
    def _graph_emits_mask(session, output_size):
        """True when output[1] is a single-channel map matching the image.

        Accepts (1,1,S,S) and (1,S,S), and tolerates symbolic dims — an export
        with dynamic spatial axes still declares its CHANNEL count, which is the
        part that separates a mask from a leaked feature tensor.
        """
        outs = session.get_outputs()
        if len(outs) < 2:
            return False
        shape = list(outs[1].shape or [])
        if len(shape) == 4:
            chan, spatial = shape[1], shape[2:]
        elif len(shape) == 3:
            chan, spatial = 1, shape[1:]
        else:
            return False
        if chan != 1:
            return False
        return all((not isinstance(d, int)) or d == output_size for d in spatial)

    @staticmethod
    def _parse_swap_model(model_path, want_emap):
        """Parse the swap net's protobuf ONCE; returns (model, emap-or-None).

        `Initialize` used to call `onnx.load(model_path)` twice for every emap
        model: once here for the identity matrix, again for the graph transforms
        below it. For inswapper_128 (554 MB) that is 0.22 s warm / 0.42 s cold of
        pure duplicate parse per render start (measured 2026-10-12; hyperswap
        0.17 s, hififace 0.09 s for the one parse the transforms need anyway).
        The emap is read BEFORE any transform runs, from the pristine graph, so it
        is the same array it always was."""
        model = onnx.load(model_path)
        emap = FaceSwapInsightFace._find_emap(model.graph) if want_emap else None
        return model, emap

    @staticmethod
    def _find_emap(graph):
        """Locate the 512x512 identity-projection matrix (emap) embedded in the onnx."""
        for init in reversed(graph.initializer):
            arr = onnx.numpy_helper.to_array(init)
            if arr.ndim == 2 and arr.shape == (512, 512):
                return arr
        # Fallback: inswapper_128 stores emap as the last initializer.
        return onnx.numpy_helper.to_array(graph.initializer[-1])

    def _compute_latent(self, source_face: Face) -> np.ndarray:
        """Prepare the registered source identity vector per the loaded contract.
        Converter results are cached on the Face object (keyed by model) so the
        crossface MLP runs once per source face, not once per frame."""
        mode = self.embedding_mode
        source_embedding = None
        if mode in ("normed", "normed_emap", "converted_raw", "converted_norm"):
            # Validate before consulting the per-face latent cache: a cached
            # tensor must not let an unlabelled or cross-namespace vector reach
            # the swap graph. The contract values come from RecognitionModelSpec.
            from roop.swapper_contract import validate_source_face_embedding
            source_embedding = validate_source_face_embedding(
                source_face, self.model_contract,
                source="source face for %s" % self.loaded_model_key)
        if mode == "normed":
            cache_key = f"_latent_{self.loaded_model_key}"
            cached = source_face.get(cache_key) if hasattr(source_face, 'get') else None
            if cached is not None:
                return cached
            from roop.hyperswap_optimizer import get_hyperswap_source_cache
            latent = get_hyperswap_source_cache().get_latent(
                source_face, model_key=self.loaded_model_key, embedding_mode="normed"
            )
            return latent
        if mode in ("converted_raw", "converted_norm"):
            cache_key = f"_latent_{self.loaded_model_key}"
            cached = source_face.get(cache_key) if hasattr(source_face, 'get') else None
            if cached is not None:
                return cached
            converted = self.converter.run(None, {self.converter_input: source_embedding})[0]
            converted = converted.ravel()
            if mode == "converted_norm":
                converted = converted / np.linalg.norm(converted)
            latent = converted.reshape(1, -1).astype(np.float32)
            try:
                source_face[cache_key] = latent
            except Exception as _degrade_error:
                _swallowed("roop/processors/FaceSwapInsightFace.py:889", _degrade_error, "fallback continued")
                pass
            return latent
        if mode == "cscs_dual":
            cache_key = f"_latent_{self.loaded_model_key}"
            cached = source_face.get(cache_key) if hasattr(source_face, 'get') else None
            if cached is not None:
                return cached
            crop = source_face.get(self.source_crop_key) if hasattr(source_face, 'get') else None
            if crop is None:
                # Source ingested before the crops were attached. Falling back to
                # buffalo_l's vector would be WORSE than useless — it is a
                # different space, so it would produce a confident swap toward
                # nobody. Signal "no identity" and let the caller skip.
                return None
            blob = (crop[:, :, ::-1].astype(np.float32) / 255.0 - 0.5) / 0.5
            blob = blob.transpose(2, 0, 1)[None].astype(np.float32)
            def _emb(sess):
                v = sess.run(None, {sess.get_inputs()[0].name: blob})[0].reshape(-1)
                return v / (np.linalg.norm(v) or 1.0)
            # Summed, and deliberately NOT re-normalized afterwards: the sum's
            # magnitude is what carries the appearance/identity balance CSCS was
            # trained with, and normalizing it away measurably flattens it.
            latent = (_emb(self.cscs_rec) + _emb(self.cscs_id)).reshape(1, -1).astype(np.float32)
            try:
                source_face[cache_key] = latent
            except Exception as _degrade_error:
                _swallowed("roop/processors/FaceSwapInsightFace.py:915", _degrade_error, "fallback continued")
                pass
            return latent
        # Default: inswapper-family normed_embedding @ emap.
        cache_key = f"_latent_{self.loaded_model_key}"
        cached = source_face.get(cache_key) if hasattr(source_face, 'get') else None
        if cached is not None:
            return cached
        from roop.hyperswap_optimizer import get_hyperswap_source_cache
        latent = get_hyperswap_source_cache().get_latent(
            source_face, model_key=self.loaded_model_key, embedding_mode="normed_emap", emap=self.emap
        )
        return latent

    def _prepare_source_crop(self, source_face: Face) -> np.ndarray:
        """Image-source models (BlendSwap/UniFace): build the (1,3,H,W) source
        blob from the pre-warped aligned source crop (BGR→RGB, /255 — no
        mean/std, matching FaceFusion's prepare_source_frame). Cached per source
        face + model. Returns None when the crop is absent (source ingested
        before crops were attached — caller falls back to a no-op swap)."""
        cache_key = f"_srcblob_{self.loaded_model_key}"
        cached = source_face.get(cache_key) if hasattr(source_face, 'get') else None
        if cached is not None:
            return cached
        crop = source_face.get(self.source_crop_key) if hasattr(source_face, 'get') else None
        if crop is None:
            return None
        blob = crop[:, :, ::-1] / 255.0
        blob = blob.transpose(2, 0, 1)[np.newaxis].astype(np.float32)
        try:
            source_face[cache_key] = blob
        except Exception as _degrade_error:
            _swallowed("roop/processors/FaceSwapInsightFace.py:942", _degrade_error, "fallback continued")
            pass
        return blob

    def _compute_source_input(self, source_face: Face):
        """Return whatever the loaded model feeds into its source input: an
        image blob for image-source models, else the identity latent vector."""
        if self.embedding_mode == "image":
            return self._prepare_source_crop(source_face)
        return self._compute_latent(source_face)

    @staticmethod
    def _is_trt(p):
        name = p[0] if isinstance(p, (tuple, list)) else p
        return 'tensorrt' in str(name).lower()

    def _canary_gate(self, swap_model, spec):
        """Verify a TensorRT FP16/mixed swapper engine against CUDA FP32 and
        rebuild it safely if it is corrupt.

        Runs once, right after the session is built and warmed, and only when
        the TensorRT provider asked for FP16 kernels (nothing else can drift).
        On failure the swapper is rebuilt on the TensorRT FP32 engine (the same
        ``_swap_fp32`` cache ``ROOP_SWAP_FP32=1`` uses, ~15 ms vs ~5.6 ms for
        inswapper); if that cannot be built or also fails, on CUDA/CPU.
        ``self.swap_canary`` keeps the last result for diagnostics.
        """
        from roop import swap_canary
        self.swap_canary = None
        providers = self._swap_providers
        if not swap_canary.enabled() or not swap_canary.trt_fp16_active(providers):
            return
        reference_providers = swap_canary.non_trt_providers(providers)
        if not any('cuda' in str(p[0] if isinstance(p, (tuple, list)) else p).lower()
                   for p in reference_providers):
            return   # no GPU reference to compare against; nothing to verify with
        tag = f"swapper:{swap_model}"
        emap = self.emap if self.embedding_mode == "normed_emap" else None

        def _reference():
            return onnxruntime.InferenceSession(
                self._model_arg, get_onnx_session_options(), providers=reference_providers)

        result = swap_canary.check_engine(
            self.model_swap_insightface, _reference, tag, emap=emap)
        self.swap_canary = result
        if not result.ran:
            print(f"[SwapCanary] {tag}: skipped - {result.reason}", flush=True)
            return
        if result.passed:
            print(f"[SwapCanary] {tag}: OK - min SSIM {result.min_ssim:.4f} vs FP32 "
                  f"({result.seconds:.1f}s)", flush=True)
            return

        print(f"[SwapCanary] {tag}: FAILED - {result.reason}; cases={result.per_case}. "
              f"This TensorRT FP16/mixed engine would swap every face to the wrong picture "
              f"with no error. Rebuilding on a TensorRT FP32 engine.", flush=True)
        fp32 = _force_fp32_providers(providers)
        try:
            from roop.strict_session import create_strictly_accelerated_session
            self.model_swap_insightface = create_strictly_accelerated_session(
                self._model_arg, providers=fp32, tag=f'swapper:{swap_model}:fp32')
            baseline_probe.log_session(f'swapper:{swap_model}:fp32-fallback',
                                       self.model_swap_insightface, fp32)
            from roop import predictor
            predictor.verify_and_warmup(
                self.model_swap_insightface, fp32, tag + ":fp32-fallback",
                default_hw=(spec["output_size"],))
            self._swap_providers = fp32
            again = swap_canary.check_engine(
                self.model_swap_insightface, _reference, tag, emap=emap)
            if not again.passed:        # None = the check could not run: unverified after a known-bad engine
                raise RuntimeError(f"FP32 engine did not pass the canary: {again.reason}")
            self.swap_canary = again
            backend_manager.record_provider_degradation(
                "tensorrt-fp16", "tensorrt-fp32", result.reason, "swap canary", model=tag)
            print(f"[SwapCanary] {tag}: running on the TensorRT FP32 engine "
                  f"(min SSIM {again.min_ssim}).", flush=True)
        except Exception as exc:
            if is_fatal_cuda_error(exc):
                raise
            _swallowed("FaceSwapInsightFace.py:_canary_gate", exc,
                       "TensorRT FP32 fallback failed; using CUDA/CPU")
            print(f"[SwapCanary] {tag}: TensorRT FP32 rebuild failed "
                  f"({type(exc).__name__}: {exc}); falling back to CUDA/CPU.", flush=True)
            self._swap_providers = providers
            self._trt_disabled = False
            self._rebuild_failed = False
            self._rebuild_without_trt()

    def _rebuild_without_trt(self) -> bool:
        """Rebuild the swap session(s) with the TensorRT provider stripped out,
        keeping CUDA/CPU. Some torch_jit swap exports (notably GHOST) build a
        TensorRT engine that then fails shape verification at run time
        ('OrtValue shape verification failed. Current shape:{1,1024,2,2}
        Requested shape:{1,512,1,1}') because TRT mis-fuses the identity
        Reshape → ConvTranspose. The swap net is tiny (128-256px), so CUDA EP
        costs almost nothing. Returns False (→ caller re-raises) when TRT was
        already gone, so a genuine non-TRT error is not swallowed."""
        lock = getattr(self, '_rebuild_lock', None)
        with (lock if lock is not None else nullcontext()):
            if self._trt_disabled:
                # A concurrent worker that raced into the first rebuild can
                # retry once if the rebuild succeeded; if the rebuild itself
                # failed (e.g. poisoned CUDA -> ProviderAssertionError), stop.
                return not getattr(self, '_rebuild_failed', False)
            if not self._swap_providers:
                return False
            providers = [p for p in self._swap_providers if not self._is_trt(p)]
            if len(providers) == len(self._swap_providers):
                return False   # no TRT provider to strip — can't help, re-raise
            def _build(_i=0):
                from roop.strict_session import create_strictly_accelerated_session
                sess = create_strictly_accelerated_session(
                    self._model_arg, providers=providers,
                    tag=f'swapper:{self.loaded_model_key}:no-trt')
                baseline_probe.log_session(f'swapper:{self.loaded_model_key}:no-trt', sess,
                                           providers)
                return sess
            try:
                new_primary = _build()
                new_pool = None
                if self.pool is not None:
                    old_pool = self.pool
                    self.pool = None
                    # The failed TRT pool may still have leases on other workers.  Its
                    # release waits for them instead of clearing a live context while
                    # this fallback session is being published.
                    old_pool.release()
                    n = session_pool.pool_size(
                        model_key=f"swapper:{self.loaded_model_key}")
                    extras = [_build(i) for i in range(n - 1)]
                    new_pool = session_pool.SessionPool(
                        lambda i, _e=([new_primary] + extras): _e[i], n,
                        model_key=f"swapper:{self.loaded_model_key}")
                self.model_swap_insightface = new_primary
                if getattr(self, '_io_bindings', None) is not None:
                    self._io_bindings.clear()
                self._graph_slots = {}          # the graphed TRT sessions are gone
                if new_pool is not None:
                    self.pool = new_pool
                self._rebuild_failed = False
                self._trt_disabled = True
                self._swap_providers = providers
            except Exception:
                # Latch on error BEFORE raising so a failing strict/CUDA build
                # never loops rebuilds on subsequent frames.
                self._rebuild_failed = True
                self._trt_disabled = True
                raise
            print(f"[swap] '{self.loaded_model_key}' failed under TensorRT; "
                  f"rebuilt on CUDA/CPU for this model.")
            lead = providers[0] if providers else 'CPUExecutionProvider'
            backend_manager.record_provider_degradation(
                "tensorrt", lead if isinstance(lead, str) else lead[0], "TensorRT engine failed",
                "swap session", model=f"swapper:{self.loaded_model_key}")
            return True

    def set_plate_context(self, plate, M, usable):
        """Publish the plate and the primary's crop affine for the next Run.

        `usable` is ProcessMgr's call, not this processor's, because ProcessMgr
        is what knows whether the primary's crop is still a plain align_crop of
        the plate. Two cases where it is not, and where a plate-derived
        secondary crop would therefore sit in a different place from the base it
        is composited onto:

          * pixel boost > 1 -- the crop is imploded into INTERLEAVED SUBSAMPLE
            tiles, and a tile has no plate-space equivalent;
          * frontalization -- the crop has been warped to a frontal pose after
            alignment, so it is no longer align_crop(plate, kps).

        Both default off, so the shipped configuration takes the fast path.
        """
        self._plate_tls.ctx = (plate, M) if usable else None

    def clear_plate_context(self):
        """Drop the published plate. Not optional: left set, it would be served
        to the NEXT face on this thread, which is the same trap the swap mask
        has (see take_masks) -- and a stale plate would put another face's
        eyelids on this one."""
        self._plate_tls.ctx = None

    def _stash_masks(self, ort_outs, count=1):
        """Keep this call's mask output(s) for the calling thread to collect.

        `take_masks` below is the only reader, and it clears as it reads, so a
        model WITHOUT a mask cannot serve a stale one left behind by a previous
        model in the same session.
        """
        masks = None
        if len(ort_outs) > 1 and ort_outs[1] is not None:
            m = np.asarray(ort_outs[1])
            # (B,1,H,W) -> list of (H,W); some exports drop the channel axis.
            if m.ndim == 4:
                masks = [m[i, 0] for i in range(m.shape[0])]
            elif m.ndim == 3:
                masks = [m[i] for i in range(m.shape[0])]
        self._mask_tls.masks = masks if masks and len(masks) >= count else None

    def take_masks(self):
        """The mask(s) from this thread's most recent inference, or None. Clears,
        so each swap's mask is consumed exactly once."""
        masks = getattr(self._mask_tls, 'masks', None)
        self._mask_tls.masks = None
        return masks

    def _republish_masks(self, masks):
        """Publish a batch's worth of masks that were collected one call at a
        time, so a sequential fallback keeps the batched path's contract: the
        caller does ONE take_masks() and expects one mask per crop.

        A partial set is published as None rather than as a short list — the
        caller pairs masks to crops by position, so a gap would misattribute
        every mask after it to the wrong face.
        """
        self._mask_tls.masks = (
            masks if masks and all(m is not None for m in masks) else None
        )

    def _load_quantized(self, model_path, swap_model):
        """Move the batch-1 path onto a native reduced-precision engine.

        `swap_quantization`: 'off' (ORT, the default), 'auto' (FP8 on compute
        capability >= 8.9, INT8 on 8.0-8.6, FP16 below), or a tier forced by
        name. The ORT session stays loaded: batched calls, the tensor names and
        the fallback all still use it. Every failure here is printed and leaves
        the ORT path in charge -- a quantized engine that did not load must not
        look like one that did.
        """
        self._native, self._native_tier = None, None
        cfg = getattr(roop.globals, 'CFG', None)
        mode = str(getattr(cfg, 'swap_quantization', 'off') or 'off').lower()
        if mode in ('off', '', 'none'):
            return
        if not any(self._is_trt(p) for p in (self._swap_providers or ())):
            print(f"[swap] swap_quantization={mode} needs the TensorRT provider; "
                  f"staying on ORT {self._swap_providers}", flush=True)
            return
        from roop import trt_quant
        device_id = int(getattr(roop.globals, 'cuda_device_id', 0) or 0)
        try:
            engine, tier, rebuilt = trt_quant.ensure_engine(
                model_path, tier=None if mode == 'auto' else mode, device_id=device_id)
            contexts = self.pool._admission_limit if self.pool is not None else 1
            runner = trt_quant.NativeTRTRunner(engine, device_id=device_id, contexts=contexts,
                                               source_path=model_path)
            order = [o.name for o in self.model_swap_insightface.get_outputs()]
            if sorted(order) != sorted(runner.outputs):
                raise trt_quant.QuantizationError(
                    f"engine outputs {runner.outputs} != graph outputs {order}")
            probe = {n: np.zeros(runner.shapes[n], np.float32) for n in runner.inputs}
            if not all(np.isfinite(o).all() for o in runner.run(probe)):
                raise trt_quant.QuantizationError("engine produced non-finite output")
        except trt_quant.CalibrationSetMissing as error:
            print(f"[swap] swap_quantization={mode}: no calibration set at {error}. "
                  f"Run tools/build_calibration_set.py; staying on ORT.", flush=True)
            return
        except Exception as error:
            print(f"[swap] swap_quantization={mode}: native engine unavailable "
                  f"({type(error).__name__}: {error}); staying on ORT.", flush=True)
            return
        self._native_order = order
        self._native, self._native_tier = runner, tier
        note = f", rebuilt: {', '.join(rebuilt)}" if rebuilt else ""
        print(f"[swap] '{swap_model}' batch-1 swaps run on a native TensorRT "
              f"{tier.upper()} engine ({engine.name}, {contexts} context(s){note})",
              flush=True)

    def _swap_graph_feeds(self, session, size):
        """Initial inputs for the tune and the slot: a face-like target in the model's input
        range and a unit-norm identity (or a second image for image-source models)."""
        from roop.processors import graph_tune
        rng = np.random.default_rng(5)
        feeds = {}
        for inp in session.get_inputs():
            dt = graph_tune._NP.get(inp.type, np.float32)
            shape = [d if isinstance(d, int) and d > 0 else (1 if k == 0 else size)
                     for k, d in enumerate(inp.shape)]
            if len(shape) == 4:
                feeds[inp.name] = graph_tune.probe_input(shape[-1]).astype(dt).reshape(shape)
            else:
                v = rng.standard_normal(shape).astype(np.float32)
                feeds[inp.name] = (v / max(float(np.linalg.norm(v)), 1e-6)).astype(dt)
        return feeds

    def _attach_swap_graph(self, swap_model, model_path, spec, providers):
        """Decide the graph for this swap model; when kept, rebuild the primary session with
        capture on and give it a slot. Returns the chain the pool extras must use."""
        from roop.processors import graph_tune
        from roop.strict_session import create_strictly_accelerated_session
        if not str(getattr(self, 'devicename', '') or '').startswith('cuda'):
            return providers
        if not graph_tune.gpu_capable(providers):
            return providers
        cfg = getattr(roop.globals, 'CFG', None)
        if str(getattr(cfg, 'swap_quantization', 'off') or 'off').lower() not in ('off', '', 'none'):
            return providers    # batch-1 swaps run on the native quantized engine instead
        dev_id = int(getattr(roop.globals, 'cuda_device_id', 0) or 0)
        primary = self.model_swap_insightface
        size = int(spec["output_size"])
        try:
            feeds = self._swap_graph_feeds(primary, size)
            if any(np.shape(v)[0] != 1 for v in feeds.values()):
                return providers
            self._graph_feeds = feeds
            self._graph_primary = self.image_input_name
            def builder(chain):
                return create_strictly_accelerated_session(
                    self._model_arg, providers=chain, tag=f'swapper:{swap_model}')
            plan = graph_tune.decide(
                model_path, providers, builder,
                name=f'swap_{swap_model}', device_id=dev_id, tag=f'swap:{swap_model}',
                plain_session=primary, feeds=feeds, primary=self.image_input_name,
                env=graph_tune.MODEL_ENV)
            if not plan:
                return providers
            self._graph_plan = plan
            self._graph_plain_chain = providers
            chain = graph_tune.graph_providers(providers)
            sess = builder(chain)
            self._graph_slot_for(sess)
            self.model_swap_insightface = sess  # the plain primary is dropped
        except Exception as exc:
            _swallowed("roop/processors/FaceSwapInsightFace.py:graph", exc, "plain swap session")
            self._graph_slots = {}
            return providers
        return chain

    def _graph_or_plain(self, session, swap_model):
        """A pool extra built with capture on: its recorded slot, or, if recording fails, a
        plain session in its place (an unrecorded graph session would record mid-render)."""
        try:
            self._graph_slot_for(session)
            return session
        except Exception as exc:
            _swallowed("roop/processors/FaceSwapInsightFace.py:graph_extra", exc, "plain extra")
            print(f"[swap] CUDA graph capture failed for a pool session ({type(exc).__name__}); "
                  f"that session runs plain.", flush=True)
            from roop.strict_session import create_strictly_accelerated_session
            return create_strictly_accelerated_session(
                self._model_arg, providers=self._graph_plain_chain, tag=f'swapper:{swap_model}')

    def _graph_slot_for(self, session):
        """Give a graphed session its fixed slot (and capture it now, not on frame 0)."""
        from roop.processors import graph_tune
        dev_id = int(getattr(roop.globals, 'cuda_device_id', 0) or 0)
        slot = graph_tune.make_slot(self._graph_plan, session, device_id=dev_id,
                                    feeds=self._graph_feeds, primary=self._graph_primary)
        self._graph_slots[id(session)] = slot
        return slot

    def _infer(self, feed):
        """Run the swap net, transparently falling back off a broken TensorRT
        engine to CUDA/CPU the first time a SINGLE-FRAME (batch=1) call fails
        (see _rebuild_without_trt). Shared by Run / RunBatch / RunBatchMulti.

        A batch>1 failure must NOT trigger this: for a model whose export has
        an internal reshape baked to batch=1 (e.g. hyperswap), batch>1 failing
        says nothing about whether batch=1 works under TensorRT — it does,
        measured at ~24ms/call vs ~600ms/call once wrongly disabled here (a
        25x regression that used to hit every single-frame swap for the rest
        of the run). RunBatch/RunBatchMulti already have their own fallback
        to sequential Run() calls for exactly this case, and each of those
        goes through _infer() again with batch=1 — so re-raising immediately
        here just lets that fallback's own single-frame calls get a fair,
        unpoisoned shot at TensorRT instead of inheriting a CUDA-only session
        that a batch-shape problem, not a real TRT failure, forced onto them.
        """
        batch_size = feed[self.image_input_name].shape[0]
        is_batch1 = batch_size <= 1
        native = getattr(self, '_native', None)
        if native is not None and is_batch1:
            from roop.trt_health import cuda_replay_session, run_with_cuda_replay, validate

            def native_run():
                outs = native.run(feed)
                return [outs[native.outputs.index(n)] for n in self._native_order]

            def cuda_run():
                with self._rebuild_lock:
                    session = getattr(self, '_native_cuda_replay', None)
                    if session is None:
                        session = self._native_cuda_replay = cuda_replay_session(
                            self._model_arg, self._swap_providers)
                return validate(session.run(self._native_order, feed), reject_zero=False)

            return run_with_cuda_replay(f'swapper:{self.loaded_model_key}:native', native_run, cuda_run)
        def _run(session):
            # A graphed session (graph_tune) is only ever run through its own
            # fixed slot: a replay reads the device addresses it captured.
            slots = getattr(self, '_graph_slots', None)
            slot = slots.get(id(session)) if slots else None
            if slot is not None:
                if not slot.matches(feed, dtype=False):
                    raise RuntimeError(
                        f"graphed swap session fed {[np.shape(v) for v in feed.values()]}; "
                        f"it was captured at {[v.shape for v in slot.initial.values()]}")
                return slot.run_many(feed)
            # IO binding is intentionally tried inside the session lease.  This
            # keeps the preallocated CUDA buffers associated with the exact ORT
            # / TensorRT execution context that owns the call.
            if os.environ.get('ROOP_ORT_IO_BINDING', '1') != '0':
                if getattr(self, '_io_bindings', None) is None:
                    self._io_bindings = {}
                key = id(session)
                binding = self._io_bindings.get(key)
                if binding is None:
                    binding = CudaOrtIOBinding(
                        session, int(getattr(roop.globals, 'cuda_device_id', 0) or 0))
                    self._io_bindings[key] = binding
                bound = binding.run(feed)
                if bound is not None:
                    return bound
            return session.run(None, feed)
        trt_was_disabled = getattr(self, '_trt_disabled', False)
        from roop.trt_health import allow_batch_split
        try:
            with nullcontext() if is_batch1 else allow_batch_split(batch_size):
                if self.pool is not None:
                    with self.pool.lease() as sess:
                        return _run(sess)
                return _run(self.model_swap_insightface)
        except Exception as exc:
            if is_fatal_cuda_error(exc) or trt_was_disabled:
                raise
            if not is_batch1 or not self._rebuild_without_trt():
                raise
            if self.pool is not None:
                with self.pool.lease() as sess:
                    return _run(sess)
            return _run(self.model_swap_insightface)

    # ── RealSwap: two nets, one crop ─────────────────────────────────────────

    @staticmethod
    def _crop_to_crop(kps, size, src_template, dst_template):
        """The affine carrying a crop aligned on `src_template` into
        `dst_template`'s crop space, for THIS face: M_dst @ inv(M_src).

        Computed per face because that is exact and costs nothing — two umeyama
        fits on 5 points, against a face that takes ~210 ms end to end.

        It is NOT, however, meaningfully face-dependent, and the comment here
        used to claim it was. The reasoning was that estimate_norm is a
        least-squares SIMILARITY fit, so it lands the keypoints near the
        template rather than on it, and a profile fits a frontal 5-point
        template far worse than a frontal head does — so the two crops' relation
        should inherit that residual. Measured, it does not: between a frontal
        and a profile keypoint set the matrix moves by 1.1e-05 on a 256px crop,
        because the residual enters the composition only at second order. So
        this could equally be a cached constant per (size, template pair); it is
        left per-face because exactness is free here and a cache is one more
        thing to invalidate.
        """
        from roop.face_util import estimate_norm
        pts = np.asarray(kps, dtype=np.float32).reshape(5, 2)
        src = np.vstack([estimate_norm(pts, size, src_template), [0, 0, 1]])
        dst = np.vstack([estimate_norm(pts, size, dst_template), [0, 0, 1]])
        return (dst @ np.linalg.inv(src))[:2].astype(np.float32)

    @staticmethod
    def _warp_chw(chw, M, size):
        """Resample a [3,H,W] float tensor through a 2x3 affine.

        LANCZOS4, not the obvious INTER_LINEAR, because a routed face is
        resampled TWICE — into the secondary's template space and back — and
        bilinear is far more destructive over a round trip than it looks.
        Measured over 12 real profile crops, detail retained after the pair of
        warps (Laplacian variance against the un-warped crop):

            INTER_LINEAR    35.8%      <- throws away nearly two thirds
            INTER_CUBIC     71.4%
            INTER_LANCZOS4  81.6%

        This was a live quality bug, not a micro-optimisation: bilinear here
        softened every routed face before the second net even saw it, and on
        contact/profile footage two thirds of faces route. It showed up as
        "the face is blurred with no definite landmarks", and it was visible in
        the sweep's own `ghost` column all along — realswap read 0.931/0.917 at
        profile against hyperswap's 0.945/0.944 and native hififace's
        0.955/0.942, i.e. softer than BOTH of its parents, which a derived crop
        has no business being.

        BORDER_REPLICATE for the same reason align_crop uses it: the two
        templates do not frame the face identically, so one crop's edge maps
        outside the other's, and a black wedge there is a hard edge the net
        never saw in training.
        """
        img = np.ascontiguousarray(np.asarray(chw).transpose(1, 2, 0))
        c_min, c_max = float(np.min(chw)), float(np.max(chw))
        # CUDA's bicubic sampler is the closest hardware path to the existing
        # high-detail LANCZOS4 contract.  It avoids a CPU-bound 256x256 warp on
        # every RealSwap secondary crop; set ROOP_GPU_AFFINE=0 for an exact
        # OpenCV/LANCZOS comparison while diagnosing quality.
        out = None
        if os.environ.get('ROOP_GPU_AFFINE', '1') != '0':
            out = cuda_warp_affine(img, M, (size, size), border_mode='replicate',
                                   interpolation='bicubic')
        if out is None:
            out = cv2.warpAffine(img, M, (size, size), flags=cv2.INTER_LANCZOS4,
                                 borderMode=cv2.BORDER_REPLICATE)
        if c_min < c_max:
            np.clip(out, c_min, c_max, out=out)
        return np.ascontiguousarray(out.transpose(2, 0, 1))

    @staticmethod
    def _prepare_blob(crop, model):
        """A BGR uint8 crop -> the model's input blob.

        Delegates to procmgr_tiling.to_blob, which is the same function
        `prepare_crop_frame` uses. This used to be a hand-copy of it, carrying a
        comment that the two had to be kept in step because a divergence would
        silently feed realswap's SECOND net a differently-scaled image. Sharing
        the definition is what actually keeps that true.
        """
        from roop.procmgr_tiling import to_blob
        return to_blob(crop, model.model_mean, model.model_standard_deviation)

    @staticmethod
    def _compose_affine(outer, inner):
        """The 2x3 affine equivalent to applying `inner` and then `outer`."""
        a = np.vstack([np.asarray(outer, dtype=np.float64), [0, 0, 1]])
        b = np.vstack([np.asarray(inner, dtype=np.float64), [0, 0, 1]])
        return (a @ b)[:2].astype(np.float32)

    def _renormalize(self, blob, src, dst):
        """Re-express an input blob prepared for `src`'s mean/std in `dst`'s.

        A no-op for the shipped pairing — hyperswap and hififace both take
        [-1,1] — but the pairing is a table entry, and a mismatched one would
        otherwise show up as a colour shift in half the face rather than as an
        error.
        """
        s_mean = np.asarray(src.model_mean, dtype=np.float32).reshape(3, 1, 1)
        s_std = np.asarray(src.model_standard_deviation, dtype=np.float32).reshape(3, 1, 1)
        d_mean = np.asarray(dst.model_mean, dtype=np.float32).reshape(3, 1, 1)
        d_std = np.asarray(dst.model_standard_deviation, dtype=np.float32).reshape(3, 1, 1)
        if np.array_equal(s_mean, d_mean) and np.array_equal(s_std, d_std):
            return blob
        return ((blob * s_std + s_mean) - d_mean) / d_std

    # ── The composition rule ─────────────────────────────────────────────────
    # hyperswap is the base for the whole face; hififace contributes ONLY the
    # eyelid / eyelash band around each eye.
    #
    # This is the user's own brief, given by feature rather than by pose:
    # hyperswap is the better model for faithfulness to the faceset and for the
    # nose, eye interior, mouth, chin and cheeks; hififace is the better one for
    # eyelids, eyelashes and expression. So the base is hyperswap and hififace
    # fills the ~15-20% it is weak at.
    #
    # It replaces a pose ROUTER that sent whole faces to hififace past ~80 deg of
    # yaw. That was measured on real contact footage (d1, 170 routed faces) and
    # is not coming back: identity to the faceset fell to 0.168 against
    # hyperswap's 0.424 -- 0.26 of identity for no gain in sharpness (90.2 vs
    # 93.6) -- and it read on screen as "the face is not visible, no definitive
    # landmark". The synthetic sweep had predicted only 0.35 -> 0.23; real
    # footage was more than twice as bad.
    #
    # Why a region composite is allowed here when a uniform blend is not: an
    # identity swap MOVES the features, so cross-dissolving two differently
    # shaped WHOLE faces superimposes two sets of them and there is no strength
    # at which that does not double (angle-handling-three-layers). Both crops
    # here are aligned from the SAME keypoints, so each eye lands in the same
    # place in both, and the blend is confined to a band whose feathered edge
    # falls on skin -- brow ridge above, cheek below -- where there is no feature
    # to double. `ghost` in the angle sweep is the check: above 1.0 means the two
    # faces are superimposing.
    # The band is an ANNULUS, not a disc: the lid margins and lashes are
    # hififace's, the eye APERTURE inside them stays hyperswap's. That is the
    # brief read exactly -- hififace for "eyelids, eyelashes, expression",
    # hyperswap for "nose, EYES, mouth, chin, cheeks" -- and it is also what the
    # measurement points to. A disc over the whole eye cost a mean 0.041 of
    # identity over the six non-profile cells of the yaw sweep, against a total
    # hyperswap->hififace gap of 0.118 in those same cells: 16.6% of the crop
    # AREA bought 34% of the available identity gap, about twice its share,
    # because ArcFace draws more identity per pixel from the periocular
    # interior than from anywhere else on a face. Keeping the aperture is the
    # attempt to put that back.
    # GRADED (yaw sweep, 1310 paired frames, 786 of them non-profile):
    #
    #                  hyperswap  hififace   disc  annulus
    #   id_source         0.7934    0.6751 0.7525   0.7645   +0.0120 vs disc
    #   eyes drift        0.0282    0.0247 0.0254   0.0245   -0.0009
    #   ghost             0.9530    0.9002 0.9172   0.9151   -0.0021
    #
    # Identity is higher on 95.7% of frames (t=+48.5) and the eye geometry did
    # NOT spring back -- it improved, to just under hififace's own 0.0247
    # (t=-9.4). Nose and mouth are unmoved. So the annulus is kept.
    #
    # But the reasoning that produced it did NOT hold, and that is the useful
    # part: cutting 61% of the band's AREA recovered only 29% of the identity
    # the disc gave up. Had the aperture been the identity-dense region, it
    # would have recovered most of it. The cost is spread across the band, if
    # anything weighted toward the lid ring that is still the secondary's. Do
    # not shrink this band further expecting identity back at that rate.
    #
    # Unfixed by this, and now the composite's largest single cost: `ghost` is
    # 0.038 below hyperswap and the annulus did not improve it (-0.0021).
    # Less secondary area bought no sharpness. One untested explanation is that
    # an annulus has TWO feathered edges rather than one, the inner running
    # straight across the eye. Measure before acting on that.
    # Radii are fractions of the interocular distance. The aperture is far wider
    # than it is tall -- an eye is a slit, not a disc -- so the inner ellipse
    # needs its own x and y factors; a single one either swallows the lid or
    # leaves the iris exposed.
    # ── LASH BAND (2026-08-21) ───────────────────────────────────────────────
    # The user's requirement, given directly: RealSwap's identity must match
    # hyperswap's, and only the EYELASHES come from hififace. That is a
    # different shape from the lid ring above, and it inverts the trade.
    #
    # The lid ring handed hififace a wide band of periocular SKIN, which is
    # where ArcFace reads identity most densely, and it only ever gave the
    # lashes half strength once opacity came down to 0.5. So it paid identity
    # for skin it did not need and still did not own the lashes outright.
    #
    # The band is now the LASH LINE only: a thin ring hugging the eye aperture,
    # at FULL opacity so the lashes really are hififace's, with the lid, brow,
    # socket and every other periocular pixel left to the base model. Radii are
    # fractions of the interocular distance; the aperture is a slit, far wider
    # than it is tall, so x and y are separate.
    # SIZED TO THE USER'S SPLIT: hififace 15%, hyperswap 85%. Measured against a
    # face oval fitted to this template (which is 36.1% of the crop -- the rest
    # is hair and background, so "% of the crop" understates the split by ~2.8x
    # and is the wrong number to quote):
    #
    #     outer_x  outer_y   % of FACE   % of crop
    #        0.40     0.26      11.52%       4.16%
    #        0.42     0.28      13.89%       5.08%
    #        0.44     0.30    * 15.16% *     5.60%
    #        0.45     0.32      17.24%       6.45%
    #
    # 0.44 horizontally is also the practical ceiling: the eye centres sit at
    # +-0.5 sep, so anything wider runs the two ellipses into each other across
    # the NOSE BRIDGE, which is the base model's outright.
    #
    # The aperture stays punched out at full size. That is the brief read
    # literally -- hififace for "eyelids, eyelashes, expression", hyperswap for
    # "nose, EYES, mouth, chin, cheeks" -- so the eye INTERIOR is the base
    # model's and the ring of lid and lash around it is the secondary's.
    _EYE_APERTURE_X = 0.225   # the eye opening itself -- stays the BASE model's
    _EYE_APERTURE_Y = 0.066
    _OUTER_X = 0.44           # outer edge of the lid+lash ring
    _OUTER_Y = 0.30
    _EYE_LIFT = 0.03          # upper lashes are longer than lower
    _EYE_FEATHER = 0.05       # small: the old 0.16 was wider than the ring
                              # itself and blurred it into a uniform blend.
    # Peak opacity of the band. 1.0 = the lid ring is wholly the secondary's,
    # which is what shipped. Lower values keep some of the base model inside the
    # ring itself, which is a DIFFERENT lever from shrinking the band: the
    # annulus cut 61% of the band's AREA and recovered only 29% of the identity
    # the disc gave up, because the cost is not at the aperture -- it is spread
    # through the ring, which area-shrinking never touched. Opacity attacks the
    # ring directly.
    #
    # MEASURED AND SET TO 0.5 (2026-08-21). The curve, yaw sweep at production
    # settings, non-profile, as a fraction of the full band's effect:
    #
    #   alpha    id_source    eyes     ghost    id cost  eye gain  ghost cost
    #   0.00      0.7897     0.0279   0.9514        0%        0%          0%
    #   0.25      0.7898     0.0272   0.9338        0%       19%         47%
    #   0.50      0.7851     0.0261   0.9213       15%       49%         80%
    #   1.00      0.7597     0.0242   0.9139      100%      100%        100%
    #
    # Identity cost is strongly CONVEX in opacity -- nearly all of it lives in
    # the top half of the range -- while eye gain is roughly linear. That is why
    # opacity works where AREA did not: the annulus cut 61% of the band's area
    # and recovered only 29% of the identity, because the cost is not at the
    # aperture. It is peak secondary content, and this is the lever for it.
    #
    # Confirmed on real footage, which is what the value is set on: d5, 6158
    # paired rows, identity distance to the faceset 0.5308 -> 0.4804 against the
    # full band (t=-88.3, better on 91.0% of frames), closing 65% of the gap to
    # plain hyperswap (+0.0776 -> +0.0272). Note the sweep predicted 85%: it
    # over-promises, as it has every time hififace is involved, so treat its
    # deltas as a direction and a ranking, never as the size of the effect.
    #
    # 0.25 was rejected despite being FREE on identity in the sweep: it keeps
    # only 19% of the eyelid gain, and the eyelid gain is the entire reason the
    # user chose to keep this band.
    #
    # Not an env knob. A knob defaulting to the old behaviour is the old
    # behaviour for everyone.
    # The measured production setting is 0.5.  Keeping the secondary eye-band
    # at full opacity reintroduces doubled brows/eyelids and a visible tone
    # boundary when the two aligned nets disagree, especially on close faces.
    _EYE_ALPHA = float(os.environ.get('ROOP_REALSWAP_BAND_ALPHA', '0.5') or '0.5')
    # Past this yaw (degrees, solve_pose_jaw_5pt) the face is in profile and the
    # secondary's eyelid band is skipped: the primary alone is kept for that face.
    _LATERAL_SKIP_DEG = float(os.environ.get('ROOP_REALSWAP_LATERAL_SKIP_DEG', '65') or '65')

    # How much secondary (hififace) goes into the BASE -- every pixel, including
    # the identity-dense skin the band deliberately avoids.
    #
    # This is the knob the block above says not to reach for. 0.15 was added on
    # 2026-08-22 with no measurement, against a comment recording that hififace
    # OUTSIDE the band cost 0.26 of faceset identity on real contact footage,
    # and it is a geometric blend of two nets whose eyes and mouth do not sit in
    # the same place (hififace's 3D shape branch), which is a soft double edge
    # by construction rather than a softer version of one face.
    #
    # Measured 2026-08-23 and REVERTED to 0. A/B on d1 under the production
    # stack, graded from the pipeline's own decision, identity distance of the
    # OUTPUT to the source faceset (lower is better), paired per frame because
    # both arms graded the same rows:
    #
    #     4702 paired frames
    #     0.00 beats 0.15 on 3185 of them (67.7%)
    #     mean delta -0.00654, median -0.00580, paired t = -30.5
    #     person 0: better on 70.8% of frames ; person 1: 64.1%
    #
    # Small per frame (~1.5-2% of the distance) and overwhelmingly consistent,
    # in exactly the direction the _EYE_ALPHA block above already recorded from
    # d5: hififace outside the band costs faceset identity. The 0.15 was added
    # on 2026-08-22 with no measurement against that comment.
    #
    # The user's brief -- "80-85% hyperswap + 15-20% hififace for eyelids,
    # lashes, expression" -- is served by the BAND, which is untouched and still
    # 100% hififace at _EYE_ALPHA=1.0. The ratio in the brief describes which
    # REGION comes from which net, not a global alpha over identity-dense skin;
    # reading it as a global blend is what produced the 0.15.
    #
    # NOTE this measures IDENTITY only. If a nonzero base is ever wanted for a
    # perceived-texture reason, measure that axis explicitly -- do not restore
    # it on the strength of this number being small.
    _BASE_MIX = float(os.environ.get('ROOP_REALSWAP_BASE_MIX', '0.0') or '0.0')

    @classmethod
    def _eye_region_mask(cls, size, template='arcface'):
        """A feathered [H,W] mask over both eyelid bands, in crop space.

        Face-independent, so it is built once per (size, template) and cached:
        the crop IS the template, so every aligned face puts its eyes on the
        same two points by construction. That is also what makes the composite
        safe -- the band is anchored to the alignment, not to a per-face
        landmark fit that could wander.
        """
        key = (int(size), str(template), float(cls._EYE_ALPHA))
        cached = cls._EYE_MASK_CACHE.get(key)
        if cached is not None:
            return cached
        from roop.face_util import swap_template_points
        pts = np.asarray(swap_template_points(int(size), template), dtype=np.float32)
        left, right = pts[0], pts[1]
        sep = float(np.linalg.norm(right - left)) or (size * 0.27)
        ax, ay = cls._EYE_APERTURE_X * sep, cls._EYE_APERTURE_Y * sep
        ox, oy = cls._OUTER_X * sep, cls._OUTER_Y * sep
        m = np.zeros((int(size), int(size)), np.float32)
        # Outer edge of the lash zone, lifted very slightly: upper lashes are
        # longer than lower ones.
        for eye in (left, right):
            c = (int(round(eye[0])), int(round(eye[1] - cls._EYE_LIFT * sep)))
            cv2.ellipse(m, c, (max(1, int(round(ox))), max(1, int(round(oy)))),
                        0, 0, 360, 1.0, -1)
        # Punch the aperture back out, centred on the eye itself. What is left
        # is the ring AT the lid margin, which is where lashes grow -- not the
        # lid, socket or brow, which are identity-dense skin and stay the base
        # model's.
        for eye in (left, right):
            c = (int(round(eye[0])), int(round(eye[1])))
            cv2.ellipse(m, c, (max(1, int(round(ax))), max(1, int(round(ay)))),
                        0, 0, 360, 0.0, -1)
        k = int(cls._EYE_FEATHER * sep) | 1
        m = cv2.GaussianBlur(m, (k, k), 0)
        # After the feather, so the edge profile is unchanged and only the peak
        # moves -- scaling before the blur would do the same thing here, but the
        # intent is "how much secondary at most", not "a smaller shape".
        a = float(cls._EYE_ALPHA)
        if a != 1.0:
            m = m * max(0.0, min(1.0, a))
        cls._EYE_MASK_CACHE[key] = m
        return m

    # -- Lip colour ----------------------------------------------------------
    # The user's report: hyperswap's lips read pale and washed out, hififace's
    # read "beautiful and authentic" -- and the ask is that colour ALONE, no
    # structure. Measured before building anything, on 40 frames of s1.mp4 with
    # person_a.fsz (`tests/diag_realswap_lip_colour.py`), and the first cut of the
    # measurement was the WRONG STATISTIC, which is the part worth recording.
    #
    # Asking "how far apart are the two nets on the lips" gives:
    #
    #     region   dL      dLAB-a   dLAB-b   |dchroma|
    #     lips    -2.25    -0.20    +1.55       1.82
    #     skin    -2.10    -0.91    +1.62       1.92
    #
    # The lips and the skin around them differ by the SAME amount, so that is a
    # global cast between the nets and nothing to do with lips. Transferring it
    # would have painted a whole-face colour shift onto the mouth.
    #
    # The statistic that actually describes "pale lips" is the lip colour
    # RELATIVE TO THAT IMAGE'S OWN SKIN -- how far the lips sit from the face
    # around them -- which is independent of any global cast:
    #
    #     image           dL      dLAB-a   dLAB-b   lip/skin chroma
    #     target plate  -14.36    +9.27    -0.40         9.38
    #     hyperswap     -15.91    +5.98    +0.43         6.15
    #     hififace      -16.07    +6.69    +0.36         6.80
    #
    # hififace's lips stand off the skin more than hyperswap's on 77.5% of
    # frames, mean +0.657 -- the user's observation, confirmed, and it is almost
    # purely LAB-a (redness). It is also only a PARTIAL recovery: BOTH nets wash
    # the lips out against the footage itself, which carries 9.27 of redness
    # separation where hyperswap manages 5.98 and hififace 6.69. hififace closes
    # 20% of that gap.
    #
    # THE AUTHENTIC LIP COLOUR IS IN THE PLATE, NOT IN HIFIFACE. That is the
    # headroom, and it is deliberately not taken here: the plate's lips are the
    # TARGET person's, so pulling colour from them would import their lipstick
    # onto the source's identity, which is a different feature needing its own
    # decision. `_LIP_COLOUR` at 1.0 does what was asked -- match hififace's
    # lip/skin relationship exactly -- and the number above says where more lives.
    #
    # WHY AN OFFSET AND NOT A BLEND. What is transferred is a single per-channel
    # MEAN offset, computed as (lips - perioral skin) in each net and differenced.
    # A scalar per channel cannot carry structure by construction, so hififace's
    # lip SHAPE, its lip line, its teeth and its 3D-shape-branch disagreement
    # with hyperswap cannot leak in -- which a per-pixel blend, however feathered,
    # would have done. The luminance component is projected out of the offset
    # before it is applied, so the operator moves hue and saturation and provably
    # nothing else.
    #
    # Free: `_run_secondary` already ran hififace on this face for the eye band.
    _LIP_RX = 0.55            # ellipse half-width, in mouth-corner distances
    _LIP_RY = 0.30            # lips are much wider than they are tall
    # FEATHER SIGMA, not a kernel size, and it is sized against the sharpest
    # thing this operator is allowed to produce. A fixed 9-tap kernel -- what
    # this was first -- is sigma ~1.7 px at a 58 px mouth, FINER than the scale
    # at which an edge reads, so the mask's own boundary showed up as added
    # high-frequency energy on a filter that is supposed to add none. Swept over
    # 40 frames, mask edge contribution against how much of the gap to hififace
    # still closes:
    #
    #     mask                          |gap|   HF /255   extent px
    #     0.58/0.32 sigma 1.7 (was)     0.063     1.328     46 x 76
    #     0.58/0.32 sigma 2.9           0.064     0.682     52 x 82
    #   * 0.55/0.30 sigma 4.7           0.069     0.398     58 x 84
    #     0.52/0.28 sigma 5.8           0.077     0.378     58 x 84
    #     0.50/0.26 sigma 7.6           0.079     0.297     64 x 90
    #     0.48/0.24 sigma 9.3           0.082     0.252     72 x 94
    #
    # 0.08 is the knee: the edge stops carrying half a grey level, for 0.006 of
    # gap. Wider buys almost nothing more and spills further onto the philtrum
    # and chin, which the ellipse already overhangs (58 px tall against a 37 px
    # lip) -- harmless at a sub-LAB-unit offset, but not worth widening for free.
    _LIP_FEATHER = 0.08
    _RING_RX = 1.15           # the perioral skin the lip colour is measured against
    _RING_RY = 0.85
    _LIP_COLOUR = float(os.environ.get('ROOP_REALSWAP_LIP_COLOUR', '1.0') or '1.0')

    @classmethod
    def _lip_masks(cls, size, template='arcface'):
        """(lip mask, perioral ring, normalised apply mask), [H,W] float32 each.

        Face-independent and cached for the same reason `_eye_region_mask` is:
        the crop IS the template, so every aligned face puts its mouth corners
        on the same two points by construction, and a mask anchored to the
        alignment cannot wander the way a per-face landmark fit could.

        The third entry is the first one rescaled so its LIP-WEIGHTED MEAN is 1,
        which is what makes the delivered offset exactly `delta` (see
        `_lip_colour`). It is a pure function of the other two, so it is built
        here once rather than per face.
        """
        key = (int(size), str(template))
        cached = cls._LIP_MASK_CACHE.get(key)
        if cached is not None:
            return cached
        from roop.face_util import swap_template_points
        pts = np.asarray(swap_template_points(int(size), template), dtype=np.float32)
        mouth_l, mouth_r = pts[3], pts[4]
        mw = float(np.linalg.norm(mouth_r - mouth_l)) or (size * 0.23)
        c = ((mouth_l + mouth_r) / 2.0).round().astype(int)
        centre = (int(c[0]), int(c[1]))

        lip = np.zeros((int(size), int(size)), np.float32)
        cv2.ellipse(lip, centre,
                    (max(1, int(round(cls._LIP_RX * mw))),
                     max(1, int(round(cls._LIP_RY * mw)))), 0, 0, 360, 1.0, -1)
        lip = cv2.GaussianBlur(lip, (0, 0),
                               sigmaX=max(0.8, cls._LIP_FEATHER * mw))

        ring = np.zeros((int(size), int(size)), np.float32)
        cv2.ellipse(ring, centre,
                    (max(1, int(round(cls._RING_RX * mw))),
                     max(1, int(round(cls._RING_RY * mw)))), 0, 0, 360, 1.0, -1)
        # The reference is SKIN, so every pixel the lip mask touches is cut out
        # of it -- keyed off the lip mask ITSELF rather than off a hand-picked
        # margin. A fixed margin was here first (`_LIP_RX + 0.10`) and it did not
        # clear the feather: the mask is still ~10% of peak out there, so the
        # "skin" mean carried a little lip colour AND a little of the tint this
        # function had just applied, which is a slow feedback on any caller that
        # re-measures its own output. Deriving the cut from `lip > 0` makes the
        # two regions provably disjoint and keeps them that way if the feather
        # is ever widened.
        ring = ring * (lip <= 1e-3)

        lip_sum = float(lip.sum())
        lip_sq = float((lip * lip).sum())
        apply = lip * (lip_sum / lip_sq) if lip_sq > 0.0 else lip

        out = (lip, ring, apply)
        cls._LIP_MASK_CACHE[key] = out
        return out

    @classmethod
    def _lip_colour(cls, base, secondary, size, template='arcface',
                    strength=None):
        """Give `base`'s lips the secondary net's lip-vs-skin colour.

        `base` and `secondary` are [3,H,W] float32 RGB in [-1,1] -- the swap
        models' own tensor layout -- and `_run_secondary` has already resampled
        the secondary into the primary's crop space, so they are comparable
        pixel for pixel.

        Three lines of arithmetic, and the shape of them is the whole design:

            delta = (lips - skin) in hififace  -  (lips - skin) in hyperswap
            out   = base + delta * normalised_lip_mask

        WHAT IT CANNOT DO. `delta` is three numbers. A per-channel constant
        carries no structure by construction, so hififace's lip shape, its lip
        line, its teeth, and its 3D-shape-branch disagreement with hyperswap
        about where the mouth is cannot leak in -- which a per-pixel blend,
        however feathered, would have done. And the mask is zero outside the
        lips, so nothing else in the crop moves at all (asserted, exactly, in
        `tests/verify_realswap_lip_colour.py`).

        WHY THE MASK IS NORMALISED. It is feathered, so its edge pixels take a
        fraction of the offset and the lip MEAN ends up short of the target.
        Rescaling so the mask's lip-weighted mean is 1 makes the delivered
        offset exactly `delta`. Measured over 40 frames, distance to hififace's
        lip/skin chroma: 0.911 to start, 0.115 un-normalised, **0.063**
        normalised.

        TWO THINGS BUILT HERE AND MEASURED AWAY -- do not re-add them:

        1. PROJECTING THE LUMINANCE OUT OF `delta`. It reads as obviously
           correct for an operator that claims to change only colour, and it
           destroys the effect. Same 40 frames, lip minus perioral skin in LAB:

               variant                        dL       a       b   |gap|
               hififace (the target)      -21.68    8.04   -0.05   0.000
               hyperswap (start)          -20.52    7.13   -0.07   0.911
               raw delta                  -21.61    7.99   -0.17   0.063
               luminance projected out    -20.46    7.50   +0.31   0.910

           It closes almost none of the gap AND pushes the b axis the wrong way,
           because a luminance-free direction in gamma-encoded RGB is not a
           constant-L direction in LAB, and removing that component rotates what
           is left. The honest statement is therefore NOT "brightness is
           untouched": the transfer moves the lip/skin LUMINANCE relationship by
           ~1.1 LAB-L as well, from -20.52 to -21.61 against hififace's -21.68.
           That is real and it is wanted -- a richer lip is slightly darker
           against the same skin, and it is a tone property of the lips, not
           structure taken from the other net.

           (Note also `_LUMA` is a weight vector, not a unit vector: `d - (w.d)w`
           removes only 45% of the component it names. That bug was here too,
           and the verification caught it as a 4.8/255 brightness change.)

        2. A REDNESS GATE, to spare teeth and tongue on an open mouth. Built,
           blurred, normalised, and it moved the result by 0.005 (gap 0.068
           against the plain mask's 0.063) while adding 1.21e-2 of
           high-frequency energy to an operator whose claim is that it adds
           none. It was solving a problem that is not there: the offset is under
           one LAB unit, which is below the just-noticeable difference, so a
           tooth inside the ellipse cannot visibly change colour.

        `strength` scales `delta`. 1.0 is "match hififace's lip/skin
        relationship exactly", which is what was asked for.

        COST 0.29 ms/face at 256 -- 0.5% of the ~62 ms/call the swap stage
        reads in a real render -- and it adds NO GPU work at all: hififace has
        already been run on this face for the eye band, so the second net's
        output is sitting in memory either way.
        """
        a = cls._LIP_COLOUR if strength is None else float(strength)
        if a <= 0.0:
            return base
        lip, ring, apply = cls._lip_masks(size, template)
        lip_w, ring_w = float(lip.sum()), float(ring.sum())
        if lip_w <= 0.0 or ring_w <= 0.0:
            return base

        f = np.asarray(base, dtype=np.float32)

        def offset(img):
            """(lip mean - perioral skin mean) per channel, [3].

            Measured per NET, then differenced, so a GLOBAL cast between the two
            cancels. The first version of the measurement compared the nets'
            lips directly and read 1.82 -- against 1.92 on the skin beside them,
            i.e. the two nets differ by a whole-face colour shift that has
            nothing to do with lips. Transferring THAT would have painted a
            face-wide tint onto the mouth.
            """
            g = np.asarray(img, dtype=np.float32)
            return ((g * lip).reshape(3, -1).sum(1) / lip_w
                    - (g * ring).reshape(3, -1).sum(1) / ring_w)

        delta = (offset(secondary) - offset(f)) * a
        if not np.isfinite(delta).all():
            return base

        return f + delta[:, None, None] * apply

    def _mix_outputs(self, primary, secondary, size, target_face=None):
        """The base mix everywhere, hififace alone inside the eyelid band.

        `_BASE_MIX` is how much secondary goes into the base -- i.e. outside the
        eye band, over identity-dense skin. It was 0 by construction until
        2026-08-22 (the band WAS the whole feature) and is measured, not
        assumed: see the constant.
        """
        m = self._eye_region_mask(size, self.model_template)
        with self._route_lock:
            self._seen_faces += 1
            self._mixed_faces += 1
        b = float(self._BASE_MIX)
        base = primary if b <= 0.0 else primary * (1.0 - b) + secondary * b
        out = base * (1.0 - m) + secondary * m
        # Lip colour last, and off `out` rather than `base`: the eye band does
        # not reach the mouth, so the two are identical there, but reading the
        # composite means this can never disagree with what is actually
        # published. Colour only -- see `_lip_colour`.
        return self._lip_colour(out, secondary, size, self.model_template)

    def mix_summary(self):
        """One line on how many faces were composited, or None for a single-net
        model. A two-path feature is unreadable without it: "the second net
        helped" and "the second net never ran" look identical from the audit."""
        if self.secondary is None or not self._seen_faces:
            return None
        cov = float(self._eye_region_mask(self.model_output_size,
                                          self.model_template).mean())
        # The crop-source split is reported because a two-path feature is
        # unreadable without it. This processor has already been bitten twice:
        # the pose router sent 69% of a clip's faces to the wrong net while the
        # audit read 100%/100%, and the batched paths dropped the composite
        # entirely while mix_summary printed nothing at all. A silent fallback
        # to the derived crop would look exactly like the fix working.
        n = self._plate_crops + self._derived_crops
        src = ""
        if n:
            src = (f"; {100.0 * self._plate_crops / n:.0f}% cropped from the "
                   f"plate ({self._derived_crops} of {n} fell back to the "
                   f"derived crop)")
        lip = (f"; lips take its lip/skin colour offset at "
               f"{self._LIP_COLOUR:g}" if self._LIP_COLOUR > 0.0
               else "; lip colour transfer OFF")
        return (f"[swap] {self.loaded_model_key}: {self._mixed_faces} of "
                f"{self._seen_faces} faces composited with "
                f"'{self.secondary.loaded_model_key}' over the eye band "
               f"({100.0 * cov:.1f}% of the crop, opacity "
               f"{self._EYE_ALPHA:g}), base mix {self._BASE_MIX:g}{lip}{src}; "
               f"{self._lateral_skips} lateral secondary skips")

    def _skip_lateral(self, target_face: Face) -> bool:
        """True when the face is at extreme yaw, so the secondary band is skipped."""
        from roop.face_util import solve_pose_jaw_5pt
        pose = solve_pose_jaw_5pt(target_face.kps)
        yaw = pose[0] if pose is not None else None
        if yaw is not None and abs(yaw) >= self._LATERAL_SKIP_DEG:
            with self._route_lock:
                self._lateral_skips += 1
            return True
        return False

    def _run_secondary(self, source_face: Face, target_face: Face, temp_frame):
        """The second net's swap of the same face, resampled back into the
        PRIMARY's crop space and normalization, or None when it is unavailable.

        A failure here is downgraded to "RealSwap runs as its primary alone" for
        the rest of the run rather than killing the render: the routing is a
        quality feature, and a face is better swapped by one net than not at all.
        """
        sec = self.secondary
        kps = getattr(target_face, 'kps', None)
        if sec is None or kps is None:
            return None
        if self._skip_lateral(target_face):
            return None
        size = int(temp_frame.shape[-1])
        try:
            ctx = getattr(self._plate_tls, 'ctx', None)
            if ctx is None and target_face is not None:
                ctx = (getattr(target_face, 'plate_ctx', None) if hasattr(target_face, 'plate_ctx')
                       else target_face.get('plate_ctx') if isinstance(target_face, dict) else None)
            with self._route_lock:
                if ctx is not None:
                    self._plate_crops += 1
                else:
                    self._derived_crops += 1
            if ctx is not None:
                # FIRST-GENERATION CROP. The secondary's pixels used to survive
                # THREE resamples: plate -> the primary's arcface crop, that crop
                # -> the secondary's template, and back again. So the second net
                # never saw plate detail at all -- its INPUT was already a
                # resampled image, and LANCZOS4 (9cd9263) reduced that damage
                # without being able to undo it.
                #
                # Cropping from the plate makes it two, and the one removed is
                # the one UPSTREAM of the net, which is the one that matters:
                # hififace now gets exactly the kind of crop it was trained on.
                from roop.face_util import align_crop
                plate, M_a = ctx
                crop_b, M_b = align_crop(plate, kps, size,
                                         mode=self.secondary_template)
                blob_b = self._prepare_blob(crop_b, sec)
                # Secondary crop -> primary crop, composed through plate space:
                # a point is M_a . (M_b^-1 . p). One warp on the output, same as
                # before -- the saving is entirely on the input side.
                back = self._compose_affine(M_a, cv2.invertAffineTransform(M_b))
            else:
                # Pixel boost or frontalization: the primary's crop is not a
                # plain align_crop of the plate, so derive from it as before.
                to_b = self._crop_to_crop(kps, size, self.model_template,
                                          self.secondary_template)
                blob = self._renormalize(temp_frame, self, sec)
                blob_b = self._warp_chw(blob[0], to_b, size)[np.newaxis]
                back = cv2.invertAffineTransform(to_b)
            out_b = sec.Run(source_face, target_face, blob_b)
            # Drain the secondary's mask and DISCARD it. Draining is not
            # optional: left stashed on the sub-processor it would be served to a
            # later face on the same thread. Discarding is the composite's
            # contract — the published mask says where the pasted face is, and
            # under the composite that face is the PRIMARY's everywhere but the
            # ~6% eye band, so the primary's mask (already stashed by Run before
            # this call) is the one that describes it.
            #
            # This block used to overwrite the primary's mask with the
            # secondary's. That was correct under the pose ROUTER it was written
            # for (a95dd42), where the whole face really was the secondary's, and
            # it was left behind when the router became a region composite
            # (aeff9df) — whose own comment in `Run` already states the primary's
            # mask is the one published. Two ways it was wrong: hififace's
            # verdict on where the face is was trimming the paste matte of a
            # face hyperswap had painted, and a secondary that emitted no mask
            # nulled the primary's too, dropping the matte trim for that face
            # entirely.
            sec.take_masks()
            out_b = np.asarray(out_b, dtype=np.float32)
            if bool(sec.model_denormalize) != bool(self.model_denormalize):
                out_b = (out_b + 1.0) / 2.0 if sec.model_denormalize else out_b * 2.0 - 1.0
            return self._warp_chw(out_b, back, size)
        except Exception as e:
            if is_fatal_cuda_error(e):
                raise
            print(f"[swap] realswap: secondary net '{sec.loaded_model_key}' failed "
                  f"({e!r}); running as '{self.loaded_model_key}' alone for the "
                  f"rest of this run.")
            self.secondary = None
            return None

    def _prepare_secondary_batch_item(self, target_face: Face, temp_frame):
        """Prepare one RealSwap secondary request without invoking its session.

        Alignment remains per-face because the plate-space affine and the
        profile safety gate are face-specific.  The expensive HifiFace inference
        is deliberately deferred so ``RunBatchMulti`` can submit all valid
        crops together.  ``None`` has the same meaning as `_run_secondary`:
        retain the HyperSwap primary for that one face.
        """
        sec = self.secondary
        kps = getattr(target_face, 'kps', None)
        if sec is None or kps is None:
            return None
        if self._skip_lateral(target_face):
            return None
        size = int(temp_frame.shape[-1])
        try:
            ctx = getattr(self._plate_tls, 'ctx', None)
            if ctx is None and target_face is not None:
                ctx = (getattr(target_face, 'plate_ctx', None) if hasattr(target_face, 'plate_ctx')
                       else target_face.get('plate_ctx') if isinstance(target_face, dict) else None)
            with self._route_lock:
                if ctx is not None:
                    self._plate_crops += 1
                else:
                    self._derived_crops += 1
            if ctx is not None:
                from roop.face_util import align_crop
                plate, M_a = ctx
                crop_b, M_b = align_crop(plate, kps, size,
                                         mode=self.secondary_template)
                blob_b = self._prepare_blob(crop_b, sec)
                back = self._compose_affine(M_a, cv2.invertAffineTransform(M_b))
            else:
                to_b = self._crop_to_crop(kps, size, self.model_template,
                                          self.secondary_template)
                blob = self._renormalize(temp_frame, self, sec)
                blob_b = self._warp_chw(blob[0], to_b, size)[np.newaxis]
                back = cv2.invertAffineTransform(to_b)
            return np.ascontiguousarray(blob_b, dtype=np.float32), back
        except Exception as exc:
            print(f"[swap] realswap: could not prepare secondary batch item "
                  f"({exc!r}); using primary for that face.", flush=True)
            return None

    def Run(self, source_face: Face, target_face: Face, temp_frame: Frame) -> Frame:
        # RealSwap runs BOTH of its nets on EVERY face and composites them by
        # region (see "The composition rule" above): hyperswap is the base, and
        # hififace supplies only the eyelid annulus. So a face costs two nets.
        #
        # WHAT THE SECOND NET COSTS, MEASURED (2026-08-25, RTX 4070, interleaved
        # rounds so warm-up cannot land on one arm -- an earlier non-interleaved
        # probe reported primary 8.76 / secondary 23.16 / whole 23.29, which
        # cannot all be true at once):
        #
        #     primary   (hyperswap)   7.33 +- 0.12 ms
        #     secondary (hififace)   13.73 +- 0.10 ms      1.87x the primary
        #     whole Run()            22.00 +- 0.16 ms
        #
        # and inside the secondary only 8.12 ms is the network -- 41% is host
        # work (blob prep, the compose, the LANCZOS4 warp back).
        #
        # THE STAGE IS AT THE GPU'S OWN FLOOR, so none of that is recoverable by
        # scheduling. Isolated swap throughput against the swapper pool size:
        #
        #     threads      1     2     3     4     6     8    10   faces/s
        #     pool 2      45    69    73    73    75    73    75
        #     pool 4      43    66    77    76    78    78    73
        #     pool 6      44    66    77    74    79    76    75
        #
        # ~75 faces/s from three threads on, at EVERY pool size. Widening the
        # pool does nothing; more threads past 3 do nothing. Only removing GPU
        # work moves it.
        #
        # And removing the whole second net barely moves the RENDER: end to end,
        # counterbalanced, realswap 21.95 fps against hyperswap_1b alone 23.00 --
        # +4.8% for deleting an entire network and the eyelid band with it. That
        # is the ceiling on "make the swap stage faster", and it is why the 26.5%
        # share ROOP_PROFILE prints for this stage is not a budget: it is thread
        # time summed across workers, most of it spent queueing.
        #
        # This replaced a pose ROUTER that ran one net per face, picked by yaw.
        # The router is measured and rejected, not merely superseded: on real
        # contact footage it cost 0.26 of faceset identity for no gain in
        # sharpness. Do not reach for it again.
        dfm = getattr(self, '_dfm', None)
        if dfm is not None:
            # The identity is in the DFM's weights; source_face only selects
            # which target faces are swapped (ProcessMgr's job, unchanged).
            out, mask = dfm.run(temp_frame)
            self._mask_tls.masks = [mask] if mask is not None else None
            return out
        latent = self._compute_source_input(source_face)
        if latent is None:
            # Image-source model but no source crop available → return the target
            # crop unchanged (no swap) rather than crashing.
            return temp_frame[0]
        # Use the standard run() API rather than io_binding.  io_binding with
        # bind_output() (no device_type) leaves output placement to TensorRT,
        # which registers a device type that copy_outputs_to_cpu() has no
        # transfer path for. run() handles all device transfers internally and
        # works correctly across CPU, CUDA, and TensorRT execution providers.
        feed = {self.image_input_name: temp_frame, self.embed_input_name: latent}
        # _infer leases an independent pool session (own TensorRT context) when
        # pooling is on, and falls back off a broken TRT engine transparently.
        ort_outs = self._infer(feed)
        # Some models (hififace, HyperSwap) emit (image, mask). The image is
        # output [0]; the mask is kept for this thread rather than dropped — see
        # `model_has_mask` and `take_masks`.
        self._stash_masks(ort_outs, 1)
        out = ort_outs[0][0]

        # RealSwap: composite the second net's eyelid band over this face. The
        # primary's mask is the one already stashed and the one published, since
        # the base of the composite -- and every pixel outside the eye band -- is
        # the primary's.
        if getattr(self, 'secondary', None) is not None:
            other = self._run_secondary(source_face, target_face, temp_frame)
            if other is not None:
                out = self._mix_outputs(out, other, int(temp_frame.shape[-1]), target_face=target_face)
        return out

    def _sequential_fallback(self, requests: list) -> list:
        """requests = list of (source_face, target_face, blob). Runs each crop
        through Run() one at a time — the numerically-identical, always-safe
        path RunBatch/RunBatchMulti fall back to when batching doesn't work."""
        results = []
        masks = []
        for src, tgt, blob in requests:
            results.append(self.Run(src, tgt, blob))
            # Each Run stashes its OWN mask into the same single-slot
            # thread-local, so it has to be drained here — otherwise only
            # the last crop's mask survives the loop and the caller, which
            # expects one mask per crop, silently loses the swap model's
            # face mask (or fails to reassemble it) on exactly the path
            # this fallback exists to rescue.
            m = self.take_masks()
            masks.append(m[0] if m else None)
        self._republish_masks(masks)
        return results

    # ── Why a composite model declines the batched paths ─────────────────────
    # Both batched entry points below run the PRIMARY net over a batch and
    # return its output directly; neither calls `_run_secondary`. For every
    # single-net model that is exactly right, but for `realswap` it silently
    # returns hyperswap alone — the eye band, which is the entire reason the
    # model exists, never happens, and nothing says so: `mix_summary` counts
    # only faces that reached `_mix_outputs`, so it reports "0 of 0" and prints
    # nothing at all.
    #
    # CORRECTION (2026-08-21, same day): this was first written as a live bug
    # and it is NOT one. `Load` already sets `_batch_unsupported = True`
    # whenever a secondary is configured — it has since a95dd42, for a different
    # stated reason (the primary's export has an internal reshape baked to
    # batch=1, so batching it is doomed anyway) — and both methods below check
    # that flag first. So a composite has always taken the sequential fallback,
    # and the eye band has never been silently dropped.
    #
    # The guard is kept because it says WHY in terms of the composite rather
    # than relying on a flag that means "this model cannot batch", which is a
    # different proposition that could be fixed one day and would then re-open
    # the hole. It is belt-and-braces, not a fix, and it should not be cited as
    # one.
    #
    # If batching a composite is ever wanted, the work is real: the secondary's
    # crops have to be coalesced in step with the primary's, which changes both
    # methods and the batcher's contract.
    def RunBatch(self, source_face: Face, target_face: Face, temp_frames: list) -> list:
        """Batched equivalent of Run: temp_frames is a list of [1,3,H,W]
        preprocessed crops sharing the same source identity. Returns a list of
        [3,H,W] outputs, one per crop — numerically identical to calling Run on
        each, but in a single inference (better GPU utilization). Requires the
        session to be batch-dynamic (ROOP_BATCH_SWAP=1)."""
        # getattr, not attribute access: `Run` guards the same way, because a
        # subclass that drives these methods over a stub session (the batch
        # fallback tests) never runs __init__.
        if (self._batch_unsupported or
                not SWAP_MODELS.get(self.loaded_model_key, {}).get(
                    "batch_capable", True)):
            return self._sequential_fallback(
                [(source_face, target_face, t) for t in temp_frames])
        return self.RunBatchMulti([
            (source_face, target_face, frame) for frame in temp_frames
        ])

    def RunBatchMulti(self, requests: list) -> list:
        """Like RunBatch but each crop carries its OWN source identity (for
        cross-frame coalescing where different faces batch together).
        requests = list of (source_face, target_face, blob[1,3,H,W]); the
        target_face is unused by the swap net. Returns a list of [3,H,W]."""
        # getattr, not attribute access: `Run` guards the same way, because a
        # subclass that drives these methods over a stub session (the batch
        # fallback tests) never runs __init__.
        if (self._batch_unsupported or
                not SWAP_MODELS.get(self.loaded_model_key, {}).get(
                    "batch_capable", True)):
            return self._sequential_fallback(requests)
        latents = [self._compute_source_input(src) for src, _tgt, _blob in requests]
        if any(l is None for l in latents):
            # Image-source model with a crop-less source → no-op passthrough.
            return [r[2][0] for r in requests]
        latent_batch = np.concatenate(latents, axis=0)                       # [B,512]
        img_batch = np.concatenate([r[2] for r in requests], axis=0).astype(np.float32)  # [B,3,H,W]
        feed = {self.image_input_name: img_batch, self.embed_input_name: latent_batch}
        try:
            ort_outs = self._infer(feed)
            out = ort_outs[0]
            self._stash_masks(ort_outs, out.shape[0])
            primary = [out[i] for i in range(out.shape[0])]

            # RealSwap is a paired composite.  Run HifiFace over every eligible
            # crop in one inference, then reapply the established per-face
            # plate/template transform and band mask.  The primary masks above
            # remain published; secondary masks are intentionally drained and
            # discarded, exactly as `_run_secondary` does for the B=1 path.
            sec = getattr(self, 'secondary', None)
            if sec is None:
                return primary
            prepared = [self._prepare_secondary_batch_item(tgt, blob)
                        for _src, tgt, blob in requests]
            indexed = [(index, item) for index, item in enumerate(prepared)
                       if item is not None]
            if not indexed:
                return primary
            secondary_requests = [
                (requests[index][0], requests[index][1], item[0])
                for index, item in indexed
            ]
            secondary_out = sec.RunBatchMulti(secondary_requests)
            sec.take_masks()
            for (index, item), other in zip(indexed, secondary_out):
                if other is None:
                    continue
                other = np.asarray(other, dtype=np.float32)
                if bool(sec.model_denormalize) != bool(self.model_denormalize):
                    other = ((other + 1.0) / 2.0 if sec.model_denormalize
                             else other * 2.0 - 1.0)
                other = self._warp_chw(other, item[1], int(requests[index][2].shape[-1]))
                primary[index] = self._mix_outputs(
                    primary[index], other, int(requests[index][2].shape[-1]),
                    target_face=requests[index][1])
            return primary
        except Exception as batch_err:
            if is_fatal_cuda_error(batch_err):
                raise
            # See RunBatch above: a model-level incompatibility, not transient.
            self._batch_unsupported = True
            print(f"[swap] '{self.loaded_model_key}' does not support batched inference "
                  f"({batch_err!r}); disabling batching for the rest of this run "
                  f"(falling back to sequential single-frame swaps).")
            return self._sequential_fallback(requests)

    def warmup_batch(self, batch_size: int = 1) -> bool:
        """Pre-warm TensorRT engine and execution providers for a batched shape.

        Without this, cross-frame batching hits TensorRT dynamic engine compilation
        on the first batched frame mid-render, which can stall workers for several
        minutes without terminal feedback.
        """
        if batch_size <= 1 or getattr(self, '_batch_unsupported', False):
            return True
        spec = SWAP_MODELS.get(self.loaded_model_key, {})
        if not spec.get("batch_capable", True):
            return True
        if getattr(self, 'model_swap_insightface', None) is None:
            return False
        h = w = int(spec.get("output_size", 256) or 256)
        dummy_blob = np.zeros((batch_size, 3, h, w), dtype=np.float32)
        dummy_latent = np.zeros((batch_size, 512), dtype=np.float32)
        feed = {self.image_input_name: dummy_blob, self.embed_input_name: dummy_latent}
        t0 = time.time()
        try:
            # Cold dynamic-batch TRT compilation can take minutes; keep output
            # validation active without tripping the 30s per-frame watchdog.
            from roop import predictor, trt_health as _trt_health
            with _trt_health.exempt_deadline():
                predictor.warmup_with_status(
                    self.model_swap_insightface,
                    f"swapper:{self.loaded_model_key} batch {batch_size}",
                    lambda: self._infer(feed),
                )
            dt = time.time() - t0
            note = " (engine build)" if dt > 5.0 else ""
            print(f"[Warmup] swapper:{self.loaded_model_key} batch {batch_size}: in {dt:.2f}s{note}", flush=True)
            if getattr(self, 'secondary', None) is not None and hasattr(self.secondary, 'warmup_batch'):
                self.secondary.warmup_batch(batch_size)
            return True
        except Exception as exc:
            if is_fatal_cuda_error(exc):
                raise
            _swallowed("FaceSwapInsightFace.py:warmup_batch", exc, "batch warmup fallback")
            return False

    def Release(self):
        summary = self.mix_summary()
        if summary:
            print(summary)
        if self.secondary is not None:
            self.secondary.Release()
            self.secondary = None
            self.secondary_template = None
        if self.pool is not None:
            for _sess in getattr(self.pool, '_items', None) or ():
                _rel = getattr(_sess, '_roop_release_replay', None)
                if callable(_rel):
                    _rel()
            self.pool.release()
            self.pool = None
        _rel_primary = getattr(getattr(self, 'model_swap_insightface', None), '_roop_release_replay', None)
        if callable(_rel_primary):
            _rel_primary()
        self._dfm = None
        if getattr(self, '_native', None) is not None:
            self._native.release()
            self._native = None
        self._native_cuda_replay = None
        if getattr(self, '_io_bindings', None) is not None:
            self._io_bindings.clear()
        self._graph_slots = {}
        del self.model_swap_insightface
        self.model_swap_insightface = None
        # The warm-up ledger is per tag; a later reload under this tag must
        # pay its dummy pass again rather than the first frame of a render.
        try:
            from roop import predictor
            predictor.forget(f"swapper:{self.loaded_model_key}")
        except Exception as _degrade_error:
            _swallowed("roop/processors/FaceSwapInsightFace.py:Release", _degrade_error,
                       "fallback continued")
        self.emap = None
        self.converter = None
        self.loaded_model_key = None
        self.model_has_mask = False
        self.model_verify_tol = None
