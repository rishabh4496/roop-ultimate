import os
from settings import Settings
from typing import List

source_path = None
target_path = None
output_path = None
target_folder_path = None
startup_args = None

cuda_device_id = 0
# Set by core.decode_execution_providers from the live compute capability
# (SM >= 8.9). Records FP8 EXPOSURE only: precision_policy still refuses to
# select FP8 for every model family until a calibrated path exists.
trt_fp8_eligible = False
frame_processors: List[str] = []
keep_fps = None
keep_frames = None
autorotate_faces = None
vr_mode = None
video_sar: float = 1.0
skip_audio = None
wait_after_extraction = None
many_faces = None
use_batch = None
source_face_index = 0
target_face_index = 0
face_position = None
video_encoder = None
video_quality = None
max_memory = None
execution_providers: List[str] = ['CUDAExecutionProvider', 'CPUExecutionProvider']
execution_threads = None
headless = None
log_level = 'error'
selected_enhancer = None
# Adaptive enhancer orchestration is opt-in. Manual selected_enhancer values
# continue to select exactly one of the existing processor paths.
adaptive_enhancer_profile = 'BALANCED'
codeformer_fidelity = 0.5
restoration_mode = 'balanced'
tile_diffusion_strength = 0.65
tile_diffusion_steps = 2
tile_diffusion_tile_size = 512
tile_diffusion_overlap = 64
subsample_size = 256
# AI upscale folded into the swap pipeline (runs as the last frame processor,
# strictly after the face is swapped/enhanced, producing one output file).
upscale_after_swap = True
upscale_model_after = 'esrganx2'
face_swap_mode = 'DFL XSeg'
enable_occlusion_mask = True
blend_ratio = 0.80
is_preview = False
solo_stage = None
# A roop.preview_diagnostics.DiagnosticSink while one /api/preview with
# `diagnostics: true` swaps; None otherwise (renders never set it).
preview_diagnostics = None
distance_threshold = 1
default_det_size = True
face_detector_size = '640'
face_detector_threshold = 0.50  # Lowered from 0.60: insightface's SCRFD was missing faces at slight angles
face_detector_nms = 0.40
detector_scale_pyramid = 'auto'  # Multi-scale pyramid levels: 'auto', '0.5,0.75,1.0', or 'none'
detector_padding_border = 64     # Frame boundary context padding (px) for close-ups and edge cuts
detector_padding_mode = 'reflect' # Padding mode: 'reflect' or 'constant'
adaptive_detection = True
adaptive_detect_interval = 8
adaptive_motion_threshold = 0.05
adaptive_roi_rescue = True
sam2_model_size = 'tiny'   # SAM2 tracked-mask checkpoint: tiny|small|base_plus|large
track_identities = True    # video: lock each tracked person to one source (anti identity-flip)
sparse_auto_range = False  # video: auto-scan keyframes and swap only active ranges, passing through inactive frames
# Skin-tone / lighting match of the swapped crop to the original crop.
# 'rct' = LAB mean/std (Reinhard, legacy default), 'lct' = LAB covariance
# whitening (handles color casts RCT can't), 'mkl' = Monge-Kantorovitch linear
# (fuller distribution match), 'none' = off.
color_transfer_mode = 'rct'
# Fine-grained photometric controls.  The base transfer mode remains the
# authoritative identity/lighting transform; these are bounded corrections
# applied only inside a robust skin-region estimate.
skin_tone_warmth = 0.0       # -100 cool .. 0 neutral .. +100 warm
saturation_match = 0.0       # 0 off .. 1 match target skin saturation
specular_highlight_recovery = 0.0  # 0.0 off .. 1.0 full specular sheen/rim recovery
ambient_shadow_match = 0.0         # 0.0 off .. 1.0 hemisphere shadow falloff match
subdermal_warmth_match = 0.0       # 0.0 off .. 1.0 shadow/mid/highlight sub-dermal warmth
# Target-conditioned appearance: the target crop supplies low-frequency
# illumination, scene cast, shadows, highlights, and skin chroma. Disabled by
# default so existing renders/custom looks remain bit-identical until enabled.
target_conditioned_appearance = False
target_conditioned_appearance_strength = 0.75
target_conditioned_appearance_temporal_alpha = 0.30
target_conditioned_appearance_cache_size = 256
# Environment Re-lighting and Normal Harmonization (neural relighting)
light_harmonizer = False
light_harmonizer_key_intensity = 1.0
light_harmonizer_ambient_bias = 0.0
light_harmonizer_eye_specular = 0.8
light_harmonizer_shadow_occlusion = 0.6
# Alignment refinement: derive the 5 arcface keypoints from the 68-point
# landmarks (more stable at angles than the detector's raw 5 kps).
refine_landmarks = False
# 3-D face geometry (roop/geometry): the 3DMM fit and its crop matrix on turned heads, the upright re-detection of
# rolled faces before landmarking (face_util._preorient_faces), and the mesh-silhouette bound on the paste matte.
active_preset = 'cinematic_video'
use_3dmm_geometry = True
auto_roll_recovery = 'auto'
profile_silhouette_clamp = True
# Stage 3 (2026-12-16): occlusion-weighted alignment, pre-ArcFace overlap isolation ('auto' | 'off'),
# pose-gated far-eye enhancer damping and eye / mouth restores.
occlusion_weighted_alignment = True
pre_recognition_overlap_isolation = 'auto'
pose_gated_far_eye_damping = True
pose_gated_anatomical_restores = True
# Stage 4: 3-Layer Temporal Lock.
temporal_trajectory_smooth = True
temporal_flow_mask_lock = True
temporal_hf_detail_carry = True
# Stage 5: Photometric & optical realism (compositor / mouth_custody).
hdr_cast_shadow_transfer = True
skin_undertone_continuity = True
corneal_catchlight_transfer = True
inner_mouth_dental_preserve = True
expression_micro_wrinkles = True
camera_lens_grain_match = True
# Stage 6 & 7: Matting, eyeglass preservation, multiview blending, and opt-in offline refiner.
hair_strand_matting = 'auto'
eyeglass_preservation = 'auto'
multiview_identity_blending = 'auto'
ultra_diffusion_refiner = False
debug_overlay_mode = 'off'
# Swap-model face mask (hififace / hyperswap emit one as a second graph output).
# Percent: how strongly to trim the paste matte to where the NET says it drew a
# face. Unlike the two above this is not pose-gated — the model's verdict is
# derived from the actual image. Off by default because it is new and unproven on
# real footage, not because it is suspected: turning it up is the first thing to
# try when a hififace/hyperswap paste reaches into hair. See
# procmgr_masking._model_mask_matte.
swap_model_mask_strength = 0.0
# Discard a swap that moved the face somewhere the plate's face was not. Past
# ~90 deg of yaw the detector claims a face on a head pointing away and the
# swapper paints a frontal one onto its cheek; no pose test separates that from
# a real profile, but the outcome does. See face_util.swap_moved_the_face.
# Costs one DETECTOR-ONLY re-detect, and only for faces turned or rolled far
# enough for the failure to be reachable — as shipped it was a full face
# analysis on every swapped face, which is 11.7 ms of an ~210 ms per-face budget
# spent mostly on an embedding nothing reads. See ProcessMgr._verify_worth_it
# and ROOP_VERIFY_MIN_OFFAXIS. ROOP_VERIFY_SWAP=0 turns the guard off entirely.
verify_swap = os.environ.get('ROOP_VERIFY_SWAP', '1') != '0'
# Jaw / chin reshape: warp the target's lower-face silhouette toward the SOURCE
# person's jaw/chin shape after the swap (identity swappers keep the target's
# geometry). strength 0..1 = amount of the shape difference applied.
jaw_reshape = False
jaw_reshape_strength = 0.5
# Skin detail transfer: inject the original footage's high-frequency texture
# (pores, grain) onto the swapped/enhanced face. 0 = off (no-op), 0..1 = amount.
detail_transfer_strength = 0.0
# Paste-matte edge ramp shape: 'gaussian' (shipped) | 'distance'. See
# procmgr_masking.blur_area.
mask_edge_mode = 'gaussian'
# DFL XSeg edge refinement. See procmgr_masking.refine_mask_edges.
mask_guided_filter = False
mask_flow_warp = False
# Restore Ultra recombination; see roop/enhance_blend.py and roop/restore_ultra_optimizer.py.
restore_ultra_frequency_blend = True
restore_ultra_detail_weight = 0.75
restore_ultra_inner_only = False
restore_ultra_profile = 'QUALITY'
restore_ultra_adaptive_strength = True
restore_ultra_identity_guard = True
def _ultramax_env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, '').strip()
    if not raw:
        return default
    try:
        val = float(raw)
    except ValueError:
        return default
    if not (val == val) or val in (float('inf'), float('-inf')):
        return default
    return max(0.0, min(1.0, val))


def _ultramax_env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name, '').strip().lower()
    if not raw:
        return default
    if raw in ('1', 'true', 'yes', 'on'):
        return True
    if raw in ('0', 'false', 'no', 'off'):
        return False
    return default


# UltraMax recombination; see roop/processors/Enhance_UltraMax.py (LOW BAND FROM THE SWAP).
ultramax_swap_lowband = True
ultramax_detail_weight = 0.75
ultramax_texture_detail = _ultramax_env_float('ROOP_ULTRAMAX_TEXTURE_DETAIL', 0.42)
ultramax_grain_match = _ultramax_env_float('ROOP_ULTRAMAX_GRAIN_MATCH', 0.30)
ultramax_local_color = _ultramax_env_bool('ROOP_ULTRAMAX_LOCAL_COLOR', True)
ultramax_eye_protect = _ultramax_env_float('ROOP_ULTRAMAX_EYE_PROTECT', 0.65)
# Signed radius in frame pixels applied to the landmark contour.  Positive
# values dilate the contour, negative values erode it.  Zero preserves the
# established hull path.
mask_erode_dilate_radius = 0
# Rim-only low-frequency grade of the paste toward the plate; 0 is a no-op.
boundary_illumination_strength = 0.0
# Persistent source identity detail from FaceSet V2. Unlike the setting above,
# this never reads the target crop's texture and is confidence/visibility gated.
# 0 = off (bit-identical legacy path), 0..1 = controlled restoration strength.
identity_detail_strength = 0.0
# Final paste-back compositing.  Kept opt-in so existing custom looks remain
# unchanged until the Phase 12 path has been explicitly selected.
temporal_compositing = False
temporal_compositing_strength = 0.65
temporal_compositing_mask_alpha = 0.30
temporal_compositing_cache_size = 256
temporal_compositing_detail_weight = 0.86
temporal_compositing_color_strength = 0.55
temporal_compositing_max_feather = 8
# Optional event-driven temporal quality control. It observes existing pipeline
# state and remains a no-op unless explicitly enabled.
temporal_quality_control = False
temporal_quality_logging = False
temporal_quality_history = 4
temporal_quality_cache_size = 256
# Eye restore: composite the TARGET's own eyes back over the swapped result.
# See ProcessMgr.apply_eyes_area. Radii are fractions of interocular distance;
# feather is a percentage of the eye radius, so none of these need a per-clip
# retune as the face changes size on screen.
restore_original_eyes = False
eyes_blend_amount = 1.0     # 0..1 how much of the plate's eyes comes back
eyes_feather_blend = 25.0   # 0..100 edge softness, % of the eye radius
eyes_size_factor = 1.0      # overall scale of both ellipses
eyes_radius_x = 1.0         # width only
eyes_radius_y = 1.0         # height only
# Face Parser mask regions — see roop/processors/Mask_FaceParser.py.
# None means "the default set", which is the inner face; a list of group names
# overrides it. parser_region_grow dilates a group before the union, in pixels
# of the 512x512 parse.
parser_regions = None
parser_region_grow = None
# Re-warp the swap crop into the enhancer's own training alignment before
# restoring, and back afterwards. See Enhance_CodeFormer.model_template for the
# measured mismatch. Off = the crop is handed over as-is, which is what every
# render before this did.
enhancer_align = False
# Run the colour transfer a SECOND time, on the enhancer's output — the first
# pass runs before it and the restorer regrades what it is given.
color_match_after_enhance = False
# ── DeepFaceLab merger post-ops (roop/procmgr_merger.py) ─────────────────────
# Cheap CPU passes over the merged crop, applied just before paste-back. Every
# one is a bit-identical no-op at the value below, and the chain short-circuits
# when they all are, so the defaults cost one attribute read each.
#   hist_match  0..1  match the plate's per-channel histogram (a 4th colour
#                     family: rct/lct/mkl match moments, this matches shape)
#   sharpen    -1..1  signed unsharp; negative softens (the denoise direction)
#   motion_blur 0..1  directional blur, axis measured off the plate's own smear
#   grain_match 0..1  add noise matched to the plate's measured noise floor —
#                     the swap comes back cleaner than the footage around it
#   degrade     0..1  bicubic down-and-up, to match a soft/compressed plate
merger_hist_match = 0.0
merger_sharpen = 0.0
merger_motion_blur = 0.0
merger_grain_match = 0.0
merger_degrade = 0.0
merger_clarity = 0.0
# Plate-adaptive limit on sharpen + clarity; see roop/procmgr_merger.plate_sharpness_gate.
merger_match_sharpness = True
merger_sharpness_headroom = 0.7
# Grow/shrink the pasted face about its own centre (DFL's output_face_scale).
# Identity swappers keep the TARGET's head size, so this is the only lever when
# the source person's face is visibly narrower or broader. 0 = off (no-op).
output_face_scale = 0.0
# Expression restorer (LivePortrait): put the TARGET's expression back onto the
# swapped face. Swappers regress toward their training set's mean expression, so
# laughing/crying/grimacing get flattened; this reads the expression deformation
# off the original frame and re-applies it. 0 = off (bit-exact no-op), 1 = adopt
# the target's expression fully, >1 exaggerates past it. Region limits the
# transfer to 'all' | 'lips' | 'eyes'.
expression_restore_strength = 0.0
expression_restore_region = 'all'
# Eye-Gaze Follow Ratio: weight on LivePortrait's eye keypoints (eyeball
# direction AND lid), independent of the strength above. None = the eyes follow
# `expression_restore_strength` per the region, i.e. the pre-split behaviour.
expression_gaze_follow = None
# Stage 11 (roop/expression_fidelity.py, roop/identity_lock.py, roop/roto_polygons.py). The scalar
# controls default to a bit-exact no-op; the two per-clip lists (user pins, roto zones) arrive with
# the request and are cleared whenever a request does not carry them.
pupil_gaze_retention = 0.0
micro_expression_restore = 0.0
inner_mouth_preserve = False
identity_lock = False
identity_lock_margin = 0.08
identity_lock_hold = 3
identity_pins = []
roto_polygons = []
roto_frame_base = 1          # UI frame number of pipeline frame 0 (frame_start + 1)
roto_preview_frame = None    # UI frame number of the frame /api/preview is drawing
# Blink sync: pin the swapped lids to the target's measured opening with
# LivePortrait's eye retargeting MLP. Runs the stage even at strength 0.
expression_blink_sync = False
# Stage 5B region expression restorer (roop/expression_restorer.ExpressionConfig holds the meaning and the
# clamps) and the second restorer slot (roop/core.enhancer_plugin).
expression_restorer = False
expression_eyes_factor = 1.0
expression_brows_factor = 0.75
expression_lips_factor = 1.0
expression_neutral_factor = 1.10
expression_relative_eyes = False
expression_relative_brows = False
expression_relative_lips = False
expression_retarget_eyes = False
expression_normalize_eyes = False
expression_eyes_threshold = 0.40
expression_max_open_ratio = 0.45
expression_smooth_keypoints = True
expression_pipeline_position = 'beginning'
restorer_2 = 'None'
# Lip-sync (MuseTalk): regenerate the mouth region to match a driving audio
# track, post-composite (same slot as restore_original_mouth — the two are
# mutually exclusive, see ProcessMgr.process_face). audio_source picks what
# drives it: 'original' re-syncs to the target video's own audio (repairs
# lipsync_audio_path instead. Off by default (bit-exact no-op).
lipsync_enabled = False
lipsync_audio_source = 'original'
lipsync_audio_path = None
lipsync_model = 'wav2lip'
# Stage 17 (roop/mouth_custody.py): the one mode that owns the mouth ('off' | 'source_mouth_restore' | 'audio_driven_sync'),
# the track the remux (and, in audio_driven_sync, the lip-sync) reads instead of the target's own audio, the audio slip in
# ms (+ = heard later, +-500), and a distributed GOP chunk's start frame in the driving audio. All inert at their defaults.
mouth_custody_mode = 'off'
override_audio_path = None
audio_offset_ms = 0.0
lipsync_frame_offset = 0
# '' or the reason AUDIO_DRIVEN_SYNC ran as SOURCE_MOUTH_RESTORE for the current clip (silent video, extraction failed).
mouth_custody_fallback = ''
lipsync_coarticulation_mode = 'keep_target_lips'
oral_cavity_restore = True
jaw_coarticulation_strength = 0.6
# Stage 18: WebGL2 3D .cube LUT Color Grading & Broadcast Scopes
lut_path = ''
lut_bake = False
lut_opacity = 1.0
color_temperature = 0.0
color_tint = 0.0
color_vibrance = 0.0
color_skin_protect = 1.0
color_lift = 0.0
color_gamma = 1.0
color_gain = 1.0
# Stage 21: Stereoscopic 3D & VR Viewport
stereo_mode = 'MONO_2D'
# Stage 22: VFX Multi-Pass & Local Cryptographic Provenance
vfx_multi_pass = False
vfx_export_matte = True
vfx_export_crops = True
enable_provenance_signer = True
embed_provenance_watermark = False
provenance_disclosure = 'AI-generated synthetic media produced with Roop Ultimate.'
# Small-face rescue: when a frame yields no detections, retry on a 2x upscale
# so tiny/distant faces get picked up (without raising the global det size).
rescue_small_faces = False
# Face detector engine: 'scrfd' (insightface default), 'yoloface' (better on
# steep profiles / occluded faces) or 'retinaface' (highest recall on hard
# poses/lighting). The alternates reuse buffalo_l's aux models for identity +
# landmarks.
detector_engine = 'scrfd'
# Temporal detection (video anti-flicker): pre-pass detects+tracks every frame,
# gap-fills short detection misses (<= ROOP_TEMPORAL_GAP frames) and smooths
# kps/lm106/bbox per track when stabilization is on; the swap pass then reads
# the cached faces instead of re-detecting, so the swap can't blink out.
temporal_detection = False

no_face_action = 1

processing = False
# True for the whole lifetime of a batch_process run (start → end_processing),
# independent of the `processing` stop-signal. `processing` is cleared the moment
# a stop is requested (UI Stop or Ctrl-C), but the background thread still needs a
# moment to wind down and finalize the output video. `batch_active` stays True
# until that teardown completes, so a terminal Ctrl-C can wait for the video to be
# finalized (ffmpeg moov atom written) before exiting — same as the UI Stop path.
batch_active = False
# When True, the per-frame processing loops block (without aborting) so the
# user can pause and later resume from the exact same spot. Stop clears both
# `processing` and `pause`, so an abort always wins over a pause.
pause = False

g_current_face_analysis = None
g_desired_face_analysis = None
# True when landmark_3d_68 is loaded for AUTOROTATE ALONE, in which case it is
# kept out of the per-face analysis loop and run on demand — see
# face_util._lm68_should_measure and ProcessMgr.initialize.
lm68_lazy = False

FACE_ENHANCER = 'GPEN'

INPUT_FACESETS = []
# Identity Blender recipe (roop.identity_algebra.BlendRecipe payload): which
# gallery sources to blend by `_source_id`, their weights, and the attribute
# dials. Runtime state like INPUT_FACESETS -- it names session sources, so it
# is not a persisted setting. Set by /api/identity/blend.
identity_blend = None
TARGET_FACES = []
# Parallel to TARGET_FACES: the person/group id each target face belongs to.
# Multiple angles of the same person share a group id; each group maps (by rank)
# to one source faceset. Enables multi-angle target tracking (anti-flicker).
TARGET_FACE_GROUP: List[int] = []
# Stage 13 stable identity projections.  These are parallel to TARGET_FACES;
# TARGET_FACE_GROUP remains only for legacy ProcessMgr compatibility.
TARGET_FACE_PERSON_IDS: List[str] = []
TARGET_REFERENCE_FACE_IDS: List[str] = []
# Optional human-friendly names keyed by RAW group id (e.g. {0: "Bride"}).
# Ranks shift when groups merge/split, but the raw group id is stable, so we key
# names by raw id and resolve to per-rank names in the API payload.
TARGET_FACE_NAMES: dict = {}


IMAGE_CHAIN_PROCESSOR = None
VIDEO_CHAIN_PROCESSOR = None
BATCH_IMAGE_CHAIN_PROCESSOR = None

CFG: Settings = None

use_3d_recon = False

# Stage 7 Surgical Mouth Dynamics and Occlusion Governance
restore_original_mouth = False
mouth_open_threshold = 0.18
enable_xseg_occlusion = False
occlusion_erosion = 3
