import os
import sys
if __name__ == 'app.settings':             # imported from the repository root: `roop` lies in this folder
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from roop.degrade import swallowed as _swallowed
import shutil
import subprocess
import yaml

from roop import stage4_settings, tracking_config


# ── The settings registry: ONE place for what the UI exposes and what reaches
# ── the environment ─────────────────────────────────────────────────────────
#
# A setting's NAME and DEFAULT are still defined where they always were, in
# Settings._load() below (`self.x = self.default_get(data, 'x', default)`).
# The two other facts about a setting live here instead of in two other files:
#
#   UI_SETTINGS   which settings the React Settings panel exposes, with the
#                 label and section the command palette shows. Rendered into
#                 react-ui/src/components/settingsCatalog.js by
#                 tools/gen_settings.py; the panel (Settings.jsx) still binds
#                 each key by hand and test_ui_settings_catalog.py keeps the
#                 two in step.
#   ENV_SETTINGS  which settings become a ROOP_* environment variable at
#                 startup, and how. apply_env() below is the one implementation;
#                 run.py and the comparison benches call it.
#
# tools/gen_settings.py also renders app/settings.schema.json (every setting,
# its default, its UI entry and its env mapping). test_settings_schema.py fails
# when either generated file is stale: after editing this registry, run
#     python tools/gen_settings.py
# and commit the two generated files with the change.
#
# Order matters in both tables: UI_SETTINGS is the palette's order, and
# ENV_SETTINGS is applied top to bottom.

UI_SETTINGS = (
    # Server
    ('server_share', 'Share server (HTTPS proxy required)', 'Server'),
    ('clear_output', 'Clear output folder before each run', 'Server'),
    ('server_name', 'Server name', 'Server'),
    ('server_port', 'Server port', 'Server'),
    ('output_template', 'Filename output template', 'Server'),
    ('faceset_library_path', 'Faceset library folder', 'Server'),
    # Performance
    ('provider', 'Provider', 'Performance'),
    ('trt_precision', 'Precision mode (TensorRT)', 'Performance'),
    ('swap_quantization', 'Swap model quantization (INT8/FP8)', 'Performance'),
    ('force_cpu', 'Force CPU for face analyser', 'Performance'),
    ('auto_thread_selection', 'Auto thread selection', 'Performance'),
    ('face_detector_threshold', 'Face detection threshold', 'Performance'),
    ('face_detector_nms', 'Overlap NMS threshold', 'Performance'),
    ('detector_scale_pyramid', 'Detector scale pyramid', 'Performance'),
    ('max_threads', 'Max threads', 'Performance'),
    ('memory_limit', 'Max memory (GB)', 'Performance'),
    # 3-stage pipeline (react-ui PipelineControls.jsx: shared with the Face Swap tab). The restorer mode is one control over
    # selected_enhancer / restore_ultra_frequency_blend / auto_bypass_restorer_native_swap, catalogued under the first.
    ('swap_model', 'Swapper model', '3-stage pipeline'),
    ('selected_enhancer', 'Restorer mode', '3-stage pipeline'),
    ('auto_bypass_restorer_native_swap', 'Auto-Bypass Restorer on >=256px Native Swap', '3-stage pipeline'),
    ('prepass_detect_interval', 'Pre-pass optical-flow stride (K)', '3-stage pipeline'),
    ('temporal_smart_skip', 'Temporal Smart-Skip (Lossless Static Reuse)', '3-stage pipeline'),
    # Advanced performance
    ('perf_trt_pool', 'Swapper TRT pool', 'Advanced performance'),
    ('distributed_halo_frames', 'Distributed render: overlap frames per chunk', 'Advanced performance'),
    ('trt_builder_optimization_level', 'TensorRT builder optimization', 'Advanced performance'),
    ('trt_auxiliary_streams', 'TensorRT auxiliary streams', 'Advanced performance'),
    ('trt_cuda_graph', 'TensorRT CUDA graphs (experimental)', 'Advanced performance'),
    ('cpu_opencv_threads', 'CPU OpenCV kernel threads', 'Advanced performance'),
    ('perf_detmask_pool', 'Detect/Mask pool', 'Advanced performance'),
    ('perf_detector_pool', 'Detector pool', 'Advanced performance'),
    ('perf_expr_pool', 'Expression pool', 'Advanced performance'),
    ('perf_encoder_preset', 'Encoder preset', 'Advanced performance'),
    ('perf_nvdec', 'GPU video decode (NVDEC)', 'Advanced performance'),
    ('perf_batch_swap', 'Batched swap', 'Advanced performance'),
    ('perf_profile', 'Stage profiling (terminal)', 'Advanced performance'),
    ('cpu_ort_intra_threads', 'ONNX intra-op threads', 'Advanced performance'),
    ('cpu_ort_inter_threads', 'ONNX inter-op threads', 'Advanced performance'),
    ('cpu_ffmpeg_threads', 'FFmpeg encoder threads', 'Advanced performance'),
    ('perf_ort_arena_strategy', 'ONNX memory arena', 'Advanced performance'),
    ('perf_cudnn_conv_algo', 'cuDNN conv algorithm search', 'Advanced performance'),
    ('perf_gpu_mem_limit', 'Provider memory limit (MiB)', 'Advanced performance'),
    ('vram_safety_margin_gb', 'VRAM safety margin (GB)', 'Advanced performance'),
    ('perf_batch_max', 'Cross-frame swap batch', 'Advanced performance'),
    ('perf_nvenc_preset', 'NVENC preset', 'Advanced performance'),
    ('perf_gpu_affine', 'CUDA affine warp', 'Advanced performance'),
    ('perf_pinned_buffers', 'Pinned host buffers (zero-copy)', 'Advanced performance'),
    ('temporal_step', 'Face tracking interval (frames)', 'Advanced performance'),
    ('enhance_min_face_px', 'Skip restorer below face size (px)', 'Advanced performance'),
    # Identity & tracking
    ('recognizer', 'Recognition model', 'Identity & tracking'),
    ('identity_confidence_threshold', 'Identity confidence threshold', 'Identity & tracking'),
    ('face_demarcate', 'Interacting-face demarcation', 'Identity & tracking'),
    ('track_stitch', 'Track stitching', 'Identity & tracking'),
    ('verify_swap', 'Swap outcome guard', 'Identity & tracking'),
    ('upright_remeasure', 'Upright re-measure (rolled faces)', 'Identity & tracking'),
    ('prepass_landmark_filter', 'Pre-pass landmark filter', 'Identity & tracking'),
    ('tracking_engine', 'Tracking engine', 'Identity & tracking'),
    ('tracking_speed_mode', 'Where faces are followed closely', 'Identity & tracking'),
    ('temporal_smoother_mode', 'Face position smoothing', 'Identity & tracking'),
    ('occlusion_gated_identity', 'No likeness check on covered faces', 'Identity & tracking'),
    ('bystander_foreground_cutout', 'Keep people in front of a swapped face', 'Identity & tracking'),
    ('sam2_tracker_model', 'Model that follows people (SAM 2)', 'Identity & tracking'),
    ('flow_backend', 'Motion model for lost faces', 'Identity & tracking'),
    ('contact_zorder_solver', 'Solve who is in front', 'Identity & tracking'),
    ('occlusion_safe_color_lock', 'Keep skin colour when covered', 'Identity & tracking'),
    ('velocity_matched_motion_blur', 'Match motion blur', 'Identity & tracking'),
    ('continuous_enhancer_attenuation', 'Fade the enhancer smoothly', 'Identity & tracking'),
    ('source_angle_hysteresis_deg', 'Source angle steadiness (degrees)', 'Identity & tracking'),
    ('process_priority', 'Process priority', 'Identity & tracking'),
    # Output
    ('output_image_format', 'Image format', 'Output'),
    ('output_video_format', 'Video format', 'Output'),
    ('output_video_codec', 'Video codec', 'Output'),
    ('video_quality', 'Video quality', 'Output'),
    ('hdr_pipeline', 'HDR / high-bit-depth colour path', 'Output'),
    ('hdr_source_transfer', 'Source transfer curve (HDR)', 'Output'),
    ('hdr_source_primaries', 'Source colour primaries (HDR)', 'Output'),
    ('hdr_output_codec', 'HDR output codec', 'Output'),
    ('use_os_temp_folder', 'Use OS temp folder', 'Output'),
    ('output_show_video', 'Show video in browser (re-encodes)', 'Output'),
    ('synthetic_label', 'Label output as synthetic media (metadata tag)', 'Output'),
    ('synthetic_watermark', 'Visible watermark on output', 'Output'),
    ('synthetic_watermark_text', 'Watermark text', 'Output'),
    ('enable_provenance_signer', 'Local cryptographic provenance signer', 'Output'),
    ('embed_provenance_watermark', 'Imperceptible frequency-domain watermark', 'Output'),
    ('provenance_disclosure', 'Synthetic media disclosure text', 'Output'),
    # Lighting & Harmonization
    ('light_harmonizer', 'Light Harmonizer', 'Lighting & Harmonization'),
    ('light_harmonizer_key_intensity', 'Key light intensity', 'Lighting & Harmonization'),
    ('light_harmonizer_ambient_bias', 'Ambient light bias', 'Lighting & Harmonization'),
    ('light_harmonizer_eye_specular', 'Eye specular catchlight restoration', 'Lighting & Harmonization'),
    ('light_harmonizer_shadow_occlusion', 'Dynamic shadow casting', 'Lighting & Harmonization'),
    ('specular_highlight_recovery', 'Specular highlight recovery', 'Lighting & Harmonization'),
    ('ambient_shadow_match', 'Ambient shadow & SH match', 'Lighting & Harmonization'),
    ('subdermal_warmth_match', 'Sub-dermal warmth & halation', 'Lighting & Harmonization'),
    # Surgical mouth & occlusion
    ('restore_original_mouth', 'Restore dynamic original mouth', 'Surgical mouth & occlusion'),
    ('mouth_open_threshold', 'Mouth open MAR threshold', 'Surgical mouth & occlusion'),
    ('enable_xseg_occlusion', 'DFL XSeg occlusion governance', 'Surgical mouth & occlusion'),
    ('occlusion_erosion', 'Occlusion erosion kernel size', 'Surgical mouth & occlusion'),
    ('occlusion_soft_nms', 'Keep overlapping faces', 'Surgical mouth & occlusion'),
    ('occlusion_gap_bridge_max', 'Bridge hidden faces (frames)', 'Surgical mouth & occlusion'),
    ('occlusion_weighted_alignment', 'Align covered faces by visible points', 'Surgical mouth & occlusion'),
    ('occlusion_crop_fill', 'Fill covered crop before swap', 'Surgical mouth & occlusion'),
    ('occlusion_rgba_layers', 'Layered compositing of touching faces', 'Surgical mouth & occlusion'),
    ('occlusion_depth_backend', 'Who-is-in-front estimator', 'Surgical mouth & occlusion'),
    ('occlusion_pose_emb_interp', 'Pose-aware identity across cover', 'Surgical mouth & occlusion'),
    ('occlusion_damped_enhance', 'Soften enhancer on covered / turned faces', 'Surgical mouth & occlusion'),
    ('occlusion_seam_ema_alpha', 'Layer seam smoothing', 'Surgical mouth & occlusion'),
)

# kinds:
#   value          str(value) unless blank or 'auto'; the env var wins if set
#   bool           '1' / '0' from a truthy/falsy value; env wins
#   mib_to_bytes   value in MiB -> bytes, unless blank or 'auto'; env wins
#   tristate       'on' -> '1', 'off' -> '0', anything else untouched; env wins
#   tristate_on    like tristate but 'auto' -> '1', and mirrors to a *_XFRAME twin
#   recognizer     'adaface' -> '1', 'default' -> '0'; env wins
#   priority       one of keep_awake's classes verbatim; anything else untouched
ENV_SETTINGS = (
    ('perf_trt_pool', 'ROOP_TRT_POOL', 'value'),
    ('trt_builder_optimization_level', 'ROOP_TRT_BUILDER_OPT_LEVEL', 'value'),
    ('trt_auxiliary_streams', 'ROOP_TRT_AUX_STREAMS', 'value'),
    ('trt_cuda_graph', 'ROOP_TRT_CUDA_GRAPH', 'bool'),
    ('cpu_opencv_threads', 'ROOP_CV_THREADS', 'value'),
    ('cpu_ort_intra_threads', 'ROOP_ORT_INTRA_THREADS', 'value'),
    ('cpu_ort_inter_threads', 'ROOP_ORT_INTER_THREADS', 'value'),
    ('cpu_ffmpeg_threads', 'ROOP_FFMPEG_THREADS', 'value'),
    ('perf_detmask_pool', 'ROOP_DETMASK_POOL', 'value'),
    ('perf_detector_pool', 'ROOP_DETECTOR_POOL', 'value'),
    ('perf_expr_pool', 'ROOP_EXPR_POOL', 'value'),
    ('perf_encoder_preset', 'ROOP_ENCODER_PRESET', 'value'),
    ('perf_stab_chunk_mb', 'ROOP_STAB_CHUNK_MB', 'value'),
    ('perf_stab_streaming', 'ROOP_STAB_STREAMING', 'value'),
    # These three names are core.py's, not invented here: it reads
    # ROOP_CUDA_ARENA_STRATEGY and ROOP_CUDA_MEM_LIMIT directly when building
    # the CUDA provider options, and ROOP_CUDNN_CONV_ALGO overrides the
    # otherwise-hardcoded conv planner. Exporting under any other name would
    # produce a setting that saves, displays, and does nothing.
    ('perf_ort_arena_strategy', 'ROOP_CUDA_ARENA_STRATEGY', 'value'),
    ('perf_cudnn_conv_algo', 'ROOP_CUDNN_CONV_ALGO', 'value'),
    ('perf_gpu_mem_limit', 'ROOP_CUDA_MEM_LIMIT', 'mib_to_bytes'),   # core.py wants BYTES
    ('perf_profile', 'ROOP_PROFILE', 'tristate'),
    ('perf_batch_swap', 'ROOP_BATCH_SWAP', 'tristate_on'),
    ('perf_nvdec', 'ROOP_NVDEC', 'tristate'),
    # Read at USE time, not import time -- see LIVE_ENV_SETTINGS below.
    ('perf_batch_max', 'ROOP_BATCH_SWAP_MAX', 'value'),
    ('perf_nvenc_preset', 'ROOP_NVENC_PRESET', 'value'),
    ('perf_gpu_affine', 'ROOP_GPU_AFFINE', 'tristate'),
    ('perf_pinned_buffers', 'ROOP_PINNED_BUFFERS', 'tristate'),
    ('temporal_step', 'ROOP_TEMPORAL_STEP', 'value'),
    # Both read at USE time, once per pre-pass (TemporalFaceTracker.from_env, _build_temporal_faces).
    ('prepass_detect_interval', 'ROOP_PREPASS_DETECT_INTERVAL', 'value'),
    ('prepass_landmark_filter', 'ROOP_PREPASS_FILTER', 'value'),
    # Read once per render by roop/tracking_config.py (the flow one by roop/flow_backend.py).
    *((key, var, 'bool' if isinstance(tracking_config.DEFAULTS[key], bool) else 'value')
      for key, var in tracking_config.ENV.items()),
    # Read at USE time (ProcessMgr.initialize, once per render) -- see LIVE_ENV_SETTINGS.
    ('enhance_min_face_px', 'ROOP_ENHANCE_MIN_FACE_PX', 'value'),
    ('auto_bypass_restorer_native_swap', 'ROOP_AUTO_BYPASS_RESTORER_NATIVE_SWAP', 'bool'),
    ('temporal_smart_skip', 'ROOP_TEMPORAL_SMART_SKIP', 'bool'),
    ('specular_highlight_recovery', 'ROOP_SPECULAR_HIGHLIGHT_RECOVERY', 'value'),
    ('ambient_shadow_match', 'ROOP_AMBIENT_SHADOW_MATCH', 'value'),
    ('subdermal_warmth_match', 'ROOP_SUBDERMAL_WARMTH_MATCH', 'value'),
    # Flow-texture locking.  These are config-only performance knobs: the
    # visible Face Swap control intentionally remains the on/off + carry weight
    # pair, while backend selection and local RAFT weights are deployment facts.
    ('hf_flow_backend', 'ROOP_HF_FLOW_BACKEND', 'value'),
    ('hf_flow_vram', 'ROOP_HF_FLOW_VRAM', 'value'),
    ('hf_flow_weights', 'ROOP_HF_FLOW_WEIGHTS', 'value'),
    ('hf_flow_cycle_sigma', 'ROOP_HF_FLOW_CYCLE_SIGMA', 'value'),
    ('hf_flow_bilateral_sigma', 'ROOP_HF_FLOW_BILATERAL_SIGMA', 'value'),
    # Identity/tracking features that used to be reachable only by editing a
    # launcher's environment. Same 'auto' contract: leave the env alone and let
    # each module keep its own default, so exposing them changed no behaviour.
    ('face_demarcate', 'ROOP_FACE_DEMARCATE', 'tristate'),
    ('track_stitch', 'ROOP_TRACK_STITCH', 'tristate'),
    ('verify_swap', 'ROOP_VERIFY_SWAP', 'tristate'),
    ('upright_remeasure', 'ROOP_UPRIGHT_REMEASURE', 'tristate'),
    # Not tri-state: a model choice and a priority class.
    ('recognizer', 'ROOP_ADAFACE', 'recognizer'),
    # The managed HDR / high-bit-depth path (roop/hdr_pipeline.py) reads all
    # four per render and per preview probe; 'auto' leaves the env alone.
    ('hdr_pipeline', 'ROOP_HDR', 'value'),
    ('hdr_source_transfer', 'ROOP_HDR_TRANSFER', 'value'),
    ('hdr_source_primaries', 'ROOP_HDR_PRIMARIES', 'value'),
    ('hdr_output_codec', 'ROOP_HDR_CODEC', 'value'),
    ('identity_confidence_threshold', 'ROOP_IDENTITY_CONFIDENCE_THRESHOLD', 'value'),
    ('swap_identity_strength', 'ROOP_SWAP_IDENTITY_STRENGTH', 'value'),
    # Stage 6: the identity hold band and the occlusion grace window (Stage 1's
    # gates), read at USE time by procmgr_runtime.selected_hold_dist /
    # track_occ_absorb_max. Defaults are the module defaults, so exposing them
    # changed no output.
    ('track_hold_distance', 'ROOP_SELECTED_HOLD', 'value'),
    ('occlusion_grace_frames', 'ROOP_TRACK_OCC_ABSORB_MAX', 'value'),
    # Stage 3's far-cheek feather past 55 deg of yaw (roop/profile_feather.py),
    # read per face by both the legacy paste and the Stage 4 matte.
    ('far_cheek_feather', 'ROOP_FAR_CHEEK_FEATHER', 'value'),
    ('dense_piecewise_warp', 'ROOP_DENSE_PIECEWISE_WARP', 'bool'),
    ('swap_contour_morph', 'ROOP_SWAP_CONTOUR_MORPH', 'value'),
    ('restore_eye_weight', 'ROOP_RESTORE_EYE_WEIGHT', 'value'),
    ('restore_mouth_weight', 'ROOP_RESTORE_MOUTH_WEIGHT', 'value'),
    ('restore_skin_weight', 'ROOP_RESTORE_SKIN_WEIGHT', 'value'),
    ('process_priority', 'ROOP_PRIORITY', 'priority'),
)

# ENV_SETTINGS whose variable is read each time it is used (per render, per
# call), not once at import. A settings save re-exports exactly these, so the
# control takes effect on the next render instead of after a restart. Adding a
# key here whose variable IS read at import would make the panel lie: it would
# re-export a value nothing reads again.
LIVE_ENV_SETTINGS = ('perf_batch_max', 'perf_nvenc_preset', 'perf_gpu_affine',
                     'perf_pinned_buffers', 'temporal_step', 'enhance_min_face_px', 'auto_bypass_restorer_native_swap', 'temporal_smart_skip',
                     'prepass_detect_interval', 'prepass_landmark_filter', *tracking_config.ENV,
                     'identity_confidence_threshold', 'swap_identity_strength',
                     'track_hold_distance', 'occlusion_grace_frames', 'far_cheek_feather',
                     'dense_piecewise_warp', 'swap_contour_morph',
                     'restore_eye_weight', 'restore_mouth_weight', 'restore_skin_weight',
                     'hdr_pipeline', 'hdr_source_transfer', 'hdr_source_primaries',
                     'hdr_output_codec')

# Variables apply_env/apply_live_env set from config in this process -- as
# opposed to ones the launcher or a benchmark put in the environment, which
# a settings save must never overwrite.
_SETTINGS_OWNED_VARS = set()

# Only the names keep_awake._PRIORITY_CLASSES accepts; it falls back to 'high'
# for anything else, so passing a value it does not know through would present
# as a working setting that does nothing.
_PRIORITY_NAMES = ('high', 'above_normal', 'normal')


def legacy_gaze_follow(strength, region):
    """The Eye-Gaze Follow Ratio a pre-split config implied: its eye keypoints
    took the expression strength whenever the region included them."""
    try:
        strength = float(strength or 0.0)
    except (TypeError, ValueError):
        strength = 0.0
    return strength if region in ('all', 'eyes') else 0.0


def _expression_restorer_keys():
    from roop.expression_restorer import ExpressionConfig
    return tuple(ExpressionConfig.KEYS)


def expression_stage_active(get):
    """Whether the expression restorer runs, from any settings source.

    `get(key, default)` reads a payload, a Settings object or roop.globals. The
    stage used to be gated on strength alone; gaze follow or blink sync on
    their own now run it too, and every gate (thread mode, the bench, the
    runtime estimate) has to agree with ProcessMgr about that."""
    def _f(key):
        try:
            return float(get(key, 0.0) or 0.0)
        except (TypeError, ValueError):
            return 0.0
    from roop.expression_restorer import ExpressionConfig
    region = ExpressionConfig.from_source({k: get(k, None) for k in ExpressionConfig.KEYS})
    return (_f('expression_restore_strength') > 0.0
            or _f('expression_gaze_follow') > 0.0
            or bool(get('expression_blink_sync', False))
            or region.active)


# Settings of a graphics card under 7 GB (measured on the RTX 3060 Laptop 6 GB). default_config.yaml is a 12 GB
# desktop's file, and its explicit values switched the engine's own small-card rules off: batch-1 swaps
# (batch_swap_enabled) and CPU decode (small_card_decode_policy). TensorRT is refused below 7 GB
# (backend_manager.is_trt_allowed_for_device), so asking for it only costs a failed start-up probe.
SMALL_CARD_PROFILE = {
    'provider': 'cuda',
    'perf_batch_swap': 'off',
    'perf_nvdec': 'auto',
    'perf_trt_pool': 'auto',
    'perf_detmask_pool': 'auto',
    'perf_detector_pool': 'auto',
    'perf_expr_pool': 'auto',
    'perf_encoder_preset': 'auto',
    'auto_thread_selection': True,
}
SMALL_CARD_PROFILE_ID = 'small-card-1'


def apply_hardware_profile(cfg, hw):
    """The config mapping with this machine's hardware profile in it; `cfg` itself when nothing changes.

    Chosen by measured VRAM, never by the GPU's name: a "3060" can have 12 GB and a "Laptop" 16. Applied once and
    stamped, so what the user changes afterwards stays; taken out again when the config moves to a bigger card.
    """
    cfg = cfg if isinstance(cfg, dict) else {}
    stamped = cfg.get('_hardware_profile') == SMALL_CARD_PROFILE_ID
    vram_gb = float(hw.get('vram_gb') or 0)
    if 0 < vram_gb < 7 and not stamped:
        profile = dict(SMALL_CARD_PROFILE, _hardware_profile=SMALL_CARD_PROFILE_ID)
        if cfg.get('provider', 'cuda') not in ('auto', 'cuda', 'tensorrt'):
            del profile['provider']
        return {**cfg, **profile}
    if vram_gb >= 7 and stamped:
        return {k: v for k, v in cfg.items()
                if k != '_hardware_profile' and SMALL_CARD_PROFILE.get(k) != v}
    return cfg


def apply_env(cfg, environ, keys=None):
    """Export the ENV_SETTINGS of a config mapping into `environ`.

    The contract every kind shares: a value already in the environment wins. A
    caller (including a controlled benchmark) owns an explicit process
    environment value; config is only the fallback, otherwise an A/B arm can be
    silently replaced before modules import it. Returns the names it set.
    """
    if not isinstance(cfg, dict):
        cfg = {}
    applied = []

    def _put(var, value):
        environ[var] = value
        applied.append(var)
        if environ is os.environ:
            _SETTINGS_OWNED_VARS.add(var)

    for key, var, kind in ENV_SETTINGS:
        if keys is not None and key not in keys:
            continue
        # mib_to_bytes is the one kind that has never deferred to the environment
        # (run.py before 2026-09-22 set ROOP_CUDA_MEM_LIMIT unconditionally); kept
        # as it was so this refactor changes nothing. Candidate for a later fix.
        if var in environ and kind != 'mib_to_bytes':
            continue
        raw = cfg.get(key)
        if kind == 'value':
            if raw is None:
                continue
            s = str(raw).strip()
            if s and s.lower() != 'auto':
                _put(var, s)
        elif kind == 'bool':
            if raw is None:
                continue
            on = raw is True or str(raw).strip().lower() in ('1', 'true', 'yes', 'on')
            _put(var, '1' if on else '0')
        elif kind == 'mib_to_bytes':
            if raw is None or str(raw).strip().lower() in ('', 'auto'):
                continue
            try:
                _put(var, str(int(float(str(raw).strip()) * 1024 * 1024)))
            except (TypeError, ValueError):
                pass
        elif kind in ('tristate', 'tristate_on'):
            v = str(cfg.get(key, 'auto')).strip().lower()
            twin = var + '_XFRAME' if kind == 'tristate_on' else None
            if v == 'on' or (v == 'auto' and kind == 'tristate_on'):
                _put(var, '1')
                if twin and twin not in environ:
                    _put(twin, '1')
            elif v == 'off':
                _put(var, '0')
                if twin and twin not in environ:
                    _put(twin, '0')
        elif kind == 'recognizer':
            v = str(cfg.get(key, 'default')).strip().lower()
            if v == 'adaface':
                _put(var, '1')
            elif v == 'default':
                _put(var, '0')
        elif kind == 'priority':
            v = str(cfg.get(key, 'auto')).strip().lower()
            if v in _PRIORITY_NAMES:
                _put(var, v)
        else:
            raise ValueError(f"ENV_SETTINGS: unknown kind {kind!r} for {key}")
    return applied


def apply_live_env(cfg, environ=None):
    """Re-export LIVE_ENV_SETTINGS after a settings save.

    A variable this process set from config is dropped and re-derived, so
    'auto' really returns to the module default. A variable the launcher or a
    benchmark set is left alone -- the same 'explicit environment wins'
    contract as apply_env. Returns the names it set.
    """
    environ = os.environ if environ is None else environ
    for key, var, _kind in ENV_SETTINGS:
        if key in LIVE_ENV_SETTINGS and var in _SETTINGS_OWNED_VARS:
            environ.pop(var, None)
    return apply_env(cfg, environ, keys=LIVE_ENV_SETTINGS)


def batch_size_arg(text):
    """argparse ``type=`` for ``--execution-batch-size``: an integer >= 1."""
    import argparse
    try:
        value = int(str(text).strip())
    except ValueError:
        raise argparse.ArgumentTypeError("must be an integer >= 1, got %r" % (text,))
    if value < 1:
        raise argparse.ArgumentTypeError("must be an integer >= 1, got %d" % value)
    return value


def apply_execution_batch_size(value, environ=None):
    """Make ``--execution-batch-size`` the cross-frame swap batch ceiling.

    Sets ROOP_BATCH_SWAP_MAX, which ProcessMgr reads at use time. It is an
    explicit environment value, so it beats config.yaml's ``perf_batch_max``; and
    it is released from the settings-owned set so a later UI save (which
    re-derives owned variables from config) cannot silently replace the flag for
    the rest of the process. ``None`` is a no-op. 1 means no cross-frame
    batching; the effective size is still clamped to the worker thread count and
    by the VRAM governor, and the flag has no effect while perf_batch_swap is
    'off'.
    """
    if value is None:
        return None
    environ = os.environ if environ is None else environ
    environ['ROOP_BATCH_SWAP_MAX'] = str(int(value))
    _SETTINGS_OWNED_VARS.discard('ROOP_BATCH_SWAP_MAX')
    return int(value)


# --- Make the TensorRT execution provider actually loadable on Windows ---
# onnxruntime advertises 'TensorrtExecutionProvider' as available even when its
# native runtime DLLs cannot be loaded. Loading onnxruntime_providers_tensorrt.dll
# requires BOTH of these to be resolvable at import time:
#   1) nvinfer_*.dll        -> shipped in the `tensorrt_libs` package folder
#   2) the CUDA/cuDNN runtime DLLs -> shipped inside torch's `lib` folder
# If either is missing, ORT fails with "LoadLibrary failed with error 126" and
# silently falls back to the CUDA provider (losing TensorRT acceleration).
#
# Since Python 3.8, Windows ignores PATH for dependent-DLL resolution and only
# searches directories registered via os.add_dll_directory(); the CUDA runtime
# additionally has to be *loaded* into the process, which importing torch does.
# settings is imported very early in every process (including spawned video
# workers), so doing this here fixes the silent CUDA fallback everywhere.
def _enable_tensorrt_runtime():
    dll_dirs = []
    try:
        import tensorrt
        trt_libs = os.path.join(os.path.dirname(os.path.dirname(tensorrt.__file__)), 'tensorrt_libs')
        if os.path.isdir(trt_libs):
            dll_dirs.append(trt_libs)
    except (ImportError, OSError, RuntimeError):
        try:
            import tensorrt_libs
            trt_libs = os.path.dirname(tensorrt_libs.__file__)
            if os.path.isdir(trt_libs):
                dll_dirs.append(trt_libs)
        except (ImportError, OSError, RuntimeError):
            pass
    except Exception as _degrade_error:
        _swallowed("settings.py:26", _degrade_error, "fallback continued")
        pass
    try:
        # Importing torch loads the CUDA/cuDNN runtime DLLs the TRT EP depends on.
        import torch
        torch_lib = os.path.join(os.path.dirname(torch.__file__), 'lib')
        if os.path.isdir(torch_lib):
            dll_dirs.append(torch_lib)
    except (ImportError, OSError, RuntimeError):
        pass
    except Exception as _degrade_error:
        _swallowed("settings.py:34", _degrade_error, "fallback continued")
        pass
    try:
        import nvidia
        nvidia_file = getattr(nvidia, '__file__', None)
        if nvidia_file:
            nvidia_base = os.path.dirname(nvidia_file)
            for root, dirs, _ in os.walk(nvidia_base):
                if os.path.basename(root).lower() == 'bin' and root not in dll_dirs:
                    dll_dirs.append(root)
        elif hasattr(nvidia, '__path__'):
            for p in nvidia.__path__:
                for root, dirs, _ in os.walk(p):
                    if os.path.basename(root).lower() == 'bin' and root not in dll_dirs:
                        dll_dirs.append(root)
    except Exception as _degrade_error:
        _swallowed("settings.py:_enable_tensorrt_runtime[nvidia]", _degrade_error,
                   "pip-installed NVIDIA runtime directories were not added")
    for d in dll_dirs:
        try:
            if hasattr(os, 'add_dll_directory'):
                os.add_dll_directory(d)
        except Exception as _degrade_error:
            _swallowed("settings.py:40", _degrade_error, "fallback continued")
            pass
        os.environ['PATH'] = d + os.pathsep + os.environ.get('PATH', '')

_enable_tensorrt_runtime()


# Bumped whenever the `default_threads` formula below changes.
#
# WHY A VERSION EXISTS AT ALL. `save()` writes `max_threads` on every settings
# save, so the moment the app persists a value it derived, that value becomes
# indistinguishable from one the user typed -- and `_hw_get` only re-derives
# when the GPU changes, not when the RULE does. So an install keeps whatever
# formula was in force the first time it saved, forever.
#
# That is not hypothetical: it is why the RTX 3060 6GB this rule was rewritten
# FOR (see the `default_threads` comment, commit 0eda23b) was still running
# max_threads 4 on 2026-08-25, a full tier below the measured knee of 8, with
# the new rule in the source and unable to reach it. The card the fix was
# written for was the card the fix could not get to.
#
# Rule 1: min(cores - 1, vram_gb / 1.5)   -- the "workers cost VRAM" premise
# Rule 2: min(max(2, cores - 1), knee)    -- left one CPU core unused
# Rule 3: reach the measured knee when the CPU has that many physical cores;
#         retain one core of headroom on smaller CPUs.
# Rule 4: high-tier workstations (>=11GB VRAM, >=16 cores, e.g. RTX 4070 Desktop)
#         scale knee to 20 to saturate cross-frame dynamic batch queues.
_THREAD_RULE = 4
_HARDWARE_CACHE = None
_DEFAULT_PROVIDER_CACHE = None


def _default_provider():
    """The provider a machine with no saved config should start on.

    Historically this was the literal 'cuda', which meant a TensorRT-capable
    install started on CUDA and the UI hid the precision selector (it only
    renders when provider == 'tensorrt'). Ask the backend what is actually
    usable and prefer the fastest validated chain, falling back the same way
    the resolver does.
    """
    global _DEFAULT_PROVIDER_CACHE
    if _DEFAULT_PROVIDER_CACHE is not None:
        return _DEFAULT_PROVIDER_CACHE
    provider = 'cuda'
    try:
        from roop.backend_manager import canonical_provider_decision
        decision = canonical_provider_decision('auto')
        provider = decision.active.replace('ExecutionProvider', '').lower()
    except Exception as _degrade_error:
        _swallowed("settings.py:_default_provider", _degrade_error,
                   "defaulting the provider to CUDA")
    _DEFAULT_PROVIDER_CACHE = provider
    return provider


def detect_hardware():
    """What every performance default on this machine is derived from.

    Returns {'gpu', 'vram_gb', 'ram_gb'}, with empty/0 values when it cannot be
    determined — an unknown machine must fall through to the safest defaults,
    never to another machine's.
    """
    global _HARDWARE_CACHE
    if _HARDWARE_CACHE is not None:
        return dict(_HARDWARE_CACHE)
    hw = {
        'gpu': '', 'architecture': '', 'compute_capability': '',
        'vram_gb': 0.0, 'vram_tier': '', 'driver': '', 'cuda': '',
        'tensorrt': '', 'onnxruntime': '', 'ram_gb': 0.0,
    }
    # Use the same complete probe as diagnostics, startup, and benchmarks.
    # Keeping this identity canonical is what prevents a benchmark saved by
    # one card from becoming an automatic recommendation on the other card.
    # The legacy aliases below are retained because the settings layer and
    # older config files still use their shorter names.
    try:
        from roop.runtime_optimizer import HardwareProfiler
        profile = HardwareProfiler().profile()
        complete = profile.as_dict()
        hw.update(complete)
        hw.update({
            'gpu': profile.gpu_name,
            'vram_gb': profile.vram_total_gb,
            'driver': profile.driver_version,
            'cuda': profile.cuda_version,
            'tensorrt': profile.tensorrt_version,
            'onnxruntime': profile.onnxruntime_version,
            'ram_gb': profile.ram_total_gb,
        })
        if complete.get('hardware_profile_key'):
            hw['hardware_profile_key'] = complete['hardware_profile_key']
        _HARDWARE_CACHE = dict(hw)
        return dict(hw)
    except Exception as _degrade_error:
        # Partial installs and the settings portability tests may not expose
        # the full runtime probe. Fall through to the lightweight collection,
        # preserving unknown capability fields as unknown.
        _swallowed("settings.py:107", _degrade_error, "fallback continued")
        pass
    # Settings is imported while the app is bootstrapping. Keep this identity
    # probe cheap; the full HardwareProfiler (including ffmpeg codec probes) is
    # used by runtime startup, diagnostics, and benchmarks.
    try:
        import torch
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            hw['gpu'] = str(props.name)
            hw['vram_gb'] = round(props.total_memory / (1024 ** 3), 1)
            major, minor = torch.cuda.get_device_capability(0)
            hw['compute_capability'] = f'{major}.{minor}'
            from roop.runtime_optimizer import HardwareProfiler
            hw['architecture'] = HardwareProfiler._architecture((int(major), int(minor)))
            hw['cuda'] = str(getattr(torch.version, 'cuda', '') or '')
    except Exception as _degrade_error:
        _swallowed("settings.py:126", _degrade_error, "fallback continued")
        pass
    try:
        import torch
        if hw['vram_gb'] > 0:
            if hw['vram_gb'] < 7:
                hw['vram_tier'] = 'small'
            elif hw['vram_gb'] < 11.5:
                hw['vram_tier'] = 'medium'
            elif hw['vram_gb'] < 15.5:
                hw['vram_tier'] = 'desktop'
            else:
                hw['vram_tier'] = 'large'
    except Exception as _degrade_error:
        _swallowed("settings.py:139", _degrade_error, "fallback continued")
        pass
    try:
        import psutil
        hw['ram_gb'] = round(psutil.virtual_memory().total / (1024 ** 3))
    except Exception as _degrade_error:
        _swallowed("settings.py:144", _degrade_error, "fallback continued")
        pass
    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=driver_version',
             '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=1, check=False)
        hw['driver'] = (result.stdout or '').strip().splitlines()[0]
    except Exception as _degrade_error:
        _swallowed("settings.py:152", _degrade_error, "fallback continued")
        pass
    try:
        from importlib.metadata import version, PackageNotFoundError
        for key, package in (('tensorrt', 'tensorrt'), ('onnxruntime', 'onnxruntime')):
            try:
                hw[key] = version(package)
            except PackageNotFoundError:
                hw[key] = ''
            except Exception as _degrade_error:
                _swallowed("settings.py:159", _degrade_error, "fallback continued")
                pass
    except Exception as _degrade_error:
        _swallowed("settings.py:161", _degrade_error, "fallback continued")
        pass
    # Some CUDA wheels expose only vendor-suffixed distribution metadata
    # (for example tensorrt_cu12), while the imported modules still publish
    # their canonical runtime versions.  Keep the settings signature aligned
    # with HardwareProfiler instead of silently dropping these identity fields.
    try:
        if not hw.get('tensorrt'):
            try:
                import tensorrt
                hw['tensorrt'] = str(getattr(tensorrt, '__version__', '') or '')
            except (ImportError, OSError, RuntimeError):
                pass
    except Exception as _degrade_error:
        _swallowed("settings.py:171", _degrade_error, "fallback continued")
        pass
    try:
        if not hw.get('onnxruntime'):
            try:
                import onnxruntime
                hw['onnxruntime'] = str(getattr(onnxruntime, '__version__', '') or '')
            except (ImportError, OSError, RuntimeError):
                pass
    except Exception as _degrade_error:
        _swallowed("settings.py:177", _degrade_error, "fallback continued")
        pass
    _HARDWARE_CACHE = dict(hw)
    return dict(hw)


def hardware_signature(hw=None):
    """A stable id for 'the machine the perf numbers were tuned on'.

    GPU model, architecture/compute capability, VRAM tier, driver/runtime
    versions, and system RAM are included. Available VRAM is intentionally not
    included because it changes during a run. The thread count carries its own
    CPU/rule basis stamp; see `_THREAD_RULE`.
    """
    hw = hw or detect_hardware()
    if not hw.get('gpu') and not hw.get('ram_gb'):
        return ''
    # Reuse the same complete identity as runtime profiles. Available VRAM is
    # intentionally absent from that key because it changes while models are
    # loaded; total VRAM, software versions, capabilities, and CPU topology
    # remain part of the stable machine identity.
    try:
        from roop.hardware_validation import hardware_profile_key
        identity = dict(hw)
        identity.setdefault('gpu_name', hw.get('gpu', ''))
        identity.setdefault('gpu_vendor', (
            'nvidia' if 'nvidia' in str(hw.get('gpu', '')).lower() else 'unknown'))
        identity.setdefault('vram_total_gb', hw.get('vram_gb', 0.0))
        identity.setdefault('driver_version', hw.get('driver', ''))
        identity.setdefault('cuda_version', hw.get('cuda', ''))
        identity.setdefault('tensorrt_version', hw.get('tensorrt', ''))
        identity.setdefault('onnxruntime_version', hw.get('onnxruntime', ''))
        identity.setdefault('ram_total_gb', hw.get('ram_gb', 0.0))
        if identity.get('gpu_name') or identity.get('ram_total_gb'):
            return 'v2|' + hardware_profile_key(identity)
    except Exception as _degrade_error:
        _swallowed("settings.py:212", _degrade_error, "fallback continued")
        pass
    return ''


def same_machine_signature(saved, current):
    """Is `saved` this machine, written by an OLDER signature FORMAT?

    WHY. `hardware_signature` gained fields over time (architecture, compute
    capability, VRAM tier, driver, CUDA, TensorRT, ONNX Runtime). A config
    written before that carries the short form, so a byte comparison against
    the long form reports "different hardware" on the SAME GPU, every launch,
    forever -- config.yaml is only rewritten on an explicit save, so it never
    settles. Measured on the RTX 4070, 2026-08-31: the stored value was
    `NVIDIA GeForce RTX 4070|12.0|32` against a computed `NVIDIA GeForce RTX
    4070|Ada Lovelace|8.9|12.0|desktop|616.56|12.8|10.9.0.34|1.23.2|32`, so
    every run re-derived the thread count and pool sizes and printed a hardware
    change warning.

    That is worse than noise. This alarm exists to catch a config COPIED TO
    ANOTHER GPU -- the failure that shows up on a small card as a thrash which
    looks like a hang. An alarm that is always on cannot report the event it
    was written for.

    The comparison is therefore made on what BOTH formats carry: the GPU model
    (first field in every version) and system RAM (last field in every
    version), plus the requirement that every field of the SHORTER signature
    still appears in the longer one. Position is not assumed -- the current
    format's second-to-last field is the ONNX Runtime version, not VRAM, so a
    rule written as "the two trailing fields" is wrong on the very case this
    function exists for.

    Only a LENGTH difference takes this path. Two signatures of the same length
    are compared strictly, so a driver or runtime change on one GPU still
    reports as a change exactly as before.
    """
    saved_parts = [part for part in str(saved).split('|') if part != '']
    current_parts = [part for part in str(current).split('|') if part != '']
    if len(saved_parts) < 2 or len(current_parts) < 2:
        return False
    # A VERSION-PREFIX change is a format change, and the newer format is an
    # opaque digest -- `v2|<sha256[:24]>` -- so there is nothing left to
    # compare field by field. Treat it as the same machine so the alarm does
    # not fire forever on a config the app itself wrote. The protective action
    # is not lost: the caller still stamps this as a migration, re-derives the
    # hardware-dependent settings from THIS GPU, and writes the new signature
    # back, so a genuine move is caught on the launch after the migration
    # rather than never being distinguishable from it.
    saved_v = saved_parts[0].startswith('v') and saved_parts[0][1:].isdigit()
    current_v = current_parts[0].startswith('v') and current_parts[0][1:].isdigit()
    if saved_v != current_v:
        return True
    if saved_v and current_v and saved_parts[0] != current_parts[0]:
        return True
    if len(saved_parts) == len(current_parts):
        # Same format: any difference is a real difference.
        return saved_parts == current_parts
    if len(saved_parts) > len(current_parts):
        saved_parts, current_parts = current_parts, saved_parts
    return (saved_parts[0] == current_parts[0]
            and saved_parts[-1] == current_parts[-1]
            and set(saved_parts) <= set(current_parts))


# The precisions the settings panel offers for the ONE global TensorRT request (roop/precision_policy.py: per-model
# entries in PRECISION_OVERRIDES win over it, and unsafe rows are clamped to FP32 by resolve()).
# No plain 'fp16': ONNX Runtime turns FP16 on for 'mixed' as well, and 'mixed' only adds the safety options. Measured
# 2026-12-27 on nine networks: same accuracy, and the same speed on eight (docs/perf/trt_fp16_vs_mixed_2026-12-27.md).
TRT_PRECISION_CHOICES = ('mixed', 'fp32')


class Settings:
    # Retired settings (Phase 12). They are CLASS attributes, not loaded from or saved to config.yaml and not in
    # settings.schema.json: the React app and POST /api/swap always render through the in-memory streaming pipeline
    # with the 3-stage sparse pre-scan and lossless (stream-copy) audio. They survive only so the frozen Gradio UI
    # (app/ui, `start_legacy.js`), which reads them while it builds its widgets, keeps launching.
    video_swapping_method = 'In-Memory processing'
    skip_audio = False
    keep_frames = False
    wait_after_extraction = False
    sparse_auto_range = True

    def __init__(self, config_file):
        self.config_file = config_file
        self.load()

    def __setattr__(self, name, value):
        """Record that `max_threads` was set by a person rather than derived.

        Every write path — the React settings panel (`POST /api/settings`), the
        Gradio settings tab, anything holding a CFG — assigns the attribute, so
        catching it here catches all of them without each one having to
        remember. `object.__setattr__` is used, so the value still lands in
        `__dict__` and `GET /api/settings` (which serialises `__dict__`) is
        unaffected.

        Only a CHANGE counts. The settings panel POSTs the whole object back on
        any unrelated save, so an untouched thread slider arrives here on nearly
        every write; treating that as a choice would re-pin the derived value
        and recreate the bug `_THREAD_RULE` exists to fix.
        """
        if name == 'max_threads' and not self.__dict__.get('_loading', False):
            try:
                new = int(value)
            except (TypeError, ValueError):
                new = None
            if new is not None and new != self.__dict__.get('max_threads'):
                object.__setattr__(self, '_threads_auto', False)
                object.__setattr__(self, '_threads_basis', 'user')
        object.__setattr__(self, name, value)

    def default_get(_, data, name, default):
        # A missing or empty YAML document is a normal state for the throwaway
        # Settings instance used by /api/settings/defaults.  Treat non-mappings
        # as an empty config instead of reporting a fallback for every default.
        if not isinstance(data, dict):
            return default
        return data.get(name, default)

    def _hw_get(self, data, name, default):
        """default_get for values that are FACTS ABOUT THE GPU, not preferences.

        A pool size, a thread count or a benchmark result describes the card it
        was chosen on. Carrying one to a different card is how a value that is
        merely optimal on 12 GB becomes fatal on 6 GB: the RTX 4070 tier is
        detmask pool 2-4 and ~10 threads, and the same numbers on an RTX 3060
        6 GB drive TensorRT context thrashing at 2 fps (see
        session_pool._advisory_pool_size). So when the hardware signature
        changes, these revert to 'auto' and the new machine re-derives them.

        Preferences are NOT touched — theme, output template, swap model, mask
        engine, enhancer. Those are the user's choices and travel with them.
        """
        if getattr(self, '_hardware_changed', False):
            return default
        return self.default_get(data, name, default)


    def load(self):
        # load() assigns max_threads itself; __setattr__ must not read those
        # assignments as a user choice.
        object.__setattr__(self, '_loading', True)
        try:
            self._load()
        finally:
            object.__setattr__(self, '_loading', False)

        # Stamp a one-off thread migration back to disk straight away, so the
        # notice it printed is true: without this the decision is recomputed
        # from the same unstamped file on every launch and the message repeats
        # forever. Guarded on the file already existing because
        # `/api/settings/defaults` builds a throwaway Settings pointed at a path
        # that deliberately does not exist, and must not bring one into being.
        if getattr(self, '_threads_migrated', False) or                 getattr(self, '_hardware_signature_migrated', False) \
                or getattr(self, '_hardware_profile_changed', False):
            object.__setattr__(self, '_threads_migrated', False)
            object.__setattr__(self, '_hardware_profile_changed', False)
            object.__setattr__(self, '_hardware_signature_migrated', False)
            try:
                if os.path.isfile(self.config_file):
                    self.save()
            except Exception as _degrade_error:
                _swallowed("settings.py:354", _degrade_error, "fallback continued")
                pass        # a read-only config is not worth failing startup for

    def _load(self):
        try:
            with open(self.config_file, 'r') as f:
                data = yaml.load(f, Loader=yaml.FullLoader)
        except FileNotFoundError:
            # No saved settings yet. A fresh install may ship a reference
            # default_config.yaml; seed from it so the first launch gets the
            # shipped provider/precision profile instead of bare code defaults.
            #
            # ONLY for a real 'config.yaml'. `default_get`'s own defaults probe
            # and several tests construct Settings() against a deliberately
            # absent path to read the CODE defaults, and seeding those would
            # silently redefine what "default" means for every such caller.
            data = None
            if os.path.basename(self.config_file) == 'config.yaml':
                default_path = os.path.join(
                    os.path.dirname(os.path.abspath(self.config_file)),
                    'default_config.yaml')
                if os.path.isfile(default_path):
                    try:
                        with open(default_path, 'r') as f:
                            data = yaml.load(f, Loader=yaml.FullLoader)
                    except Exception as _degrade_error:
                        _swallowed("settings.py:default_config", _degrade_error,
                                   "fallback continued")
        except Exception as _degrade_error:
            _swallowed("settings.py:361", _degrade_error, "fallback continued")
            data = None
            # The next save replaces this file with the defaults, so keep what the user had.
            try:
                shutil.copy2(self.config_file, self.config_file + '.damaged')
                print(f"[Settings] {self.config_file} could not be read, so the defaults are in use. "
                      f"Your file was kept as {os.path.basename(self.config_file)}.damaged", flush=True)
            except OSError as _copy_error:
                _swallowed("settings.py:keep_damaged", _copy_error, "the damaged settings file could not be copied")

        # ── Hardware portability ─────────────────────────────────────────────
        # config.yaml is per-install and gitignored, but it does get copied, and
        # the same user runs this on more than one machine. Anything derived from
        # the GPU is therefore stamped with the GPU it was derived on, and reset
        # when that changes. Without this the FIRST render on the new machine is
        # the thing that discovers the mismatch, and on a small card it discovers
        # it as a thrash that looks like a hang.
        self.hardware = detect_hardware()
        self.hardware_signature = hardware_signature(self.hardware)
        _saved_sig = self.default_get(data, 'hardware_signature', '')
        self._hardware_changed = bool(_saved_sig) and bool(self.hardware_signature) \
            and _saved_sig != self.hardware_signature
        # A config written by an OLDER SIGNATURE FORMAT is the same machine,
        # not a new GPU. Without this the warning below fires on every launch
        # and the re-derive never settles, so the alarm can no longer report
        # the config-moved-to-another-GPU case it exists for.
        self._hardware_signature_migrated = False
        if self._hardware_changed and same_machine_signature(
                _saved_sig, self.hardware_signature):
            self._hardware_changed = False
            self._hardware_signature_migrated = True
        if self._hardware_changed:
            print(f"[Hardware] this config was tuned on '{_saved_sig}' but this "
                  f"machine is '{self.hardware_signature}'. Re-deriving the "
                  f"hardware-dependent settings (thread count, pool sizes, saved "
                  f"benchmark results) from THIS GPU and undoing what Auto-tune "
                  f"set on the other one; your model and output choices are "
                  f"untouched.")
            # What Auto-tune measured on the other device goes back to what it was before.
            from roop.benchmark.autotune import undo_on_other_hardware
            data = {**(data or {}), **undo_on_other_hardware(data or {}, self.hardware_signature)}

        _profiled = apply_hardware_profile(data, self.hardware)
        self._hardware_profile = _profiled.get('_hardware_profile', '')
        self._hardware_profile_changed = self._hardware_profile != self.default_get(data, '_hardware_profile', '')
        if self._hardware_profile_changed:
            print("[Hardware] small-card settings " + (
                "are on: this graphics card has less than 7 GB. Changed: " + ', '.join(
                    f"{k} {(data or {}).get(k)} -> {v}" for k, v in SMALL_CARD_PROFILE.items()
                    if (data or {}).get(k, v) != _profiled.get(k, v)) + ". You can change them back in Settings."
                if self._hardware_profile else "are off: this graphics card has 7 GB or more."), flush=True)
            data = _profiled

        self.selected_theme = self.default_get(data, 'selected_theme', "Default")
        self.server_name = self.default_get(data, 'server_name', "")
        self.server_port = self.default_get(data, 'server_port', 0)
        self.server_share = self.default_get(data, 'server_share', False)
        self.output_image_format = self.default_get(data, 'output_image_format', 'png')
        self.output_video_format = self.default_get(data, 'output_video_format', 'mp4')
        self.output_video_codec = self.default_get(data, 'output_video_codec', 'libx264')
        # NVENC/QSV/AMF are vendor-specific. Only reset when the new machine
        # cannot possibly have the encoder — an NVIDIA->NVIDIA move keeps it.
        if self._hardware_changed and any(t in str(self.output_video_codec)
                                          for t in ('nvenc', 'qsv', 'amf')):
            _vendor_ok = (('nvenc' in self.output_video_codec
                           and 'nvidia' in self.hardware.get('gpu', '').lower())
                          or ('nvenc' not in self.output_video_codec))
            if not _vendor_ok:
                print(f"[Hardware] '{self.output_video_codec}' is not available on "
                      f"'{self.hardware.get('gpu') or 'this machine'}' — falling "
                      f"back to libx264.")
                self.output_video_codec = 'libx264'
        self.video_quality = self.default_get(data, 'video_quality', 14)
        # Managed HDR / high-bit-depth colour path (roop/hdr_pipeline.py).
        # 'auto' takes it for PQ/HLG and >8-bit sources only; the two source
        # overrides exist because Log curves (S-Log3, Canon Log) and camera
        # gamuts have no H.273 tag -- cameras label them bt709 or nothing.
        self.hdr_pipeline = self.default_get(data, 'hdr_pipeline', 'auto')
        self.hdr_source_transfer = self.default_get(data, 'hdr_source_transfer', 'auto')
        self.hdr_source_primaries = self.default_get(data, 'hdr_source_primaries', 'auto')
        self.hdr_output_codec = self.default_get(data, 'hdr_output_codec', 'auto')
        self.clear_output = self.default_get(data, 'clear_output', True)
        # Dynamically scale threads to saturate GPU without OOM
        default_threads = 3
        threads_basis = f"v{_THREAD_RULE}|unknown"
        try:
            self.provider = self.default_get(data, 'provider', _default_provider())
            try:
                from roop.backend_manager import canonical_provider_decision
                _decision = canonical_provider_decision(self.provider)
                self.provider_requested = self.provider
                self.provider_admitted = _decision.admitted
                self.provider_active = _decision.active.replace('ExecutionProvider', '').lower()
                self.degradation_reason = _decision.degradation_reason
                self.degradation_stage = _decision.degradation_stage
            except Exception:
                self.provider_requested = self.provider
                self.provider_admitted = self.provider
                self.provider_active = self.provider
                self.degradation_reason = None
                self.degradation_stage = None
            if self.provider in ['cuda', 'tensorrt']:
                import torch
                if torch.cuda.is_available():
                    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                    import psutil
                    cores = psutil.cpu_count(logical=False) or 4
                    # THREAD COUNT DOES NOT COST VRAM. This used to read
                    # `vram_gb / 1.5` -- one worker per 1.5GB -- and the premise
                    # is false: the models are held in per-model SessionPools
                    # whose size is set by session_pool, not by the number of
                    # workers, so a worker adds only its own frame buffers.
                    # Measured 2026-08-25 under the <7GB safety profile (pools 0/0),
                    # own VRAM across a whole render:
                    #
                    #     threads    4      6      8     10     12
                    #     VRAM    2317   2339   2374   2329   2369  MB
                    #     fps    14.4   17.5   18.1   17.8   17.5
                    #
                    # Flat to within noise, while the old rule derived FOUR
                    # threads on a 6GB card -- 20% below the knee at 8 -- and
                    # seven on this 12GB/24-core one, where 10 measures 22.2 fps
                    # against 8's 20.1. It was guarding a cost that is not there.
                    #
                    # So: bound by cores, capped at the measured knee for the
                    # tier. Below 7GB the pools are off (session_pool
                    # _auto_pool_defaults), which is where the knee sits at 8;
                    # above it the 12GB card measured 10, with 14 buying nothing.
                    #
                    # An 8-core / 6GB laptop used to get 7 workers because the
                    # generic formula always reserved one physical core. That
                    # leaves a measured worker unused (18.1 fps at 8 versus
                    # 17.5 at 6; VRAM remains ~2.3 GB in either case). Use the
                    # entire CPU only when it reaches the already-measured GPU
                    # knee. A smaller CPU still keeps one core for decoding,
                    # encoding and UI responsiveness.
                    if vram_gb < 7:
                        knee = 8
                    elif vram_gb >= 11 and cores >= 16:
                        knee = 20
                    else:
                        knee = 10
                    usable_cores = cores if cores >= knee else max(2, cores - 1)
                    default_threads = int(min(usable_cores, knee))
                    threads_basis = f"v{_THREAD_RULE}|{cores}|{knee}"
        except Exception as _degrade_error:
            _swallowed("settings.py:457", _degrade_error, "fallback continued")
            pass

        # _hw_get: a saved thread count is a deliberate choice ON THAT CARD.
        # -1 on a new card means "auto-scale below", which is what we want.
        saved_threads = self._hw_get(data, 'max_threads', -1)
        saved_auto = self.default_get(data, '_threads_auto', None)
        saved_basis = self.default_get(data, '_threads_basis', '')
        self._threads_auto = True
        self._threads_basis = threads_basis

        if saved_threads == -1:
            # Nothing saved (or a new card): derive.
            self.max_threads = default_threads
        elif saved_auto is False:
            # The user set this number. It sticks — including a number lower
            # than the derived one, which is the whole point of recording who
            # chose it. See __setattr__ for how that is detected.
            self.max_threads = saved_threads
            self._threads_auto = False
            self._threads_basis = saved_basis or 'user'
        elif saved_auto is True and saved_basis == threads_basis:
            # App-derived under the rule and hardware still in force.
            self.max_threads = saved_threads
        elif saved_auto is True:
            self.max_threads = default_threads
            if saved_threads != default_threads:
                self._threads_migrated = True
                print(f"[Threads] max_threads {saved_threads} -> {default_threads}: "
                      f"that value was derived by this app under an older rule or "
                      f"core count ('{saved_basis or 'unknown'}' -> '{threads_basis}'), "
                      f"not chosen by you. Set it in Settings to pin it.")
        elif saved_threads < default_threads:
            # LEGACY config, written before provenance was recorded, carrying a
            # value BELOW what this machine now derives. Every such value was
            # written by save() echoing a derived default, and leaving it is the
            # bug this stamp exists to fix. Deliberately one-directional: a
            # saved value ABOVE the derived one is left alone, because raising
            # a number costs nothing measurable (thread count does not cost
            # VRAM — see above) while lowering one someone raised on purpose
            # would be exactly the silent downgrade this project keeps finding.
            self.max_threads = default_threads
            self._threads_migrated = True
            print(f"[Threads] max_threads {saved_threads} -> {default_threads}: "
                  f"the saved value predates this machine's measured thread knee "
                  f"and had no record of being chosen by you. Set it in Settings "
                  f"to pin any value you prefer; this migration runs once.")
        elif saved_threads == default_threads:
            # LEGACY and already exactly what this machine derives. Nothing to
            # correct — but the branch below would file it as a user's choice
            # and pin it, which is how the NEXT rule change would fail to reach
            # this machine. That is the bug this whole stamp exists to fix, so
            # a value indistinguishable from the derived one stays derived.
            # Costs nothing if it really was typed: re-deriving reproduces it.
            self.max_threads = saved_threads
        else:
            # LEGACY and ABOVE the derived value: somebody raised it on purpose.
            self.max_threads = saved_threads
            self._threads_auto = False
            self._threads_basis = 'user'

        # Prevent extreme CPU oversubscription by capping max_threads to logical CPU cores
        try:
            import psutil
            logical_cores = psutil.cpu_count(logical=True) or 4
            if self.max_threads > logical_cores:
                print(f"[Threads] max_threads {self.max_threads} -> {logical_cores}: "
                      f"capped to this machine's logical core count. This is one of "
                      f"the three ways a raised Max Threads can fail to take effect "
                      f"(see tests/diag_device.py).")
                self.max_threads = logical_cores
        except Exception as _degrade_error:
            _swallowed("settings.py:528", _degrade_error, "fallback continued")
            pass

        self.auto_thread_selection = self._hw_get(data, 'auto_thread_selection', True)
        # best_threads in here was measured on the OTHER machine; resolve_threads
        # prefers it over the VRAM tier, so it has to go with the rest.
        self.benchmark_results = self._hw_get(data, 'benchmark_results', {})
        
        self.memory_limit = self.default_get(data, 'memory_limit', 0)
        # TensorRT precision mode, one of TRT_PRECISION_CHOICES (only used when provider == 'tensorrt')
        self.trt_precision = str(self.default_get(data, 'trt_precision', 'mixed')).strip().lower()
        if self.trt_precision not in TRT_PRECISION_CHOICES:
            # Phase 12: 'fp16' is no longer a choice. A global FP16 request reaches every model whose policy row is
            # only 'candidate' (GPEN, detectors, w600k), i.e. precision the policy has not gated. An older config.yaml
            # that holds it is read as the default instead of being honoured. Harnesses that need FP16 name it per
            # session through precision_policy.resolve(requested=...), which this does not touch.
            print(f"[Settings] trt_precision {self.trt_precision!r} is not a choice any more; using 'mixed'.")
            self.trt_precision = 'mixed'
        # Native TensorRT engine for the swap net: 'off' | 'auto' | 'fp8' |
        # 'int8' | 'fp16'. 'auto' picks by compute capability (roop.trt_quant).
        self.swap_quantization = self.default_get(data, 'swap_quantization', 'off')
        # TensorRT tuning. Level 3 is the documented performance baseline;
        # CUDA graphs remain opt-in because they require stable shapes.
        self.trt_builder_optimization_level = self.default_get(
            data, 'trt_builder_optimization_level', 3)
        self.trt_auxiliary_streams = self.default_get(
            data, 'trt_auxiliary_streams', -1)
        self.trt_cuda_graph = self.default_get(data, 'trt_cuda_graph', False)
        self.cpu_opencv_threads = self.default_get(data, 'cpu_opencv_threads', 'auto')
        # Optional ORT knobs.  Automatic mode stays one thread per active
        # worker/session so the Python, ORT, OpenCV, and FFmpeg budgets do not
        # multiply accidentally.
        self.cpu_ort_intra_threads = self.default_get(
            data, 'cpu_ort_intra_threads', 'auto')
        self.cpu_ort_inter_threads = self.default_get(
            data, 'cpu_ort_inter_threads', 'auto')
        self.cpu_ffmpeg_threads = self.default_get(
            data, 'cpu_ffmpeg_threads', 'auto')
        self.force_cpu = self.default_get(data, 'force_cpu', False)
        self.output_template = self.default_get(data, 'output_template', '{file}_{time}')
        # Faceset library folder: persistent, named .fsz facesets that survive
        # restarts so sources never need re-uploading. Blank = <app>/facesets.
        # Point it at a cloud-synced folder (OneDrive/Dropbox/Google Drive) to
        # sync your faceset library across devices.
        self.faceset_library_path = self.default_get(data, 'faceset_library_path', '')
        self.use_os_temp_folder = self.default_get(data, 'use_os_temp_folder', False)
        self.output_show_video = self.default_get(data, 'output_show_video', True)
        # Synthetic-media labelling (roop/synthetic_label.py). The metadata tag is
        # on by default and touches no pixels; the visible watermark is opt-in.
        # `synthetic_label_text` has no UI control; edit config.yaml to change it.
        self.synthetic_label = self.default_get(data, 'synthetic_label', True)
        self.synthetic_label_text = self.default_get(data, 'synthetic_label_text',
            'AI-generated synthetic media: face swap (Roop Ultimate). Not a real recording.')
        self.synthetic_watermark = self.default_get(data, 'synthetic_watermark', False)
        self.synthetic_watermark_text = self.default_get(data, 'synthetic_watermark_text', 'AI face swap')
        # The version (hash) of NOTICE.md's intended-use terms the user accepted on
        # the first-run screen; '' until they do, and stale again if the terms change.
        self.intended_use_acknowledged = self.default_get(data, 'intended_use_acknowledged', '')
        self.launch_browser = self.default_get(data, 'launch_browser', False)
        self.max_face_distance = self.default_get(data, 'max_face_distance', 0.75)
        # Faceswap session settings
        self.face_detection_mode = self.default_get(data, 'face_detection_mode', 'Selected face')
        # Face-detector input resolution: True = 640x640 (accurate, default),
        # False = 320x320 (~4x faster detection, may miss small/distant faces).
        self.default_det_size = self.default_get(data, 'default_det_size', True)
        self.face_detector_size = str(self.default_get(data, 'face_detector_size', '640' if self.default_det_size else '320'))
        self.face_detector_threshold = float(self.default_get(data, 'face_detector_threshold', 0.50))
        self.face_detector_nms = float(self.default_get(data, 'face_detector_nms', 0.3))
        self.sam2_model_size = self.default_get(data, 'sam2_model_size', 'tiny')
        self.track_identities = self.default_get(data, 'track_identities', True)
        self.num_swap_steps = self.default_get(data, 'num_swap_steps', 1)
        self.selected_enhancer = self.default_get(data, 'selected_enhancer', 'UltraMax')
        self.adaptive_enhancer_profile = self.default_get(data, 'adaptive_enhancer_profile', 'BALANCED')
        self.codeformer_fidelity = float(self.default_get(data, 'codeformer_fidelity', 0.55))
        self.restoration_mode = self.default_get(data, 'restoration_mode', 'balanced')
        self.tile_diffusion_strength = float(self.default_get(data, 'tile_diffusion_strength', 0.65))
        self.tile_diffusion_steps = int(self.default_get(data, 'tile_diffusion_steps', 2))
        self.tile_diffusion_tile_size = int(self.default_get(data, 'tile_diffusion_tile_size', 512))
        self.tile_diffusion_overlap = int(self.default_get(data, 'tile_diffusion_overlap', 64))
        self.subsample_upscale = self.default_get(data, 'subsample_upscale', '256px')
        self.upscale_after_swap = self.default_get(data, 'upscale_after_swap', False)
        self.upscale_model_after = self.default_get(data, 'upscale_model_after', 'fsr_x2')
        # Frame interpolation pass after the swap (and after any upscale):
        # 'off' | 'rife_2x' | 'rife_4x' | 'minterpolate_2x'
        self.interp_after_swap = self.default_get(data, 'interp_after_swap', 'off')
        self.blend_ratio = self.default_get(data, 'blend_ratio', 1.0)
        self.no_face_action = self.default_get(data, 'no_face_action', 'Use untouched original frame')
        self.vr_mode = self.default_get(data, 'vr_mode', False)
        self.autorotate_faces = self.default_get(data, 'autorotate_faces', True)
        self.output_method = self.default_get(data, 'output_method', 'File')
        self.mask_engine = self.default_get(data, 'mask_engine', 'RealityUX')
        # A second, independent occlusion engine. They compose as a union of
        # "not face", so this can only restore more of the original footage —
        # which is the answer to one engine not recognising the particular object
        # that came in front of the face. 'None' = one engine, as before.
        self.mask_engine_2 = self.default_get(data, 'mask_engine_2', 'None')
        self.mask_clip_text = self.default_get(data, 'mask_clip_text', 'cup,hands,hair,banana')
        # `sam2_model_size` and `track_identities` were also assigned in the
        # detection block above. Copy-paste duplicates, and not harmless: this
        # one ran LAST, so track_identities' real default was the False here
        # rather than the True up there, and editing the visible one changed
        # nothing. Both now live in the detection block only.
        self.show_mask_offsets = self.default_get(data, 'show_mask_offsets', False)
        self.restore_original_mouth = self.default_get(data, 'restore_original_mouth', False)
        self.mouth_open_threshold = float(self.default_get(data, 'mouth_open_threshold', 0.18))
        self.enable_xseg_occlusion = bool(self.default_get(data, 'enable_xseg_occlusion', False))
        self.occlusion_erosion = int(self.default_get(data, 'occlusion_erosion', 3))
        self.occlusion_soft_nms = bool(self.default_get(data, 'occlusion_soft_nms', True))
        self.occlusion_gap_bridge_max = int(self.default_get(data, 'occlusion_gap_bridge_max', 45))
        self.occlusion_weighted_alignment = bool(self.default_get(data, 'occlusion_weighted_alignment', True))
        self.occlusion_crop_fill = bool(self.default_get(data, 'occlusion_crop_fill', True))
        self.occlusion_rgba_layers = bool(self.default_get(data, 'occlusion_rgba_layers', True))
        _depth = str(self.default_get(data, 'occlusion_depth_backend', 'auto')).strip().lower()
        self.occlusion_depth_backend = _depth if _depth in ('auto', 'geometry', 'off', 'depth_anything_v2') else 'auto'
        self.occlusion_pose_emb_interp = bool(self.default_get(data, 'occlusion_pose_emb_interp', True))
        self.occlusion_damped_enhance = bool(self.default_get(data, 'occlusion_damped_enhance', True))
        self.occlusion_seam_ema_alpha = float(self.default_get(data, 'occlusion_seam_ema_alpha', 0.35))
        self.mask_top = self.default_get(data, 'mask_top', 0.0)
        self.mask_bottom = self.default_get(data, 'mask_bottom', 0.0)
        self.mask_left = self.default_get(data, 'mask_left', 0.0)
        self.mask_right = self.default_get(data, 'mask_right', 0.0)
        self.face_mask_blend = self.default_get(data, 'face_mask_blend', 12.0)
        self.mouth_mask_blend = self.default_get(data, 'mouth_mask_blend', 10.0)
        self.mouth_top_scale = self.default_get(data, 'mouth_top_scale', 1.0)
        self.mouth_bottom_scale = self.default_get(data, 'mouth_bottom_scale', 1.0)
        self.mouth_left_scale = self.default_get(data, 'mouth_left_scale', 1.0)
        self.mouth_right_scale = self.default_get(data, 'mouth_right_scale', 1.0)
        # 3D source pose matching
        self.use_3d_recon = self.default_get(data, 'use_3d_recon', False)
        # Multi-angle source bank (Option 1)
        self.use_source_bank = self.default_get(data, 'use_source_bank', False)
        # Target frontalization (Option 2)
        self.use_frontalization = self.default_get(data, 'use_frontalization', False)
        self.frontalization_threshold = self.default_get(data, 'frontalization_threshold', 15.0)
        self.swap_model = self.default_get(data, 'swap_model', 'realswap')
        # Face recognition backend for the embedding API (face_analyser.set_recognition_model).
        # Does NOT switch live swap matching -- see roop/ui_recognition.SCOPE_NOTE. 'app' =
        # follow the provider the rest of the app runs on.
        self.recognition_model = self.default_get(data, 'recognition_model', 'default')
        self.recognition_provider = self.default_get(data, 'recognition_provider', 'app')
        # One Euro temporal face stabilization (video)
        self.stabilize_face = self.default_get(data, 'stabilize_face', True)
        self.stabilize_method = self.default_get(data, 'stabilize_method', 'one_euro')
        self.stabilize_min_cutoff = self.default_get(data, 'stabilize_min_cutoff', 0.1)
        self.stabilize_beta = self.default_get(data, 'stabilize_beta', 0.1)
        self.stabilize_enhancer = self.default_get(data, 'stabilize_enhancer', True)
        self.stabilize_enhancer_strength = self.default_get(data, 'stabilize_enhancer_strength', 0.25)
        self.stabilize_mask = self.default_get(data, 'stabilize_mask', True)
        self.stabilize_mask_strength = self.default_get(data, 'stabilize_mask_strength', 0.5)
        self.mask_flow_warp = self.default_get(data, 'mask_flow_warp', True)
        self.mask_guided_filter = self.default_get(data, 'mask_guided_filter', False)
        self.restore_ultra_frequency_blend = self.default_get(data, 'restore_ultra_frequency_blend', True)
        self.restore_ultra_detail_weight = self.default_get(data, 'restore_ultra_detail_weight', 0.75)
        self.restore_ultra_inner_only = self.default_get(data, 'restore_ultra_inner_only', False)
        self.restore_ultra_profile = self.default_get(data, 'restore_ultra_profile', 'QUALITY')
        self.restore_ultra_adaptive_strength = self.default_get(data, 'restore_ultra_adaptive_strength', True)
        self.restore_ultra_identity_guard = self.default_get(data, 'restore_ultra_identity_guard', True)
        # UltraMax: low band from the swap + `ultramax_detail_weight` of the restorer's fine detail. False = the
        # old full-restorer paste. Measured in Enhance_UltraMax (-54% temporal shimmer at 0.75).
        self.ultramax_swap_lowband = bool(self.default_get(data, 'ultramax_swap_lowband', True))
        self.ultramax_detail_weight = float(self.default_get(data, 'ultramax_detail_weight', 0.75))
        self.ultramax_texture_detail = float(self.default_get(data, 'ultramax_texture_detail', 0.42))
        self.ultramax_grain_match = float(self.default_get(data, 'ultramax_grain_match', 0.30))
        # Optional engine3d bridge: default OFF until P1 asset/camera/rights gates and held-out qualification pass.
        self.engine3d_bridge_enabled = bool(self.default_get(data, 'engine3d_bridge_enabled', False))
        self.ultramax_local_color = bool(self.default_get(data, 'ultramax_local_color', True))
        self.ultramax_eye_protect = float(self.default_get(data, 'ultramax_eye_protect', 0.65))
        # Dense-landmark smoothing. Rides on stabilize_face: the kps filter above
        # left `landmark_2d_106` raw, and that array is what the paste matte's
        # outline is drawn from, so the crop was stabilised while its own edge
        # jittered. Defaults on because that IS the boundary-crawl fix, not an
        # experiment -- it declines safely wherever frames are non-contiguous.
        self.stabilize_landmarks = self.default_get(data, 'stabilize_landmarks', True)
        # Flow-warped high-frequency carry over the restorer's output. It is
        # safe to decline on non-contiguous worker frames, so ship the temporal
        # lock on by default while retaining an explicit persisted opt-out.
        self.stabilize_hf_texture = self.default_get(data, 'stabilize_hf_texture', True)
        self.stabilize_hf_texture_weight = self.default_get(data, 'stabilize_hf_texture_weight', 0.15)
        self.hf_flow_backend = self.default_get(data, 'hf_flow_backend', 'auto')
        self.hf_flow_vram = self.default_get(data, 'hf_flow_vram', 'auto')
        self.hf_flow_weights = self.default_get(data, 'hf_flow_weights', '')
        self.hf_flow_cycle_sigma = self.default_get(data, 'hf_flow_cycle_sigma', 1.5)
        self.hf_flow_bilateral_sigma = self.default_get(data, 'hf_flow_bilateral_sigma', 10.0)
        # Paste-matte edge ramp: 'gaussian' (shipped) | 'distance'.
        # `face_mask_blend` was calibrated against the Gaussian's behaviour, so
        # the distance ramp is offered rather than substituted.
        self.mask_edge_mode = self.default_get(data, 'mask_edge_mode', 'gaussian')
        self.mask_erode_dilate_radius = self.default_get(data, 'mask_erode_dilate_radius', 0)
        # Rim-only low-frequency grade of the paste toward the plate. 0 disables
        # and is a bit-identical no-op.
        self.boundary_illumination_strength = self.default_get(data, 'boundary_illumination_strength', 0.0)
        # Skin-tone / lighting match of swapped crop → original: none|rct|lct|mkl
        self.color_transfer_mode = self.default_get(data, 'color_transfer_mode', 'lct')
        self.__dict__.update(stage4_settings.values(data if isinstance(data, dict) else {}))
        self.skin_tone_warmth = self.default_get(data, 'skin_tone_warmth', 0.0)
        self.saturation_match = self.default_get(data, 'saturation_match', 0.0)
        # Target-conditioned appearance is opt-in; it extends the existing
        # target-referenced colour path with spatial illumination and dark-scene
        # restoration safeguards.
        self.target_conditioned_appearance = self.default_get(data, 'target_conditioned_appearance', False)
        self.target_conditioned_appearance_strength = self.default_get(data, 'target_conditioned_appearance_strength', 0.75)
        self.target_conditioned_appearance_temporal_alpha = self.default_get(data, 'target_conditioned_appearance_temporal_alpha', 0.30)
        self.target_conditioned_appearance_cache_size = self.default_get(data, 'target_conditioned_appearance_cache_size', 256)
        # Environment Re-lighting and Normal Harmonization (neural relighting)
        self.light_harmonizer = self.default_get(data, 'light_harmonizer', False)
        self.light_harmonizer_key_intensity = float(self.default_get(data, 'light_harmonizer_key_intensity', 1.0))
        self.light_harmonizer_ambient_bias = float(self.default_get(data, 'light_harmonizer_ambient_bias', 0.0))
        self.light_harmonizer_eye_specular = float(self.default_get(data, 'light_harmonizer_eye_specular', 0.8))
        self.light_harmonizer_shadow_occlusion = float(self.default_get(data, 'light_harmonizer_shadow_occlusion', 0.6))
        self.specular_highlight_recovery = float(self.default_get(data, 'specular_highlight_recovery', 0.0))
        self.ambient_shadow_match = float(self.default_get(data, 'ambient_shadow_match', 0.0))
        self.subdermal_warmth_match = float(self.default_get(data, 'subdermal_warmth_match', 0.0))
        # Stage 18: WebGL2 3D .cube LUT Grading
        self.stereo_mode = str(self.default_get(data, 'stereo_mode', 'MONO_2D'))
        self.vfx_multi_pass = bool(self.default_get(data, 'vfx_multi_pass', False))
        self.vfx_export_matte = bool(self.default_get(data, 'vfx_export_matte', True))
        self.vfx_export_crops = bool(self.default_get(data, 'vfx_export_crops', True))
        self.enable_provenance_signer = bool(self.default_get(data, 'enable_provenance_signer', True))
        self.embed_provenance_watermark = bool(self.default_get(data, 'embed_provenance_watermark', False))
        self.provenance_disclosure = str(self.default_get(data, 'provenance_disclosure', 'AI-generated synthetic media produced with Roop Ultimate.'))
        self.lut_path = str(self.default_get(data, 'lut_path', ''))
        self.lut_bake = bool(self.default_get(data, 'lut_bake', False))
        self.lut_opacity = float(self.default_get(data, 'lut_opacity', 1.0))
        self.color_temperature = float(self.default_get(data, 'color_temperature', 0.0))
        self.color_tint = float(self.default_get(data, 'color_tint', 0.0))
        self.color_vibrance = float(self.default_get(data, 'color_vibrance', 0.0))
        self.color_skin_protect = float(self.default_get(data, 'color_skin_protect', 1.0))
        self.lift_m = float(self.default_get(data, 'lift_m', 0.0))
        self.gamma_m = float(self.default_get(data, 'gamma_m', 1.0))
        self.gain_m = float(self.default_get(data, 'gain_m', 1.0))
        self.audio_offset_ms = int(self.default_get(data, 'audio_offset_ms', 0))
        # Detection refinements
        self.refine_landmarks = self.default_get(data, 'refine_landmarks', True)
        # Swap-model face mask — only hififace/hyperswap emit one; the models that
        # do not are unaffected at any value.
        self.swap_model_mask_strength = self.default_get(data, 'swap_model_mask_strength', 0.0)
        # Jaw / chin reshape toward the source face shape
        self.jaw_reshape = self.default_get(data, 'jaw_reshape', False)
        self.jaw_reshape_strength = self.default_get(data, 'jaw_reshape_strength', 0.5)
        # Skin detail transfer strength (high-frequency texture from footage)
        self.detail_transfer_strength = self.default_get(data, 'detail_transfer_strength', 0.4)
        # FaceSet V2 persistent source identity detail restoration. Opt-in to
        # keep V1 archives and existing looks unchanged.
        self.identity_detail_strength = self.default_get(data, 'identity_detail_strength', 0.0)
        self.identity_confidence_threshold = float(self.default_get(data, 'identity_confidence_threshold', 0.0))
        # Stage 3: source <-> target identity slerp (roop/identity_strength.py); 1.0 = source alone.
        self.swap_identity_strength = float(self.default_get(data, 'swap_identity_strength', 1.0))
        # Stage 6: Stage 1's hold distance (a bound track keeps its source up to
        # this cosine distance; >= max_face_distance) and occlusion grace window
        # (frames a wrecked-embedding fragment is carried inside its track).
        self.track_hold_distance = float(self.default_get(data, 'track_hold_distance', 0.95))
        self.occlusion_grace_frames = int(self.default_get(data, 'occlusion_grace_frames', 15))
        # Distributed render (roop/distributed_render.py): frames of GOP overlap around each chunk.
        # At least 30: a shorter halo restarts a track in the middle of a covered stretch at a chunk seam.
        self.distributed_halo_frames = max(30, int(self.default_get(data, 'distributed_halo_frames', 30)))
        self.far_cheek_feather = float(self.default_get(data, 'far_cheek_feather', 1.0))
        # Stage 3 addendum: dense piecewise warp of the swap crop onto target geometry (roop/dense_warp.py).
        self.dense_piecewise_warp = bool(self.default_get(data, 'dense_piecewise_warp', False))
        self.swap_contour_morph = float(self.default_get(data, 'swap_contour_morph', 1.0))
        # Stage 5: per-region restorer weights, swap + W * (restored - swap) (roop/restore_regions.py).
        # All 1.0 = the restorer's output unchanged.
        self.restore_eye_weight = float(self.default_get(data, 'restore_eye_weight', 1.0))
        self.restore_mouth_weight = float(self.default_get(data, 'restore_mouth_weight', 1.0))
        self.restore_skin_weight = float(self.default_get(data, 'restore_skin_weight', 1.0))
        # Phase 12 adaptive temporal paste-back. Opt-in to preserve existing
        # look settings and the historical linear compositor by default.
        self.temporal_compositing = self.default_get(data, 'temporal_compositing', False)
        self.temporal_compositing_strength = self.default_get(data, 'temporal_compositing_strength', 0.65)
        self.temporal_compositing_mask_alpha = self.default_get(data, 'temporal_compositing_mask_alpha', 0.30)
        self.temporal_compositing_cache_size = self.default_get(data, 'temporal_compositing_cache_size', 256)
        self.temporal_compositing_detail_weight = self.default_get(data, 'temporal_compositing_detail_weight', 0.86)
        self.temporal_compositing_color_strength = self.default_get(data, 'temporal_compositing_color_strength', 0.55)
        self.temporal_compositing_max_feather = self.default_get(data, 'temporal_compositing_max_feather', 8)
        # Phase 13 temporal QC is opt-in and diagnostics are independently opt-in.
        self.temporal_quality_control = self.default_get(data, 'temporal_quality_control', False)
        self.temporal_quality_logging = self.default_get(data, 'temporal_quality_logging', False)
        self.temporal_quality_history = self.default_get(data, 'temporal_quality_history', 4)
        self.temporal_quality_cache_size = self.default_get(data, 'temporal_quality_cache_size', 256)
        # Eye restore — the counterpart to restore_original_mouth
        self.restore_original_eyes = self.default_get(data, 'restore_original_eyes', False)
        self.eyes_blend_amount = self.default_get(data, 'eyes_blend_amount', 1.0)
        self.eyes_feather_blend = self.default_get(data, 'eyes_feather_blend', 25.0)
        self.eyes_size_factor = self.default_get(data, 'eyes_size_factor', 1.0)
        self.eyes_radius_x = self.default_get(data, 'eyes_radius_x', 1.0)
        self.eyes_radius_y = self.default_get(data, 'eyes_radius_y', 1.0)
        # Face Parser regions — which parsed parts count as the swap region
        self.parser_regions = self.default_get(data, 'parser_regions', ['skin', 'brows', 'eyes', 'nose', 'mouth'])
        self.parser_region_grow = self.default_get(data, 'parser_region_grow', {})
        # Protect eyeglass frames (rim, bridge, temple arms) from being painted
        # over, while leaving the lens directly over each eye swappable so the
        # eyes stay the faceset's own. Default ON: measured over ~800k parsed
        # glasses pixels on three subjects, ~71% of the frame was being painted
        # and the mask fusion contributed exactly nothing.
        self.glasses_frame_protect = self.default_get(data, 'glasses_frame_protect', True)
        # Enhancer alignment + a second colour pass after restoration
        self.enhancer_align = self.default_get(data, 'enhancer_align', False)
        self.color_match_after_enhance = self.default_get(data, 'color_match_after_enhance', True)
        # Lip-sync (MuseTalk) — see roop/globals.py. lipsync_audio_path is a
        # per-job temp upload reference, not a durable default.
        self.lipsync_enabled = self.default_get(data, 'lipsync_enabled', False)
        self.lipsync_model = self.default_get(data, 'lipsync_model', 'wav2lip')
        self.lipsync_coarticulation_mode = self.default_get(data, 'lipsync_coarticulation_mode', 'keep_target_lips')
        self.oral_cavity_restore = self.default_get(data, 'oral_cavity_restore', True)
        self.jaw_coarticulation_strength = self.default_get(data, 'jaw_coarticulation_strength', 0.6)
        self.lipsync_audio_source = self.default_get(data, 'lipsync_audio_source', 'original')
        # DeepFaceLab merger post-ops — see roop/procmgr_merger.py. All neutral
        # by default; each is a bit-identical no-op at 0.
        self.merger_hist_match = self.default_get(data, 'merger_hist_match', 0.4)
        self.merger_sharpen = self.default_get(data, 'merger_sharpen', 0.35)
        self.merger_motion_blur = self.default_get(data, 'merger_motion_blur', 0.0)
        self.merger_grain_match = self.default_get(data, 'merger_grain_match', 0.45)
        self.merger_degrade = self.default_get(data, 'merger_degrade', 0.0)
        # 1.0 reproduces exactly what Enhance_UltraMax used to apply to its own
        # output, so moving the filter out here is behaviour-preserving for a
        # config already on UltraMax, and gives every other enhancer the same
        # look for one LAB round trip.
        self.merger_clarity = self.default_get(data, 'merger_clarity', 1.0)
        # Plate-adaptive limit on sharpen + clarity (procmgr_merger.plate_sharpness_gate): they are scaled down only
        # where the swapped face is more detailed than the plate (factor = headroom x plate/face detail, <= 1). Measured -30% shimmer on soft footage.
        self.merger_match_sharpness = bool(self.default_get(data, 'merger_match_sharpness', True))
        self.merger_sharpness_headroom = float(self.default_get(data, 'merger_sharpness_headroom', 0.7))
        # Grow/shrink the pasted face about its own centre (DFL output_face_scale)
        self.output_face_scale = self.default_get(data, 'output_face_scale', 0.0)
        # Expression restorer (LivePortrait) — see roop.globals
        self.expression_restore_strength = self.default_get(data, 'expression_restore_strength', 0.0)
        self.expression_restore_region = self.default_get(data, 'expression_restore_region', 'all')
        # Eye-Gaze Follow Ratio: the weight on LivePortrait's eye keypoints,
        # independent of the strength above. A config written before the split
        # has no key, and its eyes followed `strength` wherever the region
        # included them — so that is the default it gets, and it renders exactly
        # as it did.
        self.expression_gaze_follow = self.default_get(
            data, 'expression_gaze_follow', legacy_gaze_follow(
                self.expression_restore_strength, self.expression_restore_region))
        # Blink sync: pin the swapped lids to the target's measured opening
        # (LivePortrait eye retargeting). Loads ~115 MB of models on first use.
        self.expression_blink_sync = self.default_get(data, 'expression_blink_sync', False)
        # Stage 5B region expression restorer (roop/expression_restorer.py: ExpressionConfig holds the meaning,
        # the clamps and these same defaults; tests/test_stage5b_expression_restorer checks they agree) and the
        # second restorer slot. Off by default; the measured verdict is in PIPELINE_STATE.md §9.
        self.expression_restorer = self.default_get(data, 'expression_restorer', False)
        self.expression_eyes_factor = self.default_get(data, 'expression_eyes_factor', 1.0)
        self.expression_brows_factor = self.default_get(data, 'expression_brows_factor', 0.75)
        self.expression_lips_factor = self.default_get(data, 'expression_lips_factor', 1.0)
        self.expression_neutral_factor = self.default_get(data, 'expression_neutral_factor', 1.10)
        self.expression_relative_eyes = self.default_get(data, 'expression_relative_eyes', False)
        self.expression_relative_brows = self.default_get(data, 'expression_relative_brows', False)
        self.expression_relative_lips = self.default_get(data, 'expression_relative_lips', False)
        self.expression_retarget_eyes = self.default_get(data, 'expression_retarget_eyes', False)
        self.expression_normalize_eyes = self.default_get(data, 'expression_normalize_eyes', False)
        self.expression_eyes_threshold = self.default_get(data, 'expression_eyes_threshold', 0.40)
        self.expression_max_open_ratio = self.default_get(data, 'expression_max_open_ratio', 0.45)
        self.expression_smooth_keypoints = self.default_get(data, 'expression_smooth_keypoints', True)
        self.expression_pipeline_position = self.default_get(data, 'expression_pipeline_position', 'beginning')
        self.restorer_2 = self.default_get(data, 'restorer_2', 'None')
        # Stage 11 "Expression & Gaze Fidelity" (roop/expression_fidelity.py): all three are bit-exact
        # no-ops at their defaults. Not default-on: the iris and crease passes are calibrated on
        # synthetic faces only, and the wide-mouth mode replaces the swap's teeth (see oral_cavity).
        self.pupil_gaze_retention = self.default_get(data, 'pupil_gaze_retention', 0.0)
        self.micro_expression_restore = self.default_get(data, 'micro_expression_restore', 0.0)
        self.inner_mouth_preserve = self.default_get(data, 'inner_mouth_preserve', False)
        # Stage 11 identity crossover lock (roop/identity_lock.py): hysteresis over the per-frame
        # source veto. Off until A/B'd on a crossing clip (AGENTS.md: measure before a gate defaults on).
        self.identity_lock = self.default_get(data, 'identity_lock', False)
        self.identity_lock_margin = self.default_get(data, 'identity_lock_margin', 0.08)
        self.identity_lock_hold = self.default_get(data, 'identity_lock_hold', 3)
        self.rescue_small_faces = self.default_get(data, 'rescue_small_faces', True)
        self.detector_engine = self.default_get(data, 'detector_engine', 'retinaface_r50')
        self.detector_scale_pyramid = self.default_get(data, 'detector_scale_pyramid', 'auto')
        # Temporal detection pre-pass (video anti-flicker): tracked detection with
        # gap-fill so the swap can't blink out on missed detections.
        self.temporal_detection = self.default_get(data, 'temporal_detection', True)
        # Advanced perf knobs (env-backed; 'auto' = leave launcher/auto-tune
        # behaviour untouched). Applied to os.environ at startup by run.py, so
        # changes take effect after an app restart.
        self.perf_trt_pool = self._hw_get(data, 'perf_trt_pool', 'auto')
        # NVDEC GPU video decode (ffmpeg -hwaccel cuda pipe). auto = enabled
        # behind a per-file probe with automatic cv2 fallback; off disables.
        self.perf_nvdec = self.default_get(data, 'perf_nvdec', 'auto')
        # LEAVE THIS ON 'auto' UNLESS A COUNTERBALANCED A/B SAYS OTHERWISE.
        # It reads like a 'more is faster' knob and is not one. Measured
        # 2026-08-25 on an RTX 4070, whole render, 10 threads, GPEN 256 Pro,
        # identical 401 faces enhanced in every arm:
        #
        #     trt/detmask   2/2 (auto)  21.71 fps
        #                   2/4         18.44 fps   -15%
        #                   4/4         17.69 fps   -19%
        #                   6/6          5.90 fps   -73%
        #
        # A config carrying an explicit '4' cost 15% for as long as it was
        # set. Above the auto default session_pool now prints an advisory
        # (it still honours the value); see _advisory_pool_size for why the
        # failure mode is thrashing rather than an OOM or a hang.
        self.perf_detmask_pool = self._hw_get(data, 'perf_detmask_pool', 'auto')
        # Instances of the standalone detector, separate from the detect/mask
        # pool because a hybrid engine (retinaface/yoloface/yunet) brings its own
        # detector and only borrows buffalo_l's aux models — widening the detmask
        # pool alone parallelises the aux models and leaves the detector
        # single-file. 'auto' = follow the detmask pool, which is what
        # session_pool.detector_pool_size() already does.
        #
        # It got a setting of its own because the benchmark can now measure the
        # two separately and they do not agree: on an RTX 4070 the detector
        # scaled to 4 instances while the recognition/landmark models plateaued
        # at 2, and without this knob the only way to act on that was an env var.
        self.perf_detector_pool = self._hw_get(data, 'perf_detector_pool', 'auto')
        # Expression restorer contexts. 'auto' is VRAM-tiered (0 below 11.5GB,
        # else 2). Worth raising to 3 only when the STAGE TIMING breakdown shows
        # 'expression' needing more concurrent threads than the pool has slots.
        self.perf_expr_pool = self._hw_get(data, 'perf_expr_pool', 'auto')
        self.perf_encoder_preset = self.default_get(data, 'perf_encoder_preset', 'auto')
        # ONNX Runtime CUDA provider options the benchmark tunes. 'auto' means
        # "leave core.py's own default alone"; a concrete value is an operator
        # (or benchmark) choice and is exported to the environment core.py
        # reads, so it survives a restart instead of living for one session.
        self.perf_gpu_mem_limit = self.default_get(data, 'perf_gpu_mem_limit', 'auto')
        self.perf_ort_arena_strategy = self.default_get(
            data, 'perf_ort_arena_strategy', 'auto')   # auto|kNextPowerOfTwo|kSameAsRequested
        self.perf_cudnn_conv_algo = self.default_get(
            data, 'perf_cudnn_conv_algo', 'auto')      # auto|DEFAULT|HEURISTIC|EXHAUSTIVE
        self.perf_profile = self.default_get(data, 'perf_profile', 'auto')       # auto|on|off
        self.perf_batch_swap = self.default_get(data, 'perf_batch_swap', 'auto')  # auto|on|off
        # Cross-frame swap batch ceiling (ROOP_BATCH_SWAP_MAX). 'auto' keeps
        # ProcessMgr's tiered default (8 on >=11.5GB, 4 below); 1 turns
        # cross-frame batching off. The VRAM governor can lower it per render.
        self.perf_batch_max = self.default_get(data, 'perf_batch_max', 'auto')
        # NVENC preset (ROOP_NVENC_PRESET), p1 fastest .. p7 best. 'auto' = p5,
        # the preset the encoder settings were validated against.
        self.perf_nvenc_preset = self.default_get(data, 'perf_nvenc_preset', 'auto')
        # utilities.cuda_warp_affine (ROOP_GPU_AFFINE). auto = on, as it has
        # shipped; off = OpenCV everywhere, for an exact-pixel comparison.
        self.perf_gpu_affine = self.default_get(data, 'perf_gpu_affine', 'auto')
        # Page-locked host buffers for decoded frames and crops
        # (ROOP_PINNED_BUFFERS). auto = on whenever CUDA is available.
        self.perf_pinned_buffers = self.default_get(data, 'perf_pinned_buffers', 'auto')
        # Tracking pre-pass scan stride (ROOP_TEMPORAL_STEP). 1 detects every
        # frame. N > 1 detects every Nth frame and INTERPOLATES the rest:
        # measured 6x worse landmark error on turned heads at 2 (13.9% of
        # interocular distance p95), and interpolated faces bypass the identity
        # gates. Keep 1 unless the footage is near-frontal and static.
        self.temporal_step = self.default_get(data, 'temporal_step', 1)
        # Tracking pre-pass DETECTION interval K (ROOP_PREPASS_DETECT_INTERVAL, 1-8): the face detector runs
        # on frame 0, K, 2K ... and on a shot cut; the frames between are carried by optical flow and the
        # holes bridged between two real detections. Unlike `temporal_step` it still looks at every frame's
        # pixels. roop/prepass_policy.py holds the clamp and `roop/procmgr_tracking.py` the consumer. The
        # default here is pinned to prepass_policy.DETECT_INTERVAL_DEFAULT by test_prepass_interval.
        self.prepass_detect_interval = self.default_get(data, 'prepass_detect_interval', 1)
        # Which smoother the tracking pre-pass runs over each track (ROOP_PREPASS_FILTER): adaptive (causal
        # velocity-ramped EMA), zero_phase (the same, forward + backward) or one_euro (roop/one_euro_vec.py,
        # a zero-phase adaptive-cutoff 1-euro filter run over the whole track at once).
        self.prepass_landmark_filter = self.default_get(data, 'prepass_landmark_filter', 'adaptive')
        # The tracking engine and its parts (roop/tracking_config.py lists the values).
        for _key, _default in tracking_config.DEFAULTS.items():
            setattr(self, _key, self.default_get(data, _key, _default))
        # Faces whose shorter detected-box side is under this many frame pixels
        # are pasted from the swap crop without running the restorer. 0 = off:
        # it changes how small faces look, so it is the user's opt-in.
        self.enhance_min_face_px = self.default_get(data, 'enhance_min_face_px', 0)
        self.auto_bypass_restorer_native_swap = self.default_get(data, 'auto_bypass_restorer_native_swap', False)
        self.temporal_smart_skip = self.default_get(data, 'temporal_smart_skip', False)
        # Free VRAM the governor keeps in reserve when it plans a render (GB,
        # 0.5-4.0). Below it, it lowers the swap batch, then GPEN's resolution.
        self.vram_safety_margin_gb = self.default_get(data, 'vram_safety_margin_gb', 1.5)

        # ── Identity & tracking behaviour ────────────────────────────────────
        # Features that shipped reachable only through a ROOP_* environment
        # variable, which means reachable only by someone editing a launcher.
        # Each maps to its flag in run.py::_apply_perf_env and each defaults to
        # 'auto' == "leave the environment alone", so the shipped behaviour is
        # unchanged and an explicit choice still wins. They are read at import
        # time, hence the "restart to apply" grouping in the panel.
        #
        # `recognizer` is the one that is genuinely a MODEL choice rather than a
        # switch: AdaFace is a second recognition model with its own distance
        # scale (roop/recognizer_adaface.py rescales every identity constant to
        # match), and it was previously unreachable from the UI entirely.
        self.recognizer = self.default_get(data, 'recognizer', 'default')     # default|adaface
        # Demarcation between two swapped faces that touch — the phase-3 work in
        # roop/face_overlap.py. Ships ON; exposed so it can be turned off.
        self.face_demarcate = self.default_get(data, 'face_demarcate', 'auto')  # auto|on|off
        # Chains track fragments back together across a cut or a brief occlusion.
        self.track_stitch = self.default_get(data, 'track_stitch', 'auto')      # auto|on|off
        # Re-detects the swapped result and undoes the swap if the face moved —
        # catches a frontal face painted onto a head pointing away.
        self.verify_swap = self.default_get(data, 'verify_swap', 'auto')        # auto|on|off
        # Re-measures a heavily rolled/inverted face on an uprighted frame
        # before anything reads its keypoints or embedding.
        self.upright_remeasure = self.default_get(data, 'upright_remeasure', 'auto')  # auto|on|off
        # Scheduling priority class while rendering. Only the names
        # keep_awake._PRIORITY_CLASSES knows are valid — it silently falls back
        # to 'high' for anything else. EcoQoS power throttling is opted out of
        # unconditionally there and is not a choice.
        self.process_priority = self.default_get(data, 'process_priority', 'auto')  # auto|high|above_normal|normal

        # ── Theme ────────────────────────────────────────────────────────────
        # User-authored themes, each a small recipe the UI expands into the full
        # CSS variable set (see react-ui/src/themeVars.js). Stored here rather
        # than in browser localStorage so they survive the Pinokio Run<->Dev
        # reload and travel with the config like every other preference.
        self.custom_themes = self.default_get(data, 'custom_themes', [])
        # When set, `selected_theme` is ignored and the theme follows the OS
        # light/dark signal, picking from this pair.
        self.theme_follow_system = self.default_get(data, 'theme_follow_system', False)
        self.theme_dark = self.default_get(data, 'theme_dark', 'Default')
        self.theme_light = self.default_get(data, 'theme_light', 'Glass Light')





    def save(self):
        data = {
            # Stamped so the next load can tell whether these numbers were
            # derived on THIS machine. See _hw_get.
            'hardware_signature': self.hardware_signature,
            '_hardware_profile': getattr(self, '_hardware_profile', ''),
            'selected_theme': self.selected_theme,
            'custom_themes': self.custom_themes,
            'theme_follow_system': self.theme_follow_system,
            'theme_dark': self.theme_dark,
            'theme_light': self.theme_light,
            'server_name': self.server_name,
            'server_port': self.server_port,
            'server_share': self.server_share,
            'output_image_format' : self.output_image_format,
            'output_video_format' : self.output_video_format,
            'output_video_codec' : self.output_video_codec,
            'video_quality' : self.video_quality,
            'hdr_pipeline': self.hdr_pipeline,
            'hdr_source_transfer': self.hdr_source_transfer,
            'hdr_source_primaries': self.hdr_source_primaries,
            'hdr_output_codec': self.hdr_output_codec,
            'clear_output' : self.clear_output,
            'max_threads' : self.max_threads,
            # Provenance for the line above: did the app derive this number, and
            # under which rule + hardware? Without it a derived default is
            # indistinguishable from a user's choice on the next load, and an
            # improved rule can never reach an existing install. See _THREAD_RULE.
            '_threads_auto': getattr(self, '_threads_auto', True),
            '_threads_basis': getattr(self, '_threads_basis', ''),
            'memory_limit' : self.memory_limit,
            'provider' : self.provider,
            'trt_precision' : self.trt_precision,
            'swap_quantization': self.swap_quantization,
            'trt_builder_optimization_level': self.trt_builder_optimization_level,
            'trt_auxiliary_streams': self.trt_auxiliary_streams,
            'trt_cuda_graph': self.trt_cuda_graph,
            'cpu_opencv_threads': self.cpu_opencv_threads,
            'cpu_ort_intra_threads': self.cpu_ort_intra_threads,
            'cpu_ort_inter_threads': self.cpu_ort_inter_threads,
            'cpu_ffmpeg_threads': self.cpu_ffmpeg_threads,
            'force_cpu' : self.force_cpu,
            'output_template' : self.output_template,
            'faceset_library_path' : self.faceset_library_path,
            'use_os_temp_folder' : self.use_os_temp_folder,
            'output_show_video' : self.output_show_video,
            'synthetic_label': self.synthetic_label,
            'synthetic_label_text': self.synthetic_label_text,
            'synthetic_watermark': self.synthetic_watermark,
            'synthetic_watermark_text': self.synthetic_watermark_text,
            'intended_use_acknowledged': self.intended_use_acknowledged,
            'launch_browser': self.launch_browser,
            'max_face_distance': self.max_face_distance,
            # Faceswap session settings
            'face_detection_mode': self.face_detection_mode,
            'default_det_size': self.default_det_size,
            'face_detector_size': self.face_detector_size,
            'face_detector_threshold': self.face_detector_threshold,
            'num_swap_steps': self.num_swap_steps,
            'selected_enhancer': self.selected_enhancer,
            'adaptive_enhancer_profile': self.adaptive_enhancer_profile,
            'codeformer_fidelity': self.codeformer_fidelity,
            'restoration_mode': self.restoration_mode,
            'tile_diffusion_strength': self.tile_diffusion_strength,
            'tile_diffusion_steps': self.tile_diffusion_steps,
            'tile_diffusion_tile_size': self.tile_diffusion_tile_size,
            'tile_diffusion_overlap': self.tile_diffusion_overlap,
            'subsample_upscale': self.subsample_upscale,
            'upscale_after_swap': self.upscale_after_swap,
            'upscale_model_after': self.upscale_model_after,
            'interp_after_swap': self.interp_after_swap,
            'blend_ratio': self.blend_ratio,
            'no_face_action': self.no_face_action,
            'vr_mode': self.vr_mode,
            'autorotate_faces': self.autorotate_faces,
            'output_method': self.output_method,
            'mask_engine': self.mask_engine,
            'mask_engine_2': self.mask_engine_2,
            'mask_clip_text': self.mask_clip_text,
            'sam2_model_size': self.sam2_model_size,
            'track_identities': self.track_identities,
            'show_mask_offsets': self.show_mask_offsets,
            'restore_original_mouth': self.restore_original_mouth,
            'mouth_open_threshold': self.mouth_open_threshold,
            'enable_xseg_occlusion': self.enable_xseg_occlusion,
            'occlusion_erosion': self.occlusion_erosion,
            'occlusion_soft_nms': bool(self.occlusion_soft_nms),
            'occlusion_gap_bridge_max': int(self.occlusion_gap_bridge_max),
            'occlusion_weighted_alignment': bool(self.occlusion_weighted_alignment),
            'occlusion_crop_fill': bool(self.occlusion_crop_fill),
            'occlusion_rgba_layers': bool(self.occlusion_rgba_layers),
            'occlusion_depth_backend': self.occlusion_depth_backend,
            'occlusion_pose_emb_interp': bool(self.occlusion_pose_emb_interp),
            'occlusion_damped_enhance': bool(self.occlusion_damped_enhance),
            'occlusion_seam_ema_alpha': float(self.occlusion_seam_ema_alpha),
            'mask_top': self.mask_top,
            'mask_bottom': self.mask_bottom,
            'mask_left': self.mask_left,
            'mask_right': self.mask_right,
            'face_mask_blend': self.face_mask_blend,
            'mouth_mask_blend': self.mouth_mask_blend,
            'mouth_top_scale': self.mouth_top_scale,
            'mouth_bottom_scale': self.mouth_bottom_scale,
            'mouth_left_scale': self.mouth_left_scale,
            'mouth_right_scale': self.mouth_right_scale,
            # 3D source pose matching
            'use_3d_recon': self.use_3d_recon,
            # Multi-angle source bank
            'use_source_bank': self.use_source_bank,
            # Target frontalization
            'use_frontalization': self.use_frontalization,
            'frontalization_threshold': self.frontalization_threshold,
            # Swap model
            'swap_model': self.swap_model,
            # Face recognition backend (embedding API only)
            'recognition_model': self.recognition_model,
            'recognition_provider': self.recognition_provider,
            # One Euro temporal face stabilization
            'stabilize_face': self.stabilize_face,
            'stabilize_method': self.stabilize_method,
            'stabilize_min_cutoff': self.stabilize_min_cutoff,
            'stabilize_beta': self.stabilize_beta,
            'stabilize_enhancer': self.stabilize_enhancer,
            'stabilize_enhancer_strength': self.stabilize_enhancer_strength,
            'stabilize_mask': self.stabilize_mask,
            'stabilize_mask_strength': self.stabilize_mask_strength,
            'mask_flow_warp': self.mask_flow_warp,
            'mask_guided_filter': self.mask_guided_filter,
            'restore_ultra_frequency_blend': self.restore_ultra_frequency_blend,
            'restore_ultra_detail_weight': self.restore_ultra_detail_weight,
            'restore_ultra_inner_only': self.restore_ultra_inner_only,
            'restore_ultra_profile': self.restore_ultra_profile,
            'restore_ultra_adaptive_strength': self.restore_ultra_adaptive_strength,
            'restore_ultra_identity_guard': self.restore_ultra_identity_guard,
            'ultramax_swap_lowband': self.ultramax_swap_lowband,
            'ultramax_detail_weight': self.ultramax_detail_weight,
            'ultramax_texture_detail': self.ultramax_texture_detail,
            'ultramax_grain_match': self.ultramax_grain_match,
            'engine3d_bridge_enabled': self.engine3d_bridge_enabled,
            'ultramax_local_color': self.ultramax_local_color,
            'ultramax_eye_protect': self.ultramax_eye_protect,
            'stabilize_landmarks': self.stabilize_landmarks,
            'stabilize_hf_texture': self.stabilize_hf_texture,
            'stabilize_hf_texture_weight': self.stabilize_hf_texture_weight,
            'hf_flow_backend': self.hf_flow_backend,
            'hf_flow_vram': self.hf_flow_vram,
            'hf_flow_weights': self.hf_flow_weights,
            'hf_flow_cycle_sigma': self.hf_flow_cycle_sigma,
            'hf_flow_bilateral_sigma': self.hf_flow_bilateral_sigma,
            'mask_edge_mode': self.mask_edge_mode,
            'mask_erode_dilate_radius': self.mask_erode_dilate_radius,
            'boundary_illumination_strength': self.boundary_illumination_strength,
            'color_transfer_mode': self.color_transfer_mode,
            **{key: getattr(self, key) for key in stage4_settings.DEFAULTS},
            'skin_tone_warmth': self.skin_tone_warmth,
            'saturation_match': self.saturation_match,
            'target_conditioned_appearance': self.target_conditioned_appearance,
            'target_conditioned_appearance_strength': self.target_conditioned_appearance_strength,
            'target_conditioned_appearance_temporal_alpha': self.target_conditioned_appearance_temporal_alpha,
            'target_conditioned_appearance_cache_size': self.target_conditioned_appearance_cache_size,
            'light_harmonizer': self.light_harmonizer,
            'light_harmonizer_key_intensity': self.light_harmonizer_key_intensity,
            'light_harmonizer_ambient_bias': self.light_harmonizer_ambient_bias,
            'light_harmonizer_eye_specular': self.light_harmonizer_eye_specular,
            'light_harmonizer_shadow_occlusion': self.light_harmonizer_shadow_occlusion,
            'specular_highlight_recovery': self.specular_highlight_recovery,
            'ambient_shadow_match': self.ambient_shadow_match,
            'subdermal_warmth_match': self.subdermal_warmth_match,
            'stereo_mode': self.stereo_mode,
            'vfx_multi_pass': self.vfx_multi_pass,
            'vfx_export_matte': self.vfx_export_matte,
            'vfx_export_crops': self.vfx_export_crops,
            'enable_provenance_signer': self.enable_provenance_signer,
            'embed_provenance_watermark': self.embed_provenance_watermark,
            'provenance_disclosure': self.provenance_disclosure,
            'lut_path': self.lut_path,
            'lut_bake': self.lut_bake,
            'lut_opacity': self.lut_opacity,
            'color_temperature': self.color_temperature,
            'color_tint': self.color_tint,
            'color_vibrance': self.color_vibrance,
            'color_skin_protect': self.color_skin_protect,
            'lift_m': self.lift_m,
            'gamma_m': self.gamma_m,
            'gain_m': self.gain_m,
            'audio_offset_ms': self.audio_offset_ms,
            'refine_landmarks': self.refine_landmarks,
            'swap_model_mask_strength': self.swap_model_mask_strength,
            'jaw_reshape': self.jaw_reshape,
            'jaw_reshape_strength': self.jaw_reshape_strength,
            'detail_transfer_strength': self.detail_transfer_strength,
            'identity_detail_strength': self.identity_detail_strength,
            'identity_confidence_threshold': float(self.identity_confidence_threshold),
            'swap_identity_strength': float(self.swap_identity_strength),
            'track_hold_distance': float(self.track_hold_distance),
            'occlusion_grace_frames': int(self.occlusion_grace_frames),
            'distributed_halo_frames': int(self.distributed_halo_frames),
            'far_cheek_feather': float(self.far_cheek_feather),
            'dense_piecewise_warp': bool(self.dense_piecewise_warp),
            'swap_contour_morph': float(self.swap_contour_morph),
            'restore_eye_weight': float(self.restore_eye_weight),
            'restore_mouth_weight': float(self.restore_mouth_weight),
            'restore_skin_weight': float(self.restore_skin_weight),
            'temporal_compositing': self.temporal_compositing,
            'temporal_compositing_strength': self.temporal_compositing_strength,
            'temporal_compositing_mask_alpha': self.temporal_compositing_mask_alpha,
            'temporal_compositing_cache_size': self.temporal_compositing_cache_size,
            'temporal_compositing_detail_weight': self.temporal_compositing_detail_weight,
            'temporal_compositing_color_strength': self.temporal_compositing_color_strength,
            'temporal_compositing_max_feather': self.temporal_compositing_max_feather,
            'temporal_quality_control': self.temporal_quality_control,
            'temporal_quality_logging': self.temporal_quality_logging,
            'temporal_quality_history': self.temporal_quality_history,
            'temporal_quality_cache_size': self.temporal_quality_cache_size,
            'restore_original_eyes': self.restore_original_eyes,
            'eyes_blend_amount': self.eyes_blend_amount,
            'eyes_feather_blend': self.eyes_feather_blend,
            'eyes_size_factor': self.eyes_size_factor,
            'eyes_radius_x': self.eyes_radius_x,
            'eyes_radius_y': self.eyes_radius_y,
            'parser_regions': self.parser_regions,
            'parser_region_grow': self.parser_region_grow,
            'glasses_frame_protect': self.glasses_frame_protect,
            'enhancer_align': self.enhancer_align,
            'color_match_after_enhance': self.color_match_after_enhance,
            'lipsync_enabled': self.lipsync_enabled,
            'lipsync_model': self.lipsync_model,
            'lipsync_coarticulation_mode': self.lipsync_coarticulation_mode,
            'oral_cavity_restore': self.oral_cavity_restore,
            'jaw_coarticulation_strength': self.jaw_coarticulation_strength,
            'lipsync_audio_source': self.lipsync_audio_source,
            'merger_hist_match': self.merger_hist_match,
            'merger_sharpen': self.merger_sharpen,
            'merger_motion_blur': self.merger_motion_blur,
            'merger_grain_match': self.merger_grain_match,
            'merger_degrade': self.merger_degrade,
            'merger_clarity': self.merger_clarity,
            'merger_match_sharpness': self.merger_match_sharpness,
            'merger_sharpness_headroom': self.merger_sharpness_headroom,
            'output_face_scale': self.output_face_scale,
            'expression_restore_strength': self.expression_restore_strength,
            'expression_restore_region': self.expression_restore_region,
            'expression_gaze_follow': self.expression_gaze_follow,
            'expression_blink_sync': self.expression_blink_sync,
            **{_key: getattr(self, _key) for _key in _expression_restorer_keys()},
            'restorer_2': self.restorer_2,
            'pupil_gaze_retention': self.pupil_gaze_retention,
            'micro_expression_restore': self.micro_expression_restore,
            'inner_mouth_preserve': self.inner_mouth_preserve,
            'identity_lock': self.identity_lock,
            'identity_lock_margin': self.identity_lock_margin,
            'identity_lock_hold': self.identity_lock_hold,
            'rescue_small_faces': self.rescue_small_faces,
            'detector_engine': self.detector_engine,
            'detector_scale_pyramid': self.detector_scale_pyramid,
            'face_detector_nms': self.face_detector_nms,
            'temporal_detection': self.temporal_detection,
            'perf_trt_pool': self.perf_trt_pool,
            'perf_nvdec': self.perf_nvdec,
            'perf_detmask_pool': self.perf_detmask_pool,
            'perf_detector_pool': self.perf_detector_pool,
            'perf_expr_pool': self.perf_expr_pool,
            'perf_encoder_preset': self.perf_encoder_preset,
            'perf_gpu_mem_limit': self.perf_gpu_mem_limit,
            'perf_ort_arena_strategy': self.perf_ort_arena_strategy,
            'perf_cudnn_conv_algo': self.perf_cudnn_conv_algo,
            'perf_profile': self.perf_profile,
            'perf_batch_swap': self.perf_batch_swap,
            'perf_batch_max': self.perf_batch_max,
            'perf_nvenc_preset': self.perf_nvenc_preset,
            'perf_gpu_affine': self.perf_gpu_affine,
            'perf_pinned_buffers': self.perf_pinned_buffers,
            'temporal_step': self.temporal_step,
            'prepass_detect_interval': self.prepass_detect_interval,
            'prepass_landmark_filter': self.prepass_landmark_filter,
            **{key: getattr(self, key) for key in tracking_config.DEFAULTS},
            'enhance_min_face_px': self.enhance_min_face_px,
            'auto_bypass_restorer_native_swap': self.auto_bypass_restorer_native_swap,
            'temporal_smart_skip': self.temporal_smart_skip,
            'vram_safety_margin_gb': self.vram_safety_margin_gb,
            'recognizer': self.recognizer,
            'face_demarcate': self.face_demarcate,
            'track_stitch': self.track_stitch,
            'verify_swap': self.verify_swap,
            'upright_remeasure': self.upright_remeasure,
            'process_priority': self.process_priority,
            'auto_thread_selection': getattr(self, 'auto_thread_selection', True),
            'benchmark_results': getattr(self, 'benchmark_results', {}),
        }
        # Atomic write: dump to a temp file and replace. Writing config.yaml in
        # place means a crash mid-write truncates it, and load()'s fallback then
        # silently resets every setting to defaults.
        tmp_file = self.config_file + '.tmp'
        with open(tmp_file, 'w') as f:
            yaml.dump(data, f)
        os.replace(tmp_file, self.config_file)

    def resolve_threads(self, mode='standard') -> int:
        if not getattr(self, 'auto_thread_selection', True):
            return getattr(self, 'max_threads', 4)

        results = getattr(self, 'benchmark_results', {}) or {}
        if isinstance(results, dict) and results.get('best_threads'):
            measured = results.get('settings_measured') or {}
            if (self._benchmark_matches_hardware(results) and
                    (not measured or self._benchmark_matches_settings(measured))):
                mode_threads = results.get('best_threads', {}).get(mode)
                if mode_threads:
                    return int(mode_threads)
            elif not self._benchmark_matches_hardware(results):
                print("[Auto Thread Selection] Ignoring benchmark thread result: "
                      "measured hardware profile does not match this runtime.",
                      flush=True)
            else:
                print("[Auto Thread Selection] Ignoring benchmark thread result: "
                      "measured model/provider settings do not match this run.",
                      flush=True)

        try:
            import torch
            if torch.cuda.is_available():
                vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                import psutil
                cores = psutil.cpu_count(logical=False) or 4
                logical = psutil.cpu_count(logical=True) or cores

                # TensorRT context sharing (trt_context_memory_sharing_enable=True)
                # allows worker threads to execute concurrently without duplicating weight memory.
                if vram_gb >= 15.5:
                    max_cap = min(logical, 16)
                elif vram_gb >= 11.5:
                    max_cap = min(logical, 16)
                elif vram_gb >= 7.5:
                    max_cap = min(logical, 12)
                else:
                    max_cap = min(cores, 8)

                if mode == 'heavy':
                    return int(min(max_cap, max(4, round(vram_gb / 1.5))))
                elif mode == 'enhanced':
                    return int(min(max_cap, max(6, round(vram_gb / 1.0))))
                else:
                    return int(min(max_cap, max(8, round(vram_gb / 0.75))))
        except Exception as _degrade_error:
            _swallowed("settings.py:1062", _degrade_error, "fallback continued")
            pass
        return getattr(self, 'max_threads', 8)

    def _benchmark_matches_hardware(self, result) -> bool:
        """Reject persisted measurements from another runtime identity.

        Reports produced by the current benchmark always include ``device``
        and ``hardware_profile_key``. A missing key is therefore unsafe for a
        real report. The narrow legacy exception keeps old in-memory callers
        that supplied only ``best_threads`` working during migration.
        """
        if not isinstance(result, dict):
            return False
        recorded = result.get('hardware_profile_key')
        if not recorded:
            return not result.get('device')
        current = getattr(self, 'hardware', {}) or {}
        current_key = current.get('hardware_profile_key')
        if not current_key:
            try:
                current_key = hardware_signature(current).split('|', 1)[-1]
            except Exception as _degrade_error:
                _swallowed("settings.py:1084", _degrade_error, "fallback continued")
                current_key = ''
        return bool(current_key and str(recorded) == str(current_key))

    def _benchmark_matches_settings(self, measured) -> bool:
        """Return whether a benchmark was measured for the active pipeline.

        Thread knees are workload-specific. Reusing a result measured with a
        different enhancer (for example GPEN 256 Pro for an UltraMax render)
        creates unstable or unnecessarily low throughput, especially in the
        heavy path. Older hand-written test fixtures without provenance remain
        accepted by ``resolve_threads``; real reports contain this map.
        """
        fields = (
            ('provider', 'provider'),
            ('swap_model', 'swap_model'),
            ('enhancer', 'selected_enhancer'),
            ('mask_engine', 'mask_engine'),
            ('detector_engine', 'detector_engine'),
            ('detector_scale_pyramid', 'detector_scale_pyramid'),
            ('subsample_upscale', 'subsample_upscale'),
            ('perf_trt_pool', 'perf_trt_pool'),
            ('perf_detmask_pool', 'perf_detmask_pool'),
            ('perf_detector_pool', 'perf_detector_pool'),
            ('perf_batch_swap', 'perf_batch_swap'),
        )
        for measured_key, setting_key in fields:
            measured_value = measured.get(measured_key)
            current_value = getattr(self, setting_key, None)
            if measured_value not in (None, '') and current_value not in (None, ''):
                if str(measured_value).lower() != str(current_value).lower():
                    return False
        return True


def load_settings(config_file=None) -> Settings:
    """The settings of this installation, or of `config_file`."""
    return Settings(config_file or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config.yaml'))
