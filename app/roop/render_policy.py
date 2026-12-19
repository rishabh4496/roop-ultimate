"""The render pipeline's fixed choices (Phase 12).

These used to be user settings and are now decisions the pipeline makes for every video:

  * **In-memory streaming.** Frames are decoded, swapped and piped straight into the encoder
    (`ProcessMgr.run_batch_inmem`). The disk route (extract every frame to PNG/JPG, swap the files, re-encode:
    `core.batch_process`' `not use_new_method` branch) is no longer reachable from the React app or
    `POST /api/swap`; `Keep frames` and `Wait before creating video` only meant something on that route.
  * **The 3-stage pipeline.** Stage 1 (sparse pre-scan) runs for every video. A still image never reaches it
    (images go through `run_batch`, not `run_batch_inmem`) and an animated WebP is excluded in
    `procmgr_batch` itself. A scan that finds nothing passes the frames through untouched; one that cannot look
    fails safe to the full range (`sparse_range_scan`), so the automatic default cannot drop a swap.
  * **Audio is kept.** Stage 4 stream-copies the source audio onto the render (`util_ffmpeg.restore_audio`,
    `-c:a copy`) and verifies the result (`finalize_output`). There is no user switch for dropping it.

`skip_audio` and `sparse_auto_range` stay readable from the request PAYLOAD, and only there: they are the
internal channel `distributed_render` uses to render audio-less chunks, and the one the test harnesses use to
build the dense 1-stage baseline (`tests/verify_three_stage_pipeline.py`). Neither is in config.yaml, in
`settings.schema.json` or on screen.
"""
from typing import Any, Dict, Mapping, Optional


ULTRAMAX_REALISM_DEFAULTS: Dict[str, Any] = {
    'ultramax_texture_detail': 0.42,
    'ultramax_grain_match': 0.30,
    'ultramax_local_color': True,
    'ultramax_eye_protect': 0.65,
}


def _coerce_unit_float(value: Any, fallback: float) -> float:
    if value is None or isinstance(value, bool):
        return fallback
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return fallback
    if parsed != parsed or parsed in (float('inf'), float('-inf')):
        return fallback
    return max(0.0, min(1.0, parsed))


def _coerce_bool(value: Any, fallback: bool) -> bool:
    if value is None:
        return fallback
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in ('1', 'true', 'yes', 'on'):
            return True
        if norm in ('0', 'false', 'no', 'off'):
            return False
    return fallback


def ultramax_realism_settings(
    payload: Optional[Mapping[str, Any]] = None,
    cfg: Any = None,
) -> Dict[str, Any]:
    """Return normalized UltraMax realism settings with backward-compatible defaults."""
    payload = payload or {}
    out: Dict[str, Any] = {}
    for key, default in ULTRAMAX_REALISM_DEFAULTS.items():
        cfg_default = getattr(cfg, key, default) if cfg is not None else default
        if isinstance(default, bool):
            fb = _coerce_bool(cfg_default, default)
            raw = payload.get(key, fb)
            out[key] = _coerce_bool(raw, fb)
        else:
            fb = _coerce_unit_float(cfg_default, float(default))
            raw = payload.get(key, fb)
            out[key] = _coerce_unit_float(raw, fb)
    return out


def streaming_render_flags(payload: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    payload = payload or {}
    return {
        'use_new_method': True,
        'keep_frames': False,
        'wait_after_extraction': False,
        'skip_audio': bool(payload.get('skip_audio', False)),
        'sparse_auto_range': bool(payload.get('sparse_auto_range', True)),
    }


def flag_on(value: Any, default: bool = True) -> bool:
    """Interpret bool and tristate ('auto' | 'on' | 'off') flags consistently."""
    if value is None:
        return bool(default)
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    norm = str(value).strip().lower()
    if norm in ('0', 'false', 'off', 'no', 'none', ''):
        return False
    return True


# Canonical Stage 8A Default-ON matrix + opt-ins + default preset.
# Single source shared by default_config.yaml, settings.py, ProcessOptions, project_io and React UI.
DEFAULT_ACTIVE_PRESET = 'cinematic_video'

STAGE8A_DEFAULT_MATRIX: Dict[str, Any] = {
    'active_preset': DEFAULT_ACTIVE_PRESET,
    # Geometry & occlusion
    'use_3dmm_geometry': True,
    'auto_roll_recovery': 'auto',
    'profile_silhouette_clamp': True,
    'occlusion_weighted_alignment': True,
    'pre_recognition_overlap_isolation': 'auto',
    'pose_gated_far_eye_damping': True,
    'pose_gated_anatomical_restores': True,
    # 3-Layer Temporal Lock
    'temporal_trajectory_smooth': True,
    'temporal_flow_mask_lock': True,
    'temporal_hf_detail_carry': True,
    # Photometric & optical realism
    'hdr_cast_shadow_transfer': True,
    'skin_undertone_continuity': True,
    'corneal_catchlight_transfer': True,
    'inner_mouth_dental_preserve': True,
    'expression_micro_wrinkles': True,
    'camera_lens_grain_match': True,
    # Matting, occluders & multi-view
    'hair_strand_matting': 'auto',
    'eyeglass_preservation': 'auto',
    'multiview_identity_blending': 'auto',
    # Opt-in offline / debug switches (OFF by default)
    'ultra_diffusion_refiner': False,
    'debug_overlay_mode': 'off',
}

_CORE_ON_MATRIX = {
    k: v for k, v in STAGE8A_DEFAULT_MATRIX.items()
    if k not in ('active_preset', 'ultra_diffusion_refiner', 'debug_overlay_mode')
}

TOP_LEVEL_PRESETS: Dict[str, Dict[str, Any]] = {
    'realtime_trt': {
        'id': 'realtime_trt',
        'label': 'Real-Time / High-FPS TRT',
        'badge': 'MAX THROUGHPUT',
        'hint': '3DMM + Roll + Silhouette + Linear HDR + Zero-Phase/Causal + Guided Trimap for max throughput.',
        'patch': {
            **_CORE_ON_MATRIX,
            'active_preset': 'realtime_trt',
            'swap_model': 'hyperswap',
            'default_det_size': False,
            'face_detector_size': '512',
            'face_detector_threshold': 0.5,
            'subsample_upscale': '128px',
            'selected_enhancer': 'None',
            'mask_engine': 'DFL XSeg',
            'num_swap_steps': 1,
            'temporal_detection': True,
            'temporal_trajectory_smooth': True,
            'temporal_flow_mask_lock': True,
            'temporal_hf_detail_carry': False,
            'skin_undertone_continuity': False,
            'corneal_catchlight_transfer': False,
            'expression_micro_wrinkles': False,
            'camera_lens_grain_match': False,
            'hair_strand_matting': 'guided_trimap',
            'eyeglass_preservation': 'auto',
            'ultra_diffusion_refiner': False,
        },
    },
    'cinematic_video': {
        'id': 'cinematic_video',
        'label': 'Cinematic Video (Recommended)',
        'badge': 'DEFAULT',
        'hint': 'Full Default-ON matrix: MatAnyone-E ROI + full HDR/Optical Realism + 3-Layer Temporal Lock.',
        'patch': {
            **_CORE_ON_MATRIX,
            'active_preset': 'cinematic_video',
            'swap_model': 'realswap',
            'default_det_size': True,
            'face_detector_size': '640',
            'refine_landmarks': True,
            'subsample_upscale': '256px',
            'selected_enhancer': 'UltraMax',
            'ultramax_swap_lowband': True,
            'ultramax_detail_weight': 0.75,
            'color_transfer_mode': 'lct',
            'merger_grain_match': 0.45,
            'merger_hist_match': 0.4,
            'merger_sharpen': 0.35,
            'detail_transfer_strength': 0.4,
            'face_mask_blend': 12,
            'mask_edge_mode': 'gaussian',
            'mask_engine': 'RealityUX',
            'temporal_detection': True,
            'track_identities': True,
            'ultra_diffusion_refiner': False,
        },
    },
    'ultra_photoreal': {
        'id': 'ultra_photoreal',
        'label': 'Ultra Photoreal (Offline)',
        'badge': 'OFFLINE',
        'hint': 'Cinematic Video plus opt-in Diffusion / Flow-Matching detail refinement pass.',
        'patch': {
            **_CORE_ON_MATRIX,
            'active_preset': 'ultra_photoreal',
            'swap_model': 'realswap',
            'default_det_size': True,
            'face_detector_size': '640',
            'refine_landmarks': True,
            'subsample_upscale': '512px',
            'selected_enhancer': 'UltraMax',
            'restoration_mode': 'vfx',
            'ultramax_swap_lowband': True,
            'ultramax_detail_weight': 0.75,
            'color_transfer_mode': 'lct',
            'merger_grain_match': 0.45,
            'merger_hist_match': 0.4,
            'mask_engine': 'RealityUX',
            'temporal_detection': True,
            'track_identities': True,
            'ultra_diffusion_refiner': True,
        },
    },
}
