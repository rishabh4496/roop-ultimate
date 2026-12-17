// Three canonical top-level presets synced with app/roop/render_policy.py.
// Every key is a real setting in faceswap/defaults.js and every enum value is
// accepted by /api/meta (verified by app/tests/test_ui_preset_recipes.py).
const CORE_ON_MATRIX = {
  use_3dmm_geometry: true,
  auto_roll_recovery: 'auto',
  profile_silhouette_clamp: true,
  occlusion_weighted_alignment: true,
  pre_recognition_overlap_isolation: 'auto',
  pose_gated_far_eye_damping: true,
  pose_gated_anatomical_restores: true,
  temporal_trajectory_smooth: true,
  temporal_flow_mask_lock: true,
  temporal_hf_detail_carry: true,
  hdr_cast_shadow_transfer: true,
  skin_undertone_continuity: true,
  corneal_catchlight_transfer: true,
  inner_mouth_dental_preserve: true,
  expression_micro_wrinkles: true,
  camera_lens_grain_match: true,
  hair_strand_matting: 'auto',
  eyeglass_preservation: 'auto',
  multiview_identity_blending: 'auto',
};

export const QUICK_RECIPES = [
  {
    id: 'realtime_trt',
    label: 'Real-Time / High-FPS TRT',
    hint: '3DMM + Roll + Silhouette + Linear HDR + Zero-Phase/Causal + Guided Trimap for max throughput.',
    patch: {
      active_preset: 'realtime_trt',
      swap_model: 'hyperswap',
      default_det_size: false,
      face_detector_size: '512',
      face_detector_threshold: 0.5,
      subsample_upscale: '128px',
      selected_enhancer: 'None',
      mask_engine: 'DFL XSeg',
      num_swap_steps: 1,
      temporal_detection: true,
      use_3dmm_geometry: true,
      auto_roll_recovery: 'auto',
      profile_silhouette_clamp: true,
      occlusion_weighted_alignment: true,
      pre_recognition_overlap_isolation: 'auto',
      pose_gated_far_eye_damping: true,
      pose_gated_anatomical_restores: true,
      temporal_trajectory_smooth: true,
      temporal_flow_mask_lock: true,
      temporal_hf_detail_carry: false,
      hdr_cast_shadow_transfer: true,
      skin_undertone_continuity: false,
      corneal_catchlight_transfer: false,
      inner_mouth_dental_preserve: true,
      expression_micro_wrinkles: false,
      camera_lens_grain_match: false,
      hair_strand_matting: 'guided_trimap',
      eyeglass_preservation: 'auto',
      multiview_identity_blending: 'auto',
      ultra_diffusion_refiner: false,
    },
  },
  {
    id: 'cinematic_video',
    label: 'Cinematic Video (Recommended)',
    hint: 'Default preset: full Default-ON matrix including MatAnyone-E ROI + full HDR/Optical Realism + 3-Layer Temporal Lock.',
    patch: {
      active_preset: 'cinematic_video',
      swap_model: 'realswap',
      default_det_size: true,
      face_detector_size: '640',
      refine_landmarks: true,
      subsample_upscale: '256px',
      selected_enhancer: 'UltraMax',
      ultramax_swap_lowband: true,
      ultramax_detail_weight: 0.75,
      color_transfer_mode: 'lct',
      merger_grain_match: 0.45,
      merger_hist_match: 0.4,
      merger_sharpen: 0.35,
      detail_transfer_strength: 0.4,
      face_mask_blend: 12,
      mask_edge_mode: 'gaussian',
      mask_engine: 'RealityUX',
      temporal_detection: true,
      track_identities: true,
      ...CORE_ON_MATRIX,
      ultra_diffusion_refiner: false,
    },
  },
  {
    id: 'ultra_photoreal',
    label: 'Ultra Photoreal (Offline)',
    hint: 'Cinematic Video plus opt-in Diffusion / Flow-Matching detail refinement pass.',
    patch: {
      active_preset: 'ultra_photoreal',
      swap_model: 'realswap',
      default_det_size: true,
      face_detector_size: '640',
      refine_landmarks: true,
      subsample_upscale: '512px',
      selected_enhancer: 'UltraMax',
      restoration_mode: 'vfx',
      ultramax_swap_lowband: true,
      ultramax_detail_weight: 0.75,
      color_transfer_mode: 'lct',
      merger_grain_match: 0.45,
      merger_hist_match: 0.4,
      mask_engine: 'RealityUX',
      temporal_detection: true,
      track_identities: true,
      ...CORE_ON_MATRIX,
      ultra_diffusion_refiner: true,
    },
  },
];

const NEAR = 1e-6;

/** One key of a recipe against the live settings. `default_det_size` is true when absent, like everywhere else. */
function sameValue(key, want, have) {
  if (key === 'default_det_size') return (have !== false) === (want !== false);
  if (typeof want === 'boolean') return !!have === want;
  if (typeof want === 'number') return Math.abs(Number(have) - want) < NEAR;
  return have === want;
}

/** True when every key of `patch` already holds in `settings`. */
export const recipeMatches = (settings, patch) => {
  const s = settings || {};
  return Object.entries(patch).every(([k, v]) => sameValue(k, v, s[k]));
};

/** The id of the recipe the settings are currently exactly in, or null. */
export const activeRecipeId = (settings) => {
  const s = settings || {};
  const explicit = QUICK_RECIPES.find((r) => r.id === s.active_preset && recipeMatches(s, r.patch));
  if (explicit) return explicit.id;
  const hit = QUICK_RECIPES.find((r) => recipeMatches(s, r.patch));
  return hit ? hit.id : null;
};
