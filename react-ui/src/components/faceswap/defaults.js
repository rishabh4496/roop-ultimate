// Baked-in defaults for every setting editable inside the Face Swap tab.
// Snapshot of the user's preferred configuration (reconciled 2026-08-22 against
// app/config.yaml and app/settings.py). The "Reset defaults" button in
// FaceSwap.jsx merges this over the live settings and persists it to the
// backend CFG.
//
// This file is ONLY read by "Reset defaults" (useUserDefaults.js) and as a
// lower-priority base in BatchSwap.jsx — live settings win there. It is NOT
// what a render uses. Changing a value here alone changes nothing about what
// runs: app/config.yaml is the live state and app/settings.py is what a fresh
// install gets, so all three have to move together or the stack silently
// disagrees with itself (it did, on 34 keys, until 2026-08-22).
// Deliberately excludes global/Settings-tab keys (provider, threads, theme,
// output codec/quality, server options, perf knobs) so a reset never touches
// anything outside this tab.
export const FACESWAP_DEFAULTS = {
  // Swap settings
  swap_model: 'realswap',
  face_detection_mode: 'Selected face',
  detector_engine: 'retinaface_r50',
  face_detector_size: '640',
  default_det_size: true,
  face_detector_threshold: 0.5,
  face_detector_nms: 0.3,
  detector_scale_pyramid: 'auto',
  refine_landmarks: true,
  // Angled-face alignment sits in the same alignment group as the two settings
  // either side of it and was the last Face Swap control missing here, so
  // "Reset defaults" restored its neighbours and silently left this one at
  // whatever it was — the same gap expression_restore_strength had below.
  // 'off'. All three angle layers below key on a 5-point pose solve that fits ONE
  // reference head, and nose protrusion carries most of the yaw signal — so a
  // prominent-nosed person turning 30° is read as 45° and gets a crop, a trim and
  // a fade meant for a pose they are not in. Kept selectable; see
  // The other two layers of the same angle structure.
  // Only hififace / hyperswap emit a mask; ignored by every other swapper.
  swap_model_mask_strength: 0,
  rescue_small_faces: true,
  num_swap_steps: 1,
  selected_enhancer: 'UltraMax',
  auto_bypass_restorer_native_swap: false,
  adaptive_enhancer_profile: 'BALANCED',
  codeformer_fidelity: 0.55,
  restoration_mode: 'balanced',
  tile_diffusion_strength: 0.65,
  tile_diffusion_steps: 2,
  tile_diffusion_tile_size: 512,
  tile_diffusion_overlap: 64,
  max_face_distance: 0.75,
  identity_confidence_threshold: 0.0,
  swap_identity_strength: 1.0,
  dense_piecewise_warp: false,
  geometry_mode: '2d_classic',
  geometry_smoothing: 0.65,
  geometry_occlusion: 0.5,
  geometry_jaw_feather: 14,
  swap_contour_morph: 1.0,
  restore_eye_weight: 1.0,
  restore_mouth_weight: 1.0,
  restore_skin_weight: 1.0,
  subsample_upscale: '256px',
  upscale_after_swap: false,
  upscale_model_after: 'fsr_x2',
  interp_after_swap: 'off',
  color_transfer_mode: 'lct',
  compositing_mode: "multiband",
  stage4_color_mode: "DFL_MKL",
  multiband_laplacian_levels: 4,
  mask_erode_dilate: 0,
  mask_gaussian_blur: 2,
  occluder_size: 0,
  stage4_lighting_strength: 0.6,
  dynamic_detail_strength: 0.35,
  stage4_acuity_strength: 0.65,
  stage4_grain_strength: 1,
  preserve_skin: false,
  preserve_eyebrows: false,
  preserve_eyes: false,
  preserve_nose: false,
  preserve_upper_lip: false,
  preserve_inner_mouth: true,
  preserve_lower_lip: false,
  preserve_hair: true,
  preserve_glasses: true,
  preserve_neck: true,
  mask_fade_top: 0,
  mask_fade_bottom: 0,
  mask_fade_left: 0,
  mask_fade_right: 0,
  grade_skin_red: 0,
  grade_skin_green: 0,
  grade_skin_blue: 0,
  grade_skin_exposure: 0,
  grade_skin_saturation: 0,
  grade_eyebrows_red: 0,
  grade_eyebrows_green: 0,
  grade_eyebrows_blue: 0,
  grade_eyebrows_exposure: 0,
  grade_eyebrows_saturation: 0,
  grade_lips_red: 0,
  grade_lips_green: 0,
  grade_lips_blue: 0,
  grade_lips_exposure: 0,
  grade_lips_saturation: 0,
  grade_hair_red: 0,
  grade_hair_green: 0,
  grade_hair_blue: 0,
  grade_hair_exposure: 0,
  grade_hair_saturation: 0,
  skin_tone_warmth: 0,
  saturation_match: 0,
  specular_highlight_recovery: 0,
  ambient_shadow_match: 0,
  subdermal_warmth_match: 0,
  // Target-conditioned appearance is opt-in and preserves source identity.
  target_conditioned_appearance: false,
  target_conditioned_appearance_strength: 0.75,
  target_conditioned_appearance_temporal_alpha: 0.30,
  blend_ratio: 1,

  // Masking parameters
  mask_engine: 'RealityUX',
  // A second occlusion engine, composed as a union with the first. 'None' is
  // the previous behaviour; the pairing to reach for is XSeg + Face Occluder.
  mask_engine_2: 'None',
  mask_clip_text: 'cup,hands,hair,banana',
  sam2_model_size: 'tiny',
  show_mask_offsets: false,
  mask_top: 0,
  mask_bottom: 0,
  mask_left: 0,
  mask_right: 0,
  face_mask_blend: 12,
  // Paste-matte edge ramp shape. 'gaussian' is the shipped behaviour that
  // face_mask_blend was calibrated against; 'distance' gives a ramp of
  // constant width regardless of the matte's local curvature.
  mask_edge_mode: 'gaussian',
  mask_erode_dilate_radius: 0,
  boundary_illumination_strength: 0,
  light_harmonizer: false,
  light_harmonizer_key_intensity: 1,
  light_harmonizer_ambient_bias: 0,
  light_harmonizer_eye_specular: 0.8,
  light_harmonizer_shadow_occlusion: 0.6,

  // Mouth & Angle math
  mouth_top_scale: 1,
  mouth_bottom_scale: 1,
  mouth_left_scale: 1,
  mouth_right_scale: 1,
  mouth_mask_blend: 10,
  // Both measured OFF, twice, and kept off deliberately — a reset must not
  // switch them back on. use_source_bank costs 0.05-0.11 of identity at EVERY
  // yaw (re-verified 2026-08-15 under the production swapper), and handing the
  // swap a correctly pose-matched source plate by hand is still worse than the
  // averaged faceset embedding, so the loss is not its pose estimate. Its
  // partner use_3d_recon is a structural no-op for this swapper family anyway
  // (ProcessMgr gates the 3D pose-warp to image-source swappers).
  use_3d_recon: false,
  use_source_bank: false,
  use_frontalization: false,
  frontalization_threshold: 15,
  jaw_reshape: false,
  jaw_reshape_strength: 0.5,
  detail_transfer_strength: 0.4,
  // DeepFaceLab merger post-ops. NO LONGER neutral: hist/sharpen/grain carry
  // real values, so a reset changes the render. Order in procmgr_merger is
  // hist -> degrade -> sharpen -> motion -> grain, which is why degrade stays
  // at 0 — a degrade/sharpen round trip blurs and then re-sharpens the blur,
  // and apply_sharpen(1.0) is 2*image - 1*blur, twice a standard unsharp.
  merger_hist_match: 0.4,
  merger_sharpen: 0.35,
  merger_motion_blur: 0,
  merger_grain_match: 0.45,
  merger_degrade: 0,
  // LAB micro-clarity on L + a soft-knee bound on chrominance. Was baked into
  // Enhance_UltraMax; 1.0 is exactly what it applied. Works with ANY enhancer.
  merger_clarity: 1,
  merger_match_sharpness: true,
  merger_sharpness_headroom: 0.7,
  output_face_scale: 0,
  // Expression restore is an editable Face Swap control and a heavy GPU stage,
  // but was missing here — so "Reset defaults" left it at whatever it was.
  expression_restore_strength: 0,
  expression_restore_region: 'all',
  expression_gaze_follow: 0,
  expression_blink_sync: false,
  // Stage 5B region expression restorer and the second restorer slot (roop/expression_restorer.py).
  expression_restorer: false,
  expression_eyes_factor: 1.0,
  expression_brows_factor: 0.75,
  expression_lips_factor: 1.0,
  expression_neutral_factor: 1.1,
  expression_relative_eyes: false,
  expression_relative_brows: false,
  expression_relative_lips: false,
  expression_retarget_eyes: false,
  expression_normalize_eyes: false,
  expression_eyes_threshold: 0.4,
  expression_max_open_ratio: 0.45,
  expression_smooth_keypoints: true,
  expression_pipeline_position: 'beginning',
  restorer_2: 'None',
  // Stage 11: Expression & Gaze Fidelity and the identity lock. All bit-exact no-ops at these values.
  pupil_gaze_retention: 0,
  micro_expression_restore: 0,
  inner_mouth_preserve: false,
  identity_lock: false,
  identity_lock_margin: 0.08,
  identity_lock_hold: 3,

  // Video parameters
  no_face_action: 'Use untouched original frame',
  temporal_detection: true,
  vr_mode: false,
  stabilize_enhancer: true,
  stabilize_enhancer_strength: 0.25,
  stabilize_mask: true,
  stabilize_mask_strength: 0.5,
  mask_flow_warp: true,
  mask_guided_filter: false,
  restore_ultra_frequency_blend: true,
  restore_ultra_detail_weight: 0.75,
  ultramax_swap_lowband: true,
  ultramax_detail_weight: 0.75,
  restore_ultra_inner_only: false,
  // Dense-landmark smoothing rides on stabilize_face; it is what keeps the
  // paste matte's OUTLINE steady, which the 5-point kps filter never touched.
  stabilize_landmarks: true,
  stabilize_hf_texture: true,
  stabilize_hf_texture_weight: 0.15,

  // System options
  autorotate_faces: true,

  // Enhancements
  track_identities: true,
  stabilize_face: true,
  stabilize_method: 'one_euro',
  stabilize_min_cutoff: 0.1,
  stabilize_beta: 0.1,
  restore_original_mouth: false,
  mouth_open_threshold: 0.18,
  enable_xseg_occlusion: false,
  occlusion_erosion: 3,
  restore_original_eyes: false,
  eyes_blend_amount: 1,
  eyes_feather_blend: 25,
  eyes_size_factor: 1,
  eyes_radius_x: 1,
  eyes_radius_y: 1,
  parser_regions: ['skin', 'brows', 'eyes', 'nose', 'mouth'],
  glasses_frame_protect: true,
  parser_region_grow: {},
  enhancer_align: false,
  color_match_after_enhance: true,
  // Stage 17 (faceswap/mouthCustody.js): the bound external track and the audio slip in ms. `mouth_custody_mode` is
  // deliberately NOT defaulted: defaults are merged under every saved recipe, and an explicit 'off' here would override
  // an old recipe's lipsync_enabled / restore_original_mouth. Absent, `modeOf` derives the mode from those keys.
  override_audio_path: null,
  audio_offset_ms: 0,
  lipsync_enabled: false,
  lipsync_audio_source: 'original',
  lipsync_audio_path: null,
  lipsync_model: 'wav2lip',
  lipsync_coarticulation_mode: 'keep_target_lips',
  oral_cavity_restore: true,
  jaw_coarticulation_strength: 0.6,

  // Stage 18: WebGL2 3D .cube LUT Color Grading & Broadcast Scopes
  lut_path: '',
  lut_bake: false,
  lut_opacity: 1.0,
  color_temperature: 0.0,
  color_tint: 0.0,
  color_vibrance: 0.0,
  color_skin_protect: 1.0,
  lift_m: 0.0,
  gamma_m: 1.0,
  gain_m: 1.0,

  // Stage 22: VFX Multi-Pass & Matte Export
  vfx_multi_pass: false,
  vfx_export_matte: false,
  vfx_export_crops: false,

  // Output
  output_method: 'File',
};
