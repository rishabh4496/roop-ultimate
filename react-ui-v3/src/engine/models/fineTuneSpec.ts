// The Studio's Fine-tune sections: React UI 1.0's Inspector groups (FaceSwap.jsx, "Detection" to "Pose,
// angle & system"), as data. A client without them leaves about 90 settings at
// whatever value 1.0 or a preset last saved, unseen.
//
// What is here and what is not:
//   - Every key below is read by the engine (each was grepped to a reader under app/roop on 2026-12-11).
//     1.0's "VFX multi-pass" toggles (vfx_multi_pass, vfx_export_matte, vfx_export_crops) are NOT ported:
//     nothing in the engine reads them.
//   - Controls the Studio has elsewhere (the Pipeline selectors, the Look sliders, mouth mode / lip-sync model in
//     Audio & mouth, "who gets swapped" in People) are not repeated here.
//   - Labels, help text and ranges are 1.0's, word for word (inspectorHelp.js); the structure, the
//     conditions (a control shown only when its parent switch is on) and the option lists are 1.0's too.
//
// An item is one of:
//   { key }                          a control of the kind 1.0 used, from INSPECTOR_HELP
//   { key, when: (v) => bool }       shown only when `when(value)` is true; `v(key)` reads a setting
//   { key, options }                 a select; `options` is a list, or (meta, v) => list
//   { key, text: true }              a text field (committed on blur / Enter)
//   { group: 'Title', items }        a fold-out sub-group, closed until opened (1.0's Disclosure)
//   { custom: 'parser' | 'padding' | 'tiers' | 'temporal', ... }   a control with its own component
import { FACESWAP_DEFAULTS, TEMPORAL_MODES } from '../legacy';
import type { EngineMeta, SettingsPatch } from '../types';
import { INSPECTOR_HELP, type ControlHelp } from './inspectorHelp';
import { UPSCALERS } from './upscalers';

/** Reads a setting (or `__video`: the target is a video) while a control decides whether to show. */
export type ReadSetting = (key: string) => unknown;
export type SpecOption = string | { value: string; label: string };
export type SpecOptions = readonly SpecOption[] | ((meta: EngineMeta | null | undefined, v?: ReadSetting) => readonly SpecOption[]);
export type CustomControl = 'parser' | 'padding' | 'mouth' | 'temporal';
export interface FineTuneItem {
  key?: string; label?: string; when?: (v: ReadSetting) => boolean; options?: SpecOptions; text?: boolean; placeholder?: string;
  group?: string; items?: FineTuneItem[]; custom?: CustomControl; keys?: string[];
}
export interface FineTuneSection { id: string; title: string; items: FineTuneItem[] }
export interface ControlSpec extends Omit<Partial<ControlHelp>, 'kind'> { kind: 'slider' | 'switch' | 'select' | 'text'; label: string; fallback: unknown }

const isOn = (x: unknown) => x === true;
const startsWith = (prefix: string) => (x: unknown) => String(x || '').startsWith(prefix);

const TILE_DIFFUSION = (e: unknown) => e === 'Tile Diffusion Synthesizer' || e === 'Tile Diffusion';
const HAS_ENHANCER = (e: unknown) => !!e && e !== 'None';

const isRealityUX = (v: ReadSetting) => v('mask_engine') === 'RealityUX' || v('mask_engine_2') === 'RealityUX';
export const hybrid = (v: ReadSetting) => isRealityUX(v) && v('compositing_mode') !== 'legacy';
export const HYBRID_COLOR_MODES = ['DFL_MKL', 'HM_MVGD_CFG', 'RCT', 'LAB_Reinhard', 'SOT', 'IDT', 'none'];
const plateRegions = ["skin","eyebrows","eyes","nose","upper_lip","inner_mouth","lower_lip","hair","glasses","neck"];
const gradeChannels = ["red","green","blue","exposure","saturation"];

export const FINE_TUNE: readonly FineTuneSection[] = [
  {
    id: 'detection',
    title: 'Detection',
    items: [
      { group: 'Advanced detector tuning', items: [
        // 1.0 also sets default_det_size with it (FaceSwap.jsx): see patchFor below.
        { key: 'face_detector_size', options: ['320', '512', '640', '960', '1280'] },
        { key: 'face_detector_nms' },
        { key: 'refine_landmarks' },
        { key: 'rescue_small_faces' },
        { key: 'no_face_action', options: (meta) => meta?.no_face_actions || [] },
      ] },
      { group: 'Identity matching', items: [
        { key: 'track_identities' },
        { key: 'identity_confidence_threshold' },
      ] },
    ],
  },
  {
    id: 'masking',
    title: 'Masking',
    items: [
      { key: 'mask_engine_2', options: (meta) => meta?.mask_engines || [] },
      { key: 'compositing_mode', options: [
        { value: 'multiband', label: 'Laplacian pyramid' },
        { value: 'soft_alpha', label: 'Soft alpha' },
        { value: 'legacy', label: 'Legacy' },
      ], when: isRealityUX },
      { key: 'multiband_laplacian_levels', when: (v) => hybrid(v) && v('compositing_mode') === 'multiband' },
      { group: 'Hybrid matte', items: [
        ...['occluder_size', 'mask_erode_dilate', 'mask_gaussian_blur',
          'mask_fade_top', 'mask_fade_bottom', 'mask_fade_left', 'mask_fade_right']
          .map((key) => ({ key, when: hybrid, ...(key === 'mask_erode_dilate' ? { label: 'Hybrid matte contour adjustment' } : {}) })),
        ...plateRegions.map((region) => ({ key: `preserve_${region}`, when: hybrid, ...(region === 'inner_mouth' ? { label: 'Keep target inner-mouth pixels' } : {}) })),
      ] },
      { custom: 'parser', keys: ['parser_regions', 'parser_region_grow'], when: (v) => startsWith('Face Parser')(v('mask_engine')) },
      { key: 'mask_clip_text', text: true, label: 'Objects to mask & restore', placeholder: 'cup,hands,hair', when: (v) => v('mask_engine') === 'Clip2Seg' },
      { key: 'sam2_model_size', options: (meta) => meta?.sam2_model_sizes || ['tiny', 'small', 'base_plus', 'large'], when: (v) => v('mask_engine') === 'Segment Anything 2 (tracked)' },
      { custom: 'mouth', keys: ['restore_original_mouth'], when: (v) => v('mask_engine') === 'RealityUX' && !!v('__video') },
      { key: 'restore_original_mouth', label: 'Restore target mouth aperture', when: (v) => v('mask_engine') === 'RealityUX' && !v('__video') },
      { key: 'mouth_open_threshold', when: (v) => v('mask_engine') === 'RealityUX' && isOn(v('restore_original_mouth')) },
      { key: 'enable_xseg_occlusion', when: (v) => isRealityUX(v) && !hybrid(v) },
      { key: 'occlusion_erosion', label: 'XSeg occlusion carve radius', when: (v) => isRealityUX(v) && !hybrid(v) && isOn(v('enable_xseg_occlusion')) },
      { key: 'glasses_frame_protect' },
      { key: 'show_mask_offsets' },
      { custom: 'padding', keys: ['mask_top', 'mask_bottom', 'mask_left', 'mask_right'] },
      { key: 'mask_edge_mode', options: [{ value: 'gaussian', label: 'Gaussian (default)' }, { value: 'distance', label: 'Distance (soft, constant width)' }] },
      { key: 'boundary_illumination_strength' },
      { key: 'mask_erode_dilate_radius', label: 'Legacy face-mask contour adjustment', when: (v) => !hybrid(v) },
      { key: 'swap_model_mask_strength', label: "Swap model's own face mask" },
      { key: 'mask_guided_filter' },
      { group: 'Mouth mask', items: [
        { key: 'mouth_top_scale' },
        { key: 'mouth_bottom_scale' },
        { key: 'mouth_left_scale' },
        { key: 'mouth_right_scale' },
        { key: 'mouth_mask_blend' },
      ] },
    ],
  },
  {
    id: 'restoration',
    title: 'Restoration & colour',
    items: [
      { group: 'Color & camera match', items: ['stage4_lighting_strength', 'dynamic_detail_strength', 'stage4_acuity_strength', 'stage4_grain_strength']
        .map((key) => ({ key, when: hybrid, ...(key === 'stage4_grain_strength' ? { label: 'Hybrid camera grain match' } : {}) })) },
      ...Object.entries({ skin: 'Skin', eyebrows: 'Eyebrows', lips: 'Lips', hair: 'Hair' })
        .map(([region, group]) => ({
          group: `${group} grading`,
          items: gradeChannels.map((channel) => ({ key: `grade_${region}_${channel}`, when: hybrid })),
        })),
      { key: 'num_swap_steps' },
      { key: 'restore_ultra_frequency_blend', when: (v) => v('selected_enhancer') === 'Restore Ultra' },
      { key: 'restore_ultra_detail_weight', when: (v) => v('selected_enhancer') === 'Restore Ultra' && v('restore_ultra_frequency_blend') !== false },
      { key: 'restore_ultra_inner_only', when: (v) => v('selected_enhancer') === 'Restore Ultra' && v('restore_ultra_frequency_blend') !== false },
      { key: 'ultramax_swap_lowband', when: (v) => v('selected_enhancer') === 'UltraMax' },
      { key: 'ultramax_detail_weight', when: (v) => v('selected_enhancer') === 'UltraMax' && v('ultramax_swap_lowband') !== false },
      { key: 'adaptive_enhancer_profile', options: ['FAST', 'BALANCED', 'REALISTIC', 'MAX QUALITY'], when: (v) => v('selected_enhancer') === 'Adaptive' },
      { key: 'codeformer_fidelity', when: (v) => String(v('selected_enhancer') || '').toLowerCase().startsWith('codeformer') },
      { key: 'tile_diffusion_strength', when: (v) => TILE_DIFFUSION(v('selected_enhancer')) },
      { key: 'tile_diffusion_steps', when: (v) => TILE_DIFFUSION(v('selected_enhancer')) },
      { key: 'tile_diffusion_tile_size', when: (v) => TILE_DIFFUSION(v('selected_enhancer')) },
      { key: 'tile_diffusion_overlap', when: (v) => TILE_DIFFUSION(v('selected_enhancer')) },
      { key: 'enhancer_align', when: (v) => HAS_ENHANCER(v('selected_enhancer')) },
      { key: 'restore_eye_weight', when: (v) => HAS_ENHANCER(v('selected_enhancer')) },
      { key: 'restore_mouth_weight', when: (v) => HAS_ENHANCER(v('selected_enhancer')) },
      { key: 'restore_skin_weight', when: (v) => HAS_ENHANCER(v('selected_enhancer')) },
      { key: 'restorer_2', options: (meta) => (Array.isArray(meta?.enhancers) ? meta.enhancers : ['None']).filter((e) => e !== 'Adaptive'), when: (v) => HAS_ENHANCER(v('selected_enhancer')) && v('selected_enhancer') !== 'Adaptive' },
      // Stage 6 dead-control audit: ProcessMgr reads it only when `stage4 is None` (the legacy path).
      { key: 'color_match_after_enhance', when: (v) => HAS_ENHANCER(v('selected_enhancer')) && !hybrid(v) },
      { group: 'Texture & grain', items: [
        // The hybrid compositor zeroes it (procmgr_merger.apply_merger_post: grain = 0 if stage4) and uses
        // stage4_grain_strength instead, so it is shown on the legacy path only (Stage 6 audit).
        { key: 'merger_grain_match', label: 'Legacy footage grain match', when: (v) => !hybrid(v) },
        { key: 'detail_transfer_strength' },
        { key: 'merger_match_sharpness' },
        { key: 'merger_sharpness_headroom', when: (v) => v('merger_match_sharpness') !== false },
        { key: 'merger_clarity' },
        { key: 'merger_degrade' },
      ] },
      { group: 'Colour & skin tone', items: [
        { key: 'merger_hist_match', when: (v) => !hybrid(v) && (v('color_transfer_mode') || 'none') !== 'none' },
        { key: 'skin_tone_warmth' },
        { key: 'saturation_match' },
        { key: 'specular_highlight_recovery' },
        { key: 'ambient_shadow_match' },
        { key: 'subdermal_warmth_match' },
      ] },
      { group: 'Target lighting', items: [
        { key: 'target_conditioned_appearance' },
        { key: 'target_conditioned_appearance_strength', label: 'Appearance conditioning strength', when: (v) => isOn(v('target_conditioned_appearance')) },
        { key: 'target_conditioned_appearance_temporal_alpha', label: 'Appearance temporal stability', when: (v) => isOn(v('target_conditioned_appearance')) },
        { key: 'light_harmonizer' },
        { key: 'light_harmonizer_key_intensity', when: (v) => isOn(v('light_harmonizer')) },
        { key: 'light_harmonizer_ambient_bias', when: (v) => isOn(v('light_harmonizer')) },
        { key: 'light_harmonizer_eye_specular', when: (v) => isOn(v('light_harmonizer')) },
        { key: 'light_harmonizer_shadow_occlusion', when: (v) => isOn(v('light_harmonizer')) },
      ] },
      { group: 'Upscale & frame rate (after swap)', items: [
        { key: 'upscale_after_swap' },
        { key: 'upscale_model_after', options: UPSCALERS, when: (v) => isOn(v('upscale_after_swap')) },
        { key: 'interp_after_swap', options: [{ value: 'off', label: 'Off' }, { value: 'rife_2x', label: 'RIFE ×2 fps' }, { value: 'rife_4x', label: 'RIFE ×4 fps' }, { value: 'minterpolate_2x', label: 'ffmpeg minterpolate ×2' }] },
      ] },
      { group: 'Face size & motion blur', items: [
        { key: 'output_face_scale' },
        { key: 'merger_motion_blur' },
      ] },
    ],
  },
  {
    id: 'temporal',
    title: 'Temporal',
    items: [
      // A mode writes these (1.0's faceswap/temporalModes.js).
      { custom: 'temporal', keys: Array.from(new Set(TEMPORAL_MODES.flatMap((m) => Object.keys(m.patch)))) },
      { key: 'temporal_detection' },
      { key: 'temporal_smart_skip' },
      { key: 'stabilize_face' },
      { key: 'stabilize_method', options: [{ value: 'one_euro', label: 'One Euro' }, { value: 'kalman', label: 'Kalman' }, { value: 'ema', label: 'EMA' }], when: (v) => isOn(v('stabilize_face')) },
      { key: 'stabilize_min_cutoff', when: (v) => isOn(v('stabilize_face')) && (v('stabilize_method') || 'one_euro') === 'one_euro' },
      { key: 'stabilize_beta', when: (v) => isOn(v('stabilize_face')) && (v('stabilize_method') || 'one_euro') === 'one_euro' },
      { key: 'stabilize_landmarks' },
      { key: 'stabilize_enhancer' },
      { key: 'stabilize_enhancer_strength', when: (v) => isOn(v('stabilize_enhancer')) },
      { key: 'stabilize_mask' },
      { key: 'stabilize_mask_strength', when: (v) => isOn(v('stabilize_mask')) },
      { key: 'mask_flow_warp', when: (v) => isOn(v('stabilize_mask')) },
      { key: 'stabilize_hf_texture' },
      { key: 'stabilize_hf_texture_weight', when: (v) => isOn(v('stabilize_hf_texture')) },
    ],
  },
  {
    id: 'face',
    title: 'Eyes, mouth & expression',
    items: [
      { key: 'restore_original_eyes' },
      { key: 'eyes_blend_amount', when: (v) => isOn(v('restore_original_eyes')) },
      { key: 'eyes_feather_blend', when: (v) => isOn(v('restore_original_eyes')) },
      { key: 'eyes_size_factor', when: (v) => isOn(v('restore_original_eyes')) },
      { key: 'eyes_radius_x', when: (v) => isOn(v('restore_original_eyes')) },
      { key: 'eyes_radius_y', when: (v) => isOn(v('restore_original_eyes')) },
      { key: 'expression_restore_strength' },
      { key: 'expression_restore_region', options: ['all', 'lips', 'eyes'], when: (v) => Number(v('expression_restore_strength')) > 0 },
      { key: 'expression_blink_sync' },
      { key: 'expression_gaze_follow' },
      { group: 'Expression restorer (regions)', items: [
        { key: 'expression_restorer' },
        { key: 'expression_eyes_factor', when: (v) => isOn(v('expression_restorer')) },
        { key: 'expression_brows_factor', when: (v) => isOn(v('expression_restorer')) },
        { key: 'expression_lips_factor', when: (v) => isOn(v('expression_restorer')) },
        { key: 'expression_neutral_factor', when: (v) => isOn(v('expression_restorer')) },
        { key: 'expression_relative_eyes', when: (v) => isOn(v('expression_restorer')) },
        { key: 'expression_relative_brows', when: (v) => isOn(v('expression_restorer')) },
        { key: 'expression_relative_lips', when: (v) => isOn(v('expression_restorer')) },
        { key: 'expression_retarget_eyes', when: (v) => isOn(v('expression_restorer')) },
        { key: 'expression_normalize_eyes', when: (v) => isOn(v('expression_restorer')) },
        { key: 'expression_eyes_threshold', when: (v) => isOn(v('expression_restorer')) && isOn(v('expression_normalize_eyes')) },
        { key: 'expression_max_open_ratio', when: (v) => isOn(v('expression_restorer')) && isOn(v('expression_normalize_eyes')) },
        { key: 'expression_smooth_keypoints', when: (v) => isOn(v('expression_restorer')) },
        { key: 'expression_pipeline_position', options: [
          { value: 'beginning', label: 'Before the restorers (default)' },
          { value: 'after_first_restorer', label: 'After restorer 1' },
          { value: 'after_second_restorer', label: 'After restorer 2' },
        ], when: (v) => isOn(v('expression_restorer')) },
      ] },
    ],
  },
  {
    id: 'fidelity',
    title: 'Expression & gaze fidelity',
    items: [
      { key: 'pupil_gaze_retention' },
      { key: 'micro_expression_restore' },
      { key: 'inner_mouth_preserve', label: 'Protect target teeth on wide-open mouths' },
      { key: 'identity_lock' },
      { key: 'identity_lock_margin', when: (v) => isOn(v('identity_lock')) },
      { key: 'identity_lock_hold', when: (v) => isOn(v('identity_lock')) },
    ],
  },
  {
    id: 'pose',
    title: 'Pose, angle & system',
    items: [
      { key: 'use_3d_recon' },
      { key: 'use_source_bank' },
      { key: 'use_frontalization', label: 'Frontalize angled faces' },
      { key: 'frontalization_threshold', when: (v) => isOn(v('use_frontalization')) },
      { key: 'jaw_reshape' },
      { key: 'jaw_reshape_strength', when: (v) => isOn(v('jaw_reshape')) },
      { key: 'swap_identity_strength' },
      { key: 'dense_piecewise_warp' },
      { key: 'swap_contour_morph', when: (v) => isOn(v('dense_piecewise_warp')) },
      { key: 'vr_mode' },
      { key: 'autorotate_faces' },
    ],
  },
];

/**
 * 1.0's audio-driven lip-sync options (faceswap/MouthCustodyPanel.jsx), shown in the Audio &
 * mouth section under the lip-sync model when the mouth mode is audio-driven.
 */
export const LIPSYNC_ITEMS: readonly FineTuneItem[] = [
  { key: 'lipsync_coarticulation_mode', options: [
    { value: 'keep_target_lips', label: 'Keep target lips (matches the original mouth motion)' },
    { value: 'redub_sync', label: 'Re-dub sync (moves mouth and jaw to the new audio)' },
  ] },
  { key: 'oral_cavity_restore', label: 'BiSeNet teeth and tongue repair' },
  { key: 'jaw_coarticulation_strength', when: (v) => v('lipsync_coarticulation_mode') === 'redub_sync' },
];

/** 1.0's emoji prefixes (🧩, ↔️) are dropped: labels are plain text. */
const plain = (s: unknown) => String(s || '').replace(/^[^\p{L}\p{N}]+/u, '').trim();

/** Everything a control needs: 1.0's help for `item.key`, with the item's own overrides on top. */
export function describe(item: FineTuneItem): ControlSpec {
  const h: Partial<ControlHelp> = INSPECTOR_HELP[item.key ?? ''] || {};
  const kind = item.text ? 'text' : item.options ? 'select' : h.kind || 'switch';
  return { ...h, kind, label: plain(item.label || h.label || item.key), info: h.info, fallback: FACESWAP_DEFAULTS[item.key ?? ''] };
}

/** The settings each item writes (a custom control lists its own). */
const keysOf = (item: FineTuneItem): string[] => (item.items ? item.items.flatMap(keysOf) : item.keys || (item.key ? [item.key] : []));
export const sectionKeys = (section: FineTuneSection): string[] => section.items.flatMap(keysOf);
export const FINE_TUNE_KEYS = Array.from(new Set([...FINE_TUNE.flatMap(sectionKeys), ...LIPSYNC_ITEMS.map((i) => i.key!)]));

/** Every label of a section (the Studio's control filter searches these). */
const CUSTOM_LABELS: Record<CustomControl, string[]> = { parser: ['Parsed regions to swap', 'Edge growth'], padding: ['Mask padding'], mouth: ['Mouth mode'], temporal: ['Temporal mode'] };
const labelsOf = (item: FineTuneItem): string[] => (item.items ? [item.group ?? '', ...item.items.flatMap(labelsOf)] : item.custom ? CUSTOM_LABELS[item.custom] || [] : [describe(item).label]);
export const sectionLabels = (section: FineTuneSection): string[] => section.items.flatMap(labelsOf);

/**
 * The patch writing `value` to `key`. Choosing a detection resolution also sets default_det_size, as 1.0
 * did, so the engine's own "is this a standard size" flag never disagrees with the size.
 */
export function patchFor(key: string, value: unknown): SettingsPatch {
  if (key === 'face_detector_size') return { face_detector_size: value, default_det_size: ['512', '640', '960', '1280'].includes(String(value)) };
  return { [key]: value };
}
