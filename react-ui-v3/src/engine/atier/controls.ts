// Stage 6: the A-tier engine controls, as typed data.
//
// The A-tier spec (docs/A_TIER_ARCHITECTURE_SPEC.md §2) names a `SwapPipelineConfig`. No such class exists in the
// engine: the live config is `app/settings.py` (`Settings`), served by GET/POST /api/settings and saved with
// /api/profiles. Every `key` below IS a `Settings` attribute, and every one has a reader in the engine (the reader is
// named in `reads`). `app/tests/test_stage6_atier_controls.py` round-trips each key through the real settings
// handlers and fails on a key `Settings` does not have, so a control here cannot be dead.
//
// `gate` says when a control is SHOWN: a control whose key the current pipeline does not read is hidden, not greyed
// (Stage 4: in the hybrid compositor `merger_grain_match` / `color_transfer_mode` are not read; outside it the
// `stage4_*` / `preserve_*` / `grade_*` keys are not).
//
// `controls.generated.json` is written from this file by `npm run atier:export` (the Python test reads it); its
// `--check` mode fails while it is stale.

export type Gate =
  | 'always'
  | 'hybrid'          // RealityUX with compositing_mode != legacy: the Stage 4 matte / colour / camera path
  | 'not_hybrid'      // the legacy mask path
  | 'reality_ux'      // RealityUX is one of the two mask engines
  | 'restorer'        // a restorer is selected
  | 'expression'      // the region expression restorer is on
  | 'hf_lock'         // the HF texture stabiliser is on
  | 'mask_stab';      // the mask stabiliser is on

export type SectionId = 'detection' | 'temporal' | 'geometry' | 'masking' | 'color' | 'expression';

interface FieldBase {
  readonly key: string;
  readonly label: string;
  readonly hint?: string;
  readonly section: SectionId;
  readonly gate: Gate;
  /** Where the engine reads it (file:symbol), so "wired" can be checked by eye as well as by the test. */
  readonly reads: string;
}

export interface SliderField extends FieldBase {
  readonly kind: 'slider';
  readonly min: number;
  readonly max: number;
  readonly step: number;
  readonly fallback: number;
  readonly integer?: boolean;
}

/** A switch over a setting. `on` / `off` are the values written; omitted, the setting is a boolean. */
export interface SwitchField extends FieldBase {
  readonly kind: 'switch';
  readonly fallback: string | number | boolean;
  readonly on?: string | number;
  readonly off?: string | number;
}

export interface SelectField extends FieldBase {
  readonly kind: 'select';
  readonly options: ReadonlyArray<{ readonly value: string; readonly label: string }>;
  readonly fallback: string;
  /** Options come from an /api/meta list at run time (the static list is a fallback). */
  readonly metaList?: 'enhancers';
}

export type Field = SliderField | SwitchField | SelectField;

export const SECTIONS: ReadonlyArray<{ readonly id: SectionId; readonly title: string; readonly hint: string }> = [
  { id: 'detection', title: 'Detection & tracking', hint: 'Who is found, and how long a person keeps their source.' },
  { id: 'temporal', title: 'Temporal stabilization', hint: 'Landmark, pre-pass and mask smoothing across frames.' },
  { id: 'geometry', title: 'Swapper, geometry & DFM', hint: 'Identity blend, profile safeguards and the model itself.' },
  { id: 'masking', title: 'Hybrid masking & per-region RGB', hint: 'XSeg / parser layers, matte edge and the Stage 4 region grades.' },
  { id: 'color', title: 'Colour, lighting, wrinkle & grain', hint: 'Colour transfer, light, expression detail and camera match.' },
  { id: 'expression', title: 'LivePortrait expression & dual restorer', hint: 'Restorer blend, texture lock, region priority and the restorer chain.' },
];

const restorerOptions = [{ value: 'None', label: 'None' }] as const;

export const FIELDS = [
  // ── Detection & tracking ──────────────────────────────────────────────────────────────────────
  { key: 'detector_scale_pyramid', kind: 'switch', on: 'auto', off: 'none', fallback: 'auto', section: 'detection', gate: 'always',
    label: 'Detector fallback (rescue pyramid)', reads: 'roop/face_detector.py:MultiScaleFaceDetector.detect',
    hint: 'On: when a frame finds no face or a close-up, the detector re-runs at other scales. Off: one pass per frame.' },
  { key: 'max_face_distance', kind: 'slider', min: 0.2, max: 1.5, step: 0.01, fallback: 0.75, section: 'detection', gate: 'always',
    label: 'Acquire distance', reads: 'api.py -> roop.globals.distance_threshold (ProcessMgr.swap_faces)',
    hint: 'Cosine distance a face must be within to TAKE a source. Similarity = 1 - distance.' },
  { key: 'track_hold_distance', kind: 'slider', min: 0, max: 1.5, step: 0.01, fallback: 0.95, section: 'detection', gate: 'always',
    label: 'Hold distance', reads: 'roop/procmgr_runtime.py:selected_hold_dist (ProcessMgr selected hold)',
    hint: 'A bound track KEEPS its source up to this distance. Must be at least the acquire distance; 0 turns the hold off.' },
  { key: 'occlusion_grace_frames', kind: 'slider', min: 0, max: 45, step: 1, integer: true, fallback: 15, section: 'detection', gate: 'always',
    label: 'Occlusion grace frames', reads: 'roop/procmgr_runtime.py:track_occ_absorb_max (procmgr_tracking._absorb_occlusion_fragments)',
    hint: 'Longest run of frames (hand over the face) carried inside the person\'s track instead of losing the swap. 0 = off.' },
  { key: 'use_source_bank', kind: 'switch', fallback: false, section: 'detection', gate: 'always',
    label: 'Pose-matched source angle', reads: 'ProcessMgr: FaceSet.select_pose_aware_reference',
    hint: 'With a multi-angle source, each frame uses the reference angle closest to the target pose.' },

  // ── Temporal stabilization ────────────────────────────────────────────────────────────────────
  { key: 'stabilize_min_cutoff', kind: 'slider', min: 0.01, max: 0.3, step: 0.01, fallback: 0.1, section: 'temporal', gate: 'always',
    label: 'One-Euro min cutoff', reads: 'ProcessMgr (ProcessOptions.stabilize_min_cutoff / stabilize_beta, One-Euro)',
    hint: 'Lower = steadier landmarks when the head is still.' },
  { key: 'stabilize_beta', kind: 'slider', min: 0, max: 0.2, step: 0.01, fallback: 0.1, section: 'temporal', gate: 'always',
    label: 'One-Euro beta', reads: 'ProcessMgr (ProcessOptions.stabilize_min_cutoff / stabilize_beta, One-Euro)',
    hint: 'Higher = less lag on fast head moves.' },
  { key: 'prepass_landmark_filter', kind: 'switch', on: 'zero_phase', off: 'adaptive', fallback: 'adaptive', section: 'temporal', gate: 'always',
    label: 'Bidirectional pre-pass smoothing', reads: 'roop/prepass_policy.py:filter_kind (ROOP_PREPASS_FILTER)',
    hint: 'Runs the pre-pass landmark smoother forward and backward (zero phase, no lag). Off = the causal adaptive filter.' },
  { key: 'stabilize_mask', kind: 'switch', fallback: true, section: 'temporal', gate: 'always',
    label: 'Mask stabilization', reads: 'ProcessMgr._cur_mask_stab',
    hint: 'Temporal filter on the matte layers.' },
  { key: 'stabilize_mask_strength', kind: 'slider', min: 0, max: 1, step: 0.05, fallback: 0.5, section: 'temporal', gate: 'mask_stab',
    label: 'Mask stabilization strength', reads: 'roop/one_euro.py:MaskStabilizer',
    hint: 'How much of the previous matte is carried.' },
  { key: 'mask_flow_warp', kind: 'switch', fallback: true, section: 'temporal', gate: 'mask_stab',
    label: 'Optical-flow mask warp', reads: 'roop/one_euro.py:MaskStabilizer (flow-warped history)',
    hint: 'Warps the carried matte with optical flow so it does not trail a moving face.' },

  // ── Geometry & swapper ────────────────────────────────────────────────────────────────────────
  { key: 'swap_identity_strength', kind: 'slider', min: 0, max: 1, step: 0.05, fallback: 1, section: 'geometry', gate: 'always',
    label: 'Identity / shape blend', reads: 'roop/identity_strength.py (ROOP_SWAP_IDENTITY_STRENGTH)',
    hint: '1 = source identity only. Lower keeps more of the target\'s face shape (0.85 kept ~96% likeness).' },
  { key: 'far_cheek_feather', kind: 'switch', on: 1, off: 0, fallback: 1, section: 'geometry', gate: 'always',
    label: 'Extreme-yaw safeguard', reads: 'roop/profile_feather.py:strength (legacy paste + mask_engine.anatomy)',
    hint: 'Past 55 deg of yaw, ramps the matte to 0 at the far-cheek silhouette so the swap does not tear against the background.' },

  // ── Masking & realism ─────────────────────────────────────────────────────────────────────────
  { key: 'compositing_mode', kind: 'switch', on: 'multiband', off: 'soft_alpha', fallback: 'multiband', section: 'masking', gate: 'reality_ux',
    label: 'Laplacian pyramid blend', reads: 'roop/compositor.py:laplacian_blend',
    hint: 'On: multi-band blend (low band adapts to the plate, high band keeps detail). Off: soft alpha.' },
  { key: 'occluder_size', kind: 'slider', min: -100, max: 100, step: 1, integer: true, fallback: 0, section: 'masking', gate: 'hybrid',
    label: 'XSeg occlusion carve', reads: 'roop/mask_engine.py:build_mask (occluder_size)',
    hint: 'Positive grows what XSeg protects (hands, mics); negative shrinks it.' },
  { key: 'enable_xseg_occlusion', kind: 'switch', fallback: false, section: 'masking', gate: 'not_hybrid',
    label: 'XSeg occlusion', reads: 'procmgr_masking (legacy RealityUX path)',
    hint: 'Legacy mask path only; the hybrid compositor always uses XSeg.' },
  { key: 'preserve_hair', kind: 'switch', fallback: true, section: 'masking', gate: 'hybrid',
    label: 'Preserve hair (BiSeNet)', reads: 'roop/mask_engine.py:build_mask (preserve)', hint: 'Keep the plate\'s hair over the swap.' },
  { key: 'preserve_glasses', kind: 'switch', fallback: true, section: 'masking', gate: 'hybrid',
    label: 'Preserve glasses (BiSeNet)', reads: 'roop/mask_engine.py:build_mask (preserve)', hint: 'Keep the plate\'s glasses.' },
  { key: 'preserve_inner_mouth', kind: 'switch', fallback: true, section: 'masking', gate: 'hybrid',
    label: 'Preserve mouth interior (BiSeNet)', reads: 'roop/mask_engine.py:build_mask (preserve)', hint: 'Keep the plate\'s teeth and tongue.' },
  { key: 'mask_erode_dilate', kind: 'slider', min: -24, max: 24, step: 1, integer: true, fallback: 0, section: 'masking', gate: 'hybrid',
    label: 'Erode / dilate', reads: 'roop/mask_engine.py:build_mask', hint: 'Aligned-crop pixels; positive grows the boundary.' },
  { key: 'mask_gaussian_blur', kind: 'slider', min: 0, max: 16, step: 0.5, fallback: 2, section: 'masking', gate: 'hybrid',
    label: 'Edge blur', reads: 'roop/mask_engine.py:build_mask', hint: 'Softens the boundary only.' },
  ...(['top', 'bottom', 'left', 'right'] as const).map((side) => ({
    key: `mask_fade_${side}`, kind: 'slider' as const, min: 0, max: 64, step: 1, integer: true, fallback: 0, section: 'masking' as const, gate: 'hybrid' as const,
    label: `Border fade ${side}`, reads: 'roop/mask_engine.py:build_mask (border_fade)',
  })),
  { key: 'stage4_color_mode', kind: 'select', fallback: 'DFL_MKL', section: 'color', gate: 'hybrid',
    options: [
      { value: 'DFL_MKL', label: 'DFL MKL (default)' }, { value: 'HM_MVGD_CFG', label: 'HM-MVGD CFG' },
      { value: 'RCT', label: 'RCT' }, { value: 'SOT', label: 'SOT' }, { value: 'LAB_Reinhard', label: 'LAB Reinhard' },
      { value: 'IDT', label: 'IDT' }, { value: 'none', label: 'None' },
    ],
    label: 'Colour transfer', reads: 'roop/color_engine.py (skin-masked)', hint: 'Computed over non-occluded skin only.' },
  { key: 'stage4_lighting_strength', kind: 'slider', min: 0, max: 1, step: 0.05, fallback: 0.6, section: 'color', gate: 'hybrid',
    label: 'Lighting transfer', reads: 'roop/compositor.py:crop_grade (shading)' },
  { key: 'dynamic_detail_strength', kind: 'slider', min: 0, max: 1, step: 0.05, fallback: 0.35, section: 'color', gate: 'hybrid',
    label: 'Dynamic wrinkle detail', reads: 'roop/color_engine.py:expression_detail (roop/compositor.py)',
    hint: 'Carries the plate\'s live wrinkle and smile-line shading onto the swap.' },
  { key: 'stage4_grain_strength', kind: 'slider', min: 0, max: 2, step: 0.05, fallback: 1, section: 'color', gate: 'hybrid',
    label: 'Film grain match', reads: 'roop/compositor.py:camera_match (deficit grain)' },
  { key: 'merger_grain_match', kind: 'slider', min: 0, max: 1, step: 0.05, fallback: 0.45, section: 'color', gate: 'not_hybrid',
    label: 'Film grain match', reads: 'roop/procmgr_merger.py:apply_merger_post (legacy path only)' },
  { key: 'stage4_acuity_strength', kind: 'slider', min: 0, max: 1, step: 0.05, fallback: 0.65, section: 'color', gate: 'hybrid',
    label: 'Camera acuity match', reads: 'roop/compositor.py:camera_match (acuity)' },
  { key: 'merger_motion_blur', kind: 'slider', min: 0, max: 1, step: 0.05, fallback: 0, section: 'color', gate: 'always',
    label: 'Motion-blur match', reads: 'roop/procmgr_merger.py:apply_merger_post (both paths)' },

  // ── Temporal restoration ──────────────────────────────────────────────────────────────────────
  { key: 'blend_ratio', kind: 'slider', min: 0, max: 1, step: 0.01, fallback: 1.0, section: 'expression', gate: 'restorer',
    label: 'Restorer blend', reads: 'ProcessMgr.paste_upscale (original / enhanced blend)' },
  { key: 'stabilize_hf_texture', kind: 'switch', fallback: true, section: 'expression', gate: 'restorer',
    label: 'Temporal residual lock', reads: 'roop/temporal_smoother.py:HighFrequencyFlowStabilizer',
    hint: 'Flow-warps the previous frames\' high band into this one so pores and lashes do not boil.' },
  { key: 'stabilize_hf_texture_weight', kind: 'slider', min: 0, max: 0.9, step: 0.05, fallback: 0.15, section: 'expression', gate: 'hf_lock',
    label: 'Residual lock strength', reads: 'roop/temporal_smoother.py:HighFrequencyFlowStabilizer' },
  { key: 'restore_eye_weight', kind: 'slider', min: 0, max: 1, step: 0.05, fallback: 1, section: 'expression', gate: 'restorer',
    label: 'Eye priority', reads: 'roop/restore_regions.py (ROOP_RESTORE_EYE_WEIGHT)' },
  { key: 'restore_mouth_weight', kind: 'slider', min: 0, max: 1, step: 0.05, fallback: 1, section: 'expression', gate: 'restorer',
    label: 'Mouth priority', reads: 'roop/restore_regions.py (ROOP_RESTORE_MOUTH_WEIGHT)' },
  { key: 'restore_skin_weight', kind: 'slider', min: 0, max: 1, step: 0.05, fallback: 1, section: 'expression', gate: 'restorer',
    label: 'Skin priority', reads: 'roop/restore_regions.py (ROOP_RESTORE_SKIN_WEIGHT)' },

  // ── Expression restorer & second restorer (Stage 5B) ──────────────────────────────────────────
  { key: 'expression_restorer', kind: 'switch', fallback: false, section: 'expression', gate: 'always',
    label: 'Region expression restorer', reads: 'ProcessMgr._restore_expression (roop/expression_restorer.py)',
    hint: 'LivePortrait, per region. Off by default: identity 0.670 -> 0.623 at the shipped factors (Stage 5B gate).' },
  { key: 'expression_eyes_factor', kind: 'slider', min: 0, max: 3, step: 0.05, fallback: 1, section: 'expression', gate: 'expression',
    label: 'Eyes', reads: 'roop/expression_restorer.py:ExpressionConfig' },
  { key: 'expression_brows_factor', kind: 'slider', min: 0, max: 3, step: 0.05, fallback: 0.75, section: 'expression', gate: 'expression',
    label: 'Brows', reads: 'roop/expression_restorer.py:ExpressionConfig' },
  { key: 'expression_lips_factor', kind: 'slider', min: 0, max: 3, step: 0.05, fallback: 1, section: 'expression', gate: 'expression',
    label: 'Lips', reads: 'roop/expression_restorer.py:ExpressionConfig' },
  { key: 'expression_pipeline_position', kind: 'select', fallback: 'beginning', section: 'expression', gate: 'expression',
    options: [
      { value: 'beginning', label: 'Before the restorers (default)' },
      { value: 'after_first_restorer', label: 'After restorer 1' },
      { value: 'after_second_restorer', label: 'After restorer 2' },
    ],
    label: 'Pipeline position', reads: 'roop/expression_restorer.py:chain_slot' },
  { key: 'restorer_2', kind: 'select', fallback: 'None', section: 'expression', gate: 'restorer', options: restorerOptions, metaList: 'enhancers',
    label: 'Second restorer', reads: 'roop/core.py:enhancer_plugin (restorer chain)',
    hint: 'Fed restorer 1\'s output. The same network twice is refused by the engine.' },

  // ── Per-region RGB (Stage 4 grades) ───────────────────────────────────────────────────────────
  ...(['skin', 'eyebrows', 'lips', 'hair'] as const).flatMap((region) => (['red', 'green', 'blue'] as const).map((channel) => ({
    key: `grade_${region}_${channel}`, kind: 'slider' as const, min: -20, max: 20, step: 1, integer: true, fallback: 0,
    section: 'masking' as const, gate: 'hybrid' as const,
    label: `${region[0].toUpperCase()}${region.slice(1)} ${channel}`, reads: 'roop/color_engine.py (region grades)',
  }))),
] as const satisfies ReadonlyArray<Field>;

export type ATierKey = (typeof FIELDS)[number]['key'];
export const FIELD_KEYS: ReadonlyArray<string> = FIELDS.map((f) => f.key);
const BY_KEY: ReadonlyMap<string, Field> = new Map(FIELDS.map((f) => [f.key, f as Field]));
export const fieldOf = (key: string): Field | undefined => BY_KEY.get(key);

export type Settings = Readonly<Record<string, unknown>>;
type Read = (key: string) => unknown;

const isOn = (x: unknown): boolean => x === true || x === 'true' || x === 1 || x === '1';
const hasRestorer = (e: unknown): boolean => typeof e === 'string' && e !== '' && e !== 'None';
const realityUx = (v: Read): boolean => v('mask_engine') === 'RealityUX' || v('mask_engine_2') === 'RealityUX';

/** Whether `gate` is open for the settings `v` reads (the same rules fineTuneSpec.js uses). */
export function gateOpen(gate: Gate, v: Read): boolean {
  switch (gate) {
    case 'always': return true;
    case 'reality_ux': return realityUx(v);
    case 'hybrid': return realityUx(v) && v('compositing_mode') !== 'legacy';
    case 'not_hybrid': return !(realityUx(v) && v('compositing_mode') !== 'legacy');
    case 'restorer': return hasRestorer(v('selected_enhancer'));
    case 'expression': return isOn(v('expression_restorer'));
    case 'hf_lock': return hasRestorer(v('selected_enhancer')) && isOn(v('stabilize_hf_texture'));
    case 'mask_stab': return isOn(v('stabilize_mask'));
  }
}

/** A switch's state from its stored value. */
export function switchState(field: SwitchField, value: unknown): boolean {
  if (field.on === undefined) return isOn(value);
  if (typeof field.on === 'number') return Number(value) > 0;
  return String(value) === String(field.on);
}

/** The value a switch writes. */
export const switchValue = (field: SwitchField, on: boolean): string | number | boolean =>
  field.on === undefined ? on : on ? field.on : (field.off as string | number);

/** Clamp / snap a slider value to what the engine accepts. */
export function sliderValue(field: SliderField, raw: unknown): number {
  const n = Number(raw);
  const x = Number.isFinite(n) ? Math.min(field.max, Math.max(field.min, n)) : field.fallback;
  return field.integer ? Math.round(x) : x;
}

/**
 * The patch writing `value` to `key`, with the hysteresis rule of the spec's SwapPipelineConfig: the hold distance
 * never sits below the acquire distance (raising acquire past the hold drags the hold with it; 0 keeps the hold off).
 */
export function patchFor(key: string, value: unknown, settings: Settings): Record<string, unknown> {
  const patch: Record<string, unknown> = { [key]: value };
  const hold = Number(key === 'track_hold_distance' ? value : settings.track_hold_distance ?? 0.95);
  const acquire = Number(key === 'max_face_distance' ? value : settings.max_face_distance ?? 0.75);
  // Either edit can break the order; both are repaired by moving the hold up to the acquire distance.
  if (hold > 0 && hold < acquire) patch.track_hold_distance = acquire;
  return patch;
}

/** Hysteresis violations in a settings object or patch (empty when valid). */
export function hysteresisErrors(s: Settings): string[] {
  const hold = Number(s.track_hold_distance ?? 0.95);
  const acquire = Number(s.max_face_distance ?? 0.75);
  return hold > 0 && hold < acquire ? [`hold distance ${hold} is tighter than acquire distance ${acquire}`] : [];
}

// ── Presets ───────────────────────────────────────────────────────────────────────────────────────
// Each preset writes only keys that exist in `Settings`. `selected_enhancer` / `restorer_2` values are checked
// against /api/meta before they are applied (engine/presets.js fitToMeta). Values are the measured defaults where
// one exists (Stage 1-5B records in docs/PIPELINE_STATE.md); the presets as SETS were not render-measured.

export interface ATierPreset {
  readonly id: 'realtime' | 'cinema' | 'extreme' | 'batch';
  readonly name: string;
  readonly hint: string;
  readonly recommended?: boolean;
  readonly patch: Readonly<Partial<Record<ATierKey | 'selected_enhancer' | 'mask_engine', string | number | boolean>>>;
}

export const ATIER_PRESETS: ReadonlyArray<ATierPreset> = [
  {
    id: 'realtime', name: 'Realtime Preview',
    hint: 'For scrubbing: no restorer, single detector pass, causal smoothing, soft-alpha composite, no grain or blur.',
    patch: {
      selected_enhancer: 'None', restorer_2: 'None', expression_restorer: false,
      detector_scale_pyramid: 'none', prepass_landmark_filter: 'adaptive',
      compositing_mode: 'soft_alpha', stage4_grain_strength: 0, merger_motion_blur: 0, stabilize_hf_texture: false,
    },
  },
  {
    id: 'cinema', name: 'A-Tier Cinema', recommended: true,
    hint: 'The shipped A-tier defaults: GPEN 256 (lowest restorer flicker with detail, Stage 5), hybrid matte, DFL MKL, Laplacian blend, camera match.',
    patch: {
      selected_enhancer: 'GPEN 256', restorer_2: 'None', mask_engine: 'RealityUX',
      detector_scale_pyramid: 'auto', max_face_distance: 0.75, track_hold_distance: 0.95, occlusion_grace_frames: 15,
      stabilize_min_cutoff: 0.1, stabilize_beta: 0.1, prepass_landmark_filter: 'adaptive',
      stabilize_mask: true, stabilize_mask_strength: 0.5, mask_flow_warp: true,
      swap_identity_strength: 1, far_cheek_feather: 1,
      compositing_mode: 'multiband', stage4_color_mode: 'DFL_MKL', stage4_lighting_strength: 0.6,
      stage4_grain_strength: 1, stage4_acuity_strength: 0.65,
      stabilize_hf_texture: true, stabilize_hf_texture_weight: 0.15,
      restore_eye_weight: 1, restore_mouth_weight: 1, restore_skin_weight: 1,
    },
  },
  {
    id: 'extreme', name: 'Extreme Angle / Heavy Occlusion',
    hint: 'Keeps the swap through profiles and hands: looser hold, 30 grace frames, pose-matched source angle, bidirectional pre-pass, grown XSeg carve.',
    patch: {
      mask_engine: 'RealityUX', detector_scale_pyramid: 'auto',
      max_face_distance: 0.8, track_hold_distance: 1.05, occlusion_grace_frames: 30, use_source_bank: true,
      prepass_landmark_filter: 'zero_phase', stabilize_mask: true, stabilize_mask_strength: 0.7, mask_flow_warp: true,
      far_cheek_feather: 1, swap_identity_strength: 0.9, compositing_mode: 'multiband', occluder_size: 20,
    },
  },
  {
    id: 'batch', name: 'Ultra Fast Batch',
    hint: 'Throughput first: no restorer or expression model, single detector pass, soft-alpha composite, no texture lock, grain or blur.',
    patch: {
      selected_enhancer: 'None', restorer_2: 'None', expression_restorer: false,
      detector_scale_pyramid: 'none', prepass_landmark_filter: 'adaptive', use_source_bank: false,
      compositing_mode: 'soft_alpha', stabilize_hf_texture: false, stage4_grain_strength: 0, merger_motion_blur: 0,
    },
  },
];

/** The keys of a preset's patch the settings no longer hold (`same` is the engine's per-key equality). */
export function driftOf(
  patch: Readonly<Record<string, unknown>>,
  read: (key: string) => unknown,
  same: (key: string, a: unknown, b: unknown) => boolean,
): string[] {
  return Object.keys(patch).filter((k) => !same(k, read(k), patch[k]));
}

/** Every key an A-tier preset may write (added to engine/presets.js PRESET_KEYS, so saved profiles carry them). */
export const ATIER_PRESET_KEYS: ReadonlyArray<string> = Array.from(new Set([
  ...FIELD_KEYS, ...ATIER_PRESETS.flatMap((p) => Object.keys(p.patch)),
]));

/** Float / int ranges for engine/presets.js fitToMeta (the slider ranges). */
export const ATIER_RANGES: Readonly<Record<string, readonly [number, number]>> = Object.fromEntries(
  FIELDS.filter((f): f is Extract<(typeof FIELDS)[number], { kind: 'slider' }> => f.kind === 'slider').map((f) => [f.key, [f.min, f.max] as const]),
);
