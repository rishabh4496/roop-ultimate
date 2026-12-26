// The shapes the UI shares with the engine, under the names the A-tier spec uses
// (docs/A_TIER_ARCHITECTURE_SPEC.md §2). The engine has no classes by these names: each type below mirrors
// what actually crosses the API, and app/tests/test_ui2_types_sync.py checks 2.0's copy.
//
//   SwapPipelineConfig  GET / POST /api/settings          (generated from app/settings.schema.json)
//   KeyframeMarker      engine/markers.js scenesOf        (a scene start on the timeline)
//   SwapPair            faceMapping -> face_mapping       (person -> cast face)
//   DiagnosticFrameMeta /api/preview preview_diagnostics  (app/roop/preview_diagnostics.py collect)

import type { RotoZone } from '@state/contracts';
import type { SwapPipelineConfig } from './types.generated';

export type { SwapPipelineConfig } from './types.generated';

export interface KeyframeMarker {
  index: number;
  start: number;
  end: number;
  /** Added by the user (a scene cut is not). */
  user: boolean;
}

export interface SwapPair {
  /** The target person's stable id (a rank in an older target context). */
  personId: string | number;
  /** A cast index, -1 to leave the person untouched, or undefined for automatic. */
  source?: number;
}

export type LockState = 'ACQUIRED' | 'HELD' | 'GRACE' | 'OUT' | 'UNGATED' | 'NOT_SWAPPED';

export interface DiagnosticFace {
  face: number;
  bbox: [number, number, number, number];
  person_id: number | string | null;
  track_id: number | null;
  source_index: number | null;
  distance: number | null;
  similarity: number | null;
  /** Absent for a face that was not swapped. */
  source_similarity?: number | null;
  gated?: boolean;
  lock: LockState;
  /** yaw, pitch, roll in degrees. */
  pose: [number, number, number] | null;
  kps_raw: Array<[number, number]> | null;
  kps_used: Array<[number, number]> | null;
  layers: boolean;
  rotated?: boolean;
}

export interface ExecutionInfo {
  provider: string;
  downgrades: number;
  last_downgrade: { model: string; requested: string; active: string; stage: string; reason: string } | null;
  fallbacks: number | null;
}

export interface DiagnosticFrameMeta {
  mask_overlay: string | null;
  faces: DiagnosticFace[];
  thresholds: { acquire: number; hold: number };
  colors: { swap: string; xseg_carve: string; parser_preserve: string; brush: string };
  execution: ExecutionInfo;
  /** Set instead of everything else when the measurement failed. */
  error?: string;
}

// ── What the studio store holds, as /api/state, /api/target/* and /api/preview send it ──────────────────────────

/** GET / POST /api/settings. A key the schema does not know is still carried, as unknown. */
export type Settings = Partial<SwapPipelineConfig> & Record<string, unknown>;
export type SettingsPatch = Record<string, unknown>;

/** GET /api/meta (app/api.py get_meta): the choice lists this engine offers. */
export interface EngineMeta {
  git_version?: string;
  installed_commit?: { sha: string | null; short: string | null; date: string | null };
  providers?: string[];
  available_providers?: string[];
  requested_provider?: string | null;
  active_provider?: string | null;
  admitted_provider?: string | null;
  degradation_reason?: string | null;
  degradation_stage?: string | null;
  tensorrt_available?: boolean;
  tensorrt_allowed?: boolean;
  tensorrt_active?: boolean;
  tensorrt_session_usable?: boolean;
  is_sub_7gb_gpu?: boolean;
  allow_small_gpu_trt?: boolean;
  provider_status?: { requested?: string | null; admitted?: string | null; active?: string | null; available?: string[]; degraded?: boolean; degradation_reason?: string | null; degradation_stage?: string | null; [key: string]: unknown };
  trt_precisions?: string[];
  enhancers?: string[];
  restoration_modes?: string[];
  swap_models?: string[];
  face_detection_modes?: string[];
  mask_engines?: string[];
  sam2_model_sizes?: string[];
  color_transfer_modes?: string[];
  detector_engines?: string[];
  encoder_presets?: string[];
  pool_sizes?: string[];
  tristate?: string[];
  recognizers?: string[];
  lipsync_models?: string[];
  priorities?: string[];
  no_face_actions?: string[];
  upscale?: string[];
  output_methods?: string[];
  image_formats?: string[];
  video_formats?: string[];
  video_codecs?: string[];
}

export interface SourceInfo { id: string; name: string; count?: number; poses?: string[] }

/** One clip or picture of the media bin (app/api.py _target_entry_dict). start_frame / end_frame are 1-based, inclusive. */
export interface TargetMedia {
  id?: string;
  media_id?: string;
  name: string;
  frames?: number;
  fps?: number;
  start_frame?: number;
  end_frame?: number;
  startframe?: number;
  endframe?: number;
  width?: number;
  height?: number;
  preview_available?: boolean;
  has_target_faces?: boolean;
  color_badge?: string;
  bit_depth?: number;
  pix_fmt?: string;
}

export interface TargetFaceInfo { pose?: string; bbox?: number[]; width?: number; height?: number; name?: string }

/** A person: a stable id, or a rank in an older target context. */
export type PersonId = string | number;
/** person id -> cast index (-1 = left untouched), or the source's stable id as the engine hands it back. */
export type FaceMapping = Record<string, number | string | null | Array<number | string>>;

export interface IdentityPin {
  id: string; frame: number; bbox: [number, number, number, number]; source_index: number;
  person_id: string | null; track_id: number | null; face_index?: number | null;
}
export interface SceneOverride { id: string; start: number; end: number; label: string; bypass: boolean; params: Record<string, number | string>; order: number }
export interface CurveKey { frame: number; value: number; interp?: string }
export type CurveTracks = Record<string, CurveKey[]>;

/** The tool state of one clip. */
export interface ClipFx {
  roto: RotoZone[];
  pins: IdentityPin[];
  overrides: SceneOverride[];
  curves: CurveTracks;
  /** Frames only; the values a marker opens live in overrides and curves. */
  markers: number[];
  /** Mouth and dub settings of this clip, over the global ones. */
  audio?: Record<string, unknown>;
}

export interface BrushMask { dataUrl: string | null; refKps: number[][] | null; version: number }

export interface IdentityKeyframe { frame_index: number; curve: string; bezier: number[]; weights: Record<string, number> }
export interface BlendComponent { source_id: string; weight: number; [key: string]: unknown }
/** GET / POST /api/identity/blend `recipe`. */
export interface IdentityBlend {
  enabled: boolean;
  components: BlendComponent[];
  dials: Record<string, number>;
  min_cosine: number;
  mode: string;
  keyframes: readonly IdentityKeyframe[];
  deidentify: { enabled: boolean; references: readonly string[]; max_cosine: number; min_primary_cosine: number };
}
/** The engine's answer to a blend: its measurements, or why it was refused. */
export type BlendDiagnostics = Record<string, unknown> & { error?: string };

/** The state every payload builder reads. All optional: a builder falls back exactly as 1.0's do. */
export interface StudioInput {
  settings?: Settings | null;
  sources?: string[];
  sourcesInfo?: SourceInfo[];
  selectedSource?: number;
  targets?: TargetMedia[];
  selectedTarget?: number;
  targetMediaId?: string | null;
  targetFaces?: string[];
  targetGroups?: number[];
  targetNames?: string[];
  targetFacesInfo?: TargetFaceInfo[];
  targetPersonIds?: Array<string | null>;
  faceMapping?: FaceMapping;
  selTargetFace?: number;
  selectedTargetPersonId?: string | null;
  selectedReferenceFaceId?: string | null;
  selectionVersion?: number | null;
  clipFx?: Record<string, Partial<ClipFx>>;
  masks?: Record<string, BrushMask>;
  identityBlend?: IdentityBlend;
}

/** What 1.0's buildProcessingSelection returns; app/roop/processing_selection.py reads it. */
export interface ProcessingSelection {
  request_id?: string;
  target_media_id?: string | null;
  target_person_ids?: Array<string | null>;
  target_person_id?: string | null;
  target_groups?: number[];
  target_reference_face_id?: string | null;
  target_person_source_mapping?: Record<string, string | number | null>;
  source_identity_id?: string | null;
  source_identity_ids?: string[];
  [key: string]: unknown;
}

/** The /api/swap body: the whole settings object plus the selection and the names the engine reads. */
export type SwapPayload = Record<string, unknown> & {
  target_media_id?: string | null;
  target_person_ids?: Array<string | null>;
  target_groups?: number[];
  target_person_source_mapping?: Record<string, string | number | null>;
  processing_selection?: ProcessingSelection;
  selected_target_person_id?: string | null;
  selected_reference_face_id?: string | null;
  selected_source_id?: string | null;
  selected_source_name?: string | null;
  source_mapping_ids?: Array<string | null>;
  source_mapping_names?: Array<string | null>;
  face_mapping?: number[];
  face_detection_mode?: string;
  selection_version?: number | null;
  swap_model?: string;
  enhancer?: string;
  mask_engine?: string;
};
/** The /api/preview body. */
export type PreviewPayload = SwapPayload & {
  index: number; target_index: number; frame: number; fake_preview: boolean;
  preview_consent_id?: string; diagnostics?: boolean;
};

export interface SegmentSpec { group: string; index: number; count: number }
/** A /api/queue/add body. */
export interface QueueJobDraft {
  label?: string;
  target_name?: string;
  target_media_id?: string | null;
  source_index?: number;
  source_name?: string;
  source_id?: string;
  payload: SwapPayload;
  processing_selection?: ProcessingSelection;
  selection_version?: number | null;
  request_id?: string;
  frame_start?: number;
  frame_end?: number;
  segment?: SegmentSpec;
}

/** /api/preview's answer as the studio keeps it. */
export interface PreviewState {
  image: string | null;
  /** Boxes in frame pixels, [x1, y1, x2, y2]. */
  faces: number[][];
  /** 0-based person ranks (see models/people personOfPreviewId). */
  personIds: Array<number | string | null>;
  kps?: number[][][];
  frame: number | null;
  loading: boolean;
  error: string | null;
  /** The engine's counters for this one swap; swapped faces are in it, a success alone is not proof. */
  audit: Record<string, number> | null;
  diagnostic: string | null;
  message: string | null;
  size?: { w: number; h: number } | null;
  swapped?: boolean;
  diagnostics?: DiagnosticFrameMeta | null;
  from?: { source: string | null; model: string | null; restorer: string | null; mask: string | null; setup: number };
}

/** The parts of /api/target/* and /api/state answers that carry the target context. */
export interface TargetContextResponse {
  target_media_id?: string | null;
  active_target_media_id?: string | null;
  target_faces?: string[] | null;
  target_groups?: Array<number | string | Array<number>> | null;
  target_names?: string[] | null;
  target_faces_info?: TargetFaceInfo[] | null;
  target_person_ids?: Array<string | null> | null;
  target_reference_face_ids?: Array<string | null> | null;
  target_person_source_mapping?: FaceMapping | null;
  face_mapping?: FaceMapping | number[] | null;
  selected_target_person_id?: string | null;
  selected_reference_face_id?: string | null;
  selected_target_face_index?: number;
  scene_cuts?: number[];
}

/** GET /api/state. */
export interface EngineStateResponse extends TargetContextResponse {
  source_faces?: string[];
  source_faces_info?: SourceInfo[];
  targets?: TargetMedia[];
  selected_target_index?: number;
  selected_source_index?: number;
  selected_source_id?: string | null;
  faceset_count?: number;
  desync?: { message?: string } | null;
}

/** The answer of the people routes (auto_capture, face_bank, auto_angles, ...). */
/** One person's sampled lane on the timeline (GET /api/target/timeline_tracks). */
export interface TimelineTracks {
  target_media_id: string | null;
  scene_cuts: number[];
  presence: Array<{ person_id: PersonId; name?: string; intervals: Array<[number, number]> }>;
  presence_source?: string;
  sample_stride?: number;
  render?: unknown;
  /** Points are [frame, confidence, amber]. */
  identity_confidence: Array<{ person_id: PersonId; name?: string; points: Array<[number, number, (boolean | number)?]>; amber?: number[] }>;
  identity_confidence_source?: string;
  identity_threshold?: number;
}
export interface PeopleResponse extends TargetContextResponse {
  count?: number;
  message?: string;
  separation?: number | null;
  angles_added?: number;
  scanned?: number;
  bins?: number;
  notes?: string[];
  characters?: unknown[];
  scene_cuts_count?: number;
  people?: number;
  review?: unknown[];
  rejected?: Record<string, number>;
}
