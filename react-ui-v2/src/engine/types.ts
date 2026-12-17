// The shapes the UI shares with the engine, under the names the A-tier spec uses
// (docs/A_TIER_ARCHITECTURE_SPEC.md §2). The engine has no classes by these names: each type below mirrors
// what actually crosses the API, and app/tests/test_ui2_types_sync.py fails when the two drift.
//
//   SwapPipelineConfig  GET / POST /api/settings          (generated from app/settings.schema.json)
//   KeyframeMarker      engine/markers.js scenesOf        (a scene start on the timeline)
//   SwapPair            faceMapping -> face_mapping       (person -> cast face)
//   DiagnosticFrameMeta /api/preview preview_diagnostics  (app/roop/preview_diagnostics.py collect)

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
  overlay_mode?: string;
  faces: DiagnosticFace[];
  thresholds: { acquire: number; hold: number };
  colors: { swap: string; xseg_carve: string; parser_preserve: string; brush: string };
  execution: ExecutionInfo;
  /** Set instead of everything else when the measurement failed. */
  error?: string;
}
