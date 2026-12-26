// 1.0's pure logic with types: selections, mappings, scene overrides, curves, zones, pins, blends, queue states.
// The logic is imported, never restated, so a contract change in the engine is still one edit (in react-ui/src).
import * as faceMapping from '@engine/components/faceswap/faceMapping.js';
import * as selection from '@engine/components/faceswap/processingSelection.js';
import * as mouth from '@engine/components/faceswap/mouthCustody.js';
import * as roto from '@engine/components/faceswap/rotoModel.js';
import * as lock from '@engine/components/faceswap/identityLock.js';
import * as blend from '@engine/components/faceswap/identityBlend.js';
import * as pose from '@engine/components/faceswap/headPoseModel.js';
import * as overrides from '@engine/components/faceswap/timeline/overrides.js';
import * as curves from '@engine/components/faceswap/curves/curveModel.js';
import * as pieces from '@engine/components/faceswap/curves/curvePieces.js';
import * as recipes from '@engine/components/faceswap/recipes.js';
import * as diff from '@engine/components/settingsDiff.js';
import * as queue from '@engine/components/faceswap/useQueue.js';
import * as segments from '@engine/components/segments/segmentModel.js';
import * as logRing from '@engine/components/faceswap/logRing.js';
import * as pipeline from '@engine/components/faceswap/pipelineRules.js';
import * as temporal from '@engine/components/faceswap/temporalModes.js';
import * as output from '@engine/components/outputUrl.js';
import { FACESWAP_DEFAULTS as DEFAULTS } from '@engine/components/faceswap/defaults.js';
import type { RotoPoint, RotoZone } from '@state/contracts';
import type {
  CurveKey, CurveTracks, FaceMapping, IdentityBlend, IdentityPin, PersonId, ProcessingSelection, SceneOverride, Settings, SettingsPatch, SwapPayload,
} from './types';
import type { Segment, SegmentGroup, TrajectoryPose } from './server';

// ── selections and mappings ──
/** What every selection builder takes (payload.ts selectionInputs). */
export interface SelectionInputs {
  targetGroups: number[];
  faceMapping: FaceMapping;
  sourceCount: number;
  faceSelection: string | undefined;
  selTargetFace: number;
  selectedSource: number;
  targetPersonIds: Array<string | null>;
  selectedTargetPersonId: string | null;
  sourceIdentityIds: string[];
}
export type SelectionState = Record<string, unknown>;

export const SKIP: number = faceMapping.SKIP;
export const buildFaceMappingArray = faceMapping.buildFaceMappingArray as unknown as (inputs: SelectionInputs) => number[];
export const buildTargetSelectionState = faceMapping.buildTargetSelectionState as unknown as (inputs: SelectionInputs & {
  targetReferenceIndex: number; targetMediaIndex: number; selectedReferenceFaceId: string | null;
}) => SelectionState;
export const stableTargetSourceMapping = faceMapping.stableTargetSourceMapping as unknown as (inputs: SelectionInputs) => Record<string, string | number | null>;
export const remapSourceMappingAfterRemoval = faceMapping.remapSourceMappingAfterRemoval as unknown as (mapping: number[], removed: number) => number[];
export const remapSourceMappingAfterMove = faceMapping.remapSourceMappingAfterMove as unknown as (mapping: number[], from: number, to: number) => number[];
export const buildProcessingSelection = selection.buildProcessingSelection as unknown as (inputs: {
  targetMediaId: string | null; targetGroups: number[]; targetPersonIds: Array<string | null>; faceMapping: FaceMapping; sourceCount: number;
  sourceIdentityIds: string[]; faceSelection: string | undefined; selectedTargetPersonId: string | null; selectedReferenceFaceId: string | null;
  selectedSource: number; selectionState: SelectionState; selectionVersion: number | null; requestId: string | null;
}) => ProcessingSelection;
export const nextSelectionVersion = selection.nextSelectionVersion as (previous: number | null | undefined) => number;
export const newRequestId = selection.newRequestId as () => string;

// ── head angles of the running render ──
export interface HeadPoseView {
  caption: string;
  faces: Array<{ track: number; label: string; note: string; dials: Array<{ name: 'yaw' | 'pitch' | 'roll'; text: string }> }>;
}
export const headPoseModel = pose.hudModel as unknown as (payload: TrajectoryPose | undefined) => HeadPoseView;

// ── mouth and dub ──
export type MouthMode = 'off' | 'source_mouth_restore' | 'audio_driven_sync';
export const MOUTH_MODES = mouth.MODES as readonly MouthMode[];
export const MOUTH_MODE_LABELS = mouth.MODE_LABELS as Readonly<Record<MouthMode, string>>;
export const MOUTH_MODE_HINTS = mouth.MODE_HINTS as Readonly<Record<MouthMode, string>>;
export const MOUTH_OFFSET_LIMIT_MS: number = mouth.OFFSET_LIMIT_MS;
export const MOUTH_SLIP_NUDGES = mouth.SLIP_NUDGES as readonly number[];
export const MOUTH_AUDIO_ACCEPT: string = mouth.AUDIO_ACCEPT;
export const mouthRequestFields = mouth.requestFields as (params: SettingsPatch) => SettingsPatch;
export const mouthModeOf = mouth.modeOf as (params: SettingsPatch | null | undefined) => MouthMode;
export const mouthModePatch = mouth.modePatch as (mode: MouthMode) => SettingsPatch;
export const mouthOverridePatch = mouth.overridePatch as (path: string | null, opts?: { legacy?: boolean; empty?: string | null }) => SettingsPatch;
export const mouthAdvisory = mouth.advisory as (params: SettingsPatch, context?: { hasTargetAudio?: boolean | null; isImage?: boolean }) => { tone: 'warn'; text: string } | null;
export const mouthClampOffset = mouth.clampOffset as (value: unknown) => number;
export const mouthOffsetText = mouth.offsetText as (value: unknown) => string;
export const mouthOffsetMeaning = mouth.offsetMeaning as (value: unknown) => string;
export const mouthTrackShiftSeconds = mouth.trackShiftSeconds as (params: SettingsPatch) => number;

// ── roto zones (RotoCanvas edits them; the render reads what serializeRoto returns) ──
type ZoneMode = RotoZone['mode'];
export const ROTO_LIMITS = { zones: roto.MAX_ZONES as number, points: roto.MAX_POINTS as number, feather: roto.MAX_FEATHER as number };
export const rotoPoint = roto.point as (x: number, y: number) => RotoPoint;
export const newZone = roto.newZone as unknown as (init?: { id?: string; mode?: ZoneMode; feather?: number; frames?: [number, number] | null }) => RotoZone;
export const addPoint = roto.addPoint as (zone: RotoZone, x: number, y: number) => RotoZone;
export const movePoint = roto.movePoint as (zone: RotoZone, index: number, x: number, y: number) => RotoZone;
export const removePoint = roto.removePoint as (zone: RotoZone, index: number) => RotoZone;
export const setHandle = roto.setHandle as (zone: RotoZone, index: number, which: 'hin' | 'hout', dx: number, dy: number, mirror?: boolean) => RotoZone;
export const clearHandles = roto.clearHandles as (zone: RotoZone, index: number) => RotoZone;
export const closeZone = roto.closeZone as (zone: RotoZone) => RotoZone;
export const setZoneMode = roto.setMode as (zone: RotoZone, mode: ZoneMode) => RotoZone;
export const setZoneFeather = roto.setFeather as (zone: RotoZone, px: number) => RotoZone;
export const setZoneRange = roto.setRange as (zone: RotoZone, range: [number, number] | null) => RotoZone;
export const flattenZone = roto.flatten as (points: RotoPoint[], steps?: number, closed?: boolean) => Array<[number, number]>;
export const hitPoint = roto.hitPoint as (zone: RotoZone, x: number, y: number, tolerance: number) => number;
export const serializeRoto = roto.serialize as unknown as (zones: RotoZone[]) => unknown;

// ── identity pins ──
export const makePin = lock.makePin as (pin: {
  frame: number; bbox: number[]; personId?: PersonId | null; sourceIndex?: number | null; faceIndex?: number | null; id?: string | null;
}) => IdentityPin | null;
export const addPin = lock.addPin as (pins: IdentityPin[], pin: IdentityPin | null) => IdentityPin[];
export const removePin = lock.removePin as (pins: IdentityPin[], id: string) => IdentityPin[];
export const pinFor = lock.pinFor as (pins: IdentityPin[], frame: number, source: number, tolerance?: number) => IdentityPin | null;
export const serializePins = lock.serializePins as (pins: IdentityPin[]) => unknown[];
export interface ConfidenceCell { start: number; end: number; frame: number; confidence: number; amber: boolean; tone: 'amber' | 'ok' | 'fair' }
export const laneCells = lock.laneCells as (points: unknown[], total: number) => ConfidenceCell[];
export const nextAmber = lock.nextAmber as (amber: number[], frame: number, direction?: number) => number | null;
export const allAmber = lock.allAmber as (lanes: Array<{ amber?: number[] }>) => number[];

// ── identity blend ──
export const EMPTY_BLEND = blend.EMPTY_BLEND as unknown as IdentityBlend;
export const normalizeBlend = blend.normalizeBlend as unknown as (recipe: unknown) => IdentityBlend;
export const BLEND_MODES = blend.BLEND_MODES as readonly string[];
export const BLEND_MODE_LABELS = blend.BLEND_MODE_LABELS as Readonly<Record<string, string>>;
export const MAX_BLEND_SOURCES: number = blend.MAX_BLEND_SOURCES;

// ── scene overrides ──
export interface OverrideField {
  id: string; key: string; payloadKey?: string; label: string; kind: 'range' | 'model' | 'choice';
  min?: number; max?: number; step?: number; base?: number | string; options?: readonly string[]; hint: string;
}
export interface RangePiece { start: number; end: number; override: SceneOverride | null }
export interface RenderPiece extends RangePiece { curves: Record<string, number> | null }
export const STAGE4_COLOR_MODES = overrides.STAGE4_COLOR_MODES as readonly string[];
export const OVERRIDE_FIELDS = overrides.OVERRIDE_FIELDS as OverrideField[];
export const canBypass = overrides.canBypass as (mode: string | null | undefined) => boolean;
export const overrideAt = overrides.overrideAt as (list: SceneOverride[], frame: number) => SceneOverride | null;
export const overridePieces = overrides.overridePieces as (list: SceneOverride[], from: number, to: number) => RangePiece[];
export const patchPayload = overrides.patchPayload as (base: SwapPayload, override: SceneOverride | null) => SwapPayload;
export const patchSettings = overrides.patchSettings as (settings: Settings, override: SceneOverride | null) => Settings;
export const addOverride = overrides.addOverride as unknown as (list: SceneOverride[], init: { start: number; end: number; label?: string; bypass?: boolean }, total: number) => { list: SceneOverride[]; created: SceneOverride };
export const updateOverride = overrides.updateOverride as unknown as (list: SceneOverride[], id: string, patch: Partial<SceneOverride>, total: number) => SceneOverride[];
export const removeOverride = overrides.removeOverride as (list: SceneOverride[], id: string) => SceneOverride[];
export const normalizeOverrides = overrides.normalizeOverrides as unknown as (list: unknown, total: number) => SceneOverride[];
export const describeOverride = overrides.describeOverride as (override: SceneOverride | null) => string;

// ── curves ──
export interface CurveParam {
  id: string; key: string | null; payloadKey?: string; label: string; min: number; max: number; digits: number; quantum: number; base: number;
  unit: string; color: string; needs?: { key: string; label: string }; identity?: boolean;
}
export const CURVE_PARAMS = curves.CURVE_PARAMS as readonly CurveParam[];
export const DIRECT_PARAMS = curves.DIRECT_PARAMS as readonly CurveParam[];
export const CURVE_INTERPS = curves.INTERPS as readonly string[];
export const CURVE_INTERP_LABELS = curves.INTERP_LABELS as Readonly<Record<string, string>>;
export const clampCurveValue = curves.clampValue as (param: CurveParam, value: unknown) => number;
export const evaluateCurve = curves.evaluate as (list: CurveKey[], frame: number) => number | null;
export const addCurveKey = curves.addKey as (list: CurveKey[], param: CurveParam, frame: number, value: number | null | undefined, total: number, interp?: string) => { list: CurveKey[]; created: boolean; frame: number; full?: boolean };
export const moveCurveKey = curves.moveKey as (list: CurveKey[], param: CurveParam, frame: number, toFrame: number, toValue: number | undefined, total: number) => CurveKey[];
export const removeCurveKey = curves.removeKey as (list: CurveKey[], frame: number) => CurveKey[];
export const setCurveValue = curves.setValue as (list: CurveKey[], param: CurveParam, frame: number, value: number) => CurveKey[];
export const setCurveInterp = curves.setInterp as (list: CurveKey[], frame: number, interp: string) => CurveKey[];
export const patchSettingsWithCurves = curves.patchSettingsWithCurves as (settings: Settings, tracks: CurveTracks, frame: number) => Settings;
export const applyCurveValues = curves.applyCurveValues as (payload: SwapPayload, values: Record<string, number> | null) => SwapPayload;
export const curveIneffective = curves.curveIneffective as (param: CurveParam, settings: Settings) => string | null;
export interface CurveBake { pieces: RenderPiece[]; widen: number; steps: Record<string, number> }
export const bakeCurvePieces = pieces.bakeCurvePieces as unknown as (list: RangePiece[], tracks: CurveTracks) => CurveBake;
export const piecesHaveCurves = pieces.piecesHaveCurves as (list: RenderPiece[], base?: SwapPayload | null) => boolean;
export const describeBake = pieces.describeBake as unknown as (bake: CurveBake) => string;

// ── recipes, defaults, labels ──
export interface QuickRecipe { id: string; label: string; hint: string; patch: SettingsPatch }
export const QUICK_RECIPES = recipes.QUICK_RECIPES as unknown as QuickRecipe[];
export const FACESWAP_DEFAULTS = DEFAULTS as unknown as Settings;
export const labelFor = diff.labelFor as (key: string) => string;
export const fmtWithUnit = diff.fmtWithUnit as (key: string, value: unknown) => string;
export const TEMPORAL_MODES = temporal.TEMPORAL_MODES as unknown as Array<{ id: string; label: string; hint: string; patch: SettingsPatch }>;
export const temporalModeOf = temporal.temporalModeOf as (settings: Settings) => string;
export const temporalPatch = temporal.temporalPatch as (id: string) => SettingsPatch;
export const temporalNote = temporal.temporalNote as (settings: Settings) => string;

// ── swapper and restorer rules ──
export interface OptionGroup { group: string; options: Array<{ value: string; label: string }> }
export type RestorerMode = 'bypass' | 'laplacian' | 'full' | 'custom';
export const swapperLabel = pipeline.swapperLabel as (key: string | null | undefined) => string;
export const swapperOptions = pipeline.swapperOptions as (available: string[] | null | undefined, current?: string | null) => OptionGroup[];
export const restorerModeOf = pipeline.restorerModeOf as (settings: Settings | null) => RestorerMode;
export const restorerPatch = pipeline.restorerPatch as (mode: RestorerMode) => SettingsPatch;
export const restorerOptions = pipeline.restorerOptions as (settings: Settings) => Array<{ value: string; label: string }>;
export const restorerNote = pipeline.restorerNote as (settings: Settings | null) => string;
export const clampStride = pipeline.clampStride as (value: unknown) => number;
export const strideText = pipeline.strideText as (value: unknown) => string;

// ── the queue (app/routes_queue.py _snapshot) ──
export type QueueState = 'QUEUED' | 'PREPARING' | 'PROCESSING' | 'PAUSE_REQUESTED' | 'PAUSED' | 'CANCEL_REQUESTED' | 'VERIFYING'
  | 'COMPLETED' | 'FAILED' | 'CANCELLED' | 'INTERRUPTED' | 'RECOVERABLE';
export interface QueueJob {
  id: string;
  state?: string;
  status?: string;
  label?: string;
  target_name?: string;
  target_media_id?: string | null;
  source_name?: string;
  source_index?: number;
  source_id?: string;
  payload?: SwapPayload;
  processing_selection?: ProcessingSelection;
  frame_start?: number | null;
  frame_end?: number | null;
  segment?: { group: string; index: number; count: number } | null;
  repair?: Record<string, unknown> | null;
  position?: number;
  progress?: Record<string, unknown>;
  outputs?: string[];
  error?: string;
  added?: number;
  started?: number;
  finished?: number;
  project_id?: string;
  resume_pending?: boolean;
  recoverable?: boolean;
  fallback?: unknown;
  telemetry?: Record<string, unknown>;
  [key: string]: unknown;
}
export interface QueueSnapshot { schema_version?: number; generation?: string; seq?: number; jobs: QueueJob[]; running: boolean; paused: boolean; current: string | null }
export const jobState = queue.jobState as (job: Pick<QueueJob, 'state' | 'status'> | null | undefined) => QueueState;
export const RUNNABLE_STATES = queue.RUNNABLE_STATES as QueueState[];
export const ACTIVE_STATES = queue.ACTIVE_STATES as QueueState[];
export const RETRYABLE_STATES = queue.RETRYABLE_STATES as QueueState[];
export const TERMINAL_STATES = queue.TERMINAL_STATES as QueueState[];
export const QUEUE_STATE_LABEL = queue.QUEUE_STATE_LABEL as Record<QueueState, string>;

// ── split renders (GET /api/queue/segments) ──
export type SegmentPill = 'queued' | 'rendering' | 'completed' | 'failed';
export const pillOf = segments.pillOf as unknown as (state: string | null | undefined) => SegmentPill;
export const canRerender = segments.canRerender as unknown as (segment: Segment | null | undefined) => boolean;
export const pillCounts = segments.pillCounts as unknown as (group: SegmentGroup | null | undefined) => Record<SegmentPill, number>;
/** What a slice shows: finished without its file on disk is a failure, with the reason. */
export const wornPill = segments.wornPill as unknown as (segment: Segment) => { key: SegmentPill; label: string; note: string | null };
export const verifyLabel = segments.verifyLabel as unknown as (verify: Record<string, unknown> | null | undefined) => { ok: boolean | null; text: string } | null;
export const groupSummary = segments.groupSummary as unknown as (group: SegmentGroup) => string;
export const joinDisabledReason = segments.joinDisabledReason as unknown as (group: SegmentGroup, busy?: boolean) => string;
export const visibleGroups = segments.visibleGroups as unknown as (groups: SegmentGroup[] | null | undefined) => SegmentGroup[];
export const segmentsActive = segments.isActive as unknown as (groups: SegmentGroup[] | null | undefined) => boolean;

// ── the log ──
export type Severity = 'ERROR' | 'WARN' | 'PERF' | 'INFO';
export interface EngineLogLine { seq?: number; t?: string; msg?: string; level?: string; category?: string; part?: number }
export interface LogRing {
  ingest: (lines: EngineLogLine[] | null | undefined) => boolean;
  snapshot: () => Array<EngineLogLine & { sev: Severity }>;
  clear: () => void;
  readonly size: number;
  readonly capacity: number;
  readonly version: number;
  readonly lastSeq: number;
  counts: () => Record<Severity, number>;
}
export const LOG_RING_CAPACITY: number = logRing.LOG_RING_CAPACITY;
export const severityOf = logRing.severityOf as (line: EngineLogLine) => Severity;
export const createLogRing = logRing.createLogRing as (capacity?: number) => LogRing;

// ── a finished file ──
/** The clip the latest render was made from; only that one is kept. Output time 0 is `offsetS` in it. */
export const outputSource = output.outputSource as unknown as (out: unknown) => { url: string; kind: string; name: string; offsetS: number } | null;
