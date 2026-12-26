// The /api/preview and /api/swap bodies, as one pure function of the studio state.
//
// The selection half (face_mapping, target_person_source_mapping, selection_state,
// processing_selection) is built by React UI 1.0's own pure builders - the same functions 1.0's
// Face Swap calls - so V3 cannot drift from the contract app/roop/processing_selection.py and
// app/roop/target_selection.py expect. That contract is where "the render swapped nothing"
// lives; it is not re-derived here.
//
// The settings half is the whole settings object (what /api/settings returns) plus the handful
// of keys the engine reads under a different name than the setting (enhancer <- selected_enhancer,
// face_distance <- max_face_distance, ...), exactly as 1.0's buildSwapPayload renames them, and
// the mouth-custody request fields. The engine reads every key with a CFG default, so a key it
// does not use is ignored.
import {
  SKIP, applyCurveValues, bakeCurvePieces, buildFaceMappingArray, buildProcessingSelection, buildTargetSelectionState, canBypass,
  mouthRequestFields as requestFields, normalizeBlend, overrideAt, overridePieces, patchPayload, patchSettings, patchSettingsWithCurves,
  piecesHaveCurves, serializePins, serializeRoto, stableTargetSourceMapping,
} from './legacy';
import type { RenderPiece, SelectionInputs } from './legacy';
import type { BrushMask, ClipFx, PreviewPayload, QueueJobDraft, Settings, SettingsPatch, StudioInput, SwapPayload, TargetMedia } from './types';

/** The per-clip tool state (roto zones, pins, scene overrides, curves) of the selected target. */
export const clipKeyOf = (s: StudioInput): string => s.targetMediaId || `legacy-index-${s.selectedTarget ?? 0}`;
export const clipFxOf = (s: StudioInput): ClipFx => ({ roto: [], pins: [], overrides: [], curves: {}, markers: [], ...(s.clipFx || {})[clipKeyOf(s)] });
const EMPTY_MASK: BrushMask = { dataUrl: null, refKps: null, version: 0 };
export const maskKeyOf = (s: StudioInput): string => JSON.stringify([clipKeyOf(s), sourceIdAt(s, s.selectedSource || 0)]);
export const maskOf = (s: StudioInput): BrushMask => s.masks?.[maskKeyOf(s)] || EMPTY_MASK;

/** The brush mask as ProcessMgr reads it: {"<faceset>": {exclude: dataUrl, canonical, ref_kps}}; '' when none. */
export function maskJsonOf(s: StudioInput): string {
  const m = maskOf(s);
  if (!m?.dataUrl) return '';
  const entry: { exclude: string; canonical: boolean; ref_kps?: number[][] } = { exclude: m.dataUrl, canonical: false };
  if (m.refKps) entry.ref_kps = m.refKps;
  return JSON.stringify({ [String(s.selectedSource || 0)]: entry });
}

const num = (v: unknown, d: number): number => {
  const n = Number(v);
  return Number.isFinite(n) ? n : d;
};

/** Stable id of source `i` (the gallery is positional; ids survive a reorder). */
export const sourceIdAt = (s: StudioInput, i: number): string => s.sourcesInfo?.[i]?.id || `memory-slot-${i}`;
export const sourceNameAt = (s: StudioInput, i: number): string | null => s.sourcesInfo?.[i]?.name || (s.sources?.[i] ? `Face ${i + 1}` : null);

/** The selection inputs every builder takes, from the studio state. */
function selectionInputs(s: StudioInput, faceSelection: string | undefined): SelectionInputs {
  const sourceCount = (s.sources || []).length;
  return {
    targetGroups: s.targetGroups || [],
    faceMapping: s.faceMapping || {},
    sourceCount,
    faceSelection,
    selTargetFace: s.selTargetFace || 0,
    selectedSource: s.selectedSource || 0,
    targetPersonIds: s.targetPersonIds || [],
    selectedTargetPersonId: s.selectedTargetPersonId || null,
    sourceIdentityIds: Array.from({ length: sourceCount }, (_, i) => sourceIdAt(s, i)),
  };
}

/**
 * The /api/swap body (also what a queued job replays, and the base of a preview body).
 * `s` is the studio state: { settings, sources, sourcesInfo, selectedSource, targets, selectedTarget,
 * targetMediaId, targetGroups, targetPersonIds, faceMapping, selTargetFace, selectedTargetPersonId,
 * selectedReferenceFaceId, selectionVersion }.
 */
export function buildEnginePayload(s: StudioInput, { requestId = null }: { requestId?: string | null } = {}): SwapPayload {
  const settings: Settings = s.settings || {};
  const mode = settings.face_detection_mode;
  const inputs = selectionInputs(s, mode);
  const faceMappingArray = buildFaceMappingArray(inputs);
  const selectionState = buildTargetSelectionState({
    ...inputs,
    targetReferenceIndex: inputs.selTargetFace,
    targetMediaIndex: s.selectedTarget ?? 0,
    selectedReferenceFaceId: s.selectedReferenceFaceId || null,
  });
  const processingSelection = buildProcessingSelection({
    targetMediaId: s.targetMediaId || null,
    targetGroups: inputs.targetGroups,
    targetPersonIds: inputs.targetPersonIds,
    faceMapping: inputs.faceMapping,
    sourceCount: inputs.sourceCount,
    sourceIdentityIds: inputs.sourceIdentityIds,
    faceSelection: mode,
    selectedTargetPersonId: inputs.selectedTargetPersonId,
    selectedReferenceFaceId: s.selectedReferenceFaceId || null,
    selectedSource: inputs.selectedSource,
    selectionState,
    selectionVersion: s.selectionVersion ?? null,
    requestId,
  });
  const sel = inputs.selectedSource;
  return {
    ...settings,
    ...requestFields({ ...settings, ...clipFxOf(s).audio }),
    face_mapping: faceMappingArray,
    target_person_source_mapping: stableTargetSourceMapping(inputs),
    target_person_ids: inputs.targetPersonIds,
    source_mapping_names: faceMappingArray.map((i) => (i >= 0 ? sourceNameAt(s, i) : null)),
    source_mapping_ids: faceMappingArray.map((i) => (i >= 0 ? sourceIdAt(s, i) : null)),
    selection_state: selectionState,
    processing_selection: processingSelection,
    face_detection_mode: mode,
    detection: mode,
    enhancer: settings.selected_enhancer,
    adaptive_enhancer_profile: settings.adaptive_enhancer_profile || 'BALANCED',
    upscale: settings.subsample_upscale,
    mask_engine: settings.mask_engine,
    mask_engine_2: settings.mask_engine_2,
    clip_text: settings.mask_clip_text,
    autorotate: settings.autorotate_faces,
    face_distance: num(settings.max_face_distance, 0.75),
    blend_ratio: num(settings.blend_ratio, 0.8),
    num_swap_steps: num(settings.num_swap_steps, 1),
    selected_source_name: sourceNameAt(s, sel),
    selected_source_id: sourceIdAt(s, sel),
    target_media_id: s.targetMediaId || null,
    selection_version: s.selectionVersion ?? null,
    // The tools. The engine CLEARS roto zones and pins on a request that does not carry them, so what
    // is sent is the whole truth for this render (the per-clip lists, never another clip's).
    imagemask: maskJsonOf(s),
    roto_polygons: serializeRoto(clipFxOf(s).roto),
    identity_pins: serializePins(clipFxOf(s).pins),
    identity_blend: normalizeBlend(s.identityBlend),
    // Not read by the render (overrides and curves reach it as per-piece settings): recorded in the
    // .roop project so a reload brings the timeline back (app/roop/project_io.py).
    clip_timeline: (({ overrides, curves, markers }) => ({ overrides, curves, markers }))(clipFxOf(s)),
  };
}

/** The settings in force at `frame`: the clip's, with the scene override and the curves at that frame on top. */
export function settingsAtFrame(s: StudioInput, frame: number): Settings {
  const fx = clipFxOf(s);
  return patchSettingsWithCurves(patchSettings(s.settings || {}, overrideAt(fx.overrides, frame)), fx.curves, frame);
}

/**
 * The In/Out range in the frames the UI shows: 1-based, inclusive - the frames /api/preview decodes, the
 * queue's frame_start/frame_end, and (since 11-28) the target list's start_frame/end_frame and what
 * /api/target/set_frame takes. The engine stores a 0-based seek + exclusive end (`startframe`/`endframe`)
 * and converts at the API. Before that fix it stored In raw, so In 300 rendered from 301 (measured live).
 * The one place V3 reads the range, so a contract change is one edit.
 */
export function inOutOf(t: TargetMedia | null | undefined): { a: number; b: number; total: number } {
  const total = Math.max(1, t?.frames || 1);
  const s1 = Number(t?.start_frame) || 1;
  const e1 = Number(t?.end_frame) || 0;
  const a = Math.min(total, Math.max(1, s1));
  const b = Math.min(total, Math.max(a, e1 > 0 ? e1 : total));
  return { a, b, total };
}

/** The value /api/target/set_frame takes for a UI frame `f` at `which`: the frame itself (1-based). */
export function engineFrameFor(_which: 'start' | 'end', f: number): number {
  return Math.max(1, Math.round(Number(f) || 1));
}

export interface RenderPlan { pieces: RenderPiece[]; has: boolean; base: SwapPayload; lo: number; hi: number }

/**
 * The render plan for the In/Out range: the pieces the scene overrides and parameter curves cut it into
 * (React UI 1.0's overridePieces + bakeCurvePieces). `has` = some piece differs from the clip's own
 * settings, so the range must render as one queued job per piece instead of one /api/swap.
 */
export function renderPlan(s: StudioInput): RenderPlan {
  const t = s.targets?.[s.selectedTarget ?? 0];
  const { a: lo, b: hi } = inOutOf(t);
  const fx = clipFxOf(s);
  const { pieces } = bakeCurvePieces(overridePieces(fx.overrides, lo, hi), fx.curves);
  const base = buildEnginePayload(s);
  const has = pieces.some((pc) => pc.override) || piecesHaveCurves(pieces, base);
  return { pieces, has, base, lo, hi };
}

/** The queue jobs for a plan: each piece's payload is the base with its override and curve values written over it. */
export function planJobs(s: StudioInput, plan: RenderPlan): QueueJobDraft[] {
  const name = s.targets?.[s.selectedTarget ?? 0]?.name || '';
  const group = `ovr-${Date.now().toString(36)}`;
  return plan.pieces.map((pc, i) => buildQueueJob(s, {
    label: `${name} - ${pc.override ? pc.override.label : 'clip settings'}${pc.curves ? ' + curves' : ''} (${pc.start}-${pc.end})`,
    frame_start: pc.start,
    frame_end: pc.end,
    payload: applyCurveValues(patchPayload(plan.base, pc.override), pc.curves),
    ...(plan.pieces.length > 1 ? { segment: { group, index: i + 1, count: plan.pieces.length } } : {}),
  }));
}

export const MAX_SPLIT = 32;

/**
 * "Split into N": the In/Out range as N equal slices of one split render (one `segment.group`), so a
 * failed slice can be redone and the set joined (screens/Segments.jsx). The scene overrides and
 * curves still apply: a slice boundary only cuts a plan piece in two, it never drops its values.
 */
export function splitSegmentJobs(s: StudioInput, count: number): QueueJobDraft[] {
  const t = s.targets?.[s.selectedTarget ?? 0];
  if (!t) return [];
  const plan = renderPlan(s);
  const total = plan.hi - plan.lo + 1;
  const n = Math.min(MAX_SPLIT, total, Math.max(2, Math.round(Number(count) || 2)));
  if (n < 2) return [];
  const cuts = Array.from({ length: n + 1 }, (_, i) => plan.lo + Math.floor((i * total) / n));
  const slices: Array<{ pc: RenderPiece; start: number; end: number }> = [];
  for (let i = 0; i < n; i += 1) {
    for (const pc of plan.pieces) {
      const start = Math.max(pc.start, cuts[i]);
      const end = Math.min(pc.end, cuts[i + 1] - 1);
      if (start <= end) slices.push({ pc, start, end });
    }
  }
  const group = `split-${Date.now().toString(36)}`;
  const name = t.name || 'clip';
  return slices.map(({ pc, start, end }, i) => buildQueueJob(s, {
    label: `${name} - part ${i + 1}/${slices.length} (${start}-${end})`,
    frame_start: start,
    frame_end: end,
    payload: applyCurveValues(patchPayload(plan.base, pc.override), pc.curves),
    segment: { group, index: i + 1, count: slices.length },
  }));
}

/** Why a planned render cannot run (a bypass piece outside the targeted detection modes), or null. */
export function planBlocked(s: StudioInput, plan: RenderPlan): string | null {
  if (plan.pieces.some((pc) => pc.override?.bypass) && !canBypass(s.settings?.face_detection_mode)) {
    return 'Bypass swap needs the "Selected face" detection mode: the all-faces modes have no match threshold to close.';
  }
  return null;
}

/** A request as text, without the ids that are new on every build: equal text asks for the same picture. */
export const requestStamp = (body: unknown): string => JSON.stringify(body, (key, value: unknown) => (key === 'request_id' || key === 'preview_consent_id' ? undefined : value));
/** The same as a short cache key (FNV-1a). */
export function requestKey(body: unknown): string {
  const str = requestStamp(body);
  let h = 0x811c9dc5;
  for (let i = 0; i < str.length; i++) { h ^= str.charCodeAt(i); h = Math.imul(h, 0x01000193); }
  return (h >>> 0).toString(36);
}

/**
 * The /api/preview body for `frame` (1-based). `swap: false` asks for the untouched frame + face boxes.
 * `override` is applied AFTER the scene override and curves: the viewport grid varies one setting per pane
 * (an enhancer, a mask engine, a swapper), and a scene override of that same key must not win over the
 * pane's own value, or two panes would render the same thing under different captions.
 */
export function buildPreviewPayload(
  s: StudioInput, { frame = 1, swap = true, override = null }: { frame?: number; swap?: boolean; override?: SettingsPatch | null } = {},
): PreviewPayload {
  // Scrubbing shows the scene override and the curves in force at this frame.
  const atFrame = settingsAtFrame(s, frame);
  const body = buildEnginePayload({ ...s, settings: override ? { ...atFrame, ...override } : atFrame });
  return {
    ...body,
    index: s.selectedTarget ?? 0,
    target_index: s.selectedTarget ?? 0,
    frame,
    fake_preview: !!swap,
    processing_selection: body.processing_selection,
  };
}

/** A /api/queue/add job: the swap body frozen with the names the queue shows. */
export function buildQueueJob(s: StudioInput, extra: Partial<QueueJobDraft> = {}): QueueJobDraft {
  const payload = extra.payload || buildEnginePayload(s);
  const sel = s.selectedSource || 0;
  const target = s.targets?.[s.selectedTarget ?? 0];
  const { a, b } = inOutOf(target);
  return {
    target_name: target?.name || '',
    target_media_id: s.targetMediaId || null,
    source_index: sel,
    source_name: sourceNameAt(s, sel) || 'Selected face',
    source_id: sourceIdAt(s, sel),
    payload,
    processing_selection: payload.processing_selection,
    selection_version: payload.selection_version,
    request_id: payload.processing_selection?.request_id,
    ...((target?.frames ?? 0) > 1 ? { frame_start: a, frame_end: b } : {}),
    ...extra,
  };
}

/**
 * The job for target `index` with no person choice of its own: the selected faceset on the first face
 * found (a "Selected face/people" mode has no captured person to honour there). The fallback of
 * useStudio's stageEveryTarget for a target whose people were never captured.
 */
export function automaticJobFor(s: StudioInput & { targets: TargetMedia[] }, index: number): QueueJobDraft {
  const mode = s.settings?.face_detection_mode;
  const target = s.targets[index];
  return buildQueueJob({
    ...s,
    selectedTarget: index,
    targetMediaId: target.media_id || target.id || null,
    targetPersonIds: [],
    targetGroups: [],
    faceMapping: {},
    selTargetFace: 0,
    selectedTargetPersonId: null,
    selectedReferenceFaceId: null,
    masks: {},
    settings: {
      ...s.settings,
      face_detection_mode: ['Selected face', 'Selected people'].includes(mode ?? '') ? 'First found' : mode,
    },
  });
}

/** One automatic job per target (every mapping ignored). Kept for callers that cannot switch targets. */
export function buildAutomaticQueueJobs(s: StudioInput & { targets: TargetMedia[] }): QueueJobDraft[] {
  return s.targets.map((_, index) => automaticJobFor(s, index));
}

/**
 * Why a job cannot start yet, or null. The swap that "succeeds" with nothing to swap is this
 * project's most repeated failure, so the UI refuses it up front instead.
 */
/** "Selected face" with nobody picked yet: there is no one to swap. */
export const needsPerson = (s: StudioInput): boolean => s.settings?.face_detection_mode === 'Selected face'
  && !(s.targetPersonIds || []).length && !(s.targetGroups || []).length;

export function readiness(s: StudioInput): string | null {
  if (!(s.sources || []).length) return 'Add a source face to the cast';
  if (!(s.targets || []).length) return 'Add target media';
  const mode = s.settings?.face_detection_mode;
  if (needsPerson(s)) return 'Pick the target person on the viewport (click a face)';
  const mapping = buildFaceMappingArray(selectionInputs(s, mode));
  if ((mode === 'Selected face' || mode === 'Selected people') && mapping.length && mapping.every((i) => i === SKIP)) {
    return 'Every target person is set to Skip - map one to a source';
  }
  return null;
}
