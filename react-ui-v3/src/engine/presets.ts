// Pure logic behind the Studio's quality presets, settings history and A/B setups: no React, no I/O,
// so it can be run (and was checked) without a browser.
//
// A "setup" is the subset of the engine settings a person tunes by eye: the pipeline selectors
// (swapper, restorer, mask, detector, ...) and the Look sliders, plus every key React UI 1.0's quick
// recipes write. Nothing here invents a setting: the key list is the union of what the Pipeline and
// Look panels bind and what faceswap/recipes.js already writes (that file's own test checks each key
// against faceswap/defaults.js), and every enum value is checked against /api/meta before it is
// offered (`fitToMeta`), so a preset can never write a model this engine does not list.
import { QUICK_RECIPES, fmtWithUnit, labelFor } from './legacy';
import { FINE_TUNE_KEYS } from './models/fineTuneSpec';
import { ATIER_PRESETS, ATIER_PRESET_KEYS, ATIER_RANGES } from './atier/controls';
import type { EngineMeta, Settings, SettingsPatch } from './types';

export const PIPELINE_KEYS = ['swap_model', 'selected_enhancer', 'mask_engine', 'detector_engine', 'subsample_upscale', 'color_transfer_mode', 'stage4_color_mode'];
export const ULTRAMAX_REALISM_KEYS = ['ultramax_texture_detail', 'ultramax_grain_match', 'ultramax_local_color', 'ultramax_eye_protect'];
export const LOOK_KEYS = ['blend_ratio', 'max_face_distance', 'face_mask_blend', 'merger_sharpen', 'face_detector_threshold'];

// React UI 1.0's Quality Profiles that the quick recipes do not already cover (QualityProfilesModal.jsx). 1.0
// showed an fps and ms/frame for each; those were constants, never measured, so they are not carried over.
// Every key here has a reader in the engine (grep'd 2026-12-11); 1.0's string distances are numbers here.
export const PROFILE_PATCHES: Record<'cinematic' | 'group' | 'lowvram', SettingsPatch> = {
  cinematic: {
    swap_model: 'realswap', selected_enhancer: 'UltraMax', mask_engine: 'RealityUX', subsample_upscale: '512px',
    max_face_distance: 0.75, num_swap_steps: 1, blend_ratio: 1.0, face_mask_blend: 12, swap_model_mask_strength: 0,
    detail_transfer_strength: 0.4, color_match_after_enhance: true, merger_degrade: 0, merger_hist_match: 0.4,
    merger_grain_match: 0.45, merger_sharpen: 0.35, stabilize_enhancer_strength: 0.25,
  },
  // 1.0 wrote 'CodeFormer'; /api/meta lists 'Codeformer' (roop/core.py normalises the other spelling), so fitToMeta would drop it.
  group: { selected_enhancer: 'Codeformer', max_face_distance: 0.75, track_identities: true },
  lowvram: { selected_enhancer: 'Restoreformer++' },
};

/** Every key a preset, an A/B slot or a history step may carry. */
export const PRESET_KEYS: string[] = Array.from(new Set<string>([
  ...PIPELINE_KEYS, ...LOOK_KEYS, ...ULTRAMAX_REALISM_KEYS,
  ...QUICK_RECIPES.flatMap((r) => Object.keys(r.patch)),
  ...Object.values(PROFILE_PATCHES).flatMap((p) => Object.keys(p)),
  // Stage 6: the A-tier controls and presets (engine/atier/controls.ts), so a saved profile carries them.
  ...ATIER_PRESET_KEYS,
]));
const PRESET_KEY_SET = new Set(PRESET_KEYS);
export const isPresetKey = (key: string): boolean => PRESET_KEY_SET.has(key);

/** The output settings the render deck edits (all in settings.schema.json; the render reads them from CFG). */
export const OUTPUT_KEYS = ['output_video_format', 'output_video_codec', 'video_quality', 'output_template', 'output_image_format'];
/** What the undo history records: the setups above, the output settings, and the Fine-tune sections' keys. */
// The colour grade (studio/panels/GradePanel.jsx) is undoable like the rest of the look.
const GRADE_HISTORY_KEYS = ['lut_path', 'lut_bake', 'lut_opacity', 'color_temperature', 'color_tint', 'color_vibrance', 'color_skin_protect', 'lift_m', 'gamma_m', 'gain_m'];
const HISTORY_KEY_SET = new Set<string>([...PRESET_KEYS, ...OUTPUT_KEYS, ...FINE_TUNE_KEYS, ...GRADE_HISTORY_KEYS]);
export const isHistoryKey = (key: string): boolean => HISTORY_KEY_SET.has(key);

/** Which /api/meta list holds the legal values of an enum setting. */
const META_LIST: Record<string, keyof EngineMeta | undefined> = {
  swap_model: 'swap_models',
  selected_enhancer: 'enhancers',
  mask_engine: 'mask_engines',
  mask_engine_2: 'mask_engines',
  detector_engine: 'detector_engines',
  subsample_upscale: 'upscale',
  color_transfer_mode: 'color_transfer_modes',
  restorer_2: 'enhancers',
};
/** Float ranges the engine enforces on POST /api/settings (api.py _SETTINGS_FLOAT_RANGES). */
const RANGE: Record<string, readonly [number, number] | undefined> = {
  face_detector_threshold: [0, 1], max_face_distance: [0, 2], blend_ratio: [0, 1],
  codeformer_fidelity: [0, 1], ultramax_detail_weight: [0, 1],
  ultramax_texture_detail: [0, 1], ultramax_grain_match: [0, 1], ultramax_eye_protect: [0, 1],
  pupil_gaze_retention: [0, 1], micro_expression_restore: [0, 1],
  ...ATIER_RANGES,
};

const NEAR = 1e-6;
/** Setting equality as the engine sees it: numbers within 1e-6, `default_det_size` true when absent, else strict. */
export function sameValue(key: string, a: unknown, b: unknown): boolean {
  if (key === 'default_det_size') return (a !== false) === (b !== false);
  if (typeof a === 'number' && typeof b === 'number') return Math.abs(a - b) < NEAR;
  if (typeof a === 'boolean' || typeof b === 'boolean') return !!a === !!b;
  return JSON.stringify(a ?? null) === JSON.stringify(b ?? null);
}

/** The keys of `patch` whose value differs from `settings`. */
export function changedKeys(settings: SettingsPatch | null | undefined, patch: SettingsPatch | null | undefined): string[] {
  const s = settings || {};
  const p = patch || {};
  return Object.keys(p).filter((k) => !sameValue(k, s[k], p[k]));
}

/** `keys` of `settings` that are present (never writes `undefined` over a real value). */
export function pick(settings: SettingsPatch | null | undefined, keys: readonly string[] = PRESET_KEYS): SettingsPatch {
  const out: SettingsPatch = {};
  keys.forEach((k) => { if (settings && settings[k] !== undefined && settings[k] !== null) out[k] = settings[k]; });
  return out;
}

export interface DroppedKey { key: string; value: unknown; why: string }

/**
 * `patch` restricted to values this engine accepts. Returns { patch, dropped: [{ key, value, why }] }.
 * Enum values must be in the /api/meta list (when meta has one); floats must be inside the engine's range.
 * Without `meta` (offline) nothing can be proven legal, so enum keys are dropped rather than guessed.
 */
export function fitToMeta(patch: SettingsPatch | null | undefined, meta: EngineMeta | null | undefined): { patch: SettingsPatch; dropped: DroppedKey[] } {
  const out: SettingsPatch = {};
  const dropped: DroppedKey[] = [];
  Object.entries(patch || {}).forEach(([key, value]) => {
    if (!isPresetKey(key)) { dropped.push({ key, value, why: 'not a pipeline or look setting' }); return; }
    const list = META_LIST[key];
    if (list) {
      const options = meta?.[list];
      if (!Array.isArray(options) || !options.some((o) => String(o) === String(value))) {
        dropped.push({ key, value, why: 'not offered by this engine' });
        return;
      }
    }
    const range = RANGE[key];
    if (range && (typeof value !== 'number' || !(value >= range[0] && value <= range[1]))) {
      dropped.push({ key, value, why: `outside ${range[0]}-${range[1]}` });
      return;
    }
    if (typeof value === 'object') { dropped.push({ key, value, why: 'not a plain value' }); return; }
    out[key] = value;
  });
  return { patch: out, dropped };
}

export interface DiffRow { key: string; label: string; from: unknown; to: unknown; fromText: string; toText: string }

/** Rows { key, label, from, to, fromText, toText } for every key of `patch` that would change `settings`. */
export function diffPatch(settings: SettingsPatch | null | undefined, patch: SettingsPatch): DiffRow[] {
  const s = settings || {};
  return changedKeys(s, patch).map((key) => ({
    key, label: labelFor(key), from: s[key], to: patch[key],
    fromText: fmtWithUnit(key, key === 'default_det_size' ? s[key] !== false : s[key]),
    toText: fmtWithUnit(key, key === 'default_det_size' ? patch[key] !== false : patch[key]),
  }));
}

// ── Built-in presets ─────────────────────────────────────────────────────────
// Recipe, profile and A-tier patches are merged into five primary choices; the two legacy profiles stay secondary.
export interface PresetSource {
  id: string; name: string; hint: string; recipe?: string; profile?: keyof typeof PROFILE_PATCHES; atier?: string;
  recommended?: boolean; heavy?: boolean; secondary?: boolean;
}
export interface BuiltinPreset extends PresetSource { patch: SettingsPatch }
const recipe = (id: string | undefined) => QUICK_RECIPES.find((r) => r.id === id);
const atierPreset = (id: string | undefined) => ATIER_PRESETS.find((p) => p.id === id);
const PRESET_SOURCES: PresetSource[] = [
  { id: 'fast', name: 'Realtime', hint: 'For scrubbing: no restorer, one detector pass, soft-alpha blend, no grain or blur.', recipe: 'fast', atier: 'realtime' },
  { id: 'balanced', name: 'Balanced', hint: 'The shipped look: UltraMax, LCT colour, light grain and sharpening. Safe on a 6 GB card.', recipe: 'natural', recommended: true },
  { id: 'cinematic', name: 'Cinema', hint: 'GPEN 256 with cinematic colour and grain, RealityUX and Laplacian blend. Wants 8 GB+ of VRAM.', recipe: 'fidelity', profile: 'cinematic', atier: 'cinema', heavy: true },
  { id: 'occlusion', name: 'Heavy Occlusion', hint: 'Keeps swaps through profiles and hands with 30 grace frames, pose-matched sources and a grown XSeg carve.', recipe: 'occlusion', atier: 'extreme' },
  { id: 'batch', name: 'Fast Batch', hint: 'Throughput first: no restorer, one detector pass, soft-alpha blend, no texture lock, grain or blur.', recipe: 'fast', atier: 'batch' },
  { id: 'group', name: 'Group scenes', hint: 'Codeformer restorer, strict matching (0.75) and identity tracking across people.', profile: 'group', secondary: true },
  { id: 'lowvram', name: 'Low VRAM', hint: 'Restoreformer++ as the restorer, nothing else changed. For 8 GB cards and under.', profile: 'lowvram', secondary: true },
];
export const BUILTIN_PRESETS: BuiltinPreset[] = PRESET_SOURCES.map((p) => ({
  ...p,
  patch: {
    ...recipe(p.recipe)?.patch,
    ...(p.profile && PROFILE_PATCHES[p.profile]),
    ...atierPreset(p.atier)?.patch,
  },
}));

/** Built-ins fitted to this engine; presets whose every key was dropped are left out. */
export function builtinPresets(meta: EngineMeta | null | undefined): Array<BuiltinPreset & { dropped: DroppedKey[] }> {
  return BUILTIN_PRESETS.map((p) => {
    const { patch, dropped } = fitToMeta(p.patch, meta);
    return { ...p, patch, dropped };
  }).filter((p) => Object.keys(p.patch).length);
}

/** Whether every key of `patch` already holds in `settings`. */
export const matchesPatch = (settings: SettingsPatch | null | undefined, patch: SettingsPatch | null | undefined): boolean => Object.keys(patch || {}).length > 0 && changedKeys(settings, patch).length === 0;

// ── Named presets: normalising what storage / an imported file / /api/profiles hands back ───────────
const NAME_MAX = 40;
export const cleanName = (name: unknown): string => String(name ?? '').replace(/\s+/g, ' ').trim().slice(0, NAME_MAX);

export interface NamedPreset { name: string; settings: SettingsPatch; ts: number }

/** A list of { name, settings, ts? } from untrusted JSON; invalid entries are skipped, names are unique (last wins). */
export function sanitizePresets(list: unknown): NamedPreset[] {
  const byName = new Map<string, NamedPreset>();
  (Array.isArray(list) ? list as Array<Partial<NamedPreset> | null | undefined> : []).forEach((p) => {
    const name = cleanName(p?.name);
    if (!name || !p || typeof p.settings !== 'object' || p.settings === null || Array.isArray(p.settings)) return;
    byName.set(name, { ...p, name, settings: p.settings, ts: Number(p.ts) || 0 });
  });
  return Array.from(byName.values());
}

/** A name not in `names`: "Look", "Look 2", "Look 3"... */
export function uniqueName(base: string, names: Iterable<string>): string {
  const taken = new Set(names);
  const root = cleanName(base) || 'Preset';
  if (!taken.has(root)) return root;
  for (let i = 2; i < 1000; i += 1) {
    const candidate = `${root.slice(0, NAME_MAX - String(i).length - 1)} ${i}`;
    if (!taken.has(candidate)) return candidate;
  }
  return root;
}

// ── History: past / future stacks of { before, after, t } over `keys` that changed ───────────────────
export const HISTORY_LIMIT = 100;
export const COALESCE_MS = 700;
export interface HistoryEntry { before: SettingsPatch; after: SettingsPatch; t: number }
export interface SettingsHistory { past: HistoryEntry[]; future: HistoryEntry[] }
export const EMPTY_HISTORY: SettingsHistory = { past: [], future: [] };
const sig = (o: SettingsPatch) => Object.keys(o).sort().join('|');

/**
 * Record `patch` over `settings`. A change within COALESCE_MS of the last one on the same keys (a slider
 * being dragged) updates that step's `after` instead of adding one, so a drag is one undo.
 * Returns the same history object when nothing changed.
 */
export function recordChange(hist: SettingsHistory, settings: Settings | null | undefined, patch: SettingsPatch, now = Date.now()): SettingsHistory {
  const keys = changedKeys(settings, patch);
  if (!keys.length) return hist;
  const before: SettingsPatch = {};
  const after: SettingsPatch = {};
  keys.forEach((k) => { before[k] = settings?.[k]; after[k] = patch[k]; });
  const past = hist.past;
  const last = past[past.length - 1];
  if (last && now - last.t < COALESCE_MS && sig(last.after) === sig(after)) {
    return { past: [...past.slice(0, -1), { ...last, after, t: now }], future: [] };
  }
  return { past: [...past, { before, after, t: now }].slice(-HISTORY_LIMIT), future: [] };
}

export interface HistoryStep { hist: SettingsHistory; patch: SettingsPatch; entry: HistoryEntry }

/** { hist, patch } after stepping back (the values to write), or null at the start. */
export function stepBack(hist: SettingsHistory): HistoryStep | null {
  const entry = hist.past[hist.past.length - 1];
  if (!entry) return null;
  return { hist: { past: hist.past.slice(0, -1), future: [...hist.future, entry] }, patch: entry.before, entry };
}
/** { hist, patch } after stepping forward, or null at the end. */
export function stepForward(hist: SettingsHistory): HistoryStep | null {
  const entry = hist.future[hist.future.length - 1];
  if (!entry) return null;
  return { hist: { past: [...hist.past, entry], future: hist.future.slice(0, -1) }, patch: entry.after, entry };
}

/** "Blend 80% to 70%" for the tooltip of an undo / redo step. */
export function describeStep(entry: HistoryEntry | null | undefined, direction: 'to' | 'from' = 'to'): string {
  if (!entry) return '';
  const keys = Object.keys(entry.after);
  const k = keys[0];
  const side = direction === 'from' ? entry.after : entry.before;
  const other = direction === 'from' ? entry.before : entry.after;
  const head = keys.length === 1 ? `${labelFor(k)} ${fmtWithUnit(k, side[k])} to ${fmtWithUnit(k, other[k])}` : `${keys.length} settings`;
  return head;
}

// ── Setup slots (A / B) ──────────────────────────────────────────────────────
export type SlotId = 'A' | 'B';
export interface SetupSlot { settings: SettingsPatch; ts: number }
export const SLOT_IDS: SlotId[] = ['A', 'B'];
/** Snapshot of the current setup. */
export const snapshotOf = (settings: SettingsPatch | null | undefined, now = Date.now()): SetupSlot => ({ settings: pick(settings), ts: now });
export const otherSlot = (id: SlotId): SlotId => (id === 'A' ? 'B' : 'A');

/** Number of keys on which two snapshots (or a snapshot and live settings) differ. */
export const slotDistance = (settings: SettingsPatch | null | undefined, slot: SetupSlot | null | undefined): number => (slot ? changedKeys(settings, slot.settings).length : 0);

// ── Defaults ─────────────────────────────────────────────────────────────────
/** The subset of `keys` whose live value differs from the machine default; [] while defaults are unknown. */
export function changedFromDefault(settings: SettingsPatch | null | undefined, defaults: SettingsPatch | null | undefined, keys: readonly string[]): string[] {
  if (!defaults || !settings) return [];
  return keys.filter((k) => Object.prototype.hasOwnProperty.call(defaults, k) && !sameValue(k, settings[k], defaults[k]));
}

// ── Preset files ─────────────────────────────────────────────────────────────
export const PRESET_FILE_KIND = 'roop-ultimate-presets';
export function presetsToFile(list: unknown): string {
  return JSON.stringify({ kind: PRESET_FILE_KIND, version: 1, presets: sanitizePresets(list).map((p) => ({ name: p.name, settings: pick(p.settings), ts: p.ts })) }, null, 2);
}
/** Parse a file saved by presetsToFile, or 1.0's bare array of { name, settings }. Throws a readable Error. */
export function presetsFromFile(text: string): NamedPreset[] {
  let data: { presets?: unknown } | unknown[] | null;
  try { data = JSON.parse(text); } catch { throw new Error('That file is not valid JSON'); }
  const list = Array.isArray(data) ? data : data?.presets;
  const clean = sanitizePresets(list);
  if (!clean.length) throw new Error('No presets found in that file');
  return clean;
}
