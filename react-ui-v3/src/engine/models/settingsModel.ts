// Pure logic behind the Settings screen: matching, restart-required, the three-way diff, and the
// validation of an imported settings file. No React, no network, so it is testable on its own.

import { messageOf } from '../api';

// Settings whose ROOP_* variable is read per render, so a save takes effect on the next render.
// Mirrors settings.LIVE_ENV_SETTINGS in app/settings.py: every other env-backed setting is exported once
// at startup and needs an app restart. Keep the two lists in step.
const LIVE_ENV = new Set([
  'perf_batch_max', 'perf_nvenc_preset', 'perf_gpu_affine', 'perf_pinned_buffers', 'temporal_step', 'enhance_min_face_px',
  'auto_bypass_restorer_native_swap', 'temporal_smart_skip', 'prepass_detect_interval', 'prepass_landmark_filter',
  'tracking_engine', 'tracking_speed_mode', 'temporal_smoother_mode', 'occlusion_gated_identity',
  'bystander_foreground_cutout', 'sam2_tracker_model', 'flow_backend',
  'contact_zorder_solver', 'occlusion_safe_color_lock', 'velocity_matched_motion_blur', 'continuous_enhancer_attenuation',
  'source_angle_hysteresis_deg',
  'identity_confidence_threshold', 'hdr_pipeline', 'hdr_source_transfer', 'hdr_source_primaries', 'hdr_output_codec',
]);
// Read at launch without an env flag: inference sessions are built at startup (provider, TensorRT precision) and
// server_share is only honoured when the API binds (save_settings says so in its log line).
const LAUNCH_ONLY = new Set(['provider', 'trt_precision', 'server_share']);

/** A row of the Settings screen, from app/settings.schema.json. */
export interface SettingItem { key: string; label: string; section: string; type: string; env?: string | null }
type Values = Record<string, unknown>;

export const needsRestart = (item: Pick<SettingItem, 'key' | 'env'>): boolean => LAUNCH_ONLY.has(item.key) || (!!item.env && !LIVE_ENV.has(item.key));

export const sameValue = (a: unknown, b: unknown): boolean => JSON.stringify(a ?? null) === JSON.stringify(b ?? null);

const words = (q: unknown) => String(q || '').trim().toLowerCase().split(/\s+/).filter(Boolean);

/** Every word of the query appears in the label, key or section. An empty query matches everything. */
export function matches(item: Pick<SettingItem, 'key' | 'label' | 'section'>, q: string): boolean {
  const ws = words(q);
  if (!ws.length) return true;
  const hay = `${item.label} ${item.key} ${item.key.replace(/_/g, ' ')} ${item.section}`.toLowerCase();
  return ws.every((w) => hay.includes(w));
}

const esc = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');

/** Split `text` into [{ text, hit }] on the query's words, for <mark> highlighting. */
export function highlightParts(text: unknown, q: string): Array<{ text: string; hit: boolean }> {
  const s = String(text ?? '');
  const ws = words(q);
  if (!ws.length) return [{ text: s, hit: false }];
  const re = new RegExp(`(${ws.map(esc).join('|')})`, 'gi');
  return s.split(re).filter((p) => p !== '').map((p) => ({ text: p, hit: ws.includes(p.toLowerCase()) }));
}

/** The value a setting shows: the staged edit if there is one, else what the engine has. */
export const currentOf = (key: string, saved: Values | null | undefined, draft: Values): unknown => (Object.prototype.hasOwnProperty.call(draft, key) ? draft[key] : saved?.[key]);

/** Differs from this machine's default. Unknown until the defaults are loaded. */
export const differsFromDefault = (item: Pick<SettingItem, 'key'>, value: unknown, defaults: Values | null | undefined): boolean => !!defaults && Object.prototype.hasOwnProperty.call(defaults, item.key) && !sameValue(value, defaults[item.key]);

/** Rows of the three-way diff: only settings that are staged, or not at their default. */
export interface DiffRow<I> { item: I; def: unknown; saved: unknown; current: unknown; staged: boolean; offDefault: boolean }
export function diffRows<I extends Pick<SettingItem, 'key'>>(items: readonly I[], defaults: Values | null | undefined, saved: Values | null | undefined, draft: Values): DiffRow<I>[] {
  const rows: DiffRow<I>[] = [];
  for (const item of items) {
    const cur = currentOf(item.key, saved, draft);
    const def = defaults && Object.prototype.hasOwnProperty.call(defaults, item.key) ? defaults[item.key] : undefined;
    const sv = saved?.[item.key];
    const staged = Object.prototype.hasOwnProperty.call(draft, item.key) && !sameValue(draft[item.key], sv);
    const offDefault = def !== undefined && !sameValue(cur, def);
    if (staged || offDefault) rows.push({ item, def, saved: sv, current: cur, staged, offDefault });
  }
  return rows;
}

const TYPE_CHECK: Partial<Record<string, (v: unknown) => boolean>> = {
  bool: (v) => typeof v === 'boolean',
  int: (v) => Number.isInteger(v),
  float: (v) => typeof v === 'number' && Number.isFinite(v),
  str: (v) => typeof v === 'string',
  list: (v) => Array.isArray(v),
  dict: (v) => v !== null && typeof v === 'object' && !Array.isArray(v),
};

/** '' when `value` is acceptable for the setting, else why not. `choices` is the setting's closed list, if any. */
export function invalidReason(item: Pick<SettingItem, 'type'>, value: unknown, choices?: readonly unknown[] | null): string {
  const check = TYPE_CHECK[item.type];
  if (check && !check(value)) return `expected ${item.type}`;
  if (choices && !choices.map(String).includes(String(value))) return `not one of ${choices.slice(0, 6).join(', ')}${choices.length > 6 ? '…' : ''}`;
  return '';
}

export const EXPORT_FORMAT = 'roop-ultimate-settings';

/** The file Export writes: only schema-listed UI settings, with the schema version for the import check. */
export function exportDoc(items: ReadonlyArray<Pick<SettingItem, 'key'>>, values: Values, schemaVersion?: number | null) {
  const settings: Values = {};
  for (const item of items) if (values[item.key] !== undefined) settings[item.key] = values[item.key];
  return { format: EXPORT_FORMAT, schema_version: schemaVersion ?? null, exported_at: new Date().toISOString(), settings };
}

/**
 * Validate an imported file against the schema and say what applying it would change.
 * Returns { error } for a file that is not a settings document, else
 * { changes: [{ item, from, to }], unchanged, rejected: [{ key, label, reason }], unknown: [key], note }.
 */
export interface ImportPlan<I> {
  changes: Array<{ item: I; from: unknown; to: unknown }>; unchanged: number; rejected: Array<{ key: string; label: string; reason: string }>; unknown: string[]; note: string;
  error?: undefined;
}
export function parseImport<I extends SettingItem>(text: string, items: readonly I[], current: (key: string) => unknown,
  choicesOf: (item: I) => readonly unknown[] | null | undefined, schemaVersion?: number | null): ImportPlan<I> | { error: string } {
  let doc: Values;
  try { doc = JSON.parse(text) as Values; } catch (e) { return { error: `Not valid JSON: ${messageOf(e)}` }; }
  if (doc === null || typeof doc !== 'object' || Array.isArray(doc)) return { error: 'Expected a JSON object of settings.' };
  if (doc.format !== undefined && doc.format !== EXPORT_FORMAT) return { error: `This file is “${doc.format}”, not a Roop Ultimate settings export.` };
  const body = doc.settings !== undefined ? doc.settings : doc;
  if (body === null || typeof body !== 'object' || Array.isArray(body)) return { error: '“settings” must be an object.' };
  const byKey = new Map(items.map((i) => [i.key, i]));
  const changes: ImportPlan<I>['changes'] = [];
  const rejected: ImportPlan<I>['rejected'] = [];
  const unknown: string[] = [];
  let unchanged = 0;
  for (const [key, value] of Object.entries(body)) {
    const item = byKey.get(key);
    if (!item) { unknown.push(key); continue; }
    const reason = invalidReason(item, value, choicesOf(item));
    if (reason) { rejected.push({ key, label: item.label, reason }); continue; }
    if (sameValue(current(key), value)) unchanged += 1;
    else changes.push({ item, from: current(key), to: value });
  }
  const note = doc.schema_version != null && schemaVersion != null && doc.schema_version !== schemaVersion
    ? `Exported from settings schema ${doc.schema_version}; this engine uses ${schemaVersion}. Settings it does not know are skipped.` : '';
  return { changes, unchanged, rejected, unknown, note };
}

/** A short, display-safe rendering of a setting value. */
export function showValue(v: unknown): string {
  if (v === undefined) return '—';
  if (v === true) return 'on';
  if (v === false) return 'off';
  if (v === null || v === '') return '—';
  if (typeof v === 'number') return Number.isInteger(v) ? String(v) : String(Math.round(v * 1000) / 1000);
  if (typeof v === 'string') return v;
  const s = JSON.stringify(v);
  return s.length > 60 ? `${s.slice(0, 57)}…` : s;
}
