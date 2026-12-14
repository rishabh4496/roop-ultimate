// Pure helpers for the History screen: what a run record means, how the visible rows are filtered and
// sorted, the settings diff, and the CSV export. A run record (app/api.py _record_run_history) is
// {id, time (epoch s), outputs[], settings{}, duration_s, frames, fps, report?}; `report` is the stage
// telemetry summary and is absent on older runs, so anything read from it may be unknown (null).

import schema from '@schema';

// A run records the swap REQUEST, which names some settings differently (engine/payload.js).
const REQUEST_NAMES = {
  enhancer: 'selected_enhancer', upscale: 'subsample_upscale', face_distance: 'max_face_distance',
  autorotate: 'autorotate_faces', clip_text: 'mask_clip_text',
};

const BOOL_WORDS = { true: true, false: false, 1: true, 0: false };

/** A recorded value as the type the schema gives its key today; undefined when it cannot be one. */
function coerce(type, value) {
  if (value === null || value === undefined) return undefined;
  if (type === 'float' || type === 'int') {
    const n = typeof value === 'boolean' || value === '' ? NaN : Number(value);
    if (!Number.isFinite(n)) return undefined;
    return type === 'int' ? Math.round(n) : n;
  }
  if (type === 'bool') return typeof value === 'boolean' ? value : BOOL_WORDS[String(value).toLowerCase()];
  if (type === 'str') return typeof value === 'object' ? undefined : String(value);
  if (type === 'list') return Array.isArray(value) ? value : undefined;
  if (type === 'dict') return typeof value === 'object' && !Array.isArray(value) ? value : undefined;
  return value;
}

/**
 * A history entry as this version reads it: older records lack fields, or hold them as another type.
 * Entries that are not objects are dropped (null).
 */
export function hydrateRun(e) {
  if (!e || typeof e !== 'object') return null;
  const object = (v) => (v && typeof v === 'object' && !Array.isArray(v) ? v : null);
  return {
    ...e,
    outputs: Array.isArray(e.outputs) ? e.outputs.filter((o) => typeof o === 'string' && o) : [],
    settings: object(e.settings) || {},
    report: object(e.report) || undefined,
  };
}

/** The run's Studio settings: schema keys only, with the request's own names mapped back. */
export function runSettings(settings) {
  const data = { ...settings };
  for (const [request, key] of Object.entries(REQUEST_NAMES)) {
    if (data[request] != null) data[key] = data[request];
  }
  // A value of the wrong type is left out: the engine refuses a whole patch for one bad key.
  return Object.fromEntries(Object.entries(data)
    .filter(([key]) => Object.hasOwn(schema.settings, key))
    .map(([key, value]) => [key, coerce(schema.settings[key].type, value)])
    .filter(([, value]) => value !== undefined));
}

/** Per-clip tool state a run carried besides its settings. */
export function runClipFx(settings) {
  const data = settings || {};
  const list = (v) => (Array.isArray(v) ? v : (() => { try { const p = JSON.parse(v || '[]'); return Array.isArray(p) ? p : []; } catch { return []; } })());
  const out = {};
  if (list(data.roto_polygons).length) out.roto = list(data.roto_polygons);
  if (list(data.identity_pins).length) out.pins = list(data.identity_pins);
  const timeline = data.clip_timeline;
  if (Array.isArray(timeline?.markers)) out.markers = timeline.markers;
  if (Array.isArray(timeline?.overrides)) out.overrides = timeline.overrides;
  if (timeline?.curves && typeof timeline.curves === 'object' && !Array.isArray(timeline.curves)) out.curves = timeline.curves;
  const audio = {};
  for (const key of ['override_audio_path', 'audio_offset_ms', 'mouth_custody_mode', 'lipsync_audio_path']) {
    if (data[key] != null) audio[key] = data[key];
  }
  return { fx: out, audio, blend: data.identity_blend || null };
}

/** Resolve saved source IDs against the current gallery, which may have been reordered. */
export function runSwapPairs(settings, { targetPersonIds, sourcesInfo }) {
  const saved = settings?.target_person_source_mapping;
  if (!saved || typeof saved !== 'object' || Array.isArray(saved)) return {};
  const people = new Set(targetPersonIds);
  return Object.fromEntries(Object.entries(saved).flatMap(([person, source]) => {
    if (!people.has(person)) return [];
    if (source === -1) return [[person, -1]];
    const index = sourcesInfo.findIndex(({ id }) => id === source);
    return index < 0 ? [] : [[person, index]];
  }));
}

export const SWAP_STAGE = 'STAGE_3_MAIN_SWAP';

export const timeOf = (e) => { const t = Number(e?.time); return Number.isFinite(t) ? (t > 1e12 ? t / 1000 : t) : 0; };
export const runName = (e) => e.target || (e.outputs || [])[0] || `run ${e.id}`;
const pos = (v) => { const n = Number(v); return Number.isFinite(n) && n > 0 ? n : null; };

export const facesSwapped = (e) => pos(e.report?.stages?.[SWAP_STAGE]?.faces_swapped);
/** Faces swapped per second of the swap stage's own wall clock (falls back to the whole run). */
export const facesPerSec = (e) => {
  const n = facesSwapped(e);
  const s = pos(e.report?.stages?.[SWAP_STAGE]?.wall_s) ?? pos(e.duration_s);
  return n && s ? n / s : null;
};
export const runStatus = (e) => (!e.report ? 'unverified' : e.report.ok === false ? 'problems' : 'verified');

export const METRICS = {
  time: (e) => timeOf(e),
  frames: (e) => pos(e.frames),
  fps: (e) => pos(e.fps),
  duration: (e) => pos(e.duration_s),
  faces: (e) => facesPerSec(e),
  model: (e) => (e.settings?.swap_model == null ? null : String(e.settings.swap_model)),
};

export function distinct(entries, key) {
  return Array.from(new Set(entries.map((e) => e.settings?.[key]).filter((v) => v != null && v !== '').map(String))).sort();
}

const startOfDay = (s) => { const d = new Date(`${s}T00:00:00`); return Number.isNaN(d.getTime()) ? null : d.getTime() / 1000; };
const endOfDay = (s) => { const d = new Date(`${s}T23:59:59.999`); return Number.isNaN(d.getTime()) ? null : d.getTime() / 1000; };

export function filterRuns(entries, f, pins) {
  const q = (f.query || '').trim().toLowerCase();
  const from = f.from ? startOfDay(f.from) : (f.since || null);
  const to = f.to ? endOfDay(f.to) : null;
  return entries.filter((e) => {
    const t = timeOf(e);
    if (from != null && t < from) return false;
    if (to != null && t > to) return false;
    if (f.model && String(e.settings?.swap_model) !== f.model) return false;
    if (f.enhancer && String(e.settings?.selected_enhancer) !== f.enhancer) return false;
    if (f.status === 'pinned' && !pins.has(e.id)) return false;
    if (f.status && f.status !== 'pinned' && runStatus(e) !== f.status) return false;
    if (q) {
      const hay = `${runName(e)} ${(e.outputs || []).join(' ')} ${e.settings?.swap_model ?? ''} ${e.settings?.selected_enhancer ?? ''}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });
}

/** Unknown values sort last in either direction. */
export function sortRuns(rows, { key, dir }) {
  const get = METRICS[key] || METRICS.time;
  const sign = dir === 'asc' ? 1 : -1;
  return rows.slice().sort((a, b) => {
    const x = get(a); const y = get(b);
    if (x == null && y == null) return timeOf(b) - timeOf(a);
    if (x == null) return 1;
    if (y == null) return -1;
    const c = typeof x === 'string' ? x.localeCompare(y) : x - y;
    return c ? c * sign : timeOf(b) - timeOf(a);
  });
}

const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
/** Keys whose values differ between two settings objects. */
export function diffSettings(a = {}, b = {}) {
  return Array.from(new Set([...Object.keys(a), ...Object.keys(b)])).filter((k) => !same(a[k], b[k])).sort();
}
export const show = (v) => (v === undefined ? '—' : typeof v === 'object' ? JSON.stringify(v) : String(v));

/** Percent change from a to b, or null when either is unknown / a is zero. */
export const delta = (a, b) => (a == null || b == null || a === 0 ? null : ((b - a) / a) * 100);

const csvCell = (v) => {
  const s = v == null ? '' : String(v);
  return /[",\r\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
};
export function toCsv(rows, pins) {
  const head = ['id', 'time', 'outputs', 'frames', 'fps', 'duration_s', 'faces_swapped', 'faces_per_s', 'swap_model', 'enhancer', 'status', 'pinned'];
  const lines = rows.map((e) => [
    e.id, timeOf(e) ? new Date(timeOf(e) * 1000).toISOString() : '', (e.outputs || []).join('; '), e.frames ?? '', e.fps ?? '', e.duration_s ?? '',
    facesSwapped(e) ?? '', facesPerSec(e) != null ? facesPerSec(e).toFixed(3) : '', e.settings?.swap_model ?? '', e.settings?.selected_enhancer ?? '',
    runStatus(e), pins.has(e.id) ? 'yes' : '',
  ].map(csvCell).join(','));
  return [head.join(','), ...lines].join('\r\n');
}
