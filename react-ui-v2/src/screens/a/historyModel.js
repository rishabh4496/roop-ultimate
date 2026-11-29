// Pure helpers for the History screen: what a run record means, how the visible rows are filtered and
// sorted, the settings diff, and the CSV export. A run record (app/api.py _record_run_history) is
// {id, time (epoch s), outputs[], settings{}, duration_s, frames, fps, report?}; `report` is the stage
// telemetry summary and is absent on older runs, so anything read from it may be unknown (null).

import schema from '@schema';

/** History snapshots also contain request-specific media, selections and tool state. */
export function runSettings(settings) {
  return Object.fromEntries(Object.entries(settings || {}).filter(([key]) => Object.hasOwn(schema.settings, key)));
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
