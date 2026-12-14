// Live round-trip of every Stage 6 A-tier control against a RUNNING backend.
//
//   node scripts/verify-atier-roundtrip.mjs [--base http://127.0.0.1:7860] [--token <api token>]
//
// For each control: POST /api/settings {key: probe}, GET /api/settings, compare; then POST the original values
// back. A key the engine silently ignores (save_settings skips unknown names) fails here. Also checks that the
// hysteresis guard refuses a hold tighter than the acquire distance, and that a preset patch saved as a profile
// comes back from /api/profiles unchanged (the profile list is restored afterwards).
import { loadRegistry } from './atier-export.mjs';

const arg = (name, d) => { const i = process.argv.indexOf(name); return i > 0 ? process.argv[i + 1] : d; };
const BASE = arg('--base', process.env.ROOP_API || 'http://127.0.0.1:7860').replace(/\/$/, '');
const TOKEN = arg('--token', process.env.ROOP_API_TOKEN || '');
const headers = { 'Content-Type': 'application/json', ...(TOKEN ? { Authorization: `Bearer ${TOKEN}` } : {}) };

async function call(method, path, body) {
  const res = await fetch(BASE + path, { method, headers, body: body === undefined ? undefined : JSON.stringify(body) });
  const text = await res.text();
  let json = null;
  try { json = JSON.parse(text); } catch { /* not json */ }
  return { status: res.status, json, text };
}

/** A value that differs from `cur` and is legal for `f`. */
function probe(f, cur) {
  if (f.kind === 'slider') {
    const span = f.max - f.min;
    let v = f.min + span * 0.37;
    if (f.integer) v = Math.round(v);
    else v = Math.round(v / f.step) * f.step;
    if (Math.abs(v - Number(cur)) < 1e-9) v = f.integer ? Math.round(f.min + span * 0.61) : f.min + Math.round((span * 0.61) / f.step) * f.step;
    return Number(v.toFixed(6));
  }
  if (f.kind === 'switch') {
    if (f.on === undefined) return !(cur === true);
    return String(cur) === String(f.on) ? f.off : f.on;
  }
  const opts = f.options.length > 1 ? f.options : ['None', 'GPEN 256'];
  return opts.find((o) => String(o) !== String(cur));
}
const same = (a, b) => (typeof a === 'number' || typeof b === 'number' ? Math.abs(Number(a) - Number(b)) < 1e-6 : String(a) === String(b));

const mod = await loadRegistry();
const fields = mod.FIELDS;
const before = await call('GET', '/api/settings');
if (before.status !== 200 || !before.json) { console.error(`GET /api/settings -> ${before.status}`); process.exit(2); }
const original = before.json;
const failures = [];
let ok = 0;
try {
  for (const f of fields) {
    if (!(f.key in original)) { failures.push(`${f.key}: not a backend setting (absent from GET /api/settings)`); continue; }
    // Keep the hysteresis valid while probing the two distances.
    const extra = f.key === 'max_face_distance' ? { track_hold_distance: 1.5 } : f.key === 'track_hold_distance' ? { max_face_distance: 0.2 } : {};
    const value = probe(f, original[f.key]);
    const post = await call('POST', '/api/settings', { ...extra, [f.key]: value });
    if (post.status !== 200) { failures.push(`${f.key}=${JSON.stringify(value)}: POST ${post.status} ${post.text.slice(0, 160)}`); continue; }
    const got = (await call('GET', '/api/settings')).json?.[f.key];
    if (!same(got, value)) failures.push(`${f.key}: wrote ${JSON.stringify(value)}, read back ${JSON.stringify(got)}`);
    else ok += 1;
  }
  const bad = await call('POST', '/api/settings', { max_face_distance: 0.9, track_hold_distance: 0.5 });
  if (bad.status !== 400) failures.push(`hysteresis: a hold (0.5) tighter than acquire (0.9) was accepted (${bad.status})`);

  const profilesBefore = (await call('GET', '/api/profiles')).json?.profiles ?? [];
  try {
    for (const p of mod.ATIER_PRESETS) {
      const name = `__stage6_roundtrip_${p.id}`;
      const saved = await call('POST', '/api/profiles', { profiles: [...profilesBefore, { name, settings: p.patch }] });
      if (saved.status !== 200) { failures.push(`profile ${p.id}: POST ${saved.status}`); continue; }
      const back = ((await call('GET', '/api/profiles')).json?.profiles ?? []).find((x) => x.name === name);
      const diff = Object.entries(p.patch).filter(([k, v]) => !same(back?.settings?.[k], v));
      if (diff.length) failures.push(`profile ${p.id}: ${diff.map(([k]) => k).join(', ')} did not round-trip`);
      else ok += 1;
    }
  } finally {
    await call('POST', '/api/profiles', { profiles: profilesBefore });
  }
} finally {
  const restore = Object.fromEntries(fields.filter((f) => f.key in original).map((f) => [f.key, original[f.key]]));
  const r = await call('POST', '/api/settings', restore);
  if (r.status !== 200) failures.push(`restore: POST ${r.status} ${r.text.slice(0, 160)}`);
}
console.log(`${ok} round-trips OK (${fields.length} controls + ${mod.ATIER_PRESETS.length} preset profiles) against ${BASE}`);
if (failures.length) {
  console.error(`${failures.length} FAILED:\n  ${failures.join('\n  ')}`);
  process.exit(1);
}
