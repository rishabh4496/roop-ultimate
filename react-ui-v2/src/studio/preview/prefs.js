import { create } from 'zustand';

// The viewport's persisted display preferences (localStorage `roop.v2.preview.prefs`). Everything read
// back is validated against the same table that supplies the defaults.

const KEY = 'roop.v2.preview.prefs';

export const ASPECTS = { '16:9': 16 / 9, '9:16': 9 / 16, '1:1': 1, '4:5': 4 / 5, '2.39:1': 2.39 };
export const BACKDROPS = ['void', 'checker', 'black', 'grey'];
export const FLICKER_HZ = [1, 2, 3];   // never more than three flashes a second (WCAG 2.3.1)
export const COMPARE_STYLES = ['wipe', 'blend', 'diff'];
export const LOUPE_ZOOMS = [3.5, 8];

const bool = (d) => ({ d, ok: (v) => typeof v === 'boolean' });
const oneOf = (d, list) => ({ d, ok: (v) => list.includes(v) });

const SCHEMA = {
  guidesOn: bool(true),
  thirds: bool(false),
  cross: bool(false),
  action: bool(false),
  title: bool(false),
  aspect: oneOf('off', ['off', ...Object.keys(ASPECTS)]),
  bg: oneOf('void', BACKDROPS),
  labels: bool(true),
  loupe: bool(false),
  loupeZoom: oneOf(3.5, LOUPE_ZOOMS),
  compare: oneOf('wipe', COMPARE_STYLES),
  blendPct: { d: 50, ok: (v) => Number.isFinite(v) && v >= 0 && v <= 100 },
  hud: bool(true),
  minimap: bool(true),
  orient: oneOf('v', ['v', 'h']),
  flickerHz: oneOf(2, FLICKER_HZ),
  scopes: bool(false),
  scopeKind: oneOf('parade', ['parade', 'luma', 'vector']),
  scopeSide: oneOf('swap', ['swap', 'orig']),
};

const defaults = () => Object.fromEntries(Object.entries(SCHEMA).map(([k, s]) => [k, s.d]));

function sanitize(raw) {
  const out = defaults();
  if (raw && typeof raw === 'object') for (const [k, s] of Object.entries(SCHEMA)) if (s.ok(raw[k])) out[k] = raw[k];
  return out;
}

function load() {
  try { return sanitize(JSON.parse(localStorage.getItem(KEY))); } catch { return defaults(); }
}

function save(prefs) {
  try { localStorage.setItem(KEY, JSON.stringify(prefs)); } catch { /* storage unavailable */ }
}

export const usePvPrefs = create((set, get) => ({
  ...load(),
  set: (patch) => {
    const { set: _s, toggle: _t, ...cur } = get();
    const next = sanitize({ ...cur, ...patch });
    save(next);
    set(next);
  },
  toggle: (key) => get().set({ [key]: !get()[key] }),
}));

/** True when at least one guide is switched on (the master switch aside). */
export const anyGuide = (p) => p.thirds || p.cross || p.action || p.title || p.aspect !== 'off';
