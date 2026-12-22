// React UI 2.0 - appearance and performance preferences of the shell, per browser.
//
// Presentation only (nothing here is an engine setting): UI density, UI scale, the Performance
// mode that drops every effect that competes with a render for the GPU, the navigation style and
// the status bar. Persisted under roop.v2.shell.*; every stored value is validated on load.
import { create } from 'zustand';

const KEY = 'roop.v2.shell.prefs';

export const DENSITIES = [
  { id: 'comfortable', label: 'Comfortable' },
  { id: 'compact', label: 'Compact' },
];
export const NAV_MODES = [
  { id: 'style', label: 'Follow the style' },
  { id: 'dock', label: 'Dock' },
  { id: 'rail', label: 'Side rail' },
  { id: 'hidden', label: 'Hidden' },
];
export const SCALE_MIN = 90;
export const SCALE_MAX = 125;
export const SCALE_STEP = 5;

export const DEFAULT_PREFS = {
  density: 'comfortable',
  uiScale: 100,
  performance: false,   // no horizon, grain, title sweep, backdrop blur, transitions or animation
  autoLite: false,      // the same, but only while a render runs
  nav: 'style',         // where the workstation style puts it, unless the user chose a place
  railCollapsed: null,  // the side rail shows icons only; null: as the style has it
  statusbar: true,
};

const clampScale = (v) => {
  const n = Number(v);
  if (!Number.isFinite(n)) return DEFAULT_PREFS.uiScale;
  return Math.min(SCALE_MAX, Math.max(SCALE_MIN, Math.round(n / SCALE_STEP) * SCALE_STEP));
};
const oneOf = (list, v, fallback) => (list.some((x) => x.id === v) ? v : fallback);
const flag = (v, fallback) => (typeof v === 'boolean' ? v : fallback);

/** Validate a stored (or patched) object into a complete, in-range prefs object. */
export function sanitize(raw) {
  const o = raw && typeof raw === 'object' ? raw : {};
  return {
    density: oneOf(DENSITIES, o.density, DEFAULT_PREFS.density),
    uiScale: clampScale(o.uiScale ?? DEFAULT_PREFS.uiScale),
    performance: flag(o.performance, DEFAULT_PREFS.performance),
    autoLite: flag(o.autoLite, DEFAULT_PREFS.autoLite),
    nav: oneOf(NAV_MODES, o.nav, DEFAULT_PREFS.nav),
    railCollapsed: flag(o.railCollapsed, DEFAULT_PREFS.railCollapsed),
    statusbar: flag(o.statusbar, DEFAULT_PREFS.statusbar),
  };
}

/** Before version 2 every save wrote the then defaults (dock, labels), so those two say nothing about what the user chose. */
export function migrate(o) {
  if (!o || typeof o !== 'object' || o.v === 2) return o;
  return { ...o, nav: o.nav === 'dock' ? 'style' : o.nav, railCollapsed: o.nav === 'rail' || o.railCollapsed ? o.railCollapsed : null };
}
function load() {
  try { return sanitize(migrate(JSON.parse(window.localStorage.getItem(KEY) || 'null'))); } catch { return { ...DEFAULT_PREFS }; }
}
function save(state) {
  try {
    const out = { v: 2 };
    Object.keys(DEFAULT_PREFS).forEach((k) => { out[k] = state[k]; });
    window.localStorage.setItem(KEY, JSON.stringify(out));
  } catch { /* blocked storage: the preference lasts for this session */ }
}

export const useShellPrefs = create((set, get) => ({
  ...load(),
  setPref: (patch) => { set(sanitize({ ...get(), ...patch })); save(get()); },
  togglePref: (key) => { set(sanitize({ ...get(), [key]: !get()[key] })); save(get()); },
  resetPrefs: () => { set({ ...DEFAULT_PREFS }); save(get()); },
}));

/** Where the navigation is and whether a rail shows icons only. A style's rail needs a wide window; a chosen one does not. */
export const navOf = ({ nav, railCollapsed }, style, wide) => ({
  nav: nav === 'style' ? (wide ? style.nav : 'dock') : nav,
  collapsed: railCollapsed ?? !!style.icons,
});

/**
 * True while effects must stay off: Performance mode, or "auto-lite" with a render running.
 * `processing` is passed in (not read from the run store) so the fx layer needs no engine import.
 */
export const useLite = (processing) => useShellPrefs((s) => s.performance || (s.autoLite && !!processing));
