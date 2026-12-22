// The Studio's sizes and folds, per workstation style: what is stored, what the window allows, and the presets.
// Pure (no React, no DOM) apart from the two localStorage calls.

export const FLAT = 44;                 // a folded side region: its rail
const GUT = 16, BAR = 36;               // splitter thickness; the layout bar with its margin
const MIN_L = 220, MAX_L = 520, MIN_R = 260, MAX_R = 560;
const MIN_LH = 140;                     // the cast region where it is sized by height
const CENTER_MIN = 420;                 // the picture never gets narrower than this
const TL_MIN = 156, TL_DEFAULT = 232, VIEW_MIN = 180, STAGES = 88;
export const SH_MIN = 200;              // stacked viewport height floor
const REVIEW_R = 480;

const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const NONE = { l: null, r: null, t: null, sh: null, lc: false, rc: false, tc: false };
export const defaultsOf = (w) => ({ ...NONE, ...w.folds });

// 01 keeps the key the Studio had before the styles had sizes of their own.
const keyOf = (w) => `roop.v2.layout.studio${w.id === '01' ? '' : `.${w.id}`}`;
// Stored values are never trusted: numbers are clamped, anything else falls back to the default.
const num = (v, a, b) => (typeof v === 'number' && Number.isFinite(v) ? Math.round(clamp(v, a, b)) : null);
export function loadLayout(w) {
  const base = defaultsOf(w);
  try {
    const o = JSON.parse(localStorage.getItem(keyOf(w)) || 'null');
    if (!o || typeof o !== 'object') return base;
    const flag = (k) => (typeof o[k] === 'boolean' ? o[k] : base[k]);
    return { l: num(o.l, w.l?.axis === 'y' ? MIN_LH : MIN_L, MAX_L), r: num(o.r, MIN_R, MAX_R), t: num(o.t, TL_MIN, 2000), sh: num(o.sh, SH_MIN, 4000), lc: flag('lc'), rc: flag('rc'), tc: flag('tc') };
  } catch { return base; }
}
export function saveLayout(w, st) {
  try { localStorage.setItem(keyOf(w), JSON.stringify(st)); } catch { /* storage unavailable: the sizes last this session */ }
}

/** Effective sizes in px, re-derived from the container (W x H) so a shrunk window never strands a region. */
export function solve(w, st, { W, H, big }) {
  const tall = w.l?.axis === 'y';
  const size = w.size || {};
  const room = w.overlay ? Infinity : W - CENTER_MIN - (tall ? 1 : 2) * GUT;
  const cap = (min, max, rest) => Math.max(min, Math.min(max, W * 0.45, rest));
  const wantL = st.l ?? size.l ?? (big ? 320 : 280);
  const wantR = st.r ?? size.r ?? (big ? 380 : 340);

  // What must stay free above and below a cast region that is sized by height.
  const rest = w.l?.over === 'r' ? GUT + 200 : BAR + VIEW_MIN + 2 * GUT + (st.tc ? 64 : TL_MIN);
  const minL = tall ? MIN_LH : MIN_L;
  const maxLH = Math.max(MIN_LH, Math.min(MAX_L, H - rest));
  const L = st.lc ? FLAT : Math.round(clamp(wantL, minL, tall ? maxLH : cap(MIN_L, MAX_L, room - (st.rc ? FLAT : MIN_R))));
  const wide = tall || w.overlay ? 0 : L;
  const R = st.rc ? FLAT : Math.round(clamp(wantR, MIN_R, cap(MIN_R, MAX_R, room - wide)));
  const maxL = Math.round(tall ? maxLH : cap(MIN_L, MAX_L, room - (w.overlay ? 0 : R)));
  const maxR = Math.round(cap(MIN_R, MAX_R, room - wide));
  const maxT = Math.max(TL_MIN, H - BAR - VIEW_MIN - GUT - (w.stages ? STAGES : 0) - (w.l?.over === 'tl' ? L + GUT : 0));
  const T = Math.round(clamp(st.t ?? size.t ?? TL_DEFAULT, TL_MIN, maxT));
  return { L, R, T, minL, maxL, minR: MIN_R, maxR, minT: TL_MIN, maxT };
}

// ── Presets
export const PRESETS = {
  default: null,
  focus: { lc: true, rc: true, tc: false },
  theater: { lc: true, rc: true, tc: true },
  review: { lc: true, rc: false, tc: false, r: REVIEW_R },
};
export const presetPatch = (w, name) => PRESETS[name] || { ...defaultsOf(w), sh: undefined };
export const sameFolds = (a, b) => !!a.lc === !!b.lc && !!a.rc === !!b.rc && !!a.tc === !!b.tc;
/** Whether the layout is this preset now. A style that starts folded is Default and Focus at once. */
export function isPreset(w, p, name) {
  if (name === 'default') return p.l == null && p.r == null && p.t == null && sameFolds(p, defaultsOf(w));
  return sameFolds(p, PRESETS[name]) && (name !== 'review' || p.r === REVIEW_R);
}
