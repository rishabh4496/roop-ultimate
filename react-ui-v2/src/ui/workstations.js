// React UI 2.0 — the twelve workstation styles (presentation only). Every style renders the same controls and
// actions from the same components; the choice is per browser and never reaches the engine.
//
// A style is one descriptor here (where the Studio's regions go, where the navigation and status bars go, the typefaces,
// the motion) plus its block in styles/workstations.css (surfaces, corners, the look of each kind of control).
// The typefaces are ones the operating system already has, with the bundled Geist and JetBrains Mono behind them.
import { create } from 'zustand';

const KEY = 'roop.v2.workstation';

// The Studio as a CSS grid. Regions: l cast and media, r render and tools, bar layout bar, view picture, tl timeline,
// gy the timeline's splitter, g1 / g2 the splitters of l / r, st the S1-S4 strip. The style deck draws its
// thumbnails from the same maps, with smaller numbers in the variables.
const G = 'var(--lay-g, 16px)';
const V = 'minmax(var(--lay-vmin, 180px), 1fr)';
const C = 'minmax(0, 1fr)';
const [L, R] = ['var(--lay-l)', 'var(--lay-r)'];
const all = (a) => `"${Array(5).fill(a).join(' ')}" auto`;

const GEIST = "'Geist Variable'";
const JET = "'JetBrains Mono Variable'";

/**
 * l.axis    'y' when the cast region is sized by height; l.over names what shares its column
 * *.rev     the region sits after its splitter, so dragging towards it shrinks it
 * folds     what starts folded; size: default sizes in px; overlay: open side regions float over the picture
 * nav       where the navigation goes on a wide window unless the user chose a place; icons: without labels
 * ambient   the horizon effect may show behind it
 * motion    spring [mass, stiffness, damping] or { ms, ease }
 */
export const WORKSTATIONS = [
  { id: '01', name: 'Obsidian Reference', surface: 'matte neutral', control: 'crisp fader',
    grid: `"l g1 bar g2 r" auto "l g1 view g2 r" ${V} "l g1 gy g2 r" auto "l g1 tl g2 r" auto / ${L} ${G} ${C} ${G} ${R}`,
    r: { rev: true }, t: { rev: true }, nav: 'dock', ambient: true,
    fonts: { sans: GEIST, mono: JET }, motion: [1, 420, 32] },
  { id: '02', name: 'Liquid Glass Spatial', surface: 'translucent islands', control: 'segmented glass',
    grid: `"l g1 bar g2 r" auto "l g1 view g2 r" ${V} ${all('gy')} ${all('tl')} / ${L} ${G} ${C} ${G} ${R}`,
    r: { rev: true }, t: { rev: true }, nav: 'dock', ambient: true,
    fonts: { sans: `'Segoe UI Variable Display', 'SF Pro Display', ${GEIST}`, mono: JET }, motion: [1, 260, 22] },
  { id: '03', name: 'Industrial Hardware', surface: 'warm machined chassis', control: 'rotary dial',
    grid: `"bar g1 l g2 r" auto "view g1 l g2 r" ${V} "gy g1 l g2 r" auto "tl g1 l g2 r" auto / ${C} ${G} ${L} ${G} ${R}`,
    l: { rev: true }, r: { rev: true }, t: { rev: true }, nav: 'dock',
    fonts: { sans: `Bahnschrift, 'DIN Alternate', ${GEIST}`, mono: `Consolas, 'Cascadia Mono', ${JET}` }, motion: { ms: 90, ease: 'steps(3, end)' } },
  { id: '04', name: 'Swiss Broadcast Grid', surface: 'strict flat rows', control: 'sharp ruler',
    grid: `${all('tl')} ${all('gy')} ${all('bar')} "l g1 view g2 r" ${V} / ${L} ${G} ${C} ${G} ${R}`,
    r: { rev: true }, nav: 'rail', stretch: '75%',
    fonts: { sans: `Bahnschrift, 'Helvetica Neue', 'Arial Narrow', ${GEIST}`, mono: `Consolas, 'SF Mono', ${JET}`, title: 'Bahnschrift, \'Arial Narrow\', sans-serif' }, motion: { ms: 140, ease: 'linear' } },
  { id: '05', name: 'Cinema Colorist Theater', surface: 'neutral black theater', control: 'cinema transport',
    grid: `"l g1 view g2 r" ${V} ${all('gy')} ${all('tl')} ${all('bar')} / ${L} ${G} ${C} ${G} ${R}`,
    r: { rev: true }, t: { rev: true }, folds: { lc: true, rc: true }, nav: 'dock',
    fonts: { sans: `'Segoe UI', 'SF Pro Text', ${GEIST}`, mono: `Consolas, ${JET}` }, motion: [1, 180, 30] },
  { id: '06', name: 'Avionics HUD', surface: 'chamfered instrument', control: 'segmented meter',
    grid: `"bar g2 l" var(--lay-bar, 36px) "view g2 l" max(0px, calc(${L} - var(--lay-bar, 36px))) "view g2 g1" ${G} "view g2 r" ${C} "gy g2 r" auto "tl g2 r" auto / ${C} ${G} ${R}`,
    l: { axis: 'y', over: 'r' }, r: { rev: true }, t: { rev: true }, size: { l: 270 }, nav: 'rail', icons: true, stretch: '87.5%',
    fonts: { sans: `Bahnschrift, Eurostile, ${GEIST}`, mono: JET }, motion: { ms: 110, ease: 'cubic-bezier(0, 0, 0.2, 1)' } },
  { id: '07', name: 'Machined Titanium', surface: 'brushed slate', control: 'pill rail in a slot',
    grid: `"l g1 bar g2 r" auto "l g1 tl g2 r" auto "l g1 gy g2 r" auto "l g1 view g2 r" ${V} / ${L} ${G} ${C} ${G} ${R}`,
    r: { rev: true }, nav: 'rail',
    fonts: { sans: `'Century Gothic', 'Avenir Next', Futura, ${GEIST}`, mono: `'Cascadia Mono', ${JET}` }, motion: [1.4, 300, 34] },
  { id: '08', name: 'Ceramic Daylight', surface: 'daylight stone, charcoal cards', control: 'soft ceramic',
    grid: `"bar g2 r" auto "view g2 r" ${V} "gy g2 r" auto "tl g2 r" auto "g1 g2 r" ${G} "l g2 r" ${L} / ${C} ${G} ${R}`,
    l: { axis: 'y', rev: true, over: 'tl' }, r: { rev: true }, t: { rev: true }, size: { l: 190, t: 184 }, nav: 'dock',
    fonts: { sans: GEIST, mono: `Consolas, 'IBM Plex Mono', ${JET}`, title: "Georgia, 'Times New Roman', serif" }, motion: [1, 320, 28] },
  { id: '09', name: 'Modular Patch Rack', surface: 'racked modules', control: 'knurled fader',
    grid: `${all('st')} "r g2 bar g1 l" auto "r g2 view g1 l" ${V} "r g2 gy g1 l" auto "r g2 tl g1 l" auto / ${R} ${G} ${C} ${G} ${L}`,
    l: { rev: true }, t: { rev: true }, stages: true, nav: 'rail', icons: true,
    fonts: { sans: `'Cascadia Code', 'SF Mono', ${JET}`, mono: `'Cascadia Code', ${JET}` }, motion: { ms: 160, ease: 'cubic-bezier(0.3, 1.4, 0.6, 1)' } },
  { id: '10', name: 'Monolith Brutalist', surface: 'raw blocks, offset shadow', control: 'square block',
    grid: `"l g1 r g2 bar" auto "l g1 r g2 view" ${V} ${all('gy')} ${all('tl')} / ${L} ${G} ${R} ${G} ${C}`,
    t: { rev: true }, size: { r: 380 }, nav: 'rail',
    fonts: { sans: `Arial, Helvetica, ${GEIST}`, mono: `'Courier New', ${JET}`, title: "'Arial Black', Impact, sans-serif" }, motion: { ms: 70, ease: 'steps(1, end)' } },
  { id: '11', name: 'Sumi & Washi Zen Studio', surface: 'warm stone and ink', control: 'thin rule',
    grid: `"bar bar bar" auto "l view r" ${V} "l gy r" auto "l tl r" auto / var(--lay-flat, 44px) ${C} var(--lay-flat, 44px)`,
    r: { rev: true }, t: { rev: true }, folds: { lc: true, rc: true }, overlay: true, nav: 'dock',
    fonts: { sans: `'Palatino Linotype', 'Iowan Old Style', Palatino, serif`, mono: JET, title: "'Palatino Linotype', 'Iowan Old Style', serif" }, motion: { ms: 480, ease: 'cubic-bezier(0.1, 0.7, 0.1, 1)' } },
  { id: '12', name: 'Kinetic Blueprint', surface: 'drafting grid', control: 'vernier',
    grid: `"bar bar bar g2 r" auto "view view view g2 r" ${V} "gy gy gy g2 r" auto "l g1 tl g2 r" auto / ${L} ${G} ${C} ${G} ${R}`,
    r: { rev: true }, t: { rev: true }, size: { t: 264, l: 300 }, rulers: true, nav: 'rail', icons: true,
    fonts: { sans: `'Trebuchet MS', 'Gill Sans', ${GEIST}`, mono: `'Lucida Console', Menlo, ${JET}` }, motion: { ms: 220, ease: 'cubic-bezier(0.65, 0, 0.35, 1)' } },
];
export const DEFAULT_WORKSTATION = '01';

/** A stored or unknown id falls back to the default. */
export const sanitizeWorkstation = (v) => (WORKSTATIONS.some((w) => w.id === v) ? v : DEFAULT_WORKSTATION);
export const workstation = (id) => WORKSTATIONS.find((w) => w.id === id) || WORKSTATIONS[0];

/** The neighbour in direction `dir` (+1 next, -1 previous), wrapping 12 -> 01 and 01 -> 12. */
export function stepWorkstation(id, dir) {
  const i = WORKSTATIONS.findIndex((w) => w.id === sanitizeWorkstation(id));
  return WORKSTATIONS[(i + dir + WORKSTATIONS.length) % WORKSTATIONS.length].id;
}

/** A spring's step response as a CSS easing: { ease: 'linear(...)', ms }, cut when it stays within 1% (600 ms at most). */
export function springEase([m, k, c]) {
  const w = Math.sqrt(k / m);
  const z = c / (2 * Math.sqrt(k * m));
  const at = (t) => {
    if (z < 1) { const d = w * Math.sqrt(1 - z * z); return 1 - Math.exp(-z * w * t) * (Math.cos(d * t) + ((z * w) / d) * Math.sin(d * t)); }
    const q = Math.sqrt(Math.max(z * z - 1, 1e-6));
    const [a, b] = [-w * (z - q), -w * (z + q)];
    return 1 + (b * Math.exp(a * t) - a * Math.exp(b * t)) / (a - b);
  };
  let ms = 600;
  while (ms > 80 && Math.abs(1 - at((ms - 10) / 1000)) < 0.01) ms -= 10;
  const pts = Array.from({ length: 19 }, (_, i) => Number(at(((i + 1) / 20) * (ms / 1000)).toFixed(3)));
  return { ease: `linear(${[0, ...pts, 1].join(', ')})`, ms };
}

/** Writes the style onto <html>: the attribute the CSS keys off, and the descriptor's type and motion. */
export function applyWorkstation(id) {
  const w = workstation(id);
  const root = document.documentElement;
  const m = Array.isArray(w.motion) ? springEase(w.motion) : w.motion;
  root.dataset.workstation = w.id;
  const vars = {
    '--font-sans': `${w.fonts.sans}, 'Geist Variable', system-ui, sans-serif`,
    '--font-mono': `${w.fonts.mono}, ui-monospace, monospace`,
    '--font-title': w.fonts.title || 'var(--font-mono)',
    '--ws-stretch': w.stretch || '100%',
    '--ws-ease': m.ease,
    '--ws-dur': `${m.ms}ms`,
  };
  for (const [k, v] of Object.entries(vars)) root.style.setProperty(k, v);
}

function load() {
  try { return sanitizeWorkstation(window.localStorage.getItem(KEY)); } catch { return DEFAULT_WORKSTATION; }
}

applyWorkstation(load());

export const useWorkstation = create((set, get) => {
  // The curtain restarts on every change, so a superseded transition is cancelled, not queued.
  const commit = (id, dir) => {
    const held = document.activeElement;
    set({ id, dir });
    try { window.localStorage.setItem(KEY, id); } catch { /* blocked storage: the style lasts this session */ }
    const root = document.documentElement;
    applyWorkstation(id);
    root.dataset.wsDir = dir > 0 ? 'next' : 'prev';
    root.classList.remove('ws-curtain');
    void root.offsetWidth;
    root.classList.add('ws-curtain');
    // The dock and the rail are the same buttons in two places: focus on one moves to its twin.
    const twin = held?.dataset?.testid?.match(/^(dock|rail)-([a-z-]+)$/);
    if (twin) requestAnimationFrame(() => { if (!held.isConnected) document.querySelector(`[data-testid="${twin[1] === 'dock' ? 'rail' : 'dock'}-${twin[2]}"]`)?.focus(); });
  };
  return {
    id: load(),
    dir: 1,
    /** Navigation command: the sign is the command's, even when the move wraps. */
    go: (dir) => commit(stepWorkstation(get().id, dir), dir),
    /** Picking from the drawer: the sign is the order of the two styles. */
    choose: (id) => {
      const to = sanitizeWorkstation(id);
      const from = WORKSTATIONS.findIndex((w) => w.id === get().id);
      const dir = WORKSTATIONS.findIndex((w) => w.id === to) >= from ? 1 : -1;
      if (to !== get().id) commit(to, dir);
    },
  };
});
/** The descriptor of the style in use. */
export const useStyle = () => workstation(useWorkstation((s) => s.id));
