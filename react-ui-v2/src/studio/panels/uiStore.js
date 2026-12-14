// How the Studio's side panels are laid out for this browser: which sections are open, the cast
// thumbnail size, recent target paths, and the control filter. Persisted under roop.v2.studio.*.
// Every stored value is validated; nothing read back is trusted.
import { create } from 'zustand';
import { FINE_TUNE, sectionLabels } from './fineTuneSpec';

const KEY = 'roop.v2.studio.ui';
export const THUMB_SIZES = ['sm', 'md', 'lg'];
const MAX_RECENT = 8;

/**
 * Sections, in on-screen order. `labels` are the control labels the filter searches (the right-hand
 * column's sections); `filterable: false` sections (the left column) are never hidden by the filter.
 */
export const SECTIONS = {
  cast: { title: 'Cast', filterable: false },
  targets: { title: 'Media', filterable: false },
  angles: { title: 'Capture angle', filterable: false },
  run: { title: 'Render', labels: ['Start render', 'Batch queue', 'Range In Out whole clip', 'Output format', 'Video codec', 'Video quality CRF', 'File name template', 'Notify when done', 'Pre-flight', 'Estimate', 'Suggest settings'] },
  people: { title: 'People', labels: ['Who gets swapped', 'Map all to selected source', 'Swap all', 'Leave all untouched', 'Scan', 'Capture faces', 'Group', 'Rename person', 'Merge'] },
  tools: { title: 'Tools', labels: ['Mask brush', 'Roto zones', 'Pins identity lock', 'Blend identities', 'Scene overrides', 'Parameter curves', 'Reference compare'] },
  pipeline: { title: 'Pipeline', labels: ['Swapper', 'Restorer', 'Mask', 'Detector', 'Swap resolution', 'Colour match', 'UltraMax Realism', 'Texture detail', 'Grain match', 'Local color transfer', 'Eye protection'] },
  look: { title: 'Look', labels: ['Blend', 'Identity distance', 'Mask feather', 'Sharpen', 'Detection threshold'] },
  grade: { title: 'Colour grade', labels: ['3D LUT (.cube)', 'Load .cube LUT', 'LUT strength', 'Temperature', 'Tint', 'Vibrance', 'Protect skin from vibrance', 'Lift (shadows)', 'Gamma (midtones)', 'Gain (highlights)', 'Bake into the render', 'Reset grade'], closed: true },
  // Stage 6 (panels/ATierPanel.jsx): the four A-tier presets and the expert accordions. Labels are listed here
  // rather than imported to keep this store free of the panel's imports.
  atier: { title: 'A-tier engine', labels: ['A-tier presets', 'Realtime Preview', 'A-Tier Cinema', 'Extreme Angle', 'Heavy Occlusion', 'Ultra Fast Batch', 'Detector fallback', 'Acquire distance', 'Hold distance', 'Occlusion grace frames', 'Multi-angle source', 'One-Euro', 'Bidirectional pre-pass smoothing', 'Optical-flow mask warp', 'Identity / shape blend', 'Extreme-yaw safeguard', 'DFM model', 'TensorRT precision', 'XSeg occlusion carve', 'Preserve hair', 'Preserve glasses', 'Erode / dilate', 'Edge blur', 'Border fade', 'Colour transfer', 'Laplacian pyramid blend', 'Lighting transfer', 'Film grain match', 'Motion-blur match', 'Restorer blend', 'Temporal residual lock', 'Eye priority', 'Mouth priority', 'Expression restorer', 'Second restorer', 'Pipeline position', 'Per-region RGB'] },
  audio: { title: 'Audio & mouth', labels: ['Mouth mode', 'Lip-sync model', 'External audio', 'Audio offset', 'Audio/Visual Co-articulation Mode', 'Mouth Cavity & Teeth Restoration (BiSeNet)', 'Jaw Co-articulation Strength'] },
  // React UI 1.0's Inspector groups (./fineTune.js). Closed until opened: seven long sections open at once
  // would push Pipeline and Look off the bottom of the column.
  ...Object.fromEntries(FINE_TUNE.map((s) => [s.id, { title: s.title, labels: sectionLabels(s), closed: true }])),
};
export const SECTION_IDS = Object.keys(SECTIONS);
export const FILTERABLE_IDS = SECTION_IDS.filter((id) => SECTIONS[id].filterable !== false);

/** Every word of `query` appears in `text` (case-insensitive). An empty query matches everything. */
export function matchText(query, text) {
  const words = String(query || '').toLowerCase().split(/\s+/).filter(Boolean);
  if (!words.length) return true;
  const hay = String(text || '').toLowerCase();
  return words.every((w) => hay.includes(w));
}

/** { any, titleMatch, labels } of section `id` for `query`; null when there is no query or the section is not filterable. */
export function sectionHits(query, id) {
  const s = SECTIONS[id];
  if (!s || s.filterable === false || !String(query || '').trim()) return null;
  const titleMatch = matchText(query, s.title);
  const labels = (s.labels || []).filter((l) => matchText(query, l));
  return { query, any: titleMatch || labels.length > 0, titleMatch, labels };
}

const read = () => {
  try {
    const o = JSON.parse(localStorage.getItem(KEY) || '{}') || {};
    const open = {};
    SECTION_IDS.forEach((id) => { if (typeof o.open?.[id] === 'boolean') open[id] = o.open[id]; });
    return {
      open,
      thumb: THUMB_SIZES.includes(o.thumb) ? o.thumb : 'md',
      recentPaths: Array.isArray(o.recentPaths) ? o.recentPaths.filter((p) => typeof p === 'string' && p && p.length < 500).slice(0, MAX_RECENT) : [],
    };
  } catch { return { open: {}, thumb: 'md', recentPaths: [] }; }
};
const write = (s) => { try { localStorage.setItem(KEY, JSON.stringify({ open: s.open, thumb: s.thumb, recentPaths: s.recentPaths })); } catch { /* storage unavailable */ } };

export const useStudioUi = create((set, get) => ({
  ...read(),
  filter: '',
  setFilter: (filter) => set({ filter }),
  toggle: (id) => { set((s) => ({ open: { ...s.open, [id]: !isOpen(s, id) } })); write(get()); },
  setAll: (open) => { set({ open: Object.fromEntries(SECTION_IDS.map((id) => [id, open])) }); write(get()); },
  setThumb: (thumb) => { if (THUMB_SIZES.includes(thumb)) { set({ thumb }); write(get()); } },
  pushRecentPath: (paths) => {
    const fresh = (paths || []).map((p) => String(p).trim()).filter(Boolean);
    if (!fresh.length) return;
    set((s) => ({ recentPaths: [...fresh, ...s.recentPaths.filter((p) => !fresh.includes(p))].slice(0, MAX_RECENT) }));
    write(get());
  },
  forgetRecentPath: (path) => { set((s) => ({ recentPaths: s.recentPaths.filter((p) => p !== path) })); write(get()); },
}));

/** Open state of section `id`: what was last chosen, else open (or closed, for a `closed` section). */
export const isOpen = (s, id) => (typeof s.open[id] === 'boolean' ? s.open[id] : !SECTIONS[id]?.closed);
