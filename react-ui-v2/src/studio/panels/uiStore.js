// How the Studio's side panels are laid out for this browser: which sections are open, the cast
// thumbnail size, recent target paths, and the control filter. Persisted under roop.v2.studio.*.
// Every stored value is validated; nothing read back is trusted.
import { create } from 'zustand';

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
  audio: { title: 'Audio & mouth', labels: ['Mouth mode', 'Lip-sync model', 'External audio', 'Audio offset'] },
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
  toggle: (id) => { set((s) => ({ open: { ...s.open, [id]: s.open[id] === false } })); write(get()); },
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

/** Open state of section `id` (sections are open until closed). */
export const isOpen = (s, id) => s.open[id] !== false;
