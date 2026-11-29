// The user's named presets (a saved pipeline + look setup).
//
// Stored where React UI 1.0 stores its "profiles": the engine's own list (GET / POST /api/profiles,
// profiles.json on disk: [{ name, settings }]), mirrored in this browser (roop.v2.studio.presets) so
// it works offline. Both clients therefore see each other's presets; a preset saved here carries only
// the pipeline + look keys (presets.js PRESET_KEYS), and applying any preset writes only those keys.
// POST /api/profiles replaces the whole list, so every write merges with the engine's current list
// first: a preset saved in 1.0 is never dropped by a save here.
import { create } from 'zustand';
import { getJSON, postJSON } from '@engine/api';
import { sanitizePresets, cleanName, uniqueName, pick, presetsToFile, presetsFromFile } from './presets';
import { notify } from '../ui/controls';

const KEY = 'roop.v2.studio.presets';
const readLocal = () => { try { return sanitizePresets(JSON.parse(localStorage.getItem(KEY) || '[]')); } catch { return []; } };
const writeLocal = (list) => { try { localStorage.setItem(KEY, JSON.stringify(list)); } catch { /* storage unavailable: engine copy only */ } };

/** Union by name; on a clash the newer `ts` wins (ties go to `b`). */
export function mergePresets(a, b) {
  const map = new Map(sanitizePresets(a).map((p) => [p.name, p]));
  sanitizePresets(b).forEach((p) => { const cur = map.get(p.name); if (!cur || p.ts >= cur.ts) map.set(p.name, p); });
  return Array.from(map.values());
}

let chain = Promise.resolve();
/** Write through to the engine: merge its list with ours, apply `mutate`, POST. Serialised; offline just warns once. */
function pushToEngine(mutate) {
  const run = async () => {
    try {
      const res = await getJSON('/api/profiles');
      const base = mergePresets(Array.isArray(res?.profiles) ? res.profiles : [], usePresets.getState().list);
      await postJSON('/api/profiles', { profiles: mutate(base) });
      usePresets.setState({ synced: true });
    } catch {
      if (usePresets.getState().synced !== false) notify('Saved in this browser only: the engine could not store the preset list', 'warn');
      usePresets.setState({ synced: false });
    }
  };
  chain = chain.then(run, run);
  return chain;
}

export const usePresets = create((set, get) => ({
  list: readLocal(),
  loaded: false,
  synced: null,                 // null = not tried, true / false = last engine write

  load: async () => {
    if (get().loaded) return;
    set({ loaded: true });
    try {
      const res = await getJSON('/api/profiles');
      const merged = mergePresets(res?.profiles, get().list);
      set({ list: merged, synced: true });
      writeLocal(merged);
    } catch { set({ synced: false }); }
  },
  /** Save `settings` (reduced to the preset keys) as `name`; an existing name is replaced. Returns the name used. */
  save: (name, settings) => {
    const clean = cleanName(name);
    if (!clean) return null;
    const entry = { name: clean, settings: pick(settings), ts: Date.now() };
    const list = [...get().list.filter((p) => p.name !== clean), entry];
    set({ list }); writeLocal(list);
    pushToEngine((base) => [...base.filter((p) => p.name !== clean), entry]);
    return clean;
  },
  remove: (name) => {
    const list = get().list.filter((p) => p.name !== name);
    set({ list }); writeLocal(list);
    pushToEngine((base) => base.filter((p) => p.name !== name));
  },
  /** Rename `name` to `next` (made unique). Returns the new name, or null. */
  rename: (name, next) => {
    const cur = get().list.find((p) => p.name === name);
    const clean = cleanName(next);
    if (!cur || !clean || clean === name) return null;
    const unique = uniqueName(clean, get().list.map((p) => p.name));
    const entry = { ...cur, name: unique, ts: Date.now() };
    const list = get().list.map((p) => (p.name === name ? entry : p));
    set({ list }); writeLocal(list);
    pushToEngine((base) => [...base.filter((p) => p.name !== name && p.name !== unique), entry]);
    return unique;
  },
  /** Merge presets from a file's text (throws a readable Error). Returns how many were read. */
  importText: (text) => {
    const incoming = presetsFromFile(text).map((p) => ({ ...p, settings: pick(p.settings), ts: Date.now() }));
    const names = new Set(incoming.map((p) => p.name));
    const list = [...get().list.filter((p) => !names.has(p.name)), ...incoming];
    set({ list }); writeLocal(list);
    pushToEngine((base) => [...base.filter((p) => !names.has(p.name)), ...incoming]);
    return incoming.length;
  },
  exportText: () => presetsToFile(get().list),
}));
