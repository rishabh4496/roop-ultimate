import { create } from 'zustand';
import { sameValue } from './settingsModel';

// Settings edits that are staged but not saved yet. Module-level, so leaving the Settings screen and coming
// back keeps them (the save bar is still there); Save sends them to the engine, Discard drops them.
export const useDraft = create((set) => ({
  draft: {},
  saving: false,
  /** Stage `patch` against the saved values: a value equal to what is saved is not an edit. */
  stage: (patch, saved) => set((s) => {
    const draft = { ...s.draft };
    for (const [k, v] of Object.entries(patch)) {
      if (sameValue(v, saved?.[k])) delete draft[k]; else draft[k] = v;
    }
    return { draft };
  }),
  drop: (keys) => set((s) => {
    const draft = { ...s.draft };
    (Array.isArray(keys) ? keys : [keys]).forEach((k) => { delete draft[k]; });
    return { draft };
  }),
  clear: () => set({ draft: {} }),
}));
