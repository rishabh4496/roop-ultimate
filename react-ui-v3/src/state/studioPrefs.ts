// This client's own layout choices. They stay in this browser: app/settings.py is the engine's and is never written from here.
import { create } from 'zustand';
import { persist } from 'zustand/middleware';
import { clamp } from '../engine/models/prefs';

export const PANE_LIMITS = {
  left: { min: 220, max: 520, start: 288 },
  right: { min: 280, max: 640, start: 360 },
} as const;
export type PaneId = keyof typeof PANE_LIMITS;
const RECENT_TARGETS = 8;

interface Prefs {
  /** Widths in CSS px. */
  panes: Record<PaneId, number>;
  /** true = folded. */
  folds: Record<string, boolean>;
  /** The open inspector section; null = none. */
  section: string | null;
  /** Paths, newest first. */
  recentTargets: string[];
}
export interface StudioPrefs extends Prefs {
  setPane: (id: PaneId, px: number) => void;
  setFold: (id: string, folded: boolean) => void;
  setSection: (section: string | null) => void;
  addRecentTarget: (path: string) => void;
}

const START: Prefs = { panes: { left: PANE_LIMITS.left.start, right: PANE_LIMITS.right.start }, folds: {}, section: 'presets', recentTargets: [] };
const width = (id: PaneId, px: unknown): number =>
  (typeof px === 'number' && Number.isFinite(px) ? clamp(px, PANE_LIMITS[id].min, PANE_LIMITS[id].max) : PANE_LIMITS[id].start);

/** Whatever was stored, stale or hand-edited, as valid preferences. */
function valid(stored: unknown): Prefs {
  const s = (stored && typeof stored === 'object' ? stored : {}) as { [K in keyof Prefs]?: unknown };
  const panes = (s.panes && typeof s.panes === 'object' ? s.panes : {}) as Partial<Record<PaneId, unknown>>;
  const folds = s.folds && typeof s.folds === 'object' ? Object.entries(s.folds).filter((e): e is [string, boolean] => typeof e[1] === 'boolean') : [];
  return {
    panes: { left: width('left', panes.left), right: width('right', panes.right) },
    folds: Object.fromEntries(folds),
    section: typeof s.section === 'string' ? s.section : START.section,
    recentTargets: Array.isArray(s.recentTargets) ? s.recentTargets.filter((p): p is string => typeof p === 'string').slice(0, RECENT_TARGETS) : [],
  };
}

export const useStudioPrefs = create<StudioPrefs>()(persist((set) => ({
  ...START,
  setPane: (id, px) => set((s) => ({ panes: { ...s.panes, [id]: width(id, px) } })),
  setFold: (id, folded) => set((s) => ({ folds: { ...s.folds, [id]: folded } })),
  setSection: (section) => set({ section }),
  addRecentTarget: (path) => set((s) => ({ recentTargets: [path, ...s.recentTargets.filter((p) => p !== path)].slice(0, RECENT_TARGETS) })),
}), {
  name: 'roop.v3.studio',
  version: 1,
  partialize: ({ panes, folds, section, recentTargets }): Prefs => ({ panes, folds, section, recentTargets }),
  merge: (stored, current) => ({ ...current, ...valid(stored) }),
}));
