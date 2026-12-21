// React UI 2.0 — the twelve workstation styles (presentation only). Every style renders the same
// controls and actions; the choice is per browser and never reaches the engine.
//
// The look of each style is its CSS block in styles/app.css (`[data-workstation="NN"]`): tokens for
// neutrals, geometry, type, motion and sheen. The accent stays the user's palette choice.
import { create } from 'zustand';

const KEY = 'roop.v2.workstation';

export const WORKSTATIONS = [
  { id: '01', name: 'Obsidian Reference' },
  { id: '02', name: 'Liquid Glass Spatial' },
  { id: '03', name: 'Industrial Hardware' },
  { id: '04', name: 'Swiss Broadcast Grid' },
  { id: '05', name: 'Cinema Colorist Theater' },
  { id: '06', name: 'Avionics HUD' },
  { id: '07', name: 'Machined Titanium' },
  { id: '08', name: 'Ceramic Daylight' },
  { id: '09', name: 'Modular Patch Rack' },
  { id: '10', name: 'Monolith Brutalist' },
  { id: '11', name: 'Sumi & Washi Zen Studio' },
  { id: '12', name: 'Kinetic Blueprint' },
];
export const DEFAULT_WORKSTATION = '01';

/** A stored or unknown id falls back to the default. */
export const sanitizeWorkstation = (v) => (WORKSTATIONS.some((w) => w.id === v) ? v : DEFAULT_WORKSTATION);

/** The neighbour in direction `dir` (+1 next, -1 previous), wrapping 12 -> 01 and 01 -> 12. */
export function stepWorkstation(id, dir) {
  const i = WORKSTATIONS.findIndex((w) => w.id === sanitizeWorkstation(id));
  return WORKSTATIONS[(i + dir + WORKSTATIONS.length) % WORKSTATIONS.length].id;
}

/** Writes the style onto <html>; the CSS keys every token off this one attribute. */
export function applyWorkstation(id) {
  document.documentElement.dataset.workstation = id;
}

function load() {
  try { return sanitizeWorkstation(window.localStorage.getItem(KEY)); } catch { return DEFAULT_WORKSTATION; }
}

applyWorkstation(load());

export const useWorkstation = create((set, get) => {
  // The curtain restarts on every change, so a superseded transition is cancelled, not queued.
  const commit = (id, dir) => {
    set({ id, dir });
    try { window.localStorage.setItem(KEY, id); } catch { /* blocked storage: the style lasts this session */ }
    const root = document.documentElement;
    applyWorkstation(id);
    root.dataset.wsDir = dir > 0 ? 'next' : 'prev';
    root.classList.remove('ws-curtain');
    void root.offsetWidth;
    root.classList.add('ws-curtain');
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
