// What the command palette and the shortcut sheet list. The shell registers its own at start-up; a screen adds its own while it
// is open with useCommands() and useShortcuts(). An action that cannot run is listed with the reason, never hidden.
import { useEffect } from 'react';
import { create } from 'zustand';
import { go } from './router';
import { rank, type Range } from './fuzzy';

export interface Command {
  id: string;
  label: string;
  group: string;
  run: () => void;
  keywords?: string[];
  /** The key that does the same, as key caps: "Alt 2". */
  hint?: string;
  /** A short word for what is true now: "on", "current". */
  state?: string;
  /** Why it cannot run now. */
  disabled?: string;
}
export interface ShortcutGroup { title: string; note?: string; items: { keys: string[]; label: string }[] }
export interface SettingEntry { key: string; label: string; section: string }
export interface PaletteItem { command: Command; ranges: Range[] }
export interface PaletteSection { title: string; items: PaletteItem[] }

// Lists stay separate so that taking one back restores what it had replaced.
export const useRegistry = create<{ commands: Command[][]; shortcuts: ShortcutGroup[][] }>()(() => ({ commands: [], shortcuts: [] }));

/** Add commands. Returns the function that takes them back. */
export function registerCommands(list: Command[]): () => void {
  useRegistry.setState((s) => ({ commands: [...s.commands, list] }));
  return () => useRegistry.setState((s) => ({ commands: s.commands.filter((l) => l !== list) }));
}
/** Add groups to the shortcut sheet. Returns the function that takes them back. */
export function registerShortcuts(list: ShortcutGroup[]): () => void {
  useRegistry.setState((s) => ({ shortcuts: [...s.shortcuts, list] }));
  return () => useRegistry.setState((s) => ({ shortcuts: s.shortcuts.filter((l) => l !== list) }));
}

/** List these commands while the calling screen is open. */
export function useCommands(list: Command[]): void { useEffect(() => registerCommands(list), [list]); }
/** List these keys in the shortcut sheet while the calling screen is open. */
export function useShortcuts(list: ShortcutGroup[]): void { useEffect(() => registerShortcuts(list), [list]); }

/** Everything registered. For the same id the newest wins. */
export const registeredCommands = (lists = useRegistry.getState().commands): Command[] => [...new Map(lists.flat().map((c) => [c.id, c])).values()];

const RECENT_KEY = 'roop.v3.recent';
export function recentCommands(): string[] {
  try {
    const saved: unknown = JSON.parse(localStorage.getItem(RECENT_KEY) ?? '[]');
    return Array.isArray(saved) ? saved.filter((x): x is string => typeof x === 'string') : [];
  } catch { return []; }
}
export function rememberCommand(id: string): void {
  try { localStorage.setItem(RECENT_KEY, JSON.stringify([id, ...recentCommands().filter((x) => x !== id)].slice(0, 5))); } catch { /* storage unavailable: no recent list */ }
}

/** The palette's list: recent and every group while the query is empty, the best groups first otherwise, settings at half weight. */
export function paletteSections(commands: Command[], query: string, recent: string[], settings: SettingEntry[]): PaletteSection[] {
  const needle = query.trim();
  const groups = new Map<string, (PaletteItem & { score: number })[]>();
  const add = (command: Command, ranges: Range[], score: number) => { groups.set(command.group, [...(groups.get(command.group) ?? []), { command, ranges, score }]); };
  for (const command of commands) { const m = rank(needle, command); if (m) add(command, m.ranges, m.score); }
  if (!needle) {
    const known = recent.flatMap((id) => commands.filter((c) => c.id === id)).map((command) => ({ command, ranges: [] }));
    return [...(known.length ? [{ title: 'Recent', items: known }] : []), ...[...groups].map(([title, items]) => ({ title, items }))];
  }
  if (needle.length > 1) {
    settings.flatMap((s) => { const m = rank(needle, { label: s.label, group: s.section, keywords: [s.key, 'setting'] }); return m ? [{ s, m }] : []; })
      .sort((a, b) => b.m.score - a.m.score).slice(0, 8)
      .forEach(({ s, m }) => add({ id: `setting:${s.key}`, group: 'Settings', label: s.label, state: s.section, run: () => go('settings', { q: s.key }) }, m.ranges, m.score * 0.5));
  }
  return [...groups].map(([title, items]) => ({ title, items: items.sort((a, b) => b.score - a.score) })).sort((a, b) => b.items[0].score - a.items[0].score);
}
