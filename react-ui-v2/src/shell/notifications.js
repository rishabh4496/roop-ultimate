// The notification history behind the bell in the top bar: every toast `notify` raises, newest
// last, bounded. Memory only (a reload starts a fresh session); toasts themselves are unchanged.
import { create } from 'zustand';

const CAP = 100;
const MERGE_MS = 5000; // an identical message inside this window counts up instead of repeating

export const LEVELS = ['error', 'warn', 'info', 'success'];
const levelOf = (type) => (type === 'warning' ? 'warn' : LEVELS.includes(type) ? type : 'info');

export const useNotifications = create((set) => ({
  items: [],   // { id, message, type, at, count, read }
  push: (message, type) => set((s) => {
    const level = levelOf(type);
    const now = Date.now();
    const text = String(message);
    const last = s.items[s.items.length - 1];
    if (last && last.message === text && last.type === level && now - last.at < MERGE_MS) {
      const merged = { ...last, at: now, count: last.count + 1, read: false };
      return { items: [...s.items.slice(0, -1), merged] };
    }
    const item = { id: `${now}-${Math.random().toString(36).slice(2, 8)}`, message: text, type: level, at: now, count: 1, read: false };
    return { items: [...s.items, item].slice(-CAP) };
  }),
  markAllRead: () => set((s) => (s.items.some((i) => !i.read) ? { items: s.items.map((i) => (i.read ? i : { ...i, read: true })) } : s)),
  remove: (id) => set((s) => ({ items: s.items.filter((i) => i.id !== id) })),
  clear: () => set({ items: [] }),
}));

/** "now", "42s", "7m", "3h", "2d" - how long ago `at` was. */
export function ago(at, now = Date.now()) {
  const s = Math.max(0, Math.round((now - at) / 1000));
  if (s < 5) return 'now';
  if (s < 60) return `${s}s`;
  const m = Math.round(s / 60);
  if (m < 60) return `${m}m`;
  const h = Math.round(m / 60);
  return h < 24 ? `${h}h` : `${Math.round(h / 24)}d`;
}
