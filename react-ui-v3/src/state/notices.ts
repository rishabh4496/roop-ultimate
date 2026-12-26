// Short messages to the user. src/shell draws the live ones and the history; each is also a terminal line.
import { create } from 'zustand';
import { termLog, type TermLevel } from './termFeed';

export type NoticeType = 'success' | 'info' | 'warn' | 'error';
export interface Notice { id: string; message: string; type: NoticeType; at: number; read: boolean }
interface NoticeState { live: Notice[]; history: Notice[]; drop: (id: string) => void; markRead: () => void; clear: () => void }

const HISTORY = 100;
const LEVEL: Record<NoticeType, TermLevel> = { success: 'ok', info: 'info', warn: 'warn', error: 'error' };

export const useNotices = create<NoticeState>()((set) => ({
  live: [],
  history: [],
  drop: (id) => set((s) => ({ live: s.live.filter((n) => n.id !== id) })),
  markRead: () => set((s) => ({ history: s.history.map((n) => (n.read ? n : { ...n, read: true })) })),
  clear: () => set({ history: [] }),
}));

export function notify(message: unknown, type: NoticeType = 'success'): void {
  const n: Notice = { id: `${Date.now()}-${Math.random()}`, message: String(message), type, at: Date.now(), read: false };
  useNotices.setState((s) => ({ live: [...s.live, n].slice(-4), history: [n, ...s.history].slice(0, HISTORY) }));
  termLog(n.message, LEVEL[type], 'notice');
  setTimeout(() => useNotices.getState().drop(n.id), type === 'error' ? 7000 : 4200);
}
