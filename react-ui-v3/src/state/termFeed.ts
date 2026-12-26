// What the CLIENT did (navigation, notices, connection changes), as terminal lines. The engine's half is the rolling log in
// /api/progress, which the terminal merges in by `seq`. Bounded, and kept from before the terminal first opens.
export type TermLevel = 'info' | 'ok' | 'warn' | 'error' | 'cmd' | 'perf';
export interface TermLine { id: string; t: string; msg: string; level: TermLevel; src: string; origin: 'ui' | 'engine'; at: number }

const CAP = 400;
let seq = 0;
let lines: TermLine[] = [];
const listeners = new Set<(lines: TermLine[]) => void>();
const emit = () => listeners.forEach((fn) => { try { fn(lines); } catch { /* a listener's failure is its own */ } });

/** `src` names the subsystem ("ui", "nav", "net"). */
export function termLog(msg: unknown, level: TermLevel = 'info', src = 'ui'): TermLine {
  const line: TermLine = { id: `ui-${++seq}`, t: new Date().toTimeString().slice(0, 8), msg: String(msg), level, src, origin: 'ui', at: Date.now() };
  lines = [...lines.slice(-(CAP - 1)), line];
  emit();
  return line;
}
export const termLines = () => lines;
export function onTermLines(fn: (lines: TermLine[]) => void): () => void { listeners.add(fn); return () => { listeners.delete(fn); }; }
export function clearTermLines(): void { lines = []; emit(); }
