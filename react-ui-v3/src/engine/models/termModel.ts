// The terminal dock's pure logic: turning backend log lines into terminal lines, folding a polled
// tail into the dock's map without repeats, and the filter chips. No React, no DOM, so
// .render-check/unit-engine-models.ts drives it directly.
import { severityOf, type EngineLogLine, type Severity } from '../legacy';
import type { TermLine } from '@state/termFeed';

/** A line of the engine's log; `seq` is its number there. */
export interface EngineTermLine extends TermLine { seq: number | null }

export const ENGINE_CAP = 1000;
export const FILTERS = ['ALL', 'ENGINE', 'UI', 'WARN', 'ERROR', 'PERF'];
const LEVEL_OF_SEV: Record<Severity, TermLine['level']> = { ERROR: 'error', WARN: 'warn', PERF: 'perf', INFO: 'info' };

/** A backend `_log_lines` entry ({t, msg, seq, level, category}) as a terminal line. */
export function engineLine(l: EngineLogLine, now = Date.now()): EngineTermLine {
  const sev = severityOf(l);
  return {
    id: `en-${l.seq ?? `${l.t}-${l.msg}`}`,
    t: l.t || '',
    msg: String(l.msg ?? ''),
    level: LEVEL_OF_SEV[sev] || 'info',
    // Whole word: the column ellipsizes in CSS (a hard slice printed "performanc").
    src: String(l.category || 'engine').toLowerCase(),
    origin: 'engine',
    seq: Number.isFinite(l.seq) ? l.seq! : null,
    at: now,
  };
}

/**
 * Fold a polled tail into `map` (id -> line, insertion-ordered). The backend sends its whole
 * 250-line tail on every poll, so a line arrives many times and must be printed once. Evicts the
 * OLDEST lines past `cap`. Returns how many lines were new.
 */
export function foldEngineLog(map: Map<string, EngineTermLine>, log: ReadonlyArray<EngineLogLine | null> | null | undefined, cap = ENGINE_CAP, now = Date.now()): number {
  if (!Array.isArray(log) || !log.length) return 0;
  let added = 0;
  for (const l of log) {
    if (!l) continue;
    const line = engineLine(l, now);
    if (map.has(line.id)) continue;
    map.set(line.id, line);
    added += 1;
  }
  if (map.size > cap) {
    const drop = map.size - cap;
    let i = 0;
    for (const k of map.keys()) { if (i++ >= drop) break; map.delete(k); }
  }
  return added;
}

/** Every word of `find`, anywhere in the line's text or source. */
export const matchesText = (line: Pick<TermLine, 'src' | 'msg'>, find: string): boolean => {
  const hay = `${line.src} ${line.msg}`.toLowerCase();
  return find.toLowerCase().split(/\s+/).every((w) => hay.includes(w));
};

export function matchesFilter(line: Pick<TermLine, 'origin' | 'level'>, filter: string): boolean {
  switch (filter) {
    case 'ENGINE': return line.origin === 'engine';
    case 'UI': return line.origin === 'ui';
    case 'WARN': return line.level === 'warn';
    case 'ERROR': return line.level === 'error';
    case 'PERF': return line.level === 'perf';
    default: return true;
  }
}
