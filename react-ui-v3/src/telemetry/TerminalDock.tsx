import { useEffect, useMemo, useRef, useState } from 'react';
import { useVirtualizer } from '@tanstack/react-virtual';
import { countRender } from '@state/renderCounter';
import { clearTermLines, onTermLines, termLines, type TermLevel, type TermLine } from '@state/termFeed';
import { useRun } from '../engine/run';
import TelemetryHudCanvas from './TelemetryHudCanvas';
import './telemetry.css';

export interface TerminalDockProps { open: boolean; onClose: () => void }
type Filter = 'all' | 'info' | 'ok' | 'warn' | 'error' | 'cmd' | 'perf';
type RawLine = { t?: unknown; msg?: unknown; seq?: unknown; level?: unknown; category?: unknown };
type EngineSequence = { max: number; ignoredThrough: number; startedAt: number };
const LEVELS: TermLevel[] = ['info', 'ok', 'warn', 'error', 'cmd', 'perf'];
const levelOf = (value: unknown): TermLevel => LEVELS.includes(String(value).toLowerCase() as TermLevel) ? String(value).toLowerCase() as TermLevel : 'info';

function readEngineLines(value: unknown, target: Map<string, TermLine>, sequence: EngineSequence): void {
  if (value === null || typeof value !== 'object') return;
  const raw = value as Record<string, unknown>;
  if (!Array.isArray(raw.log)) return;
  const startedAt = typeof raw.started_at === 'number' && Number.isFinite(raw.started_at) ? raw.started_at : 0;
  if (startedAt && sequence.startedAt && startedAt !== sequence.startedAt) {
    sequence.max = 0;
    sequence.ignoredThrough = 0;
    target.clear();
  }
  if (startedAt) sequence.startedAt = startedAt;
  const responseMax = raw.log.reduce((max, item) => {
    if (item === null || typeof item !== 'object') return max;
    const seq = (item as RawLine).seq;
    return typeof seq === 'number' && Number.isFinite(seq) ? Math.max(max, seq) : max;
  }, 0);
  if (responseMax > 0) {
    if (sequence.max > responseMax) {
      sequence.ignoredThrough = 0;
      target.clear();
    }
    sequence.max = responseMax;
  } else if (raw.log.length === 0 && sequence.max > 0) {
    sequence.max = 0;
    sequence.ignoredThrough = 0;
    target.clear();
  }
  for (const item of raw.log) {
    if (item === null || typeof item !== 'object') continue;
    const row = item as RawLine;
    const seq = typeof row.seq === 'number' && Number.isFinite(row.seq) ? row.seq : null;
    if (seq !== null && seq <= sequence.ignoredThrough) continue;
    const msg = String(row.msg ?? '');
    const id = `engine-${seq ?? `${String(row.t ?? '')}-${msg}`}`;
    if (target.has(id)) continue;
    target.set(id, { id, t: String(row.t ?? ''), msg, level: levelOf(row.level), src: String(row.category ?? 'engine').toLowerCase(), origin: 'engine', at: Date.now() });
  }
  while (target.size > 1000) { const oldest = target.keys().next().value as string | undefined; if (!oldest) break; target.delete(oldest); }
}

export default function TerminalDock({ open, onClose }: TerminalDockProps) {
  countRender('TerminalDock');
  const [height, setHeight] = useState(340);
  const [lines, setLines] = useState<TermLine[]>(termLines);
  const [filter, setFilter] = useState<Filter>('all');
  const [query, setQuery] = useState('');
  const [follow, setFollow] = useState(true);
  const [paused, setPaused] = useState(false);
  const scrollRef = useRef<HTMLDivElement>(null);
  const uiRef = useRef<TermLine[]>(termLines());
  const engineRef = useRef(new Map<string, TermLine>());
  const engineSequence = useRef<EngineSequence>({ max: 0, ignoredThrough: 0, startedAt: 0 });
  const dirtyRef = useRef(true);
  const resizeRef = useRef<{ y: number; height: number } | null>(null);

  useEffect(() => {
    if (!open) return undefined;
    const unsub = onTermLines((next) => { uiRef.current = next; dirtyRef.current = true; });
    const flush = window.setInterval(() => {
      if (paused || !dirtyRef.current) return;
      dirtyRef.current = false;
      setLines([...uiRef.current, ...engineRef.current.values()].sort((a, b) => a.at - b.at));
    }, 250);
    readEngineLines(useRun.getState().progress, engineRef.current, engineSequence.current);
    dirtyRef.current = true;
    const unsubRun = useRun.subscribe((state, previous) => {
      if (state.progress.log === previous.progress.log && state.progress.started_at === previous.progress.started_at) return;
      readEngineLines(state.progress, engineRef.current, engineSequence.current);
      dirtyRef.current = true;
    });
    return () => { unsub(); unsubRun(); window.clearInterval(flush); };
  }, [open, paused]);

  const shown = useMemo(() => lines.filter((line) => (filter === 'all' || line.level === filter) &&
    (!query || `${line.src} ${line.msg}`.toLowerCase().includes(query.toLowerCase().trim()))), [lines, filter, query]);
  // oxlint-disable-next-line react/incompatible-library -- virtualizer's imperative scroll API is used only by this host.
  const virtualizer = useVirtualizer({ count: shown.length, getScrollElement: () => scrollRef.current, estimateSize: () => 24, overscan: 10 });
  useEffect(() => {
    if (follow && shown.length) virtualizer.scrollToIndex(shown.length - 1, { align: 'end' });
  }, [shown.length, follow, virtualizer]);

  useEffect(() => {
    const move = (event: PointerEvent) => {
      const resize = resizeRef.current;
      if (resize) setHeight(Math.max(140, Math.min(620, resize.height + resize.y - event.clientY)));
    };
    const up = () => { resizeRef.current = null; };
    window.addEventListener('pointermove', move);
    window.addEventListener('pointerup', up);
    return () => { window.removeEventListener('pointermove', move); window.removeEventListener('pointerup', up); };
  }, []);

  if (!open) return null;
  return (
    <section className="terminal-dock" style={{ height }} aria-label="Activity terminal">
      {/* oxlint-disable-next-line jsx-a11y/no-noninteractive-tabindex -- keyboard focus is required for this resize separator. */}
      <div className="terminal-resize" role="separator" aria-label="Resize terminal" aria-orientation="horizontal" tabIndex={0}
        onPointerDown={(event) => { resizeRef.current = { y: event.clientY, height }; event.currentTarget.setPointerCapture(event.pointerId); }}
        onKeyDown={(event) => { if (event.key === 'ArrowUp' || event.key === 'ArrowDown') { event.preventDefault(); setHeight((old) => Math.max(140, Math.min(620, old + (event.key === 'ArrowUp' ? 12 : -12)))); } }} />
      <header className="terminal-toolbar">
        <strong>Activity</strong>
        <label>Level <select value={filter} onChange={(event) => setFilter(event.target.value as Filter)}>
          <option value="all">All</option>{LEVELS.map((level) => <option key={level} value={level}>{level}</option>)}
        </select></label>
        <input aria-label="Search activity log" type="search" placeholder="Find in log" value={query} onChange={(event) => setQuery(event.target.value)} />
        <button type="button" aria-pressed={follow} onClick={() => setFollow((value) => !value)}>{follow ? 'Following' : 'Follow'}</button>
        <button type="button" aria-pressed={paused} onClick={() => setPaused((value) => !value)}>{paused ? 'Resume' : 'Pause'}</button>
        <button type="button" onClick={() => { clearTermLines(); engineSequence.current.ignoredThrough = engineSequence.current.max; engineRef.current.clear(); uiRef.current = []; dirtyRef.current = true; }}>Clear</button>
        <button type="button" onClick={() => { void navigator.clipboard?.writeText(shown.map((line) => `${line.t} [${line.level}] ${line.src}: ${line.msg}`).join('\n')).catch(() => undefined); }}>Copy</button>
        <button type="button" aria-label="Close activity terminal" onClick={onClose}>Close</button>
      </header>
      <TelemetryHudCanvas />
      <div className="terminal-lines" ref={scrollRef} role="log" aria-label="Engine and interface activity">
        <div className="terminal-virtual" style={{ height: virtualizer.getTotalSize() }}>
          {virtualizer.getVirtualItems().map((item) => {
            const line = shown[item.index];
            return <div key={line.id} className={`terminal-line terminal-${line.level}`} style={{ transform: `translateY(${item.start}px)` }} data-index={item.index} ref={virtualizer.measureElement}>
              <time>{line.t}</time><span className="terminal-level">{line.level}</span><span className="terminal-source">{line.src}</span><span className="terminal-message">{line.msg}</span>
            </div>;
          })}
        </div>
        {!shown.length && <p className="terminal-empty">No activity matches this filter.</p>}
      </div>
    </section>
  );
}
