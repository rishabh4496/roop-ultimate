import { useSyncExternalStore } from 'react';
import { isObject, readPref, writePref } from './prefs';

type Clip = { name: string; size: number; mtime?: number; kind?: string; url: string };

// Media duration of output videos. /api/output does not report it, so it is read from the file's own
// metadata (one hidden <video preload="metadata">, one at a time) and remembered by name+size+mtime in
// roop.v3.dur so a revisit does not probe again. Probing is started only for what is on screen or
// when the gallery is sorted by duration.

const KEY = 'dur';
const MAX = 600;
let table: Record<string, number> = readPref(KEY, {}, isObject);
const listeners = new Set<() => void>();
const pending = new Set<string>();
let chain: Promise<unknown> = Promise.resolve();

const keyOf = (f: Omit<Clip, 'url' | 'kind'>) => `${f.name}|${f.size}|${Math.round(f.mtime || 0)}`;
export const getDuration = (f: Omit<Clip, 'url' | 'kind'>): number | null => { const v = table[keyOf(f)]; return typeof v === 'number' ? v : null; };

export function setDuration(f: Omit<Clip, 'url' | 'kind'>, seconds: number): void {
  if (!Number.isFinite(seconds) || seconds <= 0) return;
  const k = keyOf(f);
  const v = Math.round(seconds * 1000) / 1000;
  if (table[k] === v) return;
  const next = { ...table, [k]: v };
  const keys = Object.keys(next);
  if (keys.length > MAX) keys.slice(0, keys.length - MAX).forEach((old) => { delete next[old]; });
  table = next;
  writePref(KEY, table);
  listeners.forEach((l) => l());
}

const subscribe = (l: () => void) => { listeners.add(l); return () => { listeners.delete(l); }; };
/** Re-renders when any duration is learned; read values with getDuration(file). */
export const useDurations = (): Record<string, number> => useSyncExternalStore(subscribe, () => table);

function probe(f: Clip) {
  return new Promise<void>((resolve) => {
    const v = document.createElement('video');
    v.preload = 'metadata'; v.muted = true;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const done = () => { clearTimeout(timer); v.onloadedmetadata = null; v.onerror = null; v.removeAttribute('src'); v.load(); resolve(); };
    timer = setTimeout(done, 8000);
    v.onloadedmetadata = () => { setDuration(f, v.duration); done(); };
    v.onerror = done;
    v.src = f.url;
  });
}

export function probeDurations(files: readonly Clip[]): void {
  for (const f of files) {
    if (f.kind !== 'video' || getDuration(f) != null) continue;
    const k = keyOf(f);
    if (pending.has(k)) continue;
    pending.add(k);
    chain = chain.then(() => probe(f)).finally(() => pending.delete(k));
  }
}
