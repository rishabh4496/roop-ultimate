import { useSyncExternalStore } from 'react';
import { isObject, readPref, writePref } from './prefs';

// Media duration of output videos. /api/output does not report it, so it is read from the file's own
// metadata (one hidden <video preload="metadata">, one at a time) and remembered by name+size+mtime in
// roop.v2.sa.dur so a revisit does not probe again. Probing is started only for what is on screen or
// when the gallery is sorted by duration.

const KEY = 'dur';
const MAX = 600;
let table = readPref(KEY, {}, isObject);
const listeners = new Set();
const pending = new Set();
let chain = Promise.resolve();

const keyOf = (f) => `${f.name}|${f.size}|${Math.round(f.mtime || 0)}`;
export const getDuration = (f) => { const v = table[keyOf(f)]; return typeof v === 'number' ? v : null; };

export function setDuration(f, seconds) {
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

const subscribe = (l) => { listeners.add(l); return () => listeners.delete(l); };
/** Re-renders when any duration is learned; read values with getDuration(file). */
export const useDurations = () => useSyncExternalStore(subscribe, () => table);

function probe(f) {
  return new Promise((resolve) => {
    const v = document.createElement('video');
    v.preload = 'metadata'; v.muted = true;
    let timer = 0;
    const done = () => { clearTimeout(timer); v.onloadedmetadata = null; v.onerror = null; v.removeAttribute('src'); v.load(); resolve(); };
    timer = setTimeout(done, 8000);
    v.onloadedmetadata = () => { setDuration(f, v.duration); done(); };
    v.onerror = done;
    v.src = f.url;
  });
}

export function probeDurations(files) {
  for (const f of files) {
    if (f.kind !== 'video' || getDuration(f) != null) continue;
    const k = keyOf(f);
    if (pending.has(k)) continue;
    pending.add(k);
    chain = chain.then(() => probe(f)).finally(() => pending.delete(k));
  }
}
