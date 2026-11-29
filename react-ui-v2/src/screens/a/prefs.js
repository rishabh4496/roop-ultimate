import { useEffect, useState } from 'react';

// ScreensA's persisted UI preferences, all under `roop.v2.sa.*`. Storage may be unavailable and a stored
// value may be stale or hand-edited, so every read is guarded and validated; a bad value is the default.

const NS = 'roop.v2.sa.';

export function readPref(key, fallback, valid) {
  try {
    const raw = window.localStorage.getItem(NS + key);
    if (raw == null) return fallback;
    const value = JSON.parse(raw);
    return !valid || valid(value) ? value : fallback;
  } catch { return fallback; }
}

export function writePref(key, value) {
  try { window.localStorage.setItem(NS + key, JSON.stringify(value)); } catch { /* storage blocked: the pref just does not persist */ }
}

export const oneOf = (...list) => (v) => list.includes(v);
export const numIn = (min, max) => (v) => typeof v === 'number' && Number.isFinite(v) && v >= min && v <= max;
export const isObject = (v) => v != null && typeof v === 'object' && !Array.isArray(v);
export const isArray = (v) => Array.isArray(v);

/** useState that remembers its value across visits. */
export function usePref(key, fallback, valid) {
  const [value, setValue] = useState(() => readPref(key, fallback, valid));
  useEffect(() => { writePref(key, value); }, [key, value]);
  return [value, setValue];
}
