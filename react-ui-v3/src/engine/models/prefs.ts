import { useEffect, useState, type Dispatch, type SetStateAction } from 'react';

// The screens' persisted UI preferences, all under `roop.v3.*`. Storage may be unavailable and a stored
// value may be stale or hand-edited, so every read is guarded and validated; a bad value is the default.

const NS = 'roop.v3.';

export const clamp = (v: number, lo: number, hi: number): number => Math.min(hi, Math.max(lo, v));

export function readPref<T>(key: string, fallback: T, valid?: (value: unknown) => boolean): T {
  try {
    const raw = window.localStorage.getItem(NS + key);
    if (raw == null) return fallback;
    const value: unknown = JSON.parse(raw);
    return !valid || valid(value) ? value as T : fallback;
  } catch { return fallback; }
}

export function writePref(key: string, value: unknown): void {
  try { window.localStorage.setItem(NS + key, JSON.stringify(value)); } catch { /* storage blocked: the pref just does not persist */ }
}

export const oneOf = (...list: readonly unknown[]) => (v: unknown): boolean => list.includes(v);
export const numIn = (min: number, max: number) => (v: unknown): boolean => typeof v === 'number' && Number.isFinite(v) && v >= min && v <= max;
export const isObject = (v: unknown): boolean => v != null && typeof v === 'object' && !Array.isArray(v);
export const isArray = (v: unknown): boolean => Array.isArray(v);

/** A stored finite number, clamped into [lo, hi]. */
export const numPref = (key: string, fallback: number, lo: number, hi: number): number =>
  clamp(readPref(key, fallback, (v) => typeof v === 'number' && Number.isFinite(v)), lo, hi);

/** A stored value that must be one of `allowed`. */
export const enumPref = <T>(key: string, fallback: T, allowed: readonly T[]): T => readPref(key, fallback, (v) => allowed.includes(v as T));

export const boolPref = (key: string, fallback: boolean): boolean => readPref(key, fallback, (v) => typeof v === 'boolean');

/** useState that remembers its value across visits. */
export function usePref<T>(key: string, fallback: T, valid?: (value: unknown) => boolean): [T, Dispatch<SetStateAction<T>>] {
  const [value, setValue] = useState<T>(() => readPref(key, fallback, valid));
  useEffect(() => { writePref(key, value); }, [key, value]);
  return [value, setValue];
}
