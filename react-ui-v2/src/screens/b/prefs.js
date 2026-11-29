// ScreensB's persisted UI preferences, all under roop.v2.sb.*. Storage may be unavailable (private
// mode, blocked cookies), and a stored value is never trusted: every read is validated by the caller.
const NS = 'roop.v2.sb.';

export const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

export function readPref(key, fallback, valid = () => true) {
  try {
    const raw = window.localStorage.getItem(NS + key);
    if (raw == null) return fallback;
    const v = JSON.parse(raw);
    return valid(v) ? v : fallback;
  } catch { return fallback; }
}

export function writePref(key, value) {
  try { window.localStorage.setItem(NS + key, JSON.stringify(value)); } catch { /* storage unavailable: the preference lasts for this session only */ }
}

/** A stored finite number, clamped into [lo, hi]. */
export const numPref = (key, fallback, lo, hi) => clamp(readPref(key, fallback, (v) => typeof v === 'number' && Number.isFinite(v)), lo, hi);

/** A stored value that must be one of `allowed`. */
export const enumPref = (key, fallback, allowed) => readPref(key, fallback, (v) => allowed.includes(v));

export const boolPref = (key, fallback) => readPref(key, fallback, (v) => typeof v === 'boolean');
