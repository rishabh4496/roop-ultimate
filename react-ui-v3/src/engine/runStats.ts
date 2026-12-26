// What the render deck shows beyond the progress ring: a rolling fps trace and the opt-in
// "tell me when it is done" notification. Everything is read from telemetry React UI 1.0's store
// already carries (run.fps_now / fps, started_at); no field is invented.
import { create } from 'zustand';
import { useTelemetryStore } from './feeds';
import type { RunTelemetry } from './feeds';

const PREF_KEY = 'roop.v3.studio.run';
const readPrefs = () => {
  try { const o = JSON.parse(localStorage.getItem(PREF_KEY) || '{}') || {}; return { notifyDone: o.notifyDone === true }; } catch { return { notifyDone: false }; }
};

/** Opt-in for the browser Notification when a render ends (the toast is always shown). */
export const useRunPrefs = create<{ notifyDone: boolean; setNotifyDone: (on: boolean) => void }>()((set) => ({
  ...readPrefs(),
  setNotifyDone: (notifyDone) => {
    set({ notifyDone });
    try { localStorage.setItem(PREF_KEY, JSON.stringify({ notifyDone })); } catch { /* storage unavailable */ }
  },
}));

/**
 * Turn the opt-in on or off. Turning it on asks the browser for permission (it must come from a click);
 * a refusal leaves it off and says why. Returns the resulting state.
 */
export async function setNotifyOptIn(on: boolean): Promise<{ on: boolean; reason?: string }> {
  const { setNotifyDone } = useRunPrefs.getState();
  if (!on) { setNotifyDone(false); return { on: false }; }
  if (typeof Notification === 'undefined') return { on: false, reason: 'This browser has no notifications' };
  let permission = Notification.permission;
  if (permission === 'default') {
    try { permission = await Notification.requestPermission(); } catch { permission = 'denied'; }
  }
  if (permission !== 'granted') return { on: false, reason: 'The browser blocked notifications for this page' };
  setNotifyDone(true);
  return { on: true };
}

/** Show the browser notification for a finished / failed render, only if opted in and the page is not in front. */
export function announceRunEnd({ title, body }: { title: string; body: string }): boolean {
  if (!useRunPrefs.getState().notifyDone) return false;
  if (typeof Notification === 'undefined' || Notification.permission !== 'granted') return false;
  if (typeof document !== 'undefined' && !document.hidden && document.hasFocus()) return false;
  try { new Notification(title, { body, tag: 'roop-render' }); return true; } catch { return false; }
}

// ── The fps trace ────────────────────────────────────────────────────────────
export const MAX_SAMPLES = 120;
export interface FpsSample { t: number; v: number }

/** Append a reading to a trace (pure). Readings at most `gapMs` apart are dropped; the trace keeps the last MAX_SAMPLES. */
export function pushSample(samples: FpsSample[], value: number, now: number, gapMs = 1000): FpsSample[] {
  if (!(value > 0)) return samples;
  const last = samples[samples.length - 1];
  if (last && now - last.t < gapMs) return samples;
  return [...samples, { t: now, v: value }].slice(-MAX_SAMPLES);
}

/** { min, max, mean, last } of a trace; null when empty. */
export function summarise(samples: FpsSample[]): { min: number; max: number; mean: number; last: number } | null {
  if (!samples.length) return null;
  const values = samples.map((s) => s.v);
  return { min: Math.min(...values), max: Math.max(...values), mean: values.reduce((a, b) => a + b, 0) / values.length, last: values[values.length - 1] };
}

export const useRunStats = create<{ samples: FpsSample[] }>()(() => ({ samples: [] }));

let prevRun: RunTelemetry | null = null;
let runKey: number | null = null;
useTelemetryStore.subscribe((state) => {
  const run = state.run;
  if (run === prevRun) return;           // system / dashboard updates do not touch the trace
  prevRun = run;
  if (run.started_at !== runKey) {       // a new render starts a new trace
    runKey = run.started_at;
    if (useRunStats.getState().samples.length) useRunStats.setState({ samples: [] });
  }
  const value = Number(run.fps_now ?? run.fps);
  const before = useRunStats.getState().samples;
  const next = pushSample(before, value, Date.now());
  if (next !== before) useRunStats.setState({ samples: next });
});
