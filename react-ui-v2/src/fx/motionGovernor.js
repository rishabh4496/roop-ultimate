// The motion governor: the one place that decides how much the interface may move right now, and why.
//
// Requested: Signature (the full look), Studio Quiet (no ambient canvas, no decorative loops) or Instant (no motion at all).
// The OS reduced-motion setting always wins. While the engine works, Signature drops to Quiet so the GPU stays with the render,
// and it comes back only after the engine has been known to be idle for RECOVER_MS. It changes the look and nothing else: no
// engine setting, no request. The result is on <html> for the CSS (data-motion, .is-rendering) and in the style drawer in words.
import { useEffect, useLayoutEffect, useState } from 'react';
import { create } from 'zustand';
import { useTelemetryStore } from '@engine/store/telemetryStore';
import { useRun } from '../engine/run';
import { useMedia } from '../ui/Split';
import { useFxStore } from './fxStore';

export const MOTION_MODES = [
  { id: 'signature', label: 'Signature' },
  { id: 'quiet', label: 'Studio Quiet' },
  { id: 'instant', label: 'Instant' },
];
export const RECOVER_MS = 3000;

/** Pure: the mode in effect, and why it is not the one asked for (null when it is). `busy` is a reason in words, or null. */
export function governed(requested, { reduced = false, lite = false, busy = null } = {}) {
  if (requested === 'instant') return { mode: 'instant', why: null };
  if (reduced) return { mode: 'instant', why: 'Your system asks for reduced motion' };
  if (requested === 'quiet') return { mode: 'quiet', why: null };
  const why = busy || (lite ? 'Performance mode is on' : null);
  return { mode: why ? 'quiet' : 'signature', why };
}

/** Pure: what the engine is doing, in words, or null when it is known to be idle. An engine that went silent while busy still counts as busy. */
export function busyWith({ processing, engineState, online, held }) {
  if (!online) return processing || held ? 'The engine stopped answering during a render' : null;
  if (processing) return 'A render is running';
  return (engineState || 'IDLE') !== 'IDLE' ? 'The engine is preparing a model' : null;
}

const useGovernor = create(() => ({ mode: 'signature', why: null }));
export const useEffectiveMotion = () => useGovernor((s) => s.mode);
export const useMotionReason = () => useGovernor((s) => s.why);

/** Mount once (App). Returns the mode in effect. */
export function useMotionGovernor(lite) {
  const requested = useFxStore((s) => s.motionMode);
  const reduced = useMedia('(prefers-reduced-motion: reduce)');
  const processing = useRun((r) => !!r.progress.processing);
  const online = useRun((r) => r.online);
  const engineState = useTelemetryStore((s) => s.run?.engine_state);
  const [held, setHeld] = useState(null);
  const now = busyWith({ processing, engineState, online, held: !!held });

  useEffect(() => {
    if (now) { setHeld(now); return undefined; }
    const t = setTimeout(() => setHeld(null), RECOVER_MS);
    return () => clearTimeout(t);
  }, [now]);

  const busy = now || held;
  const { mode, why } = governed(requested, { reduced, lite, busy });
  useLayoutEffect(() => {
    useGovernor.setState({ mode, why });
    document.documentElement.dataset.motion = mode;
    document.documentElement.classList.toggle('is-rendering', !!busy);
  }, [mode, why, busy]);
  return mode;
}
