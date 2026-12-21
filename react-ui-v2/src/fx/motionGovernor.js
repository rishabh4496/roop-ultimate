// The motion governor: which motion mode is in effect right now.
//
// Requested: Signature (the full look), Studio Quiet (no ambient canvas, no decorative loops) or
// Instant (no motion at all). The OS reduced-motion setting always wins. A running render or
// engine compile drops Signature to Quiet for as long as it lasts, so the GPU stays with the
// render. The effective mode is written to <html data-motion> for the CSS to read.
import { useEffect } from 'react';
import { useFxStore, prefersReducedMotion } from './fxStore';
import { useTelemetryStore } from '@engine/store/telemetryStore';

export const MOTION_MODES = [
  { id: 'signature', label: 'Signature' },
  { id: 'quiet', label: 'Studio Quiet' },
  { id: 'instant', label: 'Instant' },
];

/** Pure: the mode in effect. Unknown requests are Signature. */
export function effectiveMotion(requested, { reduced, renderActive }) {
  if (reduced || requested === 'instant') return 'instant';
  if (requested === 'quiet' || renderActive) return 'quiet';
  return 'signature';
}

export function useEffectiveMotion() {
  const requested = useFxStore((s) => s.motionMode);
  const renderActive = useTelemetryStore((s) => (s.run?.engine_state || 'IDLE') !== 'IDLE');
  const mode = effectiveMotion(requested, { reduced: prefersReducedMotion(), renderActive });
  useEffect(() => { document.documentElement.dataset.motion = mode; }, [mode]);
  return mode;
}
