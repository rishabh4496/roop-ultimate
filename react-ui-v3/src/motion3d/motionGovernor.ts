// Contract E: the one place that decides whether decorative motion may run. A render gets the whole GPU.
import { createStore } from 'zustand/vanilla';
import { transientStore } from '@state/transientStore';

export type MotionTier = 'cinematic' | 'balanced' | 'lite';
export interface MotionState { tier: MotionTier; reduced: boolean; hidden: boolean; rendering: boolean }

const KEY = 'roop.v3.motion';
const reducedQuery = () => window.matchMedia('(prefers-reduced-motion: reduce)');
const savedTier = (): MotionTier => {
  try { const v = localStorage.getItem(KEY); return v === 'cinematic' || v === 'lite' ? v : 'balanced'; } catch { return 'balanced'; }
};

/** Pure: may a decorative 3D loop tick? */
export const decorativeAllowed = (s: MotionState): boolean => !s.rendering && !s.hidden && !s.reduced && s.tier !== 'lite';
/** Pure: why the 3D is still, in words for the settings screen, or null while it runs. */
export function stillBecause(s: MotionState): string | null {
  if (s.rendering) return 'A render is running, so the GPU is left to it';
  if (s.reduced) return 'Your system asks for reduced motion';
  if (s.tier === 'lite') return 'Motion is set to Lite';
  return s.hidden ? 'The window is hidden' : null;
}

export const motionStore = createStore<MotionState>()(() => ({ tier: 'balanced', reduced: false, hidden: false, rendering: false }));

export function setMotionTier(tier: MotionTier): void {
  try { localStorage.setItem(KEY, tier); } catch { /* storage unavailable: this session only */ }
  motionStore.setState({ tier });
}

/** Call once at start-up. Returns the clean-up. */
export function startMotionGovernor(): () => void {
  const mq = reducedQuery();
  const sync = () => motionStore.setState({ tier: motionStore.getState().tier, reduced: mq.matches, hidden: document.hidden });
  motionStore.setState({ tier: savedTier(), rendering: transientStore.getState().renderActive });
  sync();
  mq.addEventListener('change', sync);
  document.addEventListener('visibilitychange', sync);
  const off = transientStore.subscribe((s, prev) => { if (s.renderActive !== prev.renderActive) motionStore.setState({ rendering: s.renderActive }); });
  const paint = (s: MotionState) => { document.documentElement.dataset.motion = s.reduced || s.tier === 'lite' ? 'lite' : s.rendering ? 'yield' : s.tier; };
  paint(motionStore.getState());
  const offPaint = motionStore.subscribe(paint);
  return () => { mq.removeEventListener('change', sync); document.removeEventListener('visibilitychange', sync); off(); offPaint(); };
}

/**
 * Run `tick` on animation frames only while decorative motion is allowed. When it stops, no frame is scheduled at all.
 * Every decorative loop goes through here, so `window.__ROOP_3D_TICKS__` counts all of them.
 */
export function governedLoop(tick: (dt: number, now: number) => void): () => void {
  let raf = 0;
  let last = 0;
  const frame = (now: number) => {
    raf = requestAnimationFrame(frame);
    const dt = last ? Math.min(0.1, (now - last) / 1000) : 0;
    last = now;
    if (window.__ROOP_3D_TICKS__ !== undefined) window.__ROOP_3D_TICKS__ += 1;
    tick(dt, now);
  };
  const apply = () => {
    const run = decorativeAllowed(motionStore.getState());
    if (run && !raf) { last = 0; raf = requestAnimationFrame(frame); }
    if (!run && raf) { cancelAnimationFrame(raf); raf = 0; }
  };
  apply();
  const off = motionStore.subscribe(apply);
  return () => { off(); if (raf) cancelAnimationFrame(raf); raf = 0; };
}

declare global { interface Window { __ROOP_3D_TICKS__?: number } }
