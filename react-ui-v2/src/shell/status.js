// What the status bar (and the dock's Batch badge) reads that no other store carries: the batch
// queue's depth, and the system telemetry (GPU / VRAM / RAM) that 1.0's HUD polls from
// /api/system/telemetry. Both are plain GETs, quiet on failure, paused while the tab is hidden, and
// slow while idle; the telemetry poll runs only while the status bar is shown.
import { useEffect } from 'react';
import { create } from 'zustand';
import { getJSON } from '@engine/api';
import { setSystemTelemetry } from '@engine/store/telemetryStore';
import { jobState, RUNNABLE_STATES, ACTIVE_STATES } from '@engine/components/faceswap/useQueue';

export const useShellStatus = create(() => ({
  /** pending = jobs the queue would start, active = jobs in flight. `known` false until the first answer. */
  queue: { pending: 0, active: 0, total: 0, running: false, known: false },
}));

/** { pending, active, total, running } of a /api/queue snapshot. Pure. */
export function queueDepth(snap) {
  const jobs = Array.isArray(snap?.jobs) ? snap.jobs : [];
  return {
    pending: jobs.filter((j) => RUNNABLE_STATES.includes(jobState(j))).length,
    active: jobs.filter((j) => ACTIVE_STATES.includes(jobState(j))).length,
    total: jobs.length,
    running: !!snap?.running,
    known: true,
  };
}

function usePoll(fn, ms, enabled) {
  useEffect(() => {
    if (!enabled) return undefined;
    let alive = true;
    let busy = false;
    const tick = async () => {
      if (!alive || busy || document.hidden) return;
      busy = true;
      try { await fn(); } catch { /* the connection banner already says so */ } finally { busy = false; }
    };
    tick();
    const h = setInterval(tick, ms);
    const onVis = () => { if (!document.hidden) tick(); };
    document.addEventListener('visibilitychange', onVis);
    return () => { alive = false; clearInterval(h); document.removeEventListener('visibilitychange', onVis); };
  }, [fn, ms, enabled]);
}

const readQueue = async () => {
  const snap = await getJSON('/api/queue', { timeout: 8000 });
  const next = queueDepth(snap);
  const cur = useShellStatus.getState().queue;
  if (Object.keys(next).some((k) => next[k] !== cur[k])) useShellStatus.setState({ queue: next });
};
const readSystem = async () => { setSystemTelemetry(await getJSON('/api/system/telemetry', { timeout: 8000 })); };

/** Mount once (App). `processing` speeds the polls up; `telemetry` is whether the status bar shows GPU/RAM. */
export function useStatusPolls({ enabled, processing, telemetry }) {
  usePoll(readQueue, processing ? 3000 : 8000, enabled);
  usePoll(readSystem, processing ? 4000 : 10000, enabled && telemetry);
}
