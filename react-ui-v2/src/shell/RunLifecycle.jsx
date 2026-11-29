import { useEffect } from 'react';
import { useTelemetryStore, selectProg } from '@engine/store/telemetryStore';
import { useRun } from '../engine/run';

// Renders nothing. While a render runs: the tab title carries its progress ("62% - Roop Ultimate
// 2.0", "Paused 62% - ..."), and leaving or reloading the page asks first (the render lives in
// the engine, but its live view, the Stop button and its output do not survive a reload).

export const BASE_TITLE = 'Roop Ultimate 2.0';

/** The document title for a run state. Pure. */
export function titleFor({ processing, paused, percent }) {
  if (!processing) return BASE_TITLE;
  return `${paused ? 'Paused ' : ''}${percent}% - ${BASE_TITLE}`;
}

export default function RunLifecycle() {
  const processing = useRun((r) => !!r.progress.processing);
  const paused = useRun((r) => !!(r.progress.paused || r.progress.pause_requested));
  const percent = useTelemetryStore((s) => Math.round(selectProg(s) * 100));

  useEffect(() => {
    document.title = titleFor({ processing, paused, percent });
  }, [processing, paused, percent]);
  useEffect(() => () => { document.title = BASE_TITLE; }, []);

  useEffect(() => {
    if (!processing) return undefined;
    const onUnload = (e) => { e.preventDefault(); e.returnValue = ''; return ''; };
    window.addEventListener('beforeunload', onUnload);
    return () => window.removeEventListener('beforeunload', onUnload);
  }, [processing]);
  return null;
}
