import React, { useEffect, useState } from 'react';
import { useRun } from '../engine/run';
import { Panel } from '../fx/effects';
import { frameRatio, elapsedSeconds } from './observatory';

const clock = (s) => {
  if (s == null) return 'not measured';
  const t = Math.floor(s);
  return `${Math.floor(t / 3600)}:${String(Math.floor((t % 3600) / 60)).padStart(2, '0')}:${String(t % 60).padStart(2, '0')}`;
};

// Render Observatory: the running job's own counters, each shown only when the engine supplies it.
// Elapsed time comes from the backend's started_at, so reloading the view does not reset it.
export default function RenderObservatory() {
  const p = useRun((s) => s.progress) || {};
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (!p.processing) return undefined;
    const id = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(id);
  }, [p.processing]);
  const fp = p.runtime?.frame_progress || {};
  const ratio = frameRatio({ done: fp.done, total: fp.total });
  const eta = Number.isFinite(Number(p.eta_s)) && Number(p.eta_s) >= 0 ? Number(p.eta_s) : null;
  const elapsed = elapsedSeconds(p.started_at, now);

  return (
    <Panel title="Render observatory" accent={p.processing ? 'running' : 'idle'} data-testid="render-observatory">
      <div className="grid grid-cols-2 gap-2 font-mono text-[12px] sm:grid-cols-4">
        <div><div className="text-[var(--fg-faint)]">stage</div><div className="text-white">{fp.stage || p.status_line || '—'}</div></div>
        <div><div className="text-[var(--fg-faint)]">frames</div><div className="text-white">{ratio == null ? 'unknown' : `${fp.done}/${fp.total}`}</div></div>
        <div><div className="text-[var(--fg-faint)]">elapsed</div><div className="text-white">{clock(elapsed)}</div></div>
        <div><div className="text-[var(--fg-faint)]">eta</div><div className="text-white">{clock(eta)}</div></div>
        <div><div className="text-[var(--fg-faint)]">provider</div><div className="text-white">{p.runtime?.provider || '—'}</div></div>
        <div><div className="text-[var(--fg-faint)]">precision</div><div className="text-white">{p.runtime?.precision || '—'}</div></div>
      </div>
      {ratio != null && <div className="bar mt-2" aria-label={`Frames ${Math.round(ratio * 100)}%`}><i style={{ width: `${ratio * 100}%` }} /></div>}
    </Panel>
  );
}
