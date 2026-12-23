import React, { useEffect, useState } from 'react';
import { useTelemetryStore, selectRenderProgress } from '@engine/store/telemetryStore';
import { useRun } from '../engine/run';
import { STAGE_NAME, stageStatus } from '../studio/panels/stageStatus';
import { Panel } from '../fx/effects';
import { clock } from './a/format';
import { activity, elapsedSeconds, frameRatio } from './observatory';

// The render in progress, as the engine reports it, wherever it was started. Nothing is shown when nothing renders. When the engine
// goes quiet every number stops where it was and says how old it is.
export default function RenderObservatory() {
  const p = useRun((s) => s.progress);
  const online = useRun((s) => s.online);
  const heardAt = useRun((s) => s.heardAt);
  const dashboard = useTelemetryStore((s) => s.dashboard);
  const done = useTelemetryStore((s) => selectRenderProgress(s).done);
  const total = useTelemetryStore((s) => selectRenderProgress(s).total);
  const etaMs = useTelemetryStore((s) => selectRenderProgress(s).etaMs);
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (!p.processing || !online) return undefined;
    setNow(Date.now());
    const id = setInterval(() => { if (!document.hidden) setNow(Date.now()); }, 1000);
    return () => clearInterval(id);
  }, [p.processing, online]);
  if (!p.processing) return null;
  const stages = dashboard?.active ? dashboard.stages || {} : {};
  const ratio = frameRatio({ done, total });
  const slow = dashboard?.active ? dashboard.telemetry?.bottleneck : null;
  const known = (v) => (v && v !== 'UNKNOWN' ? v : 'unknown');
  const facts = [
    ['Frames in this step', ratio == null ? 'unknown' : `${done.toLocaleString()} of ${total.toLocaleString()}`],
    ['Running for', elapsedSeconds(p.started_at, now) == null ? 'unknown' : clock(elapsedSeconds(p.started_at, now))],
    ['Time left', etaMs > 0 && online ? `about ${clock(etaMs / 1000)}` : 'not measured'],
    ['Provider', known(p.runtime?.provider)],
    ['Precision', known(p.runtime?.precision)],
    slow?.label && ['Slowest part', `${slow.label}${Number.isFinite(slow.share_pct) ? ` ${Math.round(slow.share_pct)}%` : ''}`],
  ].filter(Boolean);

  return (
    <Panel title="Render observatory" accent={online ? activity(p, ratio, stages) : 'no answer'} data-testid="render-observatory">
      {!online && <p className="mb-2 text-[12px] text-[var(--warn)]" role="status">These numbers are old: the engine was last heard at {heardAt ? new Date(heardAt).toLocaleTimeString() : 'an unknown time'}. The render may still be running.</p>}
      <ol className="ob-stages" aria-label="Pipeline stages">
        {Object.entries(STAGE_NAME).map(([id, name]) => {
          const { pct, text } = stages[id]?.state ? stageStatus(stages[id]) : { pct: null, text: 'unknown' };
          return (
            <li key={id} data-state={String(stages[id]?.state || 'unknown').toLowerCase()}>
              <span><b>{id}</b> {name}</span><span>{text}</span>
              <span className="bar" aria-hidden="true"><i style={{ width: `${pct ?? 0}%` }} /></span>
            </li>
          );
        })}
      </ol>
      <dl className="mc-facts mt-3">{facts.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>
    </Panel>
  );
}
