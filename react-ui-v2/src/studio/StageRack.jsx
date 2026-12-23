import React from 'react';
import { useTelemetryStore } from '@engine/store/telemetryStore';
import { STAGE_NAME, stageStatus } from './panels/stageStatus';

// Modular Patch Rack: the engine's four stages as modules side by side. It only shows what the engine reports: without a
// render every module is idle with an empty meter, and the patch lead is live only out of the stage that is running.
export default function StageRack() {
  const dashboard = useTelemetryStore((s) => s.dashboard);
  return (
    <ol className="lay-stages" aria-label="Pipeline stages" data-testid="stage-rack">
      {Object.keys(STAGE_NAME).map((id) => {
        const stage = dashboard?.active ? dashboard.stages?.[id] : null;
        const { pct, text } = stage?.state ? stageStatus(stage) : { pct: null, text: 'idle' };
        return (
          <li key={id} data-state={String(stage?.state || 'idle').toLowerCase()}>
            <span className="lay-stage-id" aria-hidden="true">{id}</span>
            <span className="lay-stage-name">{STAGE_NAME[id]}</span>
            <span className="lay-stage-text">{text}</span>
            <span className="lay-vu" aria-hidden="true"><i style={{ width: `${pct ?? 0}%` }} /></span>
          </li>
        );
      })}
    </ol>
  );
}
