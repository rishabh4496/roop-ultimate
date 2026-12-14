// The measured numbers of a finished render (app/roop/stage_telemetry.py `telemetry`). A value the
// engine did not measure shows as a dash, never as 0.
import React from 'react';

const FIELDS = [
  ['dropped_frames', 'Dropped frames', (v) => String(v), (v) => v > 0],
  ['fallback_count', 'Fallbacks', (v) => String(v), (v) => v > 0],
  ['average_fps', 'Average FPS', (v) => Number(v).toFixed(1), () => false],
  ['peak_vram_gb', 'Peak VRAM', (v) => `${Number(v).toFixed(1)} GB`, () => false],
];

export default function RunTelemetry({ telemetry, className = '' }) {
  if (!telemetry) return null;
  return (
    <dl className={`flex flex-wrap gap-x-3 gap-y-0.5 font-mono text-[10.5px] text-[var(--fg-faint)] ${className}`} data-testid="run-telemetry">
      {FIELDS.map(([key, label, format, warn]) => {
        const value = telemetry[key];
        const has = value !== null && value !== undefined;
        return (
          <div key={key} className="flex gap-1" data-testid={`telemetry-${key}`}>
            <dt>{label}</dt>
            <dd className={has && warn(value) ? 'text-[var(--warn)]' : 'text-[var(--fg)]'}>{has ? format(value) : '—'}</dd>
          </div>
        );
      })}
    </dl>
  );
}
