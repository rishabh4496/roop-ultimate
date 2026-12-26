// What the monitors of a running render show, as data: the tracker's own report and the per-frame timing.
import { useEffect, useRef } from 'react';
import { create } from 'zustand';
import { subscribeThrottled, useTelemetryStore, type TelemetryState } from '../feeds';
import type { TrackingReport } from '../server';

const PEOPLE: Partial<Record<string, string>> = { tiny: 'SAM 2 tiny', small: 'SAM 2 small', unused: 'SAM 2 (not needed: nobody came close)', 'mask engine': 'SAM 2 (as mask engine)', failed: 'SAM 2 failed', off: 'off' };
const LOCK: Partial<Record<string, string>> = { on: 'on', off: 'off', failed: 'failed: faces stay as tracked' };

/** What the tracking stages of this job did, as [label, value] rows; the settings alone before they are done. */
export function trackingRows(data: Partial<TrackingReport> | null | undefined): Array<[label: string, value: string]> {
  const set = data?.settings || {};
  const classic = set.tracking_engine === 'classic';
  const rows: Array<[string, string]> = [['Tracker', classic ? 'classic' : `${set.tracking_engine || '—'} · ${set.tracking_speed_mode || '—'}`]];
  const job = data?.job;
  if (classic || !job) return rows;
  const n = (v: unknown) => Number(v || 0).toLocaleString();
  return [...rows,
    ['People followed by', `${PEOPLE[job.people!] || job.people || '—'}${job.people_frames ? `, ${n(job.people_frames)} frames` : ''}`],
    ['Hard spans tracked', job.points === 'off' || job.points === 'failed' ? `none (point tracking ${job.points === 'off' ? 'did not run' : 'failed'})` : `${n(job.hard_spans)} (${n(job.placed_by_points)} faces placed by points)`],
    ['Zero-flicker lock', job.lock === 'on' ? `on: ${n(job.smoothed)} of ${n(job.swapped_faces)} faces smoothed both ways` : LOCK[job.lock!] || '—'],
    ['Fading in or out', `${n(job.fading)} faces`],
    ['Somebody in front', `${n(job.cutouts)} faces`],
  ];
}

export const TIMING_STAGES = [
  { key: 'decode', label: 'Decode', where: 'CPU / NVDEC' },
  { key: 'detect', label: 'Detect', where: 'GPU' },
  { key: 'swap', label: 'Swap', where: 'GPU' },
  { key: 'mask', label: 'Mask', where: 'GPU' },
  { key: 'lipsync', label: 'Lip-sync', where: 'GPU' },
  { key: 'restore', label: 'Restore', where: 'GPU' },
  { key: 'blend', label: 'Blend', where: 'GPU / CPU' },
  { key: 'encode', label: 'Encode', where: 'NVENC / CPU' },
  { key: 'other', label: 'Other', where: '' },
] as const;
export type TimingKey = (typeof TIMING_STAGES)[number]['key'];
/** Milliseconds of thread time per frame, over one of the engine's trailing 10-second windows. */
export type TimingWindow = Partial<Record<TimingKey, number>>;
export interface TimingStat { key: TimingKey; label: string; where: string; n: number; now: number | null; min: number; avg: number; p95: number; max: number }
const MAX_WINDOWS = 400;

/** Each telemetry push's latency_ms, kept for the run and the report after it. */
export const useFrameTiming = create<{ windows: TimingWindow[]; startedAt: number }>(() => ({ windows: [], startedAt: 0 }));

export function pushWindow(windows: TimingWindow[], latency: Record<string, number | null> | null | undefined): TimingWindow[] {
  const row: TimingWindow = {};
  let any = false;
  for (const { key } of TIMING_STAGES) {
    const v = Number(latency?.[key]);
    if (Number.isFinite(v) && v > 0) { row[key] = v; any = true; }
  }
  if (!any) return windows;
  const last = windows[windows.length - 1];
  if (last && TIMING_STAGES.every(({ key }) => last[key] === row[key])) return windows;
  return [...windows, row].slice(-MAX_WINDOWS);
}

export function timingStats(windows: readonly TimingWindow[]): TimingStat[] {
  return TIMING_STAGES.flatMap((s) => {
    const vals = windows.map((w) => w[s.key]).filter((v): v is number => Number.isFinite(v)).sort((a, b) => a - b);
    if (!vals.length) return [];
    const avg = vals.reduce((a, b) => a + b, 0) / vals.length;
    return [{ ...s, n: vals.length, now: windows[windows.length - 1]![s.key] ?? null, min: vals[0]!, avg, p95: vals[Math.floor(0.95 * (vals.length - 1))]!, max: vals[vals.length - 1]! }];
  });
}

/** Collects windows while a render runs; mount once, always, so the report outlives the run. */
export function useCollectFrameTiming(processing: boolean): void {
  const was = useRef(false);
  useEffect(() => {
    if (processing && !was.current) useFrameTiming.setState({ windows: [], startedAt: Date.now() });
    was.current = processing;
  }, [processing]);
  useEffect(() => {
    if (!processing) return undefined;
    let last: unknown = null;
    const take = (s: TelemetryState) => {
      const lat = s.dashboard?.active ? s.dashboard.telemetry?.latency_ms : null;
      if (!lat || lat === last) return;
      last = lat;
      useFrameTiming.setState((st) => ({ windows: pushWindow(st.windows, lat) }));
    };
    take(useTelemetryStore.getState());
    return subscribeThrottled(take, 2);
  }, [processing]);
}

/** The timing of a render with the settings it ran with, for a JSON export. */
export function timingReport({ windows, startedAt, settings, summary, progress }: {
  windows: readonly TimingWindow[]; startedAt: number; settings?: object | null; summary?: unknown; progress?: { output?: unknown; error?: unknown } | null;
}) {
  return {
    app: 'roop-ultimate',
    kind: 'render-timing',
    exported_at: new Date().toISOString(),
    started_at: startedAt ? new Date(startedAt).toISOString() : null,
    basis: 'latency_ms per frame over the engine\'s trailing 10 s windows (terminal dashboard telemetry)',
    stage_ms: Object.fromEntries(timingStats(windows).map(({ key, n, min, avg, p95, max }) => [key, { windows: n, min, avg: Number(avg.toFixed(2)), p95, max }])),
    windows,
    summary: summary || null,
    output: progress?.output || null,
    error: progress?.error || null,
    settings: settings || {},
  };
}
