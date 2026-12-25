import React, { useEffect, useRef, useState, useSyncExternalStore } from 'react';
import { create } from 'zustand';
import { Download } from 'lucide-react';
import { getJSON } from '@engine/api';
import { useTelemetryStore } from '@engine/store/telemetryStore';
import { subscribeThrottled } from '@engine/store/liveSubscribe';
import { CONVENTION, hudModel } from '@engine/components/faceswap/headPoseModel';
import { useRun } from '../../engine/run';
import { useStudio } from '../../engine/studio';

// React UI 1.0's render monitors (LiveProcessingPeek, HeadPoseHud, DiagnosticsPanel's stage breakdown,
// FrameFlamegraph), reading only what the engine measures:
//   GET /api/live_frame?seq=      the last frame the pipeline published (JPEG, 204 before the first one).
//                                 Keyed on live_seq, so it refetches only when there is a newer frame.
//                                 Fetching marks the frame as watched, which raises publishing from one
//                                 per 3 s to two per second (3.7 ms of encode each at 1080p, roop/live_preview.py).
//   GET /api/trajectory/pose      yaw / pitch / roll from the Stage 2 trajectory cache, at most twice a second.
//   GET /api/trajectory/tracking  which tracker ran on this job, its hard stretches and the flicker lock, every 4 s.
//   GET /api/system/profile       per-stage wall time, only when the engine runs with ROOP_PROFILE=1.
//   dashboard.telemetry.latency_ms  the per-frame split over the engine's trailing 10 s window.
// 1.0's flamegraph showed made-up timings (DEFAULT_LATENCY_MS) whenever no sample had arrived; this does not.

export const LIVE_SEQ_OF = (p, run) => Math.max(Number(p?.live_seq) || 0, Number(p?.runtime?.frame_progress?.live_seq) || 0, Number(run?.live_seq) || 0);

const onVisibility = (cb) => { document.addEventListener('visibilitychange', cb); return () => document.removeEventListener('visibilitychange', cb); };
const useVisible = () => useSyncExternalStore(onVisibility, () => !document.hidden);

/** The newest frame the render published, double-buffered so a refetch never blanks the picture. */
export function LivePeek() {
  const pollSeq = useRun((s) => LIVE_SEQ_OF(s.progress, null));
  const sockSeq = useTelemetryStore((s) => Number(s.run.live_seq) || 0);
  const paused = useRun((s) => !!(s.progress.paused || s.progress.pause_requested));
  const seq = Math.max(pollSeq, sockSeq);
  const [shown, setShown] = useState({ src: '', size: '' });
  const [state, setState] = useState('waiting');
  const visible = useVisible();
  useEffect(() => {
    if (!visible) return undefined;   // a hidden tab fetches no pictures; the newest one is fetched when it shows again
    let alive = true;
    const src = `/api/live_frame?seq=${seq}`;
    const img = new Image();
    img.onload = () => { if (alive) { setShown({ src, size: `${img.naturalWidth}×${img.naturalHeight}` }); setState('live'); } };
    // 204 (nothing published yet) lands here too: keep the last picture.
    img.onerror = () => { if (alive) setState((s) => (s === 'live' ? 'live' : 'waiting')); };
    img.src = src;
    return () => { alive = false; img.onload = null; img.onerror = null; };
  }, [seq, visible]);
  return (
    <figure className="st-peek" data-testid="run-peek" data-state={shown.src ? state : 'waiting'}>
      {shown.src
        ? <img src={shown.src} alt="The frame the render finished most recently" data-testid="run-peek-img" />
        : <div className="st-peek-empty">waiting for the first finished frame…</div>}
      {shown.src && <span className={`st-peek-badge ${paused ? 'is-paused' : ''}`}>{paused ? 'paused' : 'live'}</span>}
      {shown.src && <figcaption>{shown.size} · frame #{seq}</figcaption>}
    </figure>
  );
}

const frameOf = (state) => Math.max(0, Math.floor(Number(state.run.current_frame) || 0));
const keep = (next) => (prev) => (JSON.stringify(prev) === JSON.stringify(next) ? prev : next);

/** Head pose of each tracked face near the frame being rendered (1.0's HeadPoseHud). */
export function HeadPose() {
  const [payload, setPayload] = useState(undefined);
  useEffect(() => {
    let cancelled = false;
    let asked = null;
    // The frame being rendered: the socket's counter, else the poll's. Read at most twice a second,
    // and asked only when it moved, so a stalled run costs no requests.
    const tick = () => {
      if (document.hidden) return;
      // /api/progress carries the count only under runtime.frame_progress (checked on a live render 2026-12-11).
      const pr = useRun.getState().progress;
      const frame = frameOf(useTelemetryStore.getState()) || Math.max(0, Math.floor(Number(pr.runtime?.frame_progress?.done ?? pr.current_frame) || 0));
      if (frame === asked) return;
      asked = frame;
      getJSON(`/api/trajectory/pose?frame=${frame}`, { timeout: 5000 })
        .then((p) => { if (!cancelled) setPayload(keep(p)); })
        .catch(() => { if (!cancelled) setPayload(keep({ available: false, reason: 'The trajectory could not be read.' })); });
    };
    tick();
    const h = setInterval(tick, 500);
    return () => { cancelled = true; clearInterval(h); };
  }, []);
  const model = hudModel(payload, { active: true });
  return (
    <div className="st-pose" data-testid="head-pose-hud" data-status={model.status}>
      <div className="st-mon-cap">{model.caption}</div>
      {model.faces.map((f) => (
        <div key={f.track} className="st-pose-face" data-testid="head-pose-face">
          <div className="flex items-baseline justify-between text-[11px]"><span className="font-semibold text-white">{f.label}</span>{f.note && <span className="text-[var(--warn)]">{f.note}</span>}</div>
          <div className="grid grid-cols-3 gap-2">
            {f.dials.map((d) => (
              <div key={d.name} data-dial={d.name}>
                <div className="flex justify-between font-mono text-[10.5px]"><span className="text-[var(--fg-dim)]">{d.label}</span><span className="tnum text-white">{d.text}</span></div>
                <div className="st-pose-bar" aria-hidden="true"><b />{d.pct != null && <i style={{ left: `${d.pct}%` }} />}</div>
              </div>
            ))}
          </div>
        </div>
      ))}
      {model.status === 'live' && <div className="st-mon-cap">{CONVENTION}</div>}
    </div>
  );
}

const PEOPLE = { tiny: 'SAM 2 tiny', small: 'SAM 2 small', unused: 'SAM 2 (not needed: nobody came close)', 'mask engine': 'SAM 2 (as mask engine)', failed: 'SAM 2 failed', off: 'off' };
const HEAD = { missing: 'its file is not in the models folder: 2D Classic was used', failed: 'failed: 2D Classic was used' };
const LOCK = { on: 'on', off: 'off', failed: 'failed: faces stay as tracked' };

/** What the tracking stages of this job did, as [label, value] rows; the settings alone before they are done. */
export function trackingRows(data) {
  const set = data?.settings || {};
  const classic = set.tracking_engine === 'classic';
  const rows = [['Tracker', classic ? 'classic' : `${set.tracking_engine || '—'} · ${set.tracking_speed_mode || '—'}`]];
  const job = data?.job;
  const n = (v) => Number(v || 0).toLocaleString();
  if (job?.geometry) rows.push(['3D head', job.geometry === 'on' ? `on: ${n(job.heads)} faces` : HEAD[job.geometry] || '—']);
  if (classic || !job) return rows;
  return [...rows,
    ['People followed by', `${PEOPLE[job.people] || job.people || '—'}${job.people_frames ? `, ${n(job.people_frames)} frames` : ''}`],
    ['Hard spans tracked', job.points === 'off' || job.points === 'failed' ? `none (point tracking ${job.points === 'off' ? 'did not run' : 'failed'})` : `${n(job.hard_spans)} (${n(job.placed_by_points)} faces placed by points)`],
    ['Zero-flicker lock', job.lock === 'on' ? `on: ${n(job.smoothed)} of ${n(job.swapped_faces)} faces smoothed both ways` : LOCK[job.lock] || '—'],
    ['Fading in or out', `${n(job.fading)} faces`],
    ['Somebody in front', `${n(job.cutouts)} faces`],
  ];
}

/** Tracker mode, hard spans and lock status of this job. The switches are in Settings. */
export function TrackingReadout() {
  const [data, setData] = useState(null);
  useEffect(() => {
    let alive = true;
    const poll = async () => {
      if (document.hidden) return;
      try { const d = await getJSON('/api/trajectory/tracking', { timeout: 6000 }); if (alive) setData(keep(d)); } catch { /* keep the last reading */ }
    };
    poll();
    const h = setInterval(poll, 4000);
    return () => { alive = false; clearInterval(h); };
  }, []);
  if (!data) return <div className="st-mon-cap">reading…</div>;
  return (
    <div data-testid="run-tracking">
      <table className="st-mon-table">
        <tbody>{trackingRows(data).map(([label, value]) => <tr key={label}><th scope="row">{label}</th><td className="!whitespace-normal">{value}</td></tr>)}</tbody>
      </table>
      <div className="st-mon-cap">{data.available ? 'What tracking did on this job.' : 'The tracking stage of this job has not finished yet.'} Change it in Settings, for the next render.</div>
    </div>
  );
}

/** Per-stage wall time from the engine's ROOP_PROFILE accumulators (1.0's DiagnosticsPanel breakdown). */
export function StageProfile() {
  const [prof, setProf] = useState(null);
  useEffect(() => {
    let alive = true;
    const poll = async () => {
      if (document.hidden) return;
      try { const d = await getJSON('/api/system/profile', { timeout: 6000 }); if (alive) setProf(d); } catch { /* keep the last reading */ }
    };
    poll();
    const h = setInterval(poll, 4000);
    return () => { alive = false; clearInterval(h); };
  }, []);
  if (!prof) return <div className="st-mon-cap">reading…</div>;
  const stages = Array.isArray(prof.stages) ? prof.stages : [];
  if (!prof.enabled || !stages.length) {
    return (
      <div className="st-mon-cap" data-testid="run-profile-off">
        {prof.enabled ? 'No stage has reported a timing yet.' : 'Per-call stage timing is off. Start the engine with ROOP_PROFILE=1 to record it (it costs nothing when off).'}
      </div>
    );
  }
  const top = stages.slice(0, 10);
  return (
    <div data-testid="run-profile">
      <table className="st-mon-table">
        <thead><tr><th>stage</th><th>share</th><th>ms/call</th><th>calls</th></tr></thead>
        <tbody>
          {top.map((s) => (
            <tr key={s.stage}>
              <td className="truncate" title={s.stage}>{s.stage}</td>
              <td><span className="st-mon-share"><i style={{ width: `${Math.round((Number(s.share) || 0) * 100)}%` }} /></span>{Math.round((Number(s.share) || 0) * 100)}%</td>
              <td className="tnum">{Number(s.ms_per_call).toFixed(2)}</td>
              <td className="tnum">{Number(s.calls).toLocaleString()}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <div className="st-mon-cap">Wall time summed across worker threads: shares compare stages, they are not a fraction of elapsed time.</div>
    </div>
  );
}

// ── Per-frame timing (1.0's FrameFlamegraph) ─────────────────────────────────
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
];
const MAX_WINDOWS = 400;

/** Each telemetry push's latency_ms (one trailing 10 s window), kept for the run and the report after it. */
export const useFrameTiming = create(() => ({ windows: [], startedAt: 0 }));

export function pushWindow(windows, latency) {
  const row = {};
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

export function timingStats(windows) {
  return TIMING_STAGES.map((s) => {
    const vals = windows.map((w) => w[s.key]).filter((v) => Number.isFinite(v)).sort((a, b) => a - b);
    if (!vals.length) return null;
    const avg = vals.reduce((a, b) => a + b, 0) / vals.length;
    return { ...s, n: vals.length, now: windows[windows.length - 1][s.key] ?? null, min: vals[0], avg, p95: vals[Math.floor(0.95 * (vals.length - 1))], max: vals[vals.length - 1] };
  }).filter(Boolean);
}

/** Collects windows while a render runs; mount once, always (RunDeck), so the report outlives the run. */
export function useCollectFrameTiming(processing) {
  const was = useRef(false);
  useEffect(() => {
    if (processing && !was.current) useFrameTiming.setState({ windows: [], startedAt: Date.now() });
    was.current = processing;
  }, [processing]);
  useEffect(() => {
    if (!processing) return undefined;
    let last = null;
    const take = (s) => {
      const lat = s.dashboard?.active ? s.dashboard.telemetry?.latency_ms : null;
      if (!lat || lat === last) return;
      last = lat;
      useFrameTiming.setState((st) => ({ windows: pushWindow(st.windows, lat) }));
    };
    take(useTelemetryStore.getState());
    return subscribeThrottled(take, 2);
  }, [processing]);
}

const ms = (v) => (v == null ? '—' : v >= 100 ? v.toFixed(0) : v.toFixed(1));

export function FrameTiming() {
  const windows = useFrameTiming((s) => s.windows);
  const stats = timingStats(windows);
  if (!stats.length) return <div className="st-mon-cap" data-testid="run-timing-empty">The per-frame split appears once Stage 3 has run for a few seconds.</div>;
  return (
    <div data-testid="run-timing">
      <table className="st-mon-table">
        <thead><tr><th>stage</th><th>now</th><th>avg</th><th>p95</th><th>max</th></tr></thead>
        <tbody>
          {stats.map((s) => (
            <tr key={s.key} title={s.where ? `Runs on ${s.where}` : undefined}>
              <td><i className="st-lat-dot" data-k={s.key} />{s.label}</td>
              <td className="tnum">{ms(s.now)}</td><td className="tnum">{ms(s.avg)}</td><td className="tnum">{ms(s.p95)}</td><td className="tnum">{ms(s.max)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <div className="st-mon-cap">ms of thread time per frame, over {windows.length} of the engine&apos;s 10-second windows.</div>
    </div>
  );
}

export function timingReport({ windows, startedAt, settings, summary, progress }) {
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

/** Download the timing of this (or the last) render, with the settings it ran with. */
export function TimingReportButton() {
  const windows = useFrameTiming((s) => s.windows);
  if (!windows.length) return null;
  const save = () => {
    const report = timingReport({
      ...useFrameTiming.getState(),
      settings: useStudio.getState().settings,
      summary: useTelemetryStore.getState().pipeline?.summary,
      progress: useRun.getState().progress,
    });
    const url = URL.createObjectURL(new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' }));
    const a = document.createElement('a');
    a.href = url;
    a.download = `render-timing-${new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19)}.json`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };
  return <button type="button" className="btn btn-ghost btn-sm" onClick={save} data-testid="run-timing-export" title="The per-frame timing windows, the run summary and the settings, as JSON"><Download size={12} /> Timing report</button>;
}

const TABS = [
  { id: 'frame', label: 'Frame' },
  { id: 'pose', label: 'Head pose' },
  { id: 'tracking', label: 'Tracking' },
  { id: 'timing', label: 'Per frame' },
  { id: 'profile', label: 'Stages' },
];
export const useMonitorTab = create(() => ({ tab: 'frame' }));

/** The monitors of a running render, one at a time (each polls only while shown). */
export function RunMonitor() {
  const tab = useMonitorTab((s) => s.tab);
  return (
    <div className="st-mon" data-testid="run-monitor">
      <div className="st-mon-tabs" role="tablist" aria-label="Render monitors">
        {TABS.map((t) => (
          <button key={t.id} type="button" role="tab" aria-selected={tab === t.id} className={`chip !h-6 ${tab === t.id ? 'on' : ''}`}
            onClick={() => useMonitorTab.setState({ tab: t.id })} data-testid={`run-mon-${t.id}`}>{t.label}</button>
        ))}
        <span className="flex-1" />
        {tab === 'timing' && <TimingReportButton />}
      </div>
      {tab === 'frame' && <LivePeek />}
      {tab === 'pose' && <HeadPose />}
      {tab === 'tracking' && <TrackingReadout />}
      {tab === 'timing' && <FrameTiming />}
      {tab === 'profile' && <StageProfile />}
    </div>
  );
}
