import React, { useEffect, useState } from 'react';
import { getJSON } from '@engine/api';
import { useTelemetryStore, engineTextOf, videoIoTextOf } from '@engine/store/telemetryStore';
import { useRunStats, summarise } from '../../engine/runStats';
import { Sparkline, Gauge } from './ui';

// Everything here is read from telemetry the engine already sends (React UI 1.0's telemetry store):
//   run.*                         fps_now / fps, started_at, engine_*, io_*
//   dashboard.stages S1..S4       state, pct per pipeline stage
//   dashboard.telemetry           latency_ms per stage of one frame, bottleneck {label, share_pct}
//   pipeline.summary (when done)  total_wall_s, effective_fps, stage3.faces_swapped / wall_s / peak_vram_gb
//   GET /api/system/telemetry     vram_used / vram_total / ram_used / ram_total (GB), polled while rendering
const STAGE_NAME = { S1: 'Probe', S2: 'Analysis', S3: 'Swap', S4: 'Finalize' };
const LATENCY_NAME = { decode: 'Decode', detect: 'Detect', swap: 'Swap', mask: 'Mask', lipsync: 'Lip-sync', restore: 'Restore', blend: 'Blend', encode: 'Encode', other: 'Other' };

const fmtDur = (s) => {
  if (!Number.isFinite(s) || s <= 0) return '';
  const r = Math.round(s);
  const m = Math.floor(r / 60);
  return m >= 60 ? `${Math.floor(m / 60)}h ${m % 60}m` : m > 0 ? `${m}m ${String(r % 60).padStart(2, '0')}s` : `${r}s`;
};

function useSystemPoll(active) {
  const [sys, setSys] = useState(null);
  useEffect(() => {
    if (!active) return undefined;
    let alive = true;
    const tick = async () => {
      try { const r = await getJSON('/api/system/telemetry', { timeout: 8000 }); if (alive) setSys(r); } catch { /* the gauges just hold their last reading */ }
    };
    tick();
    const h = setInterval(tick, 3000);
    return () => { alive = false; clearInterval(h); };
  }, [active]);
  return sys;
}

// GPU and CPU busy over the run (1.0's DiagnosticsPanel meters): /api/system/telemetry's gpu_util comes from
// nvidia-smi (cached 5 s engine-side), cpu_percent from psutil. A GPU well under full while a render runs means
// the limit is elsewhere (decode, the GIL, locks), which wants the opposite fix to a GPU-bound run.
const LOAD_SAMPLES = 60;
function useLoadHistory(sys) {
  const [hist, setHist] = useState({ gpu: [], cpu: [] });
  useEffect(() => {
    if (!sys) return;
    const g = Number(sys.gpu_util);
    const c = Number(sys.cpu_percent);
    setHist((h) => ({
      gpu: Number.isFinite(g) && sys.gpu_util != null ? [...h.gpu, g].slice(-LOAD_SAMPLES) : h.gpu,
      cpu: Number.isFinite(c) && sys.cpu_percent != null ? [...h.cpu, c].slice(-LOAD_SAMPLES) : h.cpu,
    }));
  }, [sys]);
  if (!hist.gpu.length && !hist.cpu.length) return null;
  const avg = (a) => (a.length ? a.reduce((x, y) => x + y, 0) / a.length : null);
  return { ...hist, gpuAvg: avg(hist.gpu), cpuAvg: avg(hist.cpu) };
}

export function loadVerdict(gpuAvg, n) {
  if (gpuAvg == null || n < 5) return '';
  if (gpuAvg >= 85) return 'GPU-bound: the models are the limit';
  if (gpuAvg < 60) return 'GPU waiting: the limit is decode, CPU or locks, not the models';
  return '';
}

function LoadLine({ load }) {
  const verdict = loadVerdict(load.gpuAvg, load.gpu.length);
  return (
    <div className="mt-2" data-testid="run-load">
      {load.gpu.length > 1 && <Sparkline values={load.gpu} mean={load.gpuAvg} height={24} label="GPU busy percentage over the last three minutes" />}
      <div className="st-spark-cap">
        {load.gpuAvg != null && <>GPU busy {Math.round(load.gpu[load.gpu.length - 1])}% · avg {Math.round(load.gpuAvg)}%</>}
        {load.cpuAvg != null && <>{load.gpuAvg != null ? ' · ' : ''}CPU {Math.round(load.cpu[load.cpu.length - 1])}%</>}
        {verdict && <span className="ml-1 text-[var(--fg-dim)]" data-testid="run-load-verdict">· {verdict}</span>}
      </div>
    </div>
  );
}

/** The trace, per-stage progress, per-frame latency split and memory gauges of a running render. */
export function LiveStats() {
  const samples = useRunStats((s) => s.samples);
  const dashboard = useTelemetryStore((s) => s.dashboard);
  const engineText = useTelemetryStore((s) => engineTextOf(s.run));
  const ioText = useTelemetryStore((s) => videoIoTextOf(s.run));
  const startedAt = useTelemetryStore((s) => s.run.started_at);
  const sys = useSystemPoll(true);
  const load = useLoadHistory(sys);
  const stat = summarise(samples);
  const [now, setNow] = useState(() => Date.now() / 1000);
  useEffect(() => { const h = setInterval(() => setNow(Date.now() / 1000), 1000); return () => clearInterval(h); }, []);
  const elapsed = startedAt > 1e9 && startedAt < 4e9 ? now - startedAt : 0;

  const stages = dashboard?.active ? ['S1', 'S2', 'S3', 'S4'].map((id) => ({ id, ...dashboard.stages?.[id] })).filter((s) => s.state) : [];
  const latency = dashboard?.active ? Object.entries(dashboard.telemetry?.latency_ms || {}).filter(([, v]) => Number(v) > 0) : [];
  const latencyTotal = latency.reduce((a, [, v]) => a + Number(v), 0);
  const bottleneck = dashboard?.active ? dashboard.telemetry?.bottleneck : null;
  const vramGb = Number(sys?.vram_used);
  const ramGb = Number(sys?.ram_used);

  return (
    <div className="st-live" data-testid="run-live">
      <div className="st-spark-row">
        <div className="min-w-0 flex-1">
          <Sparkline values={samples.map((s) => s.v)} mean={stat?.mean} label="Frames per second over the last two minutes" />
        </div>
        <dl className="st-spark-stats">
          <div><dt>now</dt><dd>{stat ? stat.last.toFixed(1) : '—'}</dd></div>
          <div><dt>avg</dt><dd>{stat ? stat.mean.toFixed(1) : '—'}</dd></div>
          <div><dt>peak</dt><dd>{stat ? stat.max.toFixed(1) : '—'}</dd></div>
        </dl>
      </div>
      <div className="st-spark-cap">fps{elapsed > 0 ? ` · running ${fmtDur(elapsed)}` : ''}</div>
      {engineText && <div className="st-note mt-1.5" data-testid="run-engine">{engineText}</div>}
      {stages.length > 0 && (
        <ul className="st-stages" aria-label="Pipeline stages" data-testid="run-stages">
          {stages.map((s) => {
            const done = s.state === 'DONE' || s.state === 'RESTORED' || s.state === 'SKIPPED';
            const pct = done ? 100 : Number.isFinite(Number(s.pct)) ? Number(s.pct) : null;
            return (
              <li key={s.id} data-state={String(s.state).toLowerCase()}>
                <span>{STAGE_NAME[s.id]}</span>
                <div className={`bar ${s.state === 'RUNNING' && pct === null ? 'indeterminate' : ''}`}><i style={{ width: `${pct ?? 0}%` }} /></div>
                <span className="font-mono">{done ? (s.state === 'DONE' ? 'done' : s.state.toLowerCase()) : pct !== null ? `${Math.round(pct)}%` : s.state === 'PENDING' ? 'wait' : '…'}</span>
              </li>
            );
          })}
        </ul>
      )}
      {latencyTotal > 0 && (
        <div className="mt-2" data-testid="run-latency">
          <div className="st-lat" role="img" aria-label={`Time per frame by stage: ${latency.map(([k, v]) => `${LATENCY_NAME[k] || k} ${v} ms`).join(', ')}`}>
            {latency.map(([k, v]) => <i key={k} data-k={k} style={{ flexGrow: Number(v) }} title={`${LATENCY_NAME[k] || k}: ${v} ms per frame (thread time)`} />)}
          </div>
          <div className="st-lat-legend">
            {latency.sort((a, b) => b[1] - a[1]).slice(0, 4).map(([k, v]) => <span key={k}><i data-k={k} />{LATENCY_NAME[k] || k} {Number(v).toFixed(0)} ms</span>)}
            {bottleneck?.label && <span className="st-bottleneck" title="The stage taking the largest share of recorded thread time over the last 10 seconds">bottleneck: {bottleneck.label} {bottleneck.share_pct}%</span>}
          </div>
        </div>
      )}
      {(vramGb >= 0 || ramGb >= 0) && (
        <div className="st-gauges" data-testid="run-gauges">
          <Gauge label="VRAM" used={vramGb} total={sys?.vram_total} />
          <Gauge label="RAM" used={ramGb} total={sys?.ram_total} />
        </div>
      )}
      {load && <LoadLine load={load} />}
      {ioText && <div className="st-note mt-1.5" title="Where video decode and encode really ran">{ioText}</div>}
    </div>
  );
}

/** The finished render's own report (pipeline.summary), once one exists and none is running. */
export function LastRun() {
  const summary = useTelemetryStore((s) => s.pipeline.summary);
  const wall = Number(summary?.total_wall_s);
  if (!(wall > 0)) return null;
  const s3 = summary.stages?.STAGE_3_MAIN_SWAP || {};
  const faces = Number(s3.faces_swapped);
  const s3wall = Number(s3.wall_s);
  const fps = Number(summary.effective_fps);
  const peak = Number(s3.peak_vram_gb ?? summary.vram?.peak_gb);
  const parts = [
    fmtDur(wall),
    fps > 0 ? `${fps.toFixed(1)} fps` : '',
    faces > 0 ? `${faces.toLocaleString()} faces${s3wall > 0 ? ` (${(faces / s3wall).toFixed(1)}/s)` : ''}` : '',
    peak > 0 ? `peak VRAM ${peak.toFixed(1)} GB` : '',
  ].filter(Boolean);
  return <div className="st-lastrun" data-testid="run-lastrun" title="From the engine's report of the last render">last run · {parts.join(' · ')}</div>;
}
