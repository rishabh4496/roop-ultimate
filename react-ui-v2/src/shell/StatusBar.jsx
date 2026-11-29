import React from 'react';
import { useShallow } from 'zustand/react/shallow';
import { Zap, Gauge, Layers, Cpu, MemoryStick, Keyboard, Feather, WifiOff } from 'lucide-react';
import { useTelemetryStore, selectRenderProgress, selectProg } from '@engine/store/telemetryStore';
import { useRun } from '../engine/run';
import { useStudio } from '../engine/studio';
import { useShellStatus } from './status';
import { emitShell } from './events';

// The slim bar along the bottom (above the terminal): engine state, provider, the render's live
// numbers while one runs, GPU / VRAM / RAM when /api/system/telemetry carries them, the batch
// queue, and a progress hairline. Every section is a button that goes where its number lives.
// It reports what the engine sent; a figure the engine did not send is not shown.

const fmtEta = (ms) => {
  if (!ms || ms < 0) return '';
  const s = Math.round(ms / 1000);
  const m = Math.floor(s / 60);
  return m >= 60 ? `${Math.floor(m / 60)}h ${m % 60}m` : `${m}m ${String(s % 60).padStart(2, '0')}s`;
};
const gb = (v) => (v >= 100 ? v.toFixed(0) : v.toFixed(1));
const num = (v) => (typeof v === 'number' && Number.isFinite(v) ? v : null);

function Seg({ onClick, title, className = '', children, ...rest }) {
  return <button type="button" className={`sh-sb-seg ${className}`} onClick={onClick} title={title} {...rest}>{children}</button>;
}

export default function StatusBar({ go, lite }) {
  const online = useRun((r) => r.online);
  const socket = useRun((r) => r.socket);
  const processing = useRun((r) => r.progress.processing);
  const paused = useRun((r) => r.progress.paused || r.progress.pause_requested);
  const meta = useStudio((s) => s.meta);
  const queue = useShellStatus((s) => s.queue);
  const t = useTelemetryStore(useShallow((s) => {
    const r = selectRenderProgress(s);
    return {
      label: r.label, done: r.done, total: r.total, fps: r.fpsNow, etaMs: r.etaMs,
      prog: selectProg(s), frameMs: num(Number(s.run.frame_ms)) || 0,
      engineText: s.run.engine_label ? s.run.engine_label : '',
    };
  }));
  const sys = useTelemetryStore(useShallow((s) => ({
    gpu: s.system?.gpu, util: num(s.system?.gpu_util), vu: num(s.system?.vram_used), vt: num(s.system?.vram_total),
    ru: num(s.system?.ram_used), rt: num(s.system?.ram_total), cpu: num(s.system?.cpu_percent), temp: num(s.system?.gpu_temp),
  })));

  const pct = Math.round(t.prog * 100);
  const frames = t.total ? `${Math.round(t.done).toLocaleString()} / ${t.total.toLocaleString()}` : '';
  const hasGpu = sys.vt != null && sys.vt > 0;
  const hasRam = sys.rt != null && sys.rt > 0;
  const indeterminate = processing && !t.prog;

  return (
    <footer className="sh-sb" aria-label="Status bar" data-testid="statusbar">
      {processing && (
        <span className={`sh-sb-bar ${indeterminate ? 'is-indeterminate' : ''} ${paused ? 'is-paused' : ''}`} role="progressbar" aria-label="Job completion"
          aria-valuemin={0} aria-valuemax={100} aria-valuenow={indeterminate ? undefined : pct} aria-valuetext={`${t.label} ${indeterminate ? '' : `${pct}%`}`}>
          <i style={indeterminate ? undefined : { width: `${pct}%` }} />
        </span>
      )}

      <Seg onClick={() => go('settings', 'tab=system')} title={online ? (socket ? 'Engine online · live telemetry socket connected' : 'Engine online · polling (socket not connected)') : 'Engine unreachable'} data-testid="sb-engine">
        {online ? <span className={socket ? 'live-dot' : 'sh-dot-warn'} aria-hidden="true" /> : <WifiOff size={12} className="text-[var(--danger)]" aria-hidden="true" />}
        <span>{online ? 'engine online' : 'engine offline'}</span>
      </Seg>

      <Seg onClick={() => go('settings', 'tab=tuning')} title="Execution provider (Settings, Tuning)" className="sh-sb-opt" data-testid="sb-provider">
        <Zap size={12} aria-hidden="true" /> <span>{meta?.active_provider || '…'}{meta?.tensorrt_active ? ' · TensorRT' : ''}</span>
      </Seg>

      {processing ? (
        <Seg onClick={() => go('studio')} title="The running render" className="sh-sb-run" data-testid="sb-render">
          <Gauge size={12} aria-hidden="true" />
          <b className="tnum">{paused ? 'paused' : t.engineText ? 'engine' : t.label.toLowerCase()}</b>
          <span className="tnum">{pct}%</span>
          {frames && <span className="tnum sh-sb-opt">{frames} fr</span>}
          {t.fps != null && <span className="tnum">{t.fps.toFixed(1)} fps</span>}
          {t.frameMs > 0 && <span className="tnum sh-sb-opt2">{t.frameMs.toFixed(0)} ms/f</span>}
          {t.etaMs > 0 && <span className="tnum sh-sb-opt">eta {fmtEta(t.etaMs)}</span>}
        </Seg>
      ) : (
        <span className="sh-sb-idle">idle</span>
      )}

      <span className="sh-sb-gap" />

      {hasGpu && (
        <Seg onClick={() => go('settings', 'tab=system')} title={`${sys.gpu || 'GPU'}${sys.temp != null ? ` · ${sys.temp}°C` : ''}`} className="sh-sb-opt" data-testid="sb-gpu">
          <Cpu size={12} aria-hidden="true" />
          <span className="tnum">{sys.util != null ? `GPU ${Math.round(sys.util)}% · ` : ''}VRAM {gb(sys.vu ?? 0)}/{gb(sys.vt)} GB</span>
        </Seg>
      )}
      {hasRam && (
        <Seg onClick={() => go('settings', 'tab=system')} title={sys.cpu != null ? `CPU ${Math.round(sys.cpu)}%` : 'System memory'} className="sh-sb-opt2" data-testid="sb-ram">
          <MemoryStick size={12} aria-hidden="true" />
          <span className="tnum">RAM {gb(sys.ru ?? 0)}/{gb(sys.rt)} GB</span>
        </Seg>
      )}

      <Seg onClick={() => go('batch')} title={queue.known ? `${queue.pending} waiting, ${queue.active} running, ${queue.total} in the queue` : 'The batch queue'} data-testid="sb-queue">
        <Layers size={12} aria-hidden="true" />
        <span className="tnum">queue {queue.known ? queue.pending : '–'}{queue.active ? ` · ${queue.active} running` : ''}</span>
      </Seg>

      {lite && <span className="sh-sb-lite" title="Performance mode: effects are off"><Feather size={11} aria-hidden="true" /> lite</span>}
      <Seg onClick={() => emitShell('shortcuts')} title="Keyboard shortcuts (?)" className="sh-sb-opt2" aria-label="Keyboard shortcuts"><Keyboard size={12} aria-hidden="true" /></Seg>
    </footer>
  );
}
