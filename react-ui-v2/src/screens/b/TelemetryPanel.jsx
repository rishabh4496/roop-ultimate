import React from 'react';
import { Activity, Trash2 } from 'lucide-react';
import { Panel } from '../../fx/effects';
import { Spark } from './Chart';
import { useSystemTelemetry, useSysTele, boundHint, WINDOW } from './telemetry';
import { useHardware, deviceLabel } from './hardware';

const gb = (v) => (Number.isFinite(Number(v)) ? `${Number(v).toFixed(1)} GB` : '—');
const HINT_TONE = { ok: 'var(--ok)', warn: 'var(--warn)', dim: 'var(--fg-dim)' };

/** GPU / VRAM / RAM / fps charts for the last few minutes, and what the GPU load says about a render. */
export default function TelemetryPanel() {
  const { samples, last, error, online } = useSystemTelemetry();
  const { hw } = useHardware();
  const gpuName = hw?.gpu_name || hw?.gpu || (last?.gpu && last.gpu !== 'CPU Only' ? last.gpu : '');
  const device = deviceLabel(hw) || gpuName || null;
  const series = (k) => samples.map((s) => s[k]);
  const hint = boundHint(samples, gpuName);
  const noGpuProbe = online && last && last.gpu_util == null;
  const minutes = Math.round((WINDOW * 3) / 60);
  const limit = Number(last?.gpu_power_limit);
  return (
    <Panel title="Live telemetry" accent={device || (online === false ? 'engine offline' : 'detecting…')} data-testid="telemetry"
      actions={<>
        <span className={`badge ${online ? 'badge-ok' : online === false ? 'badge-danger' : 'badge-dim'}`}><Activity size={11} /> {online ? 'live · 3 s' : online === false ? 'offline' : 'connecting'}</span>
        <button type="button" className="btn btn-ghost btn-sm btn-icon" aria-label="Clear the chart history" title="Clear history" onClick={() => useSysTele.setState({ samples: [] })}><Trash2 size={13} /></button>
      </>}>
      {error && <div className="mb-2 rounded-xl border border-[var(--rule-strong)] p-2 text-[12px] text-[var(--danger)]" role="alert">Telemetry is unavailable ({error}). The charts keep their history and the poll retries every 3 s.</div>}
      <div className="grid gap-4 min-[640px]:grid-cols-2 min-[1280px]:grid-cols-4">
        <Spark label="GPU utilisation" data={series('gpu')} color="var(--accent-2)" testId="chart-gpu"
          note={noGpuProbe ? 'no GPU probe (nvidia-smi reports nothing)' : last?.gpu_clock != null ? `${Math.round(last.gpu_clock)} MHz` : undefined}
          emptyText={noGpuProbe ? 'GPU utilisation unavailable' : 'waiting for samples'} />
        <Spark label="VRAM used" data={series('vram')} color="var(--accent)" testId="chart-vram"
          note={last?.vram_total ? `${gb(last.vram_used)} of ${gb(last.vram_total)}` : undefined} emptyText="no CUDA device reports VRAM" />
        <Spark label="System RAM" data={series('ram')} color="var(--fx-violet)" testId="chart-ram"
          note={last?.ram_total ? `${gb(last.ram_used)} of ${gb(last.ram_total)}${last.process_rss ? ` · this app ${gb(last.process_rss)}` : ''}` : undefined} />
        <Spark label="Render fps" data={series('fps')} autoHi hi={30} unit=" fps" decimals={1} color="var(--ok)" testId="chart-fps"
          note={samples.some((s) => s.processing) ? 'frames/s reported by the running render' : undefined} emptyText="no render running" />
      </div>
      <div className="mt-3 grid gap-4 min-[640px]:grid-cols-2 min-[1280px]:grid-cols-4">
        <Spark label="CPU" data={series('cpu')} color="var(--fx-sky)" height={44} testId="chart-cpu" />
        <Spark label="GPU temperature" data={series('temp')} autoHi hi={90} unit="°C" color="var(--warn)" height={44} emptyText="no temperature reading" />
        <Spark label="GPU power" data={series('power')} autoHi hi={Number.isFinite(limit) && limit > 0 ? Math.ceil(limit) : 100} unit=" W" color="var(--fx-plum)" height={44}
          note={Number.isFinite(limit) && limit > 0 ? `limit ${Math.round(limit)} W` : undefined} emptyText="no power reading" />
      </div>
      <p className="mt-2 text-[11px] text-[var(--fg-faint)]">Last {minutes} minutes{device ? `, measured on ${device}` : ''}. Utilisation comes from nvidia-smi through the engine and is averaged by the driver, so it lags a few seconds.</p>
      {hint && (
        <div className="mt-2 rounded-xl border p-2.5 text-[12.5px]" style={{ borderColor: `color-mix(in oklab, ${HINT_TONE[hint.tone]} 40%, transparent)`, color: HINT_TONE[hint.tone] }} role="status" data-testid="gpu-bound-hint">
          {hint.text}
        </div>
      )}
    </Panel>
  );
}
