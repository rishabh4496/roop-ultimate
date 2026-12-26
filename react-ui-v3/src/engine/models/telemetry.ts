import { useEffect } from 'react';
import { create } from 'zustand';
import { getJSON, messageOf } from '../api';
import { useTelemetryStore, type RunTelemetry } from '../feeds';
import type { SystemReading } from '../server';
import { useRun } from '../run';

// Live machine telemetry for the System and Tuning charts.
//   GET /api/system/telemetry  - GPU util / VRAM / temp / power (nvidia-smi, cached 5 s server-side), CPU, RAM
//   the run store's fps         - the render's own frames-per-second from /ws/telemetry (React UI's run socket)
// The poll is 3 s (the server's nvidia-smi cache is 5 s: polling faster only re-reads the same figure) and
// pauses while the tab is hidden. Samples live in a module store so the charts keep their history when the
// user flips between Settings pages.

export const WINDOW = 120;
const POLL_MS = 3000;

const num = (v: unknown): number | null => (typeof v === 'number' && Number.isFinite(v) ? v : null);
const pct = (used: unknown, total: unknown): number | null => {
  const [u, t] = [num(used), num(total)];
  return u != null && t ? Math.min(100, (u / t) * 100) : null;
};

export interface TelemetrySample {
  t: number; processing: boolean; gpu: number | null; vram: number | null; vramGb: number | null; ram: number | null; cpu: number | null;
  temp: number | null; power: number | null; fps: number | null;
}
export interface SystemTelemetryState { samples: TelemetrySample[]; last: SystemReading | null; error: string; online: boolean | null }

export const useSysTele = create<SystemTelemetryState>(() => ({ samples: [], last: null, error: '', online: null }));

let subs = 0;
let timer: ReturnType<typeof setInterval> | undefined;
let inflight = false;

async function tick() {
  if (inflight || document.hidden) return;
  inflight = true;
  try {
    const t = await getJSON<SystemReading>('/api/system/telemetry', { timeout: 8000 });
    const processing = !!useRun.getState().progress.processing;
    const run = useTelemetryStore.getState().run || ({} as Partial<RunTelemetry>);
    const fps = processing ? num(run.fps_now) ?? num(run.fps) : null;
    const sample: TelemetrySample = {
      t: Date.now(),
      processing,
      gpu: num(t.gpu_util),
      vram: pct(t.vram_used, t.vram_total),
      vramGb: num(t.vram_used),
      ram: pct(t.ram_used, t.ram_total),
      cpu: num(t.cpu_percent),
      temp: num(t.gpu_temp),
      power: num(t.gpu_power),
      fps,
    };
    useSysTele.setState((s) => ({ samples: [...s.samples, sample].slice(-WINDOW), last: t, error: '', online: true }));
  } catch (e) {
    useSysTele.setState({ error: messageOf(e) || 'unreachable', online: false });
  } finally { inflight = false; }
}

/** Refresh the latest reading on demand (Settings health checks). */
export const refreshSystemTelemetry = () => tick();

/** Start (and ref-count) the poller while a component that shows telemetry is mounted. */
export function useSystemTelemetry(): SystemTelemetryState {
  useEffect(() => {
    subs += 1;
    if (subs === 1) { tick(); timer = setInterval(tick, POLL_MS); }
    else if (!useSysTele.getState().samples.length) tick();
    const onVisible = () => { if (!document.hidden) tick(); };
    document.addEventListener('visibilitychange', onVisible);
    return () => {
      document.removeEventListener('visibilitychange', onVisible);
      subs -= 1;
      if (subs === 0) { clearInterval(timer); timer = undefined; }
    };
  }, []);
  return useSysTele();
}

/**
 * What the GPU utilisation during a render says about where the time goes, or null when the data does not
 * say. Only samples taken while a render was running count, and at least `MIN` of them. The wording is
 * about the detected device, never a fixed card.
 */
const MIN = 5;
export function boundHint(samples: readonly TelemetrySample[], gpuName?: string | null): { tone: 'ok' | 'warn' | 'dim'; avg: number; n: number; text: string } | null {
  const rows = samples.filter((s) => s.processing && s.gpu != null).slice(-20);
  if (rows.length < MIN) return null;
  const avg = rows.reduce((a, s) => a + s.gpu!, 0) / rows.length;
  const device = gpuName || 'the GPU';
  if (avg >= 85) {
    return { tone: 'ok', avg, n: rows.length, text: `GPU-bound: ${device} averaged ${Math.round(avg)}% busy over the last ${rows.length} render samples. Removing work per face (a lighter restorer, mask or swap resolution) is what speeds renders now; more threads will not.` };
  }
  if (avg < 50) {
    return { tone: 'warn', avg, n: rows.length, text: `Not GPU-bound: ${device} averaged only ${Math.round(avg)}% busy over the last ${rows.length} render samples, so it is waiting on something else (decode, encode, CPU work or a lock). Lighter GPU models will not speed this render up.` };
  }
  return { tone: 'dim', avg, n: rows.length, text: `${device} averaged ${Math.round(avg)}% busy over the last ${rows.length} render samples: a mix of GPU work and waiting.` };
}
