import { useEffect, useRef } from 'react';
import { getJSON } from '@engine/api';
import { setSystemTelemetry, useTelemetryStore } from '@engine/store/telemetryStore';

interface System { gpu?: string; gpu_util?: number; gpu_temp?: number; vram_used?: number; vram_total?: number; cpu_percent?: number; ram_used?: number; ram_total?: number }
const isFigure = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);
const percent = (v: unknown) => (isFigure(v) ? `${Math.round(v)}%` : 'none');
const share = (used: unknown, total: unknown) => (isFigure(used) && isFigure(total) ? `${used.toFixed(1)}/${Math.round(total)} GB` : 'none');

/** GPU, memory and processor, from /api/system/telemetry: every 4 s in a render, every 10 s otherwise, never while the window is hidden. */
export function MachineFigures({ processing }: { processing: boolean }) {
  const box = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const paint = () => {
      const s = (useTelemetryStore.getState().system ?? {}) as System;
      const words = [percent(s.gpu_util), share(s.vram_used, s.vram_total), percent(s.cpu_percent), share(s.ram_used, s.ram_total)];
      box.current?.querySelectorAll('b').forEach((el, i) => { if (el.textContent !== words[i]) el.textContent = words[i]; });
      if (box.current && s.gpu) box.current.dataset.tip = isFigure(s.gpu_temp) ? `${s.gpu}, ${Math.round(s.gpu_temp)} °C` : s.gpu;
    };
    paint();
    return useTelemetryStore.subscribe(paint);
  }, []);
  useEffect(() => {
    let busy = false;
    const read = async () => {
      if (busy || document.hidden) return;
      busy = true;
      try { setSystemTelemetry(await getJSON('/api/system/telemetry', { timeout: 8000 })); } catch { /* the offline banner already says so */ }
      busy = false;
    };
    void read();
    const timer = setInterval(() => { void read(); }, processing ? 4000 : 10_000);
    document.addEventListener('visibilitychange', read);
    return () => { clearInterval(timer); document.removeEventListener('visibilitychange', read); };
  }, [processing]);
  return (
    <div ref={box} className="machine" role="group" aria-label="This computer">
      <span>GPU <b /></span><span>VRAM <b /></span><span className="extra">CPU <b /></span><span className="last">RAM <b /></span>
    </div>
  );
}
