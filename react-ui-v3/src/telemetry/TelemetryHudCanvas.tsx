import { useEffect, useRef } from 'react';
import { countRender } from '@state/renderCounter';
import { transientStore, type TelemetryChannel } from '@state/transientStore';
import { getTelemetryReceivedAt, subscribe } from './TelemetryStream';
import './telemetry.css';

const channels: Array<{ key: TelemetryChannel; label: string; color: string; unit: string }> = [
  { key: 'fps', label: 'FPS', color: '--series-1', unit: 'fps' },
  { key: 'faces', label: 'Faces/s', color: '--series-2', unit: '/s' },
  { key: 'gpu', label: 'GPU', color: '--series-3', unit: '%' },
  { key: 'vram', label: 'VRAM', color: '--caution', unit: 'GB' },
];
const valueText = (value: number, unit: string) => Number.isFinite(value) ? `${value.toFixed(unit === 'GB' ? 1 : 0)} ${unit}` : '—';

export default function TelemetryHudCanvas() {
  countRender('TelemetryHudCanvas');
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const readoutRefs = useRef<Array<HTMLSpanElement | null>>([]);
  const staleRef = useRef<HTMLSpanElement>(null);
  useEffect(() => {
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext('2d');
    if (!canvas || !ctx) return undefined;
    let raf = 0;
    let staleTimer = 0;
    let dpr = 1;
    let width = 240;
    let height = 88;
    const colors: string[] = [];
    const resize = () => {
      const rect = canvas.getBoundingClientRect();
      if (!rect.width || !rect.height) return;
      width = rect.width; height = rect.height; dpr = Math.max(1, window.devicePixelRatio || 1);
      canvas.width = Math.round(width * dpr); canvas.height = Math.round(height * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0); schedule();
    };
    const draw = () => {
      const state = transientStore.getState(); const ring = state.telemetry;
      const received = getTelemetryReceivedAt(); const stale = !received || Date.now() - received > 10000;
      ctx.clearRect(0, 0, width, height);
      const css = getComputedStyle(document.documentElement);
      channels.forEach((channel, index) => { colors[index] = css.getPropertyValue(channel.color).trim(); });
      ctx.fillStyle = css.getPropertyValue('--well').trim(); ctx.fillRect(0, 0, width, height);
      for (let row = 0; row < channels.length; row += 1) {
        const channel = channels[row]; const top = row * (height / channels.length);
        const value = ring.latest(channel.key);
        const readout = readoutRefs.current[row];
        if (readout) readout.textContent = valueText(value, channel.unit);
        ctx.strokeStyle = css.getPropertyValue('--line').trim(); ctx.beginPath(); ctx.moveTo(0, top + height / channels.length - 0.5); ctx.lineTo(width, top + height / channels.length - 0.5); ctx.stroke();
        ctx.fillStyle = css.getPropertyValue('--text-3').trim(); ctx.font = `10px ${css.getPropertyValue('--font-mono').trim()}`; ctx.textAlign = 'left';
        if (ring.length < 2 || stale) continue;
        ctx.strokeStyle = colors[row]; ctx.lineWidth = 1.5; ctx.beginPath();
        let started = false;
        for (let i = 0; i < ring.length; i += 1) {
          const sample = ring.at(channel.key, i);
          if (!Number.isFinite(sample)) { started = false; continue; }
          const x = (i / Math.max(1, ring.length - 1)) * width;
          const scale = channel.key === 'gpu' ? 100 : channel.key === 'vram' ? 16 : Math.max(1, value * 1.4);
          const y = top + (height / channels.length - 3) - (Math.max(0, sample) / scale) * (height / channels.length - 8);
          if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y);
        }
        ctx.stroke();
      }
      if (staleRef.current) staleRef.current.textContent = stale ? (received ? 'Stale · no telemetry for 10 s' : 'Waiting for telemetry') : 'Live';
      if (staleTimer) window.clearTimeout(staleTimer);
      if (!stale && received) staleTimer = window.setTimeout(schedule, Math.max(20, received + 10000 - Date.now() + 10));
    };
    function schedule(): void { if (raf) return; raf = requestAnimationFrame(() => { raf = 0; draw(); }); }
    const resizeObserver = new ResizeObserver(resize); resizeObserver.observe(canvas);
    const chassisObserver = new MutationObserver(schedule); chassisObserver.observe(document.documentElement, { attributes: true, attributeFilter: ['data-chassis'] });
    const unsubStore = transientStore.subscribe((s) => s.latestTelemetryRing, schedule);
    const unsubStream = subscribe(schedule);
    resize();
    return () => { cancelAnimationFrame(raf); window.clearTimeout(staleTimer); resizeObserver.disconnect(); chassisObserver.disconnect(); unsubStore(); unsubStream(); };
  }, []);
  return (
    <section className="telemetry-hud" data-testid="TelemetryHudCanvas" aria-label="Live machine telemetry">
      <div className="telemetry-hud-readouts">
        {channels.map((channel, index) => <div key={channel.key}><span>{channel.label}</span><span ref={(el) => { readoutRefs.current[index] = el; }}>—</span></div>)}
        <span className="telemetry-stale" ref={staleRef}>Waiting for telemetry</span>
      </div>
      <canvas ref={canvasRef} className="telemetry-hud-canvas" role="img" aria-label="FPS, faces per second, GPU load and VRAM history" />
    </section>
  );
}
