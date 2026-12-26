import { useEffect, useRef } from 'react';
import { countRender } from '@state/renderCounter';
import { subscribe, type TelemetryPayload } from './TelemetryStream';
import './telemetry.css';

interface StageRow { label: string; state: string; seconds: number }
function stageRows(status: TelemetryPayload | null): StageRow[] {
  const active = Array.isArray(status?.active) ? status.active : [];
  const events = Array.isArray(status?.events) ? status.events : [];
  const rows = new Map<string, StageRow>();
  for (const item of events) {
    if (item === null || typeof item !== 'object') continue;
    const entry = item as Record<string, unknown>;
    const label = String(entry.stage ?? entry.kind ?? 'Stage');
    const seconds = typeof entry.elapsed_s === 'number' && Number.isFinite(entry.elapsed_s) ? entry.elapsed_s : NaN;
    if (Number.isFinite(seconds)) rows.set(label, { label, state: String(entry.state ?? 'finished'), seconds });
  }
  for (const item of active) {
    if (item === null || typeof item !== 'object') continue;
    const entry = item as Record<string, unknown>;
    const label = String(entry.stage ?? entry.kind ?? 'Stage');
    const seconds = typeof entry.elapsed_s === 'number' && Number.isFinite(entry.elapsed_s) ? entry.elapsed_s : NaN;
    rows.set(label, { label, state: 'working', seconds });
  }
  return [...rows.values()].slice(-8);
}

export default function StageWaterfallCanvas() {
  countRender('StageWaterfallCanvas');
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const detailsRef = useRef<HTMLUListElement>(null);
  useEffect(() => {
    const canvas = canvasRef.current; const ctx = canvas?.getContext('2d');
    if (!canvas || !ctx) return undefined;
    let raf = 0; let dpr = 1; let width = 360; let height = 128; let status: TelemetryPayload | null = null;
    const draw = () => {
      ctx.clearRect(0, 0, width, height);
      const css = getComputedStyle(document.documentElement);
      ctx.fillStyle = css.getPropertyValue('--well').trim(); ctx.fillRect(0, 0, width, height);
      const rows = stageRows(status); const max = Math.max(0.01, ...rows.map((row) => row.seconds));
      if (!rows.length) {
        ctx.fillStyle = css.getPropertyValue('--text-3').trim(); ctx.font = `12px ${css.getPropertyValue('--font-ui').trim()}`; ctx.textAlign = 'left';
        ctx.fillText('No pipeline stage timing', 10, 22);
      }
      rows.forEach((row, index) => {
        const y = 18 + index * 15;
        ctx.fillStyle = css.getPropertyValue('--text-2').trim(); ctx.font = `10px ${css.getPropertyValue('--font-mono').trim()}`; ctx.textAlign = 'left';
        ctx.fillText(row.label.slice(0, 22), 6, y);
        const x = Math.min(150, width * 0.45); const barW = Math.max(0, (width - x - 56) * row.seconds / max);
        ctx.fillStyle = row.state === 'working' ? css.getPropertyValue('--engrave').trim() : css.getPropertyValue('--series-2').trim();
        if (Number.isFinite(row.seconds)) ctx.fillRect(x, y - 8, barW, 8);
        ctx.fillStyle = css.getPropertyValue('--text').trim(); ctx.textAlign = 'right';
        ctx.fillText(Number.isFinite(row.seconds) ? `${row.seconds.toFixed(2)} s` : '—', width - 6, y);
      });
      if (detailsRef.current) {
        detailsRef.current.textContent = '';
        rows.forEach((row) => { const li = document.createElement('li'); li.textContent = `${row.label}: ${row.state}, ${Number.isFinite(row.seconds) ? `${row.seconds.toFixed(2)} seconds` : 'latency unavailable'}`; detailsRef.current?.append(li); });
      }
    };
    const schedule = () => { if (raf) return; raf = requestAnimationFrame(() => { raf = 0; draw(); }); };
    const resize = () => { const rect = canvas.getBoundingClientRect(); if (!rect.width || !rect.height) return; width = rect.width; height = rect.height; dpr = Math.max(1, devicePixelRatio || 1); canvas.width = Math.round(width * dpr); canvas.height = Math.round(height * dpr); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); schedule(); };
    const observer = new ResizeObserver(resize); observer.observe(canvas);
    const chassisObserver = new MutationObserver(schedule); chassisObserver.observe(document.documentElement, { attributes: true, attributeFilter: ['data-chassis'] });
    const unsub = subscribe((update) => { status = update.pipeline; schedule(); });
    resize();
    return () => { cancelAnimationFrame(raf); observer.disconnect(); chassisObserver.disconnect(); unsub(); };
  }, []);
  return <figure className="stage-waterfall"><canvas ref={canvasRef} className="stage-waterfall-canvas" role="img" aria-label="Pipeline stage duration waterfall" /><ul className="telemetry-visually-hidden" ref={detailsRef} /></figure>;
}
