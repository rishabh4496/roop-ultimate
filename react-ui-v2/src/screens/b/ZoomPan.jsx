import React, { useCallback, useEffect, useRef, useState } from 'react';
import { ZoomIn, ZoomOut, Scan } from 'lucide-react';
import { clamp } from './prefs';

// Zoom and pan for a media surface (the Editor's before/after, the Face Manager's face view).
//   Ctrl/Cmd + wheel zooms toward the pointer, drag pans when zoomed, double-click toggles 2.5x / fit,
//   + / - / 0 and the arrow keys work when the surface has focus. A plain wheel still scrolls the page.
// The transform is written straight to the registered layers: no React render while panning or zooming
// (only the % readout is state, set when the zoom changes).

export function useZoomPan({ max = 8, resetKey } = {}) {
  const box = useRef(null);
  const view = useRef({ s: 1, x: 0, y: 0 });
  const layers = useRef(new Set());
  const [zoom, setZoom] = useState(1);

  const paint = useCallback(() => {
    const { s, x, y } = view.current;
    const t = s === 1 ? '' : `translate(${x}px, ${y}px) scale(${s})`;
    layers.current.forEach((el) => { el.style.transform = t; });
  }, []);
  const fit = useCallback(() => {
    const el = box.current;
    if (!el) return;
    const v = view.current;
    v.x = clamp(v.x, el.clientWidth * (1 - v.s), 0);
    v.y = clamp(v.y, el.clientHeight * (1 - v.s), 0);
  }, []);
  const zoomAt = useCallback((factor, cx, cy) => {
    const v = view.current;
    const ns = clamp(v.s * factor, 1, max);
    const k = ns / v.s;
    v.x = cx - (cx - v.x) * k;
    v.y = cy - (cy - v.y) * k;
    v.s = ns;
    fit();
    paint();
    setZoom(ns);
  }, [max, fit, paint]);
  const reset = useCallback(() => { view.current = { s: 1, x: 0, y: 0 }; paint(); setZoom(1); }, [paint]);
  useEffect(() => { reset(); }, [resetKey, reset]);

  const layerRef = useCallback((el) => {
    if (!el) return undefined;
    layers.current.add(el);
    el.style.transformOrigin = '0 0';
    paint();
    return () => { layers.current.delete(el); };
  }, [paint]);

  const boxRef = useCallback((el) => {
    if (!el) return undefined;
    box.current = el;
    const onWheel = (e) => {
      if (!(e.ctrlKey || e.metaKey)) return;
      e.preventDefault();
      const r = el.getBoundingClientRect();
      zoomAt(Math.exp(-e.deltaY * 0.0015), e.clientX - r.left, e.clientY - r.top);
    };
    el.addEventListener('wheel', onWheel, { passive: false });
    return () => el.removeEventListener('wheel', onWheel);
  }, [zoomAt]);

  const zoomBy = useCallback((f) => { const el = box.current; if (el) zoomAt(f, el.clientWidth / 2, el.clientHeight / 2); }, [zoomAt]);

  const onPointerDown = (e) => {
    if (e.button !== 0 || view.current.s <= 1 || e.target.closest?.('[data-nopan]')) return;
    const el = e.currentTarget;
    try { el.setPointerCapture(e.pointerId); } catch { /* pointer already gone */ }
    const start = { x: e.clientX, y: e.clientY, vx: view.current.x, vy: view.current.y };
    let raf = 0;
    el.classList.add('sb-panning');
    const move = (ev) => {
      view.current.x = start.vx + ev.clientX - start.x;
      view.current.y = start.vy + ev.clientY - start.y;
      fit();
      if (!raf) raf = requestAnimationFrame(() => { raf = 0; paint(); });
    };
    const up = () => {
      cancelAnimationFrame(raf);
      el.classList.remove('sb-panning');
      el.removeEventListener('pointermove', move);
      el.removeEventListener('pointerup', up);
      el.removeEventListener('pointercancel', up);
      paint();
    };
    el.addEventListener('pointermove', move);
    el.addEventListener('pointerup', up);
    el.addEventListener('pointercancel', up);
  };
  const onDoubleClick = (e) => {
    if (e.target.closest?.('[data-nopan]')) return;
    if (view.current.s > 1) { reset(); return; }
    const r = e.currentTarget.getBoundingClientRect();
    zoomAt(2.5, e.clientX - r.left, e.clientY - r.top);
  };
  const onKeyDown = (e) => {
    if (e.target !== e.currentTarget) return;
    if (e.key === '+' || e.key === '=') { e.preventDefault(); zoomBy(1.25); } else if (e.key === '-') { e.preventDefault(); zoomBy(0.8); } else if (e.key === '0') { e.preventDefault(); reset(); } else if (view.current.s > 1 && e.key.startsWith('Arrow')) {
      e.preventDefault();
      const d = e.shiftKey ? 120 : 30;
      if (e.key === 'ArrowLeft') view.current.x += d; else if (e.key === 'ArrowRight') view.current.x -= d; else if (e.key === 'ArrowUp') view.current.y += d; else view.current.y -= d;
      fit(); paint();
    }
  };

  return { box, surfaceProps: { ref: boxRef, onPointerDown, onDoubleClick, onKeyDown, tabIndex: 0 }, layerRef, zoom, zoomBy, reset };
}

export function ZoomBar({ zoom, zoomBy, reset, className = '' }) {
  return (
    <div className={`flex items-center gap-1 ${className}`} role="group" aria-label="Zoom">
      <button type="button" className="btn btn-sm btn-icon" aria-label="Zoom out" title="Zoom out (-)" onClick={() => zoomBy(0.8)} disabled={zoom <= 1}><ZoomOut size={13} /></button>
      <button type="button" className="btn btn-sm min-w-[3.6rem] font-mono tnum" aria-label="Fit to view" title="Fit (0)" onClick={reset}>{Math.round(zoom * 100)}%</button>
      <button type="button" className="btn btn-sm btn-icon" aria-label="Zoom in" title="Zoom in (+)" onClick={() => zoomBy(1.25)}><ZoomIn size={13} /></button>
      <span className="ml-1 hidden items-center gap-1 text-[10.5px] text-[var(--fg-faint)] sm:inline-flex"><Scan size={11} /> Ctrl+wheel, drag, double-click</span>
    </div>
  );
}
