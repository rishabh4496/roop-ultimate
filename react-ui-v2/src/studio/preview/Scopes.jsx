import React, { useEffect, useRef, useState } from 'react';
import { X } from 'lucide-react';
import { usePvPrefs } from './prefs';
import { analyse, phosphor, columnsToRaster, BAR_TARGETS, SKIN_DEG, SKIN_TOL_DEG, VEC } from './scopeMath';

// The scopes panel over the viewport (1.0's BroadcastScopesDock). It reads the swap preview or the original
// frame the viewport already holds (same-origin URLs, never a new engine request) and redraws only when that
// image, the scope kind or the side changes.

const DW = 320;
const DH = 180;
const SAMPLE_W = 240;
const KINDS = [['parade', 'RGB parade'], ['luma', 'Waveform'], ['vector', 'Vectorscope']];

function loadPixels(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.decoding = 'async';
    img.onload = () => {
      const w = SAMPLE_W;
      const h = Math.max(8, Math.round((SAMPLE_W * (img.naturalHeight || 9)) / (img.naturalWidth || 16)));
      const c = document.createElement('canvas');
      c.width = w; c.height = h;
      const ctx = c.getContext('2d', { willReadFrequently: true });
      ctx.drawImage(img, 0, 0, w, h);
      try { resolve({ data: ctx.getImageData(0, 0, w, h).data, w, h }); } catch (e) { reject(e); }
    };
    img.onerror = () => reject(new Error('image did not load'));
    img.src = src;
  });
}

function rasterCanvas(w, h, paint) {
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  const ctx = c.getContext('2d');
  const id = ctx.createImageData(w, h);
  paint(id.data);
  ctx.putImageData(id, 0, 0);
  return c;
}

const M = { l: 30, r: 6, t: 8, b: 8 };
function drawLevels(ctx) {
  const ph = DH - M.t - M.b;
  ctx.font = '9px ui-monospace, monospace';
  ctx.textAlign = 'right';
  for (const v of [0, 25, 50, 75, 100]) {
    const y = M.t + (1 - v / 100) * ph;
    ctx.strokeStyle = v === 0 || v === 100 ? 'rgba(255,255,255,.28)' : 'rgba(255,255,255,.1)';
    ctx.setLineDash(v === 0 || v === 100 ? [] : [2, 3]);
    ctx.beginPath(); ctx.moveTo(M.l, y + 0.5); ctx.lineTo(DW - M.r, y + 0.5); ctx.stroke();
    ctx.fillStyle = 'rgba(255,255,255,.45)';
    ctx.fillText(`${v}`, M.l - 4, y + 3);
  }
  ctx.setLineDash([]);
}

export function drawScope(canvas, a, kind) {
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, DW, DH);
  ctx.fillStyle = '#07090d';
  ctx.fillRect(0, 0, DW, DH);
  ctx.imageSmoothingEnabled = true;
  const pw = DW - M.l - M.r;
  const ph = DH - M.t - M.b;
  if (kind === 'luma') {
    const r = rasterCanvas(a.w, 256, (out) => phosphor(out, columnsToRaster(a.wave, a.w), [110, 231, 183]));
    ctx.drawImage(r, M.l, M.t, pw, ph);
    drawLevels(ctx);
  } else if (kind === 'parade') {
    const cols = [[248, 113, 113], [74, 222, 128], [96, 165, 250]];
    const cw = pw / 3;
    a.parade.forEach((counts, k) => {
      const r = rasterCanvas(a.w, 256, (out) => phosphor(out, columnsToRaster(counts, a.w), cols[k]));
      ctx.drawImage(r, M.l + k * cw, M.t, cw, ph);
    });
    drawLevels(ctx);
    ctx.strokeStyle = 'rgba(255,255,255,.16)';
    for (const k of [1, 2]) { ctx.beginPath(); ctx.moveTo(M.l + k * cw + 0.5, M.t); ctx.lineTo(M.l + k * cw + 0.5, M.t + ph); ctx.stroke(); }
    ctx.font = '9px ui-monospace, monospace';
    ctx.textAlign = 'left';
    ['R', 'G', 'B'].forEach((t, k) => { ctx.fillStyle = `rgb(${cols[k].join(',')})`; ctx.fillText(t, M.l + k * cw + 4, M.t + 10); });
  } else {
    const size = DH - 8;
    const x0 = (DW - size) / 2;
    const y0 = 4;
    const cx = x0 + size / 2;
    const cy = y0 + size / 2;
    const rad = size / 2;
    const r = rasterCanvas(VEC, VEC, (out) => phosphor(out, a.vec, [125, 211, 252], 1.1));
    ctx.drawImage(r, x0, y0, size, size);
    ctx.strokeStyle = 'rgba(255,255,255,.12)';
    for (const f of [0.25, 0.5, 0.75, 1]) { ctx.beginPath(); ctx.arc(cx, cy, rad * f, 0, Math.PI * 2); ctx.stroke(); }
    ctx.beginPath(); ctx.moveTo(cx - rad, cy); ctx.lineTo(cx + rad, cy); ctx.moveTo(cx, cy - rad); ctx.lineTo(cx, cy + rad); ctx.stroke();
    // A full-scale chroma of 128 maps to the rim.
    const at = (cb, cr) => [cx + (cb / 128) * rad, cy - (cr / 128) * rad];
    ctx.font = '8px ui-monospace, monospace';
    ctx.textAlign = 'center';
    for (const t of BAR_TARGETS) {
      const [tx, ty] = at(t.cb, t.cr);
      ctx.strokeStyle = 'rgba(255,255,255,.45)';
      ctx.strokeRect(tx - 3.5, ty - 3.5, 7, 7);
      ctx.fillStyle = 'rgba(255,255,255,.55)';
      ctx.fillText(t.label, tx, ty - 6);
    }
    const line = (deg, alpha, dash) => {
      const a2 = (deg * Math.PI) / 180;
      ctx.strokeStyle = `rgba(251,191,36,${alpha})`;
      ctx.setLineDash(dash);
      ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(cx + Math.cos(a2) * rad, cy - Math.sin(a2) * rad); ctx.stroke();
      ctx.setLineDash([]);
    };
    line(SKIN_DEG - SKIN_TOL_DEG, 0.25, [2, 3]);
    line(SKIN_DEG + SKIN_TOL_DEG, 0.25, [2, 3]);
    ctx.lineWidth = 1.5; line(SKIN_DEG, 0.9, []); ctx.lineWidth = 1;
  }
}

export default function Scopes({ swapSrc, origSrc }) {
  const prefs = usePvPrefs();
  const kind = prefs.scopeKind;
  const side = prefs.scopeSide === 'orig' || !swapSrc ? 'orig' : 'swap';
  const src = side === 'swap' ? swapSrc : origSrc;
  const canvas = useRef(null);
  const [res, setRes] = useState({ src: '', a: null, error: '' });
  useEffect(() => {
    if (!src) { setRes({ src: '', a: null, error: '' }); return undefined; }
    let alive = true;
    loadPixels(src)
      .then(({ data, w, h }) => { if (alive) setRes({ src, a: analyse(data, w, h), error: '' }); })
      .catch(() => { if (alive) setRes({ src, a: null, error: 'This frame cannot be read back (cross-origin or not loaded).' }); });
    return () => { alive = false; };
  }, [src]);
  useEffect(() => { if (res.a && canvas.current) drawScope(canvas.current, res.a, kind); }, [res, kind]);
  const st = res.a?.stats;
  return (
    <div className="pv-scopes" data-testid="pv-scopes-panel" data-kind={kind} data-side={side} onPointerDown={(e) => e.stopPropagation()} onWheel={(e) => e.stopPropagation()}>
      <div className="pv-scopes-head">
        {KINDS.map(([id, label]) => (
          <button key={id} type="button" className={`chip !h-6 ${kind === id ? 'on' : ''}`} aria-pressed={kind === id} onClick={() => prefs.set({ scopeKind: id })} data-testid={`pv-scope-${id}`}>{label}</button>
        ))}
        <span className="flex-1" />
        <button type="button" className={`chip !h-6 ${side === 'swap' ? 'on' : ''}`} aria-pressed={side === 'swap'} disabled={!swapSrc} onClick={() => prefs.set({ scopeSide: 'swap' })} data-testid="pv-scope-swap">Swap</button>
        <button type="button" className={`chip !h-6 ${side === 'orig' ? 'on' : ''}`} aria-pressed={side === 'orig'} onClick={() => prefs.set({ scopeSide: 'orig' })} data-testid="pv-scope-orig">Original</button>
        <button type="button" className="btn btn-ghost btn-sm btn-icon !h-6 !w-6" aria-label="Close scopes" onClick={() => prefs.set({ scopes: false })}><X size={12} /></button>
      </div>
      <canvas ref={canvas} width={DW} height={DH} className="pv-scopes-canvas" role="img"
        aria-label={`${KINDS.find(([id]) => id === kind)?.[1]} of the ${side === 'swap' ? 'swapped' : 'original'} frame`} />
      <div className="pv-scopes-stats" data-testid="pv-scope-stats">
        {res.error ? <span className="text-[var(--warn)]">{res.error}</span>
          : !st ? <span>{src ? 'reading…' : 'no frame'}</span>
          : kind === 'vector'
            ? <span title={`Share of coloured samples whose hue is within ±${SKIN_TOL_DEG}° of the ${SKIN_DEG}° skin-tone line`}>on skin line {st.skinPct == null ? '—' : `${Math.round(st.skinPct)}%`} of coloured pixels</span>
            : <span>luma {st.min}–{st.max}% · avg {st.avg}%{st.clipHiPct >= 0.5 ? ` · ${st.clipHiPct.toFixed(1)}% clipped white` : ''}{st.clipLoPct >= 0.5 ? ` · ${st.clipLoPct.toFixed(1)}% crushed black` : ''}</span>}
      </div>
    </div>
  );
}
