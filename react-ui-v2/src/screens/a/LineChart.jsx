import React, { useEffect, useId, useRef, useState } from 'react';

// A small time-series chart in plain SVG (no chart library). X is the run's time, Y starts at zero.
// Hover (or Left/Right when focused) shows a guide, the point and a tooltip; Enter / click picks the run.

const H = 132;
const PAD = { l: 42, r: 12, t: 10, b: 22 };

function niceMax(v) {
  if (!(v > 0)) return 1;
  const pow = 10 ** Math.floor(Math.log10(v));
  const n = v / pow;
  return (n <= 1 ? 1 : n <= 2 ? 2 : n <= 5 ? 5 : 10) * pow;
}
const dateLabel = (t) => new Date(t * 1000).toLocaleDateString(undefined, { month: 'short', day: 'numeric' });

// `peakLabel` names the maximum: 'best' for a rate (fps, faces/s); a duration's maximum is its longest, not its best.
export default function LineChart({ id, title, unit, points, color = 'var(--accent-2)', digits = 1, onPick, activeId, format, peakLabel = 'best' }) {
  const wrap = useRef(null);
  const [w, setW] = useState(320);
  const [hover, setHover] = useState(null);
  const gid = useId().replace(/:/g, '');
  useEffect(() => {
    const el = wrap.current;
    if (!el) return undefined;
    const ro = new ResizeObserver(([e]) => setW(Math.max(180, Math.floor(e.contentRect.width))));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const fmt = format || ((v) => v.toFixed(digits));
  const pts = points.slice().sort((a, b) => a.t - b.t);
  const n = pts.length;
  const ih = H - PAD.t - PAD.b;
  const t0 = n ? pts[0].t : 0;
  const t1 = n ? pts[n - 1].t : 1;
  const top = niceMax(Math.max(0, ...pts.map((p) => p.v)));
  // Durations label longer than rates ("13h 53m"); the tick font is 10px mono.
  const left = Math.max(PAD.l, 10 + 6.2 * fmt(top).length);
  const iw = w - left - PAD.r;
  const x = (t) => left + (t1 === t0 ? iw / 2 : ((t - t0) / (t1 - t0)) * iw);
  const y = (v) => PAD.t + ih - (v / top) * ih;
  const line = pts.map((p, i) => `${i ? 'L' : 'M'}${x(p.t).toFixed(1)} ${y(p.v).toFixed(1)}`).join(' ');
  const area = n > 1 ? `${line} L${x(t1).toFixed(1)} ${PAD.t + ih} L${x(t0).toFixed(1)} ${PAD.t + ih} Z` : '';
  const avg = n ? pts.reduce((a, p) => a + p.v, 0) / n : 0;
  const best = n ? Math.max(...pts.map((p) => p.v)) : 0;

  const nearest = (clientX) => {
    const r = wrap.current.getBoundingClientRect();
    const px = clientX - r.left;
    let bi = 0; let bd = Infinity;
    pts.forEach((p, i) => { const d = Math.abs(x(p.t) - px); if (d < bd) { bd = d; bi = i; } });
    return bi;
  };
  const hp = hover != null ? pts[hover] : null;
  const onKey = (e) => {
    if (!n) return;
    if (e.key === 'ArrowLeft') setHover((h) => (h == null ? n - 1 : Math.max(0, h - 1)));
    else if (e.key === 'ArrowRight') setHover((h) => (h == null ? 0 : Math.min(n - 1, h + 1)));
    else if (e.key === 'Enter' && hp && onPick) onPick(hp.id);
    else if (e.key === 'Escape') setHover(null);
    else return;
    e.preventDefault();
  };

  return (
    <figure className="sa-chart" data-testid={`history-chart-${id}`}>
      <figcaption className="flex items-baseline justify-between gap-2">
        <span className="text-[12px] font-semibold text-white">{title}</span>
        {n > 0 && <span className="font-mono text-[10.5px] text-[var(--fg-faint)]">avg <b className="text-[var(--fg-dim)]">{fmt(avg)}</b> · {peakLabel} <b className="text-[var(--fg-dim)]">{fmt(best)}</b>{unit ? ` ${unit}` : ''}</span>}
      </figcaption>
      <div ref={wrap} className="relative mt-1" tabIndex={n ? 0 : -1} onKeyDown={onKey} onBlur={() => setHover(null)}
        aria-label={`${title} by run${n ? `, ${n} runs; use Left and Right to read each` : ''}`} role="group"
        onPointerMove={(e) => { if (n) setHover(nearest(e.clientX)); }} onPointerLeave={() => setHover(null)} onClick={(e) => { if (n && onPick) onPick(pts[nearest(e.clientX)].id); }}>
        {n === 0 ? (
          <div className="grid place-items-center text-[11.5px] text-[var(--fg-faint)]" style={{ height: H }}>No runs report this yet</div>
        ) : (
          <svg width={w} height={H} aria-hidden="true" className="block">
            <defs>
              <linearGradient id={`g${gid}`} x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor={color} stopOpacity="0.32" /><stop offset="100%" stopColor={color} stopOpacity="0" />
              </linearGradient>
            </defs>
            {[0, 0.5, 1].map((f) => (
              <g key={f}>
                <line x1={left} x2={w - PAD.r} y1={y(top * f)} y2={y(top * f)} stroke="rgba(255,255,255,0.08)" strokeDasharray={f ? '3 4' : undefined} />
                <text x={left - 6} y={y(top * f) + 3.5} textAnchor="end" className="sa-chart-tick">{fmt(top * f)}</text>
              </g>
            ))}
            {avg > 0 && <line x1={left} x2={w - PAD.r} y1={y(avg)} y2={y(avg)} stroke={color} strokeOpacity="0.45" strokeDasharray="2 4" />}
            {area && <path d={area} fill={`url(#g${gid})`} />}
            {n > 1 && <path d={line} fill="none" stroke={color} strokeWidth="1.8" strokeLinejoin="round" strokeLinecap="round" />}
            {pts.map((p, i) => <circle key={p.id} cx={x(p.t)} cy={y(p.v)} r={i === hover ? 4.5 : p.id === activeId ? 4 : 2.5} fill={p.id === activeId || i === hover ? '#fff' : color} stroke={color} strokeWidth="1.5" />)}
            {hp && <line x1={x(hp.t)} x2={x(hp.t)} y1={PAD.t} y2={PAD.t + ih} stroke="rgba(255,255,255,0.25)" />}
            <text x={left} y={H - 5} className="sa-chart-tick">{dateLabel(t0)}</text>
            {t1 > t0 && <text x={w - PAD.r} y={H - 5} textAnchor="end" className="sa-chart-tick">{dateLabel(t1)}</text>}
          </svg>
        )}
        {hp && (
          <div className="sa-chart-tip" role="status" style={{ left: Math.min(Math.max(x(hp.t), 70), w - 70), top: Math.max(4, y(hp.v) - 54) }}>
            <div className="font-mono text-[12px] font-semibold text-white">{fmt(hp.v)} {unit}</div>
            <div className="max-w-[170px] truncate text-[10.5px] text-[var(--fg-dim)]">{hp.label}</div>
            <div className="text-[10px] text-[var(--fg-faint)]">{new Date(hp.t * 1000).toLocaleString()}</div>
          </div>
        )}
      </div>
    </figure>
  );
}
