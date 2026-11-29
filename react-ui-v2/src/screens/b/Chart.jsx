import React, { useId, useMemo, useState } from 'react';
import { buildPath, summarize } from './chartMath';

// Plain-SVG time series for the System and Tuning pages. No chart library: a window of samples in,
// one line + one soft area out. A null sample breaks the line (the poll missed or the probe has no
// value), it is never drawn as zero.

const W = 240;

const finite = (v) => typeof v === 'number' && Number.isFinite(v);

export function Spark({ data, lo = 0, hi = 100, autoHi = false, color = 'var(--accent-2)', label, unit = '%', height = 64, decimals = 0, note, refLine, emptyText = 'waiting for samples', testId }) {
  const gid = useId();
  const [hover, setHover] = useState(null);
  const top = useMemo(() => {
    if (!autoHi) return hi;
    const peak = Math.max(0, ...data.filter(finite));
    return Math.max(hi, Math.ceil(peak * 1.2));
  }, [data, hi, autoHi]);
  const line = useMemo(() => buildPath(data, height, lo, top), [data, height, lo, top]);
  const fill = useMemo(() => buildPath(data, height, lo, top, true), [data, height, lo, top]);
  const s = summarize(data);
  const fmt = (v) => (finite(v) ? `${v.toFixed(decimals)}${unit}` : '—');
  const shown = hover != null && finite(data[hover]) ? data[hover] : s?.last;
  const onMove = (e) => {
    const r = e.currentTarget.getBoundingClientRect();
    if (!r.width || data.length < 2) return;
    setHover(Math.round(Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)) * (data.length - 1)));
  };
  return (
    <figure className="sb-spark" data-testid={testId}>
      <figcaption className="flex items-baseline justify-between gap-2">
        <span className="font-mono text-[10.5px] uppercase tracking-[0.12em] text-[var(--fg-faint)]">{label}</span>
        <span className="font-mono text-[13px] font-semibold tnum" style={{ color }}>{fmt(shown)}</span>
      </figcaption>
      {note && <div className="truncate font-mono text-[10px] text-[var(--fg-faint)]" title={note}>{note}</div>}
      <svg viewBox={`0 0 ${W} ${height}`} preserveAspectRatio="none" className="sb-spark-svg" style={{ height }} role="img"
        aria-label={s ? `${label}: now ${fmt(s.last)}, average ${fmt(s.avg)}, peak ${fmt(s.peak)} over ${s.n} samples` : `${label}: no samples yet`}
        onPointerMove={onMove} onPointerLeave={() => setHover(null)}>
        <defs>
          <linearGradient id={gid} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0" stopColor={color} stopOpacity="0.38" />
            <stop offset="1" stopColor={color} stopOpacity="0" />
          </linearGradient>
        </defs>
        {[0.25, 0.5, 0.75].map((k) => <line key={k} x1="0" x2={W} y1={height * k} y2={height * k} stroke="rgba(255,255,255,.07)" vectorEffect="non-scaling-stroke" strokeDasharray="2 4" />)}
        {refLine && refLine.value > lo && refLine.value < top && <line x1="0" x2={W} y1={height - ((refLine.value - lo) / (top - lo)) * height} y2={height - ((refLine.value - lo) / (top - lo)) * height} stroke="var(--warn)" strokeDasharray="4 3" vectorEffect="non-scaling-stroke" opacity="0.8"><title>{refLine.label}</title></line>}
        {fill && <path d={fill} fill={`url(#${gid})`} />}
        {line && <path d={line} fill="none" stroke={color} strokeWidth="1.6" vectorEffect="non-scaling-stroke" strokeLinejoin="round" />}
        {hover != null && data.length > 1 && <line x1={(hover / (data.length - 1)) * W} x2={(hover / (data.length - 1)) * W} y1="0" y2={height} stroke="rgba(255,255,255,.4)" vectorEffect="non-scaling-stroke" />}
      </svg>
      <div className="flex justify-between font-mono text-[10px] text-[var(--fg-faint)]">
        <span>{s ? `avg ${fmt(s.avg)}` : emptyText}</span>
        <span>{s ? `peak ${fmt(s.peak)}` : ''}</span>
      </div>
    </figure>
  );
}
