import { useState, type KeyboardEvent, type PointerEvent } from 'react';
import { useElementSize } from './hooks';
import { niceTicks, ratioOf } from './scale';

export interface Series { name: string; /** Null: no value was reported there, so the line has a gap. */ values: readonly (number | null)[] }

// Told apart by dash as well as colour, because the second and third are close for some eyes.
const TRACE = [{ stroke: 'var(--series-1)' }, { stroke: 'var(--series-2)', strokeDasharray: '6 4' }, { stroke: 'var(--series-3)', strokeDasharray: '1 4' }];
const isValue = (v: number | null | undefined): v is number => typeof v === 'number' && Number.isFinite(v);
const plain = (v: number) => v.toLocaleString(undefined, { maximumFractionDigits: 2 });

/** Path of a line that lifts over the gaps. A value alone between two gaps is drawn as a dot. */
function trace(values: readonly (number | null)[], x: (i: number) => number, y: (v: number) => number): string {
  let pen = false;
  return values.map((v, i) => {
    if (!isValue(v)) { pen = false; return ''; }
    const at = `${x(i).toFixed(1)} ${y(v).toFixed(1)}`;
    const part = pen ? `L${at}` : `M${at}${isValue(values[i + 1]) ? '' : 'h0'}`;
    pen = true;
    return part;
  }).join('');
}

export interface LineChartProps {
  /** What it shows, for the reader of the screen: "Frames per second over the last render". */
  label: string;
  /** Up to three, the tracked one first. */
  series: readonly Series[];
  /** The name of point i: a time, a run. */
  xLabel: (i: number) => string;
  format?: (value: number) => string;
  height?: number;
  /** Start the axis at zero. Default true. */
  zero?: boolean;
}

/** A line over time for data that changes seldom. Pointer or arrow keys read a point. Per-frame data belongs on a canvas. */
export function LineChart({ label, series, xLabel, format = plain, height = 160, zero = true }: LineChartProps) {
  const [ref, { width }] = useElementSize();
  const [picked, setPicked] = useState<number | null>(null);
  const count = Math.max(0, ...series.map((s) => s.values.length));
  const all = series.flatMap((s) => s.values.filter(isValue));
  if (!all.length) return <p className="m-0 text-text-3">No values recorded yet</p>;
  const ticks = niceTicks(zero ? Math.min(0, ...all) : Math.min(...all), Math.max(...all), 4);
  const [low, high] = [ticks[0], ticks[ticks.length - 1]];
  const left = Math.max(...ticks.map((t) => format(t).length)) * 7 + 8;
  const right = Math.max(left + 1, width - 6);
  const floor = height - 24;
  const x = (i: number) => left + (count > 1 ? i / (count - 1) : 0.5) * (right - left);
  const y = (v: number) => 8 + (1 - ratioOf(v, low, high)) * (floor - 8);
  const at = picked === null ? null : Math.min(picked, count - 1);
  const read = at ?? count - 1;
  const move = (e: PointerEvent<SVGSVGElement>) => setPicked(Math.max(0, Math.min(count - 1, Math.round(ratioOf(e.clientX - e.currentTarget.getBoundingClientRect().left, left, right) * (count - 1)))));
  const key = (e: KeyboardEvent<SVGSVGElement>) => {
    const to = { ArrowLeft: Math.max(0, read - 1), ArrowRight: Math.min(count - 1, read + 1), Home: 0, End: count - 1 }[e.key];
    if (to !== undefined) { e.preventDefault(); setPicked(to); }
  };
  const say = (s: Series) => { const v = s.values[read]; return isValue(v) ? format(v) : 'none'; };
  return (
    <div ref={ref} className="chart">
      <div className="chart-key" role="status">
        {series.map((s, i) => <span key={s.name}><svg width="20" height="8" style={{ width: 20 }} aria-hidden="true"><path className="trace" d="M1 4H19" style={TRACE[i % TRACE.length]} /></svg>{s.name} <b>{say(s)}</b></span>)}
        <span className="ml-auto text-text-3">{xLabel(read)}</span>
      </div>
      <svg height={height} role="slider" aria-label={label} aria-valuemin={0} aria-valuemax={count - 1} aria-valuenow={read} aria-valuetext={`${xLabel(read)}: ${series.map((s) => `${s.name} ${say(s)}`).join(', ')}`} tabIndex={0}
        onPointerMove={move} onPointerLeave={() => setPicked(null)} onKeyDown={key} onBlur={() => setPicked(null)}>
        {ticks.map((t) => <g key={t}><line className={t === low ? 'axis' : 'rule'} x1={left} x2={right} y1={y(t)} y2={y(t)} /><text x={left - 8} y={y(t) + 4} textAnchor="end">{format(t)}</text></g>)}
        <text x={left} y={height - 4}>{xLabel(0)}</text>
        {count > 1 && <text x={right} y={height - 4} textAnchor="end">{xLabel(count - 1)}</text>}
        {at !== null && <line className="axis" x1={x(at)} x2={x(at)} y1={8} y2={floor} />}
        {width > 0 && series.map((s, i) => ({ s, i })).reverse().map(({ s, i }) => <path key={s.name} className="trace" d={trace(s.values, x, y)} style={TRACE[i % TRACE.length]} />)}
        {at !== null && series.map((s, i) => { const v = s.values[at]; return isValue(v) && <circle key={s.name} cx={x(at)} cy={y(v)} r={4} fill={TRACE[i % TRACE.length].stroke} stroke="var(--panel)" strokeWidth={2} />; })}
      </svg>
    </div>
  );
}

/** A line the size of a word, for the shape only. Print the number beside it. */
export function Spark({ values, label, width = 80, height = 20 }: { values: readonly (number | null)[]; label: string; width?: number; height?: number }) {
  const all = values.filter(isValue);
  const [low, high] = all.length ? [Math.min(...all), Math.max(...all)] : [0, 1];
  return (
    <svg className="chart" role="img" aria-label={label} width={width} height={height}>
      <path className="trace" style={{ stroke: 'var(--text-2)', strokeWidth: 1.5 }} d={trace(values, (i) => 1 + (i / Math.max(1, values.length - 1)) * (width - 2), (v) => (high === low ? height / 2 : 2 + (1 - ratioOf(v, low, high)) * (height - 4)))} />
    </svg>
  );
}
