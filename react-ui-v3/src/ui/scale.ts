// The arithmetic behind the engraved scales, the chart axes, the grids and the card tilt. No DOM, no React.

/** 0..1 along a range. An empty range is 0. */
export const ratioOf = (value: number, min: number, max: number): number => (max > min ? Math.min(1, Math.max(0, (value - min) / (max - min))) : 0);

/** The nearest allowed value: on the step grid counted from `min`, inside the range, without floating-point dust. */
export function snap(value: number, min: number, max: number, step: number): number {
  if (!Number.isFinite(value)) return min;
  const steps = Math.min(Math.round((value - min) / step), Math.floor((max - min) / step + 1e-9));
  return Number((min + Math.max(0, steps) * step).toFixed(10));
}

/** How many gaps an engraved scale has, and which ticks are long: one gap per step while they fit, otherwise twenty. */
export function divisions(min: number, max: number, step: number): { count: number; major: number } {
  const steps = Math.round((max - min) / step);
  const count = steps >= 1 && steps <= 24 ? steps : 20;
  return { count, major: count <= 5 ? 1 : 5 };
}

/** Round axis values that cover lo..hi in about `want` steps. */
export function niceTicks(lo: number, hi: number, want: number): number[] {
  const span = hi - lo || Math.abs(hi) || 1;
  const raw = span / want;
  const size = 10 ** Math.floor(Math.log10(raw));
  const step = ([1, 2, 2.5, 5].find((n) => n * size >= raw * 0.999) ?? 10) * size;
  const first = Math.floor(lo / step + 1e-9);
  const last = Math.max(first + 1, Math.ceil(hi / step - 1e-9));
  return Array.from({ length: last - first + 1 }, (_, i) => Number(((first + i) * step).toPrecision(10)));
}

/** Columns of at least `least` pixels that fit in `width`. Never none. */
export const columnsFor = (width: number, least: number, gap: number): number => Math.max(1, Math.floor((width + gap) / (least + gap)));

/** Card tilt in degrees for a pointer at 0..1 on both axes: four at a corner, none in the middle. */
export const tiltOf = (x: number, y: number): { rx: number; ry: number } => ({ rx: (0.5 - y) * 8, ry: (x - 0.5) * 8 });
