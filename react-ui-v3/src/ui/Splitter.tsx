import type { KeyboardEvent, PointerEvent } from 'react';
import { dragPointer } from './drag';

export interface SplitterProps {
  /** What it resizes: "Inspector width". */
  label: string;
  /** Pixels of the pane it resizes. */
  value: number;
  min: number;
  max: number;
  onChange: (value: number) => void;
  /** At the end of a drag or key press: the time to save it. */
  onCommit?: (value: number) => void;
  /** Which side of the line the resized pane is on. */
  pane: 'before' | 'after';
  /** `x` moves left and right, between columns. */
  axis?: 'x' | 'y';
  /** Double-click goes back to this. */
  reset?: number;
}

/** The line between two panes. Drag it, or use the arrow keys (16 px), Home and End. */
export function Splitter({ label, value, min, max, onChange, onCommit, pane, axis = 'x', reset }: SplitterProps) {
  const clamp = (n: number) => Math.round(Math.min(max, Math.max(min, n)));
  const grow = pane === 'before' ? 1 : -1;
  const set = (n: number) => { onChange(clamp(n)); onCommit?.(clamp(n)); };
  const down = (e: PointerEvent<HTMLDivElement>) => {
    if (e.button !== 0) return;
    const el = e.currentTarget;
    const from = axis === 'x' ? e.clientX : e.clientY;
    const at = (p: { x: number; y: number }) => clamp(value + grow * ((axis === 'x' ? p.x : p.y) - from));
    const done = () => { delete el.dataset.dragging; };
    el.dataset.dragging = '';
    dragPointer(e, { move: (p) => onChange(at(p)), end: (p) => { done(); set(at(p)); }, cancel: () => { done(); set(value); } });
  };
  const key = (e: KeyboardEvent<HTMLDivElement>) => {
    const step = e.shiftKey ? 64 : 16;
    const [less, more] = axis === 'x' ? ['ArrowLeft', 'ArrowRight'] : ['ArrowUp', 'ArrowDown'];
    const to = { [less]: value - grow * step, [more]: value + grow * step, Home: min, End: max }[e.key];
    if (to === undefined) return;
    e.preventDefault();
    set(to);
  };
  return (
    // oxlint-disable-next-line jsx-a11y/no-noninteractive-tabindex -- a focusable separator is a widget (ARIA window splitter)
    <div role="separator" tabIndex={0} className="splitter" aria-label={label} aria-orientation={axis === 'x' ? 'vertical' : 'horizontal'} aria-valuenow={value} aria-valuemin={min} aria-valuemax={max}
      onPointerDown={down} onKeyDown={key} onDoubleClick={() => { if (reset !== undefined) set(reset); }} />
  );
}
