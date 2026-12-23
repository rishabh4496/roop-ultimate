import React, { useLayoutEffect, useRef, useSyncExternalStore } from 'react';
import { dragPointer } from '../../ui/drag';

/** Subscribe to one primitive derived from the view (re-renders only when that primitive changes). */
export function useViewSel(view, select) {
  return useSyncExternalStore(view.subscribe, () => select(view), () => select(view));
}

/**
 * A frame-sized box the view scales and positions (transform written by PreviewView, never by React).
 * Its parent is the region it fits into; `main` marks the Viewport's own canvas.
 */
export function Stage({ view, nat, main = false, className = '', style, children, ...rest }) {
  const ref = useRef(null);
  useLayoutEffect(() => view.attach(ref.current, { main }), [view, main]);
  return (
    <div ref={ref} data-pv-stage className={`pv-stage ${className}`} style={{ width: nat.w, height: nat.h, ...style }} {...rest}>
      {children}
    </div>
  );
}

const clampPct = (v) => Math.max(0, Math.min(100, v));

/**
 * The draggable divider of a wipe. The percentage lives in the `--pv-wipe` custom property of the stage:
 * dragging writes it from an animation frame and React state is committed once, on release.
 */
export function WipeHandle({ label, orient, value, onCommit }) {
  const ref = useRef(null);
  const live = useRef(value);
  live.current = value;
  const stageOf = () => ref.current?.closest('[data-pv-stage]');
  const write = (pct) => {
    stageOf()?.style.setProperty('--pv-wipe', `${pct}%`);
    ref.current?.setAttribute('aria-valuenow', String(Math.round(pct)));
    live.current = pct;
  };

  const down = (e) => {
    if (e.button !== 0) return;
    e.preventDefault();
    e.stopPropagation();
    const stage = stageOf();
    if (!stage) return;
    const r = stage.getBoundingClientRect();
    const from = live.current;
    let moved = false;
    const move = ({ x, y }) => { moved = true; write(clampPct(((orient === 'h' ? y - r.top : x - r.left) / (orient === 'h' ? r.height : r.width)) * 100)); };
    // A press without a move leaves the wipe where it is.
    dragPointer(e, { move, end: (p) => { if (moved) move(p); onCommit(live.current); }, cancel: () => write(from) });
  };

  const key = (e) => {
    const step = e.shiftKey ? 10 : 1;
    let next = null;
    if (e.key === 'ArrowLeft' || e.key === 'ArrowUp') next = live.current - step;
    else if (e.key === 'ArrowRight' || e.key === 'ArrowDown') next = live.current + step;
    else if (e.key === 'Home') next = 0;
    else if (e.key === 'End') next = 100;
    if (next == null) return;
    e.preventDefault();
    e.stopPropagation();   // the timeline listens for the arrows on window
    next = clampPct(next);
    write(next);
    onCommit(next);
  };

  return (
    <div ref={ref} data-wipe className={`wipe-handle pv-wipe ${orient === 'h' ? 'h' : ''}`} onPointerDown={down} onKeyDown={key}
      role="slider" tabIndex={0} aria-label={label} aria-orientation={orient === 'h' ? 'vertical' : 'horizontal'}
      aria-valuenow={Math.round(value)} aria-valuemin={0} aria-valuemax={100}
      aria-valuetext={`${Math.round(value)}% ${orient === 'h' ? 'from the top' : 'from the left'}`} title="Drag, or use the arrow keys (Shift = 10)" />
  );
}
