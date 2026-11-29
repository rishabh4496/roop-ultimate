import React, { useCallback, useEffect, useRef, useState } from 'react';
import { clamp, numPref, writePref } from './prefs';

// A small pointer + keyboard splitter for ScreensB's list/detail layouts and resizable boxes.
// While dragging, the size is written straight to a CSS variable from a rAF-throttled handler (no React
// render per pointermove); React state and localStorage are committed once, on pointerup or a key press.

export function Handle({ orientation = 'vertical', label, value, min, max, step = 16, getMax, invert = false, onDrag, onCommit, onReset, className = '', ...rest }) {
  const ref = useRef(null);
  const live = useRef(value);
  useEffect(() => { live.current = value; }, [value]);
  const horizontal = orientation === 'vertical'; // a vertical bar is dragged along x
  const limit = useCallback(() => Math.max(min, Math.min(max, getMax ? getMax() : max)), [min, max, getMax]);

  const down = (e) => {
    if (e.button !== 0) return;
    e.preventDefault();
    const el = ref.current;
    if (!el) return;
    try { el.setPointerCapture(e.pointerId); } catch { /* pointer already gone */ }
    const start = { p: horizontal ? e.clientX : e.clientY, v: live.current };
    let next = start.v;
    let raf = 0;
    const paint = () => { raf = 0; live.current = next; onDrag(next); el.setAttribute('aria-valuenow', String(Math.round(next))); };
    const move = (ev) => {
      const d = (horizontal ? ev.clientX : ev.clientY) - start.p;
      next = clamp(start.v + (invert ? -d : d), min, limit());
      if (!raf) raf = requestAnimationFrame(paint);
    };
    const up = () => {
      cancelAnimationFrame(raf);
      el.removeEventListener('pointermove', move);
      el.removeEventListener('pointerup', up);
      el.removeEventListener('pointercancel', up);
      el.classList.remove('dragging');
      paint();
      onCommit(next);
    };
    el.classList.add('dragging');
    el.addEventListener('pointermove', move);
    el.addEventListener('pointerup', up);
    el.addEventListener('pointercancel', up);
  };

  const key = (e) => {
    const grow = horizontal ? 'ArrowRight' : 'ArrowDown';
    const shrink = horizontal ? 'ArrowLeft' : 'ArrowUp';
    const k = e.key;
    let next = null;
    const big = e.shiftKey ? step * 4 : step;
    if (k === grow) next = live.current + (invert ? -big : big);
    else if (k === shrink) next = live.current - (invert ? -big : big);
    else if (k === 'Home') next = min;
    else if (k === 'End') next = limit();
    else if (k === 'Enter' && onReset) { e.preventDefault(); onReset(); return; }
    if (next == null) return;
    e.preventDefault();
    next = clamp(next, min, limit());
    live.current = next;
    onDrag(next);
    onCommit(next);
  };

  return (
    <div ref={ref} role="separator" tabIndex={0} aria-orientation={orientation} aria-label={label}
      aria-valuenow={Math.round(value)} aria-valuemin={min} aria-valuemax={max}
      className={`sb-handle sb-handle-${orientation} ${className}`}
      onPointerDown={down} onKeyDown={key} onDoubleClick={onReset} {...rest} />
  );
}

/**
 * Two panes side by side with a draggable divider; stacked (divider hidden) below 1280px.
 * `side="first"` sizes the first pane in px and the second takes the rest; `side="second"` the reverse.
 * `collapsed` shows the sized pane at `collapsedSize` px and disables the divider.
 */
export function SplitPane({ id, initial, min = 220, max = 640, side = 'first', collapsed = false, collapsedSize = 52, label = 'Resize panes', className = '', children }) {
  const [size, setSize] = useState(() => numPref(`split.${id}`, initial, min, max));
  const box = useRef(null);
  const paint = useCallback((v) => { box.current?.style.setProperty('--sb-split', `${v}px`); }, []);
  const getMax = useCallback(() => (box.current ? box.current.clientWidth - 320 : max), [max]);
  const commit = useCallback((v) => { setSize(v); writePref(`split.${id}`, v); }, [id]);
  const reset = useCallback(() => { paint(initial); commit(initial); }, [paint, commit, initial]);
  const [a, b] = React.Children.toArray(children);
  const handle = (
    <Handle orientation="vertical" label={label} value={size} min={min} max={max} getMax={getMax} invert={side === 'second'}
      onDrag={paint} onCommit={commit} onReset={reset} />
  );
  return (
    <div ref={box} className={`sb-split ${side === 'second' ? 'sb-split-r' : ''} ${collapsed ? 'sb-split-collapsed' : ''} ${className}`}
      style={{ '--sb-split': `${size}px`, '--sb-collapsed': `${collapsedSize}px` }}>
      {a}
      {!collapsed && handle}
      {collapsed && <span className="sb-handle-gap" aria-hidden="true" />}
      {b}
    </div>
  );
}

/** A box whose height the user can drag from a handle under it; the size persists. Children fill it. */
export function ResizeBox({ id, initial, min = 200, max = 1000, label = 'Resize preview', className = '', children, ...rest }) {
  const [size, setSize] = useState(() => numPref(`box.${id}`, initial, min, max));
  const box = useRef(null);
  const paint = useCallback((v) => { box.current?.style.setProperty('--sb-h', `${v}px`); }, []);
  const getMax = useCallback(() => Math.max(min, window.innerHeight - 120), [min]);
  const commit = useCallback((v) => { setSize(v); writePref(`box.${id}`, v); }, [id]);
  const reset = useCallback(() => { paint(initial); commit(initial); }, [paint, commit, initial]);
  return (
    <div className={className}>
      <div ref={box} className="sb-rbox" style={{ '--sb-h': `${size}px` }} {...rest}>{children}</div>
      <Handle orientation="horizontal" label={label} value={size} min={min} max={max} getMax={getMax} step={24}
        onDrag={paint} onCommit={commit} onReset={reset} />
    </div>
  );
}
