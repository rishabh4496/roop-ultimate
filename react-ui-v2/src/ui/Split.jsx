import React, { useCallback, useEffect, useLayoutEffect, useRef, useState, useSyncExternalStore } from 'react';

// ── Splitter primitive ──────────────────────────────────────────────────────
// <Gutter> is a drag handle between two panes. It owns the pointer drag, the keyboard model and the
// ARIA separator contract; the parent owns the numbers.
//
//   value        the pane's committed size in px (what aria-valuenow reports)
//   min / max    pane size limits in px (the parent re-derives them from its container size, so a
//                shrunk window can never leave a pane unreachable)
//   reverse      true when the pane sits after the gutter (right column, bottom panel): dragging the
//                gutter towards the pane then shrinks it
//   rootRef/cssVar  the element and CSS custom property that carry the pane size. While dragging the
//                size is written there straight from a rAF-throttled handler (no React render per
//                pointermove); onCommit(px) runs once on release and on every key press.
//   onReset      double-click / Enter: back to the default.
// Keyboard: arrows (Shift = 10x), Home / End = min / max, Enter = reset.

const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const root = typeof document !== 'undefined' ? document.documentElement : null;

export function Gutter({ axis = 'x', label, value, min, max, step = 16, reverse = false, rootRef, cssVar, onCommit, onReset, className = '', ...rest }) {
  const el = useRef(null);
  const drag = useRef(null);
  const raf = useRef(0);
  const live = useRef({ value, min, max });
  useLayoutEffect(() => { live.current = { value, min, max }; });

  const paint = useCallback((v) => {
    rootRef?.current?.style.setProperty(cssVar, `${v}px`);
    el.current?.setAttribute('aria-valuenow', String(v));
  }, [rootRef, cssVar]);

  const end = useCallback(() => {
    const d = drag.current;
    if (!d) return;
    drag.current = null;
    cancelAnimationFrame(raf.current); raf.current = 0;
    el.current?.classList.remove('is-active');
    if (root) delete root.dataset.layDrag;
    paint(d.v);
    if (d.v !== d.v0) onCommit(d.v);
  }, [paint, onCommit]);

  useEffect(() => () => {
    cancelAnimationFrame(raf.current);
    if (root) delete root.dataset.layDrag;
  }, []);

  const horizontal = axis === 'x';
  const sign = reverse ? -1 : 1;

  const onPointerDown = (e) => {
    if (e.button !== 0) return;
    e.preventDefault();
    e.currentTarget.setPointerCapture(e.pointerId);
    e.currentTarget.focus({ preventScroll: true });
    const v0 = live.current.value;
    drag.current = { p0: horizontal ? e.clientX : e.clientY, v0, v: v0 };
    el.current?.classList.add('is-active');
    if (root) root.dataset.layDrag = axis;
  };
  const onPointerMove = (e) => {
    const d = drag.current;
    if (!d) return;
    const { min: lo, max: hi } = live.current;
    d.v = Math.round(clamp(d.v0 + sign * ((horizontal ? e.clientX : e.clientY) - d.p0), lo, Math.max(lo, hi)));
    if (!raf.current) raf.current = requestAnimationFrame(() => { raf.current = 0; if (drag.current) paint(drag.current.v); });
  };

  const apply = (v) => {
    const { min: lo, max: hi, value: cur } = live.current;
    const next = Math.round(clamp(v, lo, Math.max(lo, hi)));
    if (next === cur) return;
    paint(next);
    onCommit(next);
  };
  const onKeyDown = (e) => {
    const { min: lo, max: hi, value: cur } = live.current;
    const inc = horizontal ? 'ArrowRight' : 'ArrowDown';
    const dec = horizontal ? 'ArrowLeft' : 'ArrowUp';
    const k = e.key;
    if (k === inc || k === dec) apply(cur + sign * (k === inc ? 1 : -1) * step * (e.shiftKey ? 10 : 1));
    else if (k === 'Home') apply(lo);
    else if (k === 'End') apply(hi);
    else if (k === 'Enter') onReset?.();
    else return;
    // The timeline listens for arrows / Home / End on window: a focused splitter keeps them.
    e.preventDefault(); e.stopPropagation();
  };

  return (
    <div ref={el} role="separator" tabIndex={0} aria-label={label} aria-orientation={horizontal ? 'vertical' : 'horizontal'}
      aria-valuenow={value} aria-valuemin={Math.round(min)} aria-valuemax={Math.round(Math.max(min, max))}
      className={`lay-gutter lay-gutter-${horizontal ? 'x' : 'y'} ${className}`}
      onPointerDown={onPointerDown} onPointerMove={onPointerMove} onPointerUp={end} onPointerCancel={end} onLostPointerCapture={end}
      onDoubleClick={() => onReset?.()} onKeyDown={onKeyDown} {...rest} />
  );
}

// Size of an element, updated at most once a frame; null until measured.
export function useElementSize(ref) {
  const [size, setSize] = useState(null);
  useLayoutEffect(() => {
    const node = ref.current;
    if (!node) return undefined;
    let id = 0;
    const read = () => {
      id = 0;
      const w = Math.round(node.clientWidth);
      const h = Math.round(node.clientHeight);
      setSize((s) => (s && s.w === w && s.h === h ? s : { w, h }));
    };
    read();
    const ro = new ResizeObserver(() => { if (!id) id = requestAnimationFrame(read); });
    ro.observe(node);
    return () => { cancelAnimationFrame(id); ro.disconnect(); };
  }, [ref]);
  return size;
}

export function useMedia(query) {
  return useSyncExternalStore(
    (cb) => {
      const m = window.matchMedia(query);
      m.addEventListener('change', cb);
      return () => m.removeEventListener('change', cb);
    },
    () => window.matchMedia(query).matches,
    () => false,
  );
}

// The window's inner height, updated at most once a frame.
export function useWindowHeight() {
  const [h, setH] = useState(() => (typeof window === 'undefined' ? 900 : window.innerHeight));
  useEffect(() => {
    let id = 0;
    const on = () => { if (!id) id = requestAnimationFrame(() => { id = 0; setH(window.innerHeight); }); };
    window.addEventListener('resize', on);
    return () => { cancelAnimationFrame(id); window.removeEventListener('resize', on); };
  }, []);
  return h;
}
