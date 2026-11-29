import React, { useRef } from 'react';
import { numIn, usePref } from './prefs';

// ── SplitPane: a main area and a resizable detail drawer beside it ───────────
// One pattern for every list/detail screen in ScreensA. Wide (>= 1280px) the drawer sits on the right
// and its separator can be dragged or driven with the keyboard like a window splitter:
//   Left/Right  +-16 px (Shift: +-64)   Home/End  smallest/largest   Enter or double-click  default
// During a drag only a CSS variable is written (rAF-throttled); React state is committed on release and
// persisted as roop.v2.sa.split.<id>. Narrower than 1280px the drawer stacks under the main area and the
// separator disappears (layout lives in screens-a.css).

const clamp = (v, lo, hi) => Math.min(Math.max(v, lo), Math.max(lo, hi));

export function SplitPane({
  id, open = true, side, children, defaultSize = 360, min = 280, max = 760, minMain = 420,
  label = 'Resize the details panel', className = '', mainClass = '', sideClass = '', sideLabel = 'Details', testid,
}) {
  const rootRef = useRef(null);
  const handleRef = useRef(null);
  const drag = useRef(null);
  const [stored, setStored] = usePref(`split.${id}`, defaultSize, numIn(0, 4000));
  const size = clamp(stored, min, max);

  const limit = () => {
    const w = rootRef.current?.getBoundingClientRect().width || 0;
    return w ? Math.min(max, w - minMain) : max;
  };
  const paint = (v) => {
    rootRef.current?.style.setProperty('--sa-side', `${Math.round(v)}px`);
    handleRef.current?.setAttribute('aria-valuenow', String(Math.round(v)));
  };
  const setTo = (v) => { const next = Math.round(clamp(v, min, limit())); paint(next); setStored(next); };

  const onPointerDown = (e) => {
    if (e.button !== 0) return;
    e.preventDefault();
    e.currentTarget.setPointerCapture(e.pointerId);
    drag.current = { x: e.clientX, start: size, cur: size, raf: 0 };
    rootRef.current?.classList.add('sa-dragging');
  };
  const onPointerMove = (e) => {
    const d = drag.current;
    if (!d) return;
    d.cur = clamp(d.start - (e.clientX - d.x), min, limit());
    if (!d.raf) d.raf = requestAnimationFrame(() => { d.raf = 0; paint(d.cur); });
  };
  const onPointerUp = (e) => {
    const d = drag.current;
    if (!d) return;
    drag.current = null;
    cancelAnimationFrame(d.raf);
    rootRef.current?.classList.remove('sa-dragging');
    try { e.currentTarget.releasePointerCapture(e.pointerId); } catch { /* already released */ }
    setTo(d.cur);
  };
  const onKeyDown = (e) => {
    const step = e.shiftKey ? 64 : 16;
    if (e.key === 'ArrowLeft' || e.key === 'ArrowUp') setTo(size + step);
    else if (e.key === 'ArrowRight' || e.key === 'ArrowDown') setTo(size - step);
    else if (e.key === 'Home') setTo(min);
    else if (e.key === 'End') setTo(max);
    else if (e.key === 'Enter') setTo(defaultSize);
    else return;
    e.preventDefault();
  };

  return (
    <div ref={rootRef} className={`sa-split ${open ? 'sa-split-open' : ''} ${className}`} style={{ '--sa-side': `${size}px` }} data-testid={testid}>
      <div className={`sa-split-main ${mainClass}`}>{children}</div>
      {open && (
        <div ref={handleRef} role="separator" aria-orientation="vertical" tabIndex={0} aria-label={label}
          aria-valuemin={min} aria-valuemax={max} aria-valuenow={size}
          className="sa-split-handle" onPointerDown={onPointerDown} onPointerMove={onPointerMove}
          onPointerUp={onPointerUp} onPointerCancel={onPointerUp} onKeyDown={onKeyDown} onDoubleClick={() => setTo(defaultSize)} />
      )}
      {open && <aside className={`sa-split-side ${sideClass}`} aria-label={sideLabel}>{side}</aside>}
    </div>
  );
}

export default SplitPane;
