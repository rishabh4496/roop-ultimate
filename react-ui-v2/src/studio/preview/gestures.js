import { useCallback, useEffect, useRef } from 'react';

// Pointer gestures for the viewport canvas: wheel / pinch zoom about the cursor, drag, middle-drag and
// Space+drag pan, two-finger pinch, double-click Fit <-> 100%. Nothing here sets React state: it all goes
// through PreviewView, which writes the transforms.

const NO_PAN = '[data-wipe],button,input,textarea,select,[role="slider"],.pv-mm,.pv-tb,.pv-pop';
const NO_DBL = '[data-face],[data-wipe],button,input,.pv-mm,.pv-tb,.pv-pop';
const DRAG_PX = 4;

/** The pane (or the canvas itself) a pointer is over, with its registration and screen rect. */
function regAt(view, canvas, target) {
  const pane = target?.closest?.('[data-pv-pane]');
  const parent = pane && canvas.contains(pane) ? pane : canvas;
  const reg = view.regOf(parent) || view.mainReg;
  return reg ? { reg, rect: parent.getBoundingClientRect() } : null;
}

export function useGestures(view, canvasRef, space) {
  const ptrs = useRef(new Map());
  const pan = useRef(null);
  const pinch = useRef(null);
  const suppress = useRef(false);
  // The Viewport swaps the view (the Grid mode's sweep has its own). onPointerDownCapture is memoised once
  // and reaches startPan from its first render, so startPan reads the live view through this ref.
  const live = useRef(view);
  live.current = view;

  useEffect(() => {
    const el = canvasRef.current;
    if (!el) return undefined;
    const onWheel = (e) => {
      if (e.target.closest?.('.pv-pop,.pv-tb')) return;
      const hit = regAt(view, el, e.target);
      if (!hit) return;
      e.preventDefault();
      const dy = e.deltaY * (e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? 400 : 1);
      // A trackpad pinch arrives as ctrl+wheel with small deltas: it needs a steeper curve than a wheel notch.
      const factor = Math.exp(-Math.max(-300, Math.min(300, dy)) * (e.ctrlKey ? 0.012 : 0.0014));
      view.zoomBy(factor, hit.reg, e.clientX - hit.rect.left, e.clientY - hit.rect.top);
    };
    el.addEventListener('wheel', onWheel, { passive: false });
    return () => el.removeEventListener('wheel', onWheel);
  }, [view, canvasRef]);

  const startPan = (e, now) => {
    const el = canvasRef.current;
    const hit = regAt(live.current, el, e.target);
    if (!hit) return;
    pan.current = { id: e.pointerId, x: e.clientX, y: e.clientY, sx: e.clientX, sy: e.clientY, started: false, reg: hit.reg };
    if (now) beginPan(e.pointerId);
  };
  const beginPan = (id) => {
    const el = canvasRef.current;
    pan.current.started = true;
    try { el.setPointerCapture(id); } catch { /* pointer already gone */ }
    el.classList.add('pv-grabbing');
  };
  const endPan = (id) => {
    const p = pan.current;
    if (!p || p.id !== id) return;
    const el = canvasRef.current;
    if (p.started) {
      suppress.current = true;   // the click that follows a drag must not pick a face
      setTimeout(() => { suppress.current = false; }, 0);
      try { el.releasePointerCapture(id); } catch { /* released */ }
      el.classList.remove('pv-grabbing');
    }
    pan.current = null;
  };

  const onPointerDownCapture = useCallback((e) => {
    if (e.target.closest?.(NO_PAN)) return;
    if (e.button === 1 || (e.button === 0 && space.current.held)) {
      e.preventDefault();
      e.stopPropagation();   // Space / middle button pan wins over the active tool
      space.current.used = true;
      startPan(e, true);
    }
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  const onPointerDown = useCallback((e) => {
    if (e.button !== 0 && e.pointerType === 'mouse') return;
    if (e.target.closest?.(NO_PAN)) return;
    ptrs.current.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (ptrs.current.size === 2) {
      pan.current = null;
      const [a, b] = Array.from(ptrs.current.values());
      pinch.current = { d: Math.hypot(a.x - b.x, a.y - b.y) || 1, mx: (a.x + b.x) / 2, my: (a.y + b.y) / 2 };
      return;
    }
    if (view.pannable && !pan.current) startPan(e, false);
  }, [view]); // eslint-disable-line react-hooks/exhaustive-deps

  const onPointerMove = useCallback((e) => {
    if (ptrs.current.has(e.pointerId)) ptrs.current.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (pinch.current && ptrs.current.size >= 2) {
      const [a, b] = Array.from(ptrs.current.values());
      const d = Math.hypot(a.x - b.x, a.y - b.y) || 1;
      const mx = (a.x + b.x) / 2;
      const my = (a.y + b.y) / 2;
      const hit = regAt(view, canvasRef.current, e.target);
      const p = view.placeMain();
      if (hit && p) {
        view.zoomTo(p.W * (d / pinch.current.d), hit.reg, mx - hit.rect.left, my - hit.rect.top);
        view.panBy(mx - pinch.current.mx, my - pinch.current.my, hit.reg);
      }
      pinch.current = { d, mx, my };
      return;
    }
    const p = pan.current;
    if (!p || p.id !== e.pointerId) return;
    if (!p.started) {
      if (Math.hypot(e.clientX - p.sx, e.clientY - p.sy) < DRAG_PX) return;
      beginPan(e.pointerId);
    }
    view.panBy(e.clientX - p.x, e.clientY - p.y, p.reg);
    p.x = e.clientX;
    p.y = e.clientY;
  }, [view]); // eslint-disable-line react-hooks/exhaustive-deps

  const onPointerUp = useCallback((e) => {
    ptrs.current.delete(e.pointerId);
    if (ptrs.current.size < 2) pinch.current = null;
    endPan(e.pointerId);
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  const onClickCapture = useCallback((e) => {
    if (suppress.current) { e.stopPropagation(); e.preventDefault(); }
  }, []);

  const onDoubleClick = useCallback((e) => {
    if (e.target.closest?.(NO_DBL)) return;
    const hit = regAt(view, canvasRef.current, e.target);
    if (hit) view.toggleFit100(hit.reg, e.clientX - hit.rect.left, e.clientY - hit.rect.top);
  }, [view, canvasRef]);

  return { onPointerDownCapture, onPointerDown, onPointerMove, onPointerUp, onPointerCancel: onPointerUp, onClickCapture, onDoubleClick };
}
