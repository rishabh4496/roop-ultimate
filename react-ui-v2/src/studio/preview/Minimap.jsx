import React, { useLayoutEffect, useRef } from 'react';

// The navigator: a thumbnail of the shown frame with the visible rectangle on it. It exists only while the
// picture is bigger than the box (the caller decides) and the rectangle is written straight to the DOM on
// every view frame; dragging it (or using the arrow keys) pans the view.

const MAX_W = 150;
const MAX_H = 110;
const clamp01 = (v) => Math.min(1, Math.max(0, v));

export default function Minimap({ view, src, nat }) {
  const rect = useRef(null);
  const host = useRef(null);
  const k = Math.min(MAX_W / nat.w, MAX_H / nat.h);
  const w = Math.max(24, Math.round(nat.w * k));
  const h = Math.max(24, Math.round(nat.h * k));

  const paint = (p) => {
    const el = rect.current;
    if (!el || !p) return;
    const { w: bw, h: bh } = view.box;
    const wf = Math.min(1, bw / p.W);
    const hf = Math.min(1, bh / p.H);
    el.style.left = `${clamp01(-p.tx / p.W) * 100}%`;
    el.style.top = `${clamp01(-p.ty / p.H) * 100}%`;
    el.style.width = `${wf * 100}%`;
    el.style.height = `${hf * 100}%`;
  };
  useLayoutEffect(() => { paint(view.placeMain()); return view.subscribeFrame(paint); }, [view]); // eslint-disable-line react-hooks/exhaustive-deps

  const at = (e) => {
    const r = host.current.getBoundingClientRect();
    view.panTo(clamp01((e.clientX - r.left) / r.width), clamp01((e.clientY - r.top) / r.height));
  };
  const drag = useRef(false);


  return (
    <div ref={host} className="pv-mm" style={{ width: w, height: h }} role="application" tabIndex={0}
      aria-label="Navigator: drag or use the arrow keys to move the view"
      data-testid="pv-minimap"
      onPointerDown={(e) => { if (e.button !== 0) return; e.stopPropagation(); drag.current = true; e.currentTarget.setPointerCapture(e.pointerId); at(e); }}
      onPointerMove={(e) => { if (drag.current) at(e); }}
      onPointerUp={() => { drag.current = false; }} onPointerCancel={() => { drag.current = false; }}
      onDoubleClick={(e) => e.stopPropagation()}
      onKeyDown={(e) => {
        const step = e.shiftKey ? 160 : 40;
        const d = { ArrowLeft: [step, 0], ArrowRight: [-step, 0], ArrowUp: [0, step], ArrowDown: [0, -step] }[e.key];
        if (d) { e.preventDefault(); e.stopPropagation(); view.panBy(d[0], d[1]); }
      }}>
      <img src={src} alt="" draggable={false} />
      <i ref={rect} className="pv-mm-rect" />
    </div>
  );
}
