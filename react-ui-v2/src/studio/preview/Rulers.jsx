import React, { useLayoutEffect, useRef } from 'react';

// Kinetic Blueprint's rulers: along the top and left of the picture, never over it. Every tick is a frame pixel, taken from the
// view's own zoom and position on each view frame, so they stay true while zooming and panning.
const THICK = 20;

function draw(cv, length, across, origin, k, nat) {
  const dpr = window.devicePixelRatio || 1;
  const [w, h] = across ? [length, THICK] : [THICK, length];
  cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr);
  cv.style.width = `${w}px`; cv.style.height = `${h}px`;
  const cx = cv.getContext('2d');
  cx.scale(dpr, dpr);
  const { color, fontFamily } = getComputedStyle(cv);
  cx.fillStyle = color; cx.font = `10px ${fontFamily}`;
  // Labels at least 60 px apart: the first of 1, 2, 5, 10, 20, 50... frame pixels that gives that.
  const need = 60 / k;
  const ten = 10 ** Math.max(0, Math.floor(Math.log10(need)));
  const step = Math.max(1, [1, 2, 5, 10].map((n) => n * ten).find((n) => n >= need));
  const minor = step >= 10 ? step / 10 : 1;
  const from = Math.max(0, Math.floor(-origin / k / minor));
  const to = Math.min(nat, (length - origin) / k) / minor;
  let first = null;
  for (let i = from; i <= to; i += 1) {
    const px = i * minor;
    const at = origin + px * k;
    const major = px % step === 0;
    const len = major ? 11 : i % 5 === 0 ? 7 : 4;
    if (across) cx.fillRect(at, THICK - len, 1, len); else cx.fillRect(THICK - len, at, len, 1);
    if (major && at < length - 26) {
      if (first === null && px > 0 && at > 0) first = [px, at];
      if (across) cx.fillText(px, at + 3, 9);
      else { cx.save(); cx.translate(9, at + 3); cx.rotate(Math.PI / 2); cx.fillText(px, 0, 0); cx.restore(); }
    }
  }
  if (first) { cv.dataset.at = first[0]; cv.dataset.atX = first[1]; }
}

export default function Rulers({ view }) {
  const x = useRef(null);
  const y = useRef(null);
  useLayoutEffect(() => {
    const paint = (p) => {
      if (!p || !x.current) return;
      draw(x.current, view.box.w, true, p.tx, p.k, view.nat.w);
      draw(y.current, view.box.h, false, p.ty, p.k, view.nat.h);
    };
    paint(view.placeMain());
    return view.subscribeFrame(paint);
  }, [view]);
  return (
    <div className="pv-rulers" aria-hidden="true">
      <canvas ref={x} data-testid="ruler-x" />
      <canvas ref={y} data-testid="ruler-y" />
    </div>
  );
}
