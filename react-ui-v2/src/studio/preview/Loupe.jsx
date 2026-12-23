import React, { useEffect, useRef } from 'react';
import { pickSource, readPixel } from './sample';
import { usePvPrefs } from './prefs';
import { screenToImage } from './pixelMath';

// A pixel loupe (3.5x or 8x) that follows the pointer. It samples the bitmap that is on screen (never a re-fetch):
// the magnified patch is drawn with drawImage (allowed on any image), the RGB value is read back with
// getImageData and simply left out when the browser refuses (cross-origin image).

// Source pixels across the loupe, per magnification.
const CELLS_AT = { 3.5: 49, 8: 15 };
const hex = (n) => n.toString(16).padStart(2, '0');

/** `nat`: the frame's size. The picture on screen may be a reduced copy; the numbers shown are always frame pixels. */
export default function Loupe({ hostRef, nat }) {
  const box = useRef(null);
  const cv = useRef(null);
  const txt = useRef(null);
  const zoom = usePvPrefs((p) => p.loupeZoom);
  const CELLS = CELLS_AT[zoom] || 15;
  const SIDE = Math.round(CELLS * zoom);

  useEffect(() => {
    const host = hostRef.current;
    const el = box.current;
    const ctx = cv.current.getContext('2d');
    ctx.imageSmoothingEnabled = false;
    let last = null;
    let raf = 0;
    const hide = () => { el.style.display = 'none'; };

    const draw = () => {
      raf = 0;
      if (!last) { hide(); return; }
      const { x, y, target } = last;
      const scope = target?.closest?.('[data-pv-pane]') || host;
      const hit = pickSource(scope, x, y);
      if (!hit) { hide(); return; }
      const nw = hit.el.naturalWidth || hit.el.videoWidth || hit.el.width;
      const nh = hit.el.naturalHeight || hit.el.videoHeight || hit.el.height;
      const q = nw && nh ? screenToImage({ x, y }, hit.stage.getBoundingClientRect(), nw, nh) : null;
      if (!q) { hide(); return; }
      const px = Math.floor(q.x);
      const py = Math.floor(q.y);
      ctx.clearRect(0, 0, SIDE, SIDE);
      ctx.drawImage(hit.el, px - (CELLS >> 1), py - (CELLS >> 1), CELLS, CELLS, 0, 0, SIDE, SIDE);
      const c0 = (CELLS >> 1) * zoom;
      ctx.lineWidth = 1;
      ctx.strokeStyle = '#000'; ctx.strokeRect(c0 - 0.5, c0 - 0.5, zoom + 1, zoom + 1);
      ctx.strokeStyle = '#fff'; ctx.strokeRect(c0 + 0.5, c0 + 0.5, zoom - 1, zoom - 1);
      const rgb = readPixel(hit.el, px, py);
      const k = nat.w / nw;
      txt.current.textContent = `${Math.floor(q.x * k)}, ${Math.floor(q.y * k)}${rgb ? `  #${hex(rgb[0])}${hex(rgb[1])}${hex(rgb[2])}  rgb(${rgb.join(' ')})` : ''}`;
      const h = host.getBoundingClientRect();
      const bw = SIDE + 2;
      const bh = SIDE + 28;
      let lx = x - h.left + 18;
      let ly = y - h.top + 18;
      if (lx + bw > h.width) lx = x - h.left - bw - 18;
      if (ly + bh > h.height) ly = y - h.top - bh - 18;
      el.style.display = 'block';
      el.style.transform = `translate(${Math.max(0, lx)}px, ${Math.max(0, ly)}px)`;
    };
    const move = (e) => { last = { x: e.clientX, y: e.clientY, target: e.target }; if (!raf) raf = requestAnimationFrame(draw); };
    const leave = () => { last = null; if (!raf) raf = requestAnimationFrame(draw); };
    host.addEventListener('pointermove', move);
    host.addEventListener('pointerleave', leave);
    return () => {
      host.removeEventListener('pointermove', move);
      host.removeEventListener('pointerleave', leave);
      if (raf) cancelAnimationFrame(raf);
    };
  }, [hostRef, nat.w, zoom, CELLS, SIDE]);

  return (
    <div ref={box} className="pv-loupe" style={{ display: 'none' }} aria-hidden="true" data-testid="pv-loupe" data-zoom={zoom}>
      <canvas ref={cv} width={SIDE} height={SIDE} style={{ width: SIDE, height: SIDE }} />
      <span ref={txt} className="pv-loupe-txt" style={{ maxWidth: SIDE + 2 }} />
    </div>
  );
}
