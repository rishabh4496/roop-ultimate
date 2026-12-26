// Things drawn in the frame's own pixels over the picture. They follow zoom and pan without a React render.
import { useEffect, useRef, type PointerEvent, type ReactNode } from 'react';
import { transientStore } from '@state/transientStore';
import { maskOf } from '../engine/payload';
import { useStudio } from '../engine/studio';
import { studio } from './actions';

/** A box of w x h frame pixels laid exactly over the picture: fitted, zoomed about its centre, then moved by pan. */
export function OnPicture({ w, h, children }: { w: number; h: number; children: ReactNode }) {
  const box = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const el = box.current;
    const host = el?.parentElement;
    if (!el || !host) return undefined;
    const place = () => {
      const { zoom, pan } = transientStore.getState();
      const k = Math.min(host.clientWidth / w, host.clientHeight / h) * zoom;
      el.style.transform = `translate(${(host.clientWidth - w * k) / 2 + pan.x}px, ${(host.clientHeight - h * k) / 2 + pan.y}px) scale(${k})`;
    };
    place();
    const size = new ResizeObserver(place);
    size.observe(host);
    const offZoom = transientStore.subscribe((s) => s.zoom, place);
    const offPan = transientStore.subscribe((s) => s.pan, place);
    return () => { size.disconnect(); offZoom(); offPan(); };
  }, [w, h]);
  return <div ref={box} className="st-on-picture" style={{ width: w, height: h }}>{children}</div>;
}

/** The engine reads the mask as grey: painted areas must be white. */
function exported(canvas: HTMLCanvasElement): string | null {
  const ctx = canvas.getContext('2d');
  if (!ctx?.getImageData(0, 0, canvas.width, canvas.height).data.some((v, i) => i % 4 === 3 && v > 0)) return null;
  const out = Object.assign(document.createElement('canvas'), { width: canvas.width, height: canvas.height });
  const o = out.getContext('2d')!;
  o.drawImage(canvas, 0, 0);
  o.globalCompositeOperation = 'source-in';
  o.fillStyle = '#fff';
  o.fillRect(0, 0, out.width, out.height);
  return out.toDataURL('image/png');
}

/** Paint where the original picture must stay. The mask goes to the engine when the stroke ends. */
export function MaskLayer({ w, h }: { w: number; h: number }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const last = useRef<{ x: number; y: number } | null>(null);
  const drawn = useRef<string | null>(null);
  const saved = useStudio((s) => maskOf(s).dataUrl);
  useEffect(() => {
    const el = canvas.current;
    const ctx = el?.getContext('2d');
    // Not after the user's own stroke: it is on the canvas already.
    if (!el || !ctx || (saved === drawn.current && saved)) return undefined;
    ctx.globalCompositeOperation = 'source-over';
    ctx.clearRect(0, 0, w, h);
    if (!saved) { drawn.current = null; return undefined; }
    let alive = true;
    const img = new Image();
    img.onload = () => {
      if (!alive) return;
      ctx.drawImage(img, 0, 0, w, h);
      ctx.globalCompositeOperation = 'source-in';
      ctx.fillStyle = INK;
      ctx.fillRect(0, 0, w, h);
      drawn.current = saved;
    };
    img.src = saved;
    return () => { alive = false; drawn.current = null; };
  }, [saved, w, h]);

  const at = (e: PointerEvent<HTMLCanvasElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    return { x: ((e.clientX - r.left) / r.width) * w, y: ((e.clientY - r.top) / r.height) * h };
  };
  const draw = (e: PointerEvent<HTMLCanvasElement>) => {
    const ctx = canvas.current?.getContext('2d');
    if (!ctx || !last.current) return;
    const { size, erase } = studio().brush;
    const to = at(e);
    ctx.globalCompositeOperation = erase ? 'destination-out' : 'source-over';
    ctx.strokeStyle = INK;
    ctx.lineWidth = size;
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(last.current.x, last.current.y);
    ctx.lineTo(to.x, to.y);
    ctx.stroke();
    last.current = to;
  };
  const end = () => {
    if (!last.current || !canvas.current) return;
    last.current = null;
    drawn.current = exported(canvas.current);
    studio().applyMask(drawn.current);
  };
  return (
    <OnPicture w={w} h={h}>
      <canvas ref={canvas} width={w} height={h} className="st-mask" aria-label="Mask: drag to paint where the original stays"
        onPointerDown={(e) => { if (e.button) return; e.stopPropagation(); e.currentTarget.setPointerCapture(e.pointerId); last.current = at(e); draw(e); }}
        onPointerMove={draw} onPointerUp={end} onPointerCancel={end} />
    </OnPicture>
  );
}
/** Rubylith red, what a mask has always looked like on a light table. */
const INK = '#e5533d';
