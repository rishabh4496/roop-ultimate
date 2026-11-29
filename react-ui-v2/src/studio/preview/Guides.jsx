import React from 'react';
import { ASPECTS } from './prefs';

// Composition guides, drawn inside the stage so they move and scale with the picture (frame pixels,
// non-scaling strokes). Purely visual: nothing here is sent to the engine.

/** The crop frame an aspect choice describes, centred in the picture. */
export function cropRect(w, h, aspect) {
  const a = ASPECTS[aspect];
  if (!a) return { x: 0, y: 0, w, h };
  const cw = a > w / h ? w : h * a;
  const ch = a > w / h ? w / a : h;
  return { x: (w - cw) / 2, y: (h - ch) / 2, w: cw, h: ch };
}

const inset = (r, f) => ({ x: r.x + r.w * f, y: r.y + r.h * f, w: r.w * (1 - 2 * f), h: r.h * (1 - 2 * f) });

export default function Guides({ nat, prefs }) {
  if (!nat.w || !nat.h || !prefs.guidesOn) return null;
  const { thirds, cross, action, title, aspect } = prefs;
  if (!(thirds || cross || action || title || aspect !== 'off')) return null;
  const f = cropRect(nat.w, nat.h, aspect);
  const line = (x1, y1, x2, y2, k) => <line key={k} x1={x1} y1={y1} x2={x2} y2={y2} className="pv-gl" />;
  const a = inset(f, 0.035);
  const t = inset(f, 0.05);
  return (
    <svg className="pv-guides" viewBox={`0 0 ${nat.w} ${nat.h}`} preserveAspectRatio="none" aria-hidden="true" data-testid="pv-guides">
      {aspect !== 'off' && (
        <>
          <path d={`M0,0H${nat.w}V${nat.h}H0Z M${f.x},${f.y}V${f.y + f.h}H${f.x + f.w}V${f.y}Z`} fillRule="evenodd" className="pv-gmask" />
          <rect x={f.x} y={f.y} width={f.w} height={f.h} className="pv-gl pv-gframe" />
        </>
      )}
      {thirds && [1, 2].flatMap((i) => [
        line(f.x + (f.w * i) / 3, f.y, f.x + (f.w * i) / 3, f.y + f.h, `tv${i}`),
        line(f.x, f.y + (f.h * i) / 3, f.x + f.w, f.y + (f.h * i) / 3, `th${i}`),
      ])}
      {cross && [
        line(f.x + f.w / 2, f.y, f.x + f.w / 2, f.y + f.h, 'cv'),
        line(f.x, f.y + f.h / 2, f.x + f.w, f.y + f.h / 2, 'ch'),
      ]}
      {action && <rect x={a.x} y={a.y} width={a.w} height={a.h} className="pv-gl pv-gdash" />}
      {title && <rect x={t.x} y={t.y} width={t.w} height={t.h} className="pv-gl pv-gdash pv-gtitle" />}
    </svg>
  );
}
