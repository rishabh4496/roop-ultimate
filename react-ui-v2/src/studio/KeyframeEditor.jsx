import React, { useEffect, useRef, useState } from 'react';
import { postJSON } from '@engine/api';
import { DEFAULT_BEZIER, curvePath, uiFrameOf } from '@engine/components/faceswap/identityKeyframes.js';

// The identity keyframe editor of React UI 1.0 (timeline/IdentityKeyframeInspector.jsx), for the Blend tab:
// the share of each blended source at one keyframe, a draggable bezier for the segment to the next one, and
// the engine's reading of the whole track (POST /api/identity/keyframes/evaluate): the angle between
// consecutive keyframe identities and the largest frame-to-frame step on the identity sphere.

const BOX = 120;
const PAD = 12;
const PRESETS = [
  ['Ease in-out', [0.42, 0, 0.58, 1]],
  ['Ease in', [0.42, 0, 1, 1]],
  ['Ease out', [0, 0, 0.58, 1]],
  ['Fast start', [0.1, 0.9, 0.3, 1]],
];
const deg = (rad) => (rad * 180) / Math.PI;
const clamp01 = (n) => Math.max(0, Math.min(1, n));

/** The engine's reading of the keyframed track, re-read 300 ms after the track or the sources change. */
export function useTrackReadout(blend) {
  const [readout, setReadout] = useState(null);
  const sig = JSON.stringify(blend.keyframes) + '|' + blend.components.map((c) => `${c.source_id}:${c.weight}`).join(',') + '|' + blend.mode;
  const ready = blend.keyframes.length > 0 && blend.components.length >= 2;
  useEffect(() => {
    if (!ready) { setReadout(null); return undefined; }
    let alive = true;
    const t = setTimeout(() => {
      postJSON('/api/identity/keyframes/evaluate', { recipe: { ...blend, enabled: true }, samples: 64 }, { timeout: 15000 })
        .then((r) => { if (alive) setReadout(r); })
        .catch((e) => { if (alive) setReadout({ error: e.message || 'the track could not be read' }); });
    }, 300);
    return () => { alive = false; clearTimeout(t); };
  }, [sig, ready]); // eslint-disable-line react-hooks/exhaustive-deps
  return readout;
}

export function readoutLine(readout) {
  if (!readout) return '';
  if (readout.error) return readout.error;
  const sm = readout.smoothness;
  const parts = [];
  if (sm && Number.isFinite(Number(sm.max_step))) parts.push(`largest step ${deg(sm.max_step).toFixed(2)}°/frame`);
  if (sm && sm.cuts > 0) parts.push(`${sm.cuts} hold cut${sm.cuts === 1 ? '' : 's'}${sm.max_cut ? ` (${deg(sm.max_cut).toFixed(1)}°)` : ''}`);
  if (readout.skipped) parts.push(`${readout.skipped} keyframe${readout.skipped === 1 ? '' : 's'} skipped (source not loaded)`);
  return parts.join(' · ') || 'track read';
}

export const angleToNext = (readout, frameIndex) => readout?.keyframes?.find((k) => k.frame_index === frameIndex)?.angle_to_next_deg;

function BezierBox({ bezier, onChange }) {
  const ref = useRef(null);
  const [x1, y1, x2, y2] = bezier;
  const toBox = (x, y) => [PAD + x * (BOX - 2 * PAD), PAD + (1 - y) * (BOX - 2 * PAD)];
  const fromEvent = (e) => {
    const r = ref.current.getBoundingClientRect();
    const sx = (e.clientX - r.left) * (BOX / r.width);
    const sy = (e.clientY - r.top) * (BOX / r.height);
    return [clamp01((sx - PAD) / (BOX - 2 * PAD)), clamp01(1 - (sy - PAD) / (BOX - 2 * PAD))];
  };
  const handle = (which) => ({
    onPointerDown: (e) => { e.preventDefault(); e.currentTarget.setPointerCapture?.(e.pointerId); },
    onPointerMove: (e) => {
      if (!(e.buttons & 1)) return;
      const [x, y] = fromEvent(e);
      onChange(which === 1 ? [x, y, x2, y2] : [x1, y1, x, y]);
    },
    onKeyDown: (e) => {
      const d = { ArrowLeft: [-0.02, 0], ArrowRight: [0.02, 0], ArrowUp: [0, 0.02], ArrowDown: [0, -0.02] }[e.key];
      if (!d) return;
      e.preventDefault();
      onChange(which === 1 ? [clamp01(x1 + d[0]), clamp01(y1 + d[1]), x2, y2] : [x1, y1, clamp01(x2 + d[0]), clamp01(y2 + d[1])]);
    },
  });
  const [p0x, p0y] = toBox(0, 0);
  const [p3x, p3y] = toBox(1, 1);
  const [h1x, h1y] = toBox(x1, y1);
  const [h2x, h2y] = toBox(x2, y2);
  return (
    <svg ref={ref} width={BOX} height={BOX} viewBox={`0 0 ${BOX} ${BOX}`} className="kf-bezier" role="group" data-testid="kf-bezier"
      aria-label={`Bezier easing (${bezier.map((n) => n.toFixed(2)).join(', ')}). Drag the handles, or focus one and use the arrow keys.`}>
      <line x1={p0x} y1={p0y} x2={h1x} y2={h1y} stroke="rgba(255,255,255,.3)" />
      <line x1={p3x} y1={p3y} x2={h2x} y2={h2y} stroke="rgba(255,255,255,.3)" />
      <path d={curvePath('cubic_bezier', bezier, BOX, BOX, PAD)} fill="none" stroke="var(--accent)" strokeWidth="2" />
      {[[1, h1x, h1y, x1, y1], [2, h2x, h2y, x2, y2]].map(([which, cx, cy, vx, vy]) => (
        <circle key={which} cx={cx} cy={cy} r="6" tabIndex={0} role="slider" aria-label={`Bezier handle ${which}`}
          aria-valuemin={0} aria-valuemax={1} aria-valuenow={Number(vx.toFixed(2))} aria-valuetext={`x ${vx.toFixed(2)}, y ${vy.toFixed(2)}`}
          data-testid={`kf-bezier-handle-${which}`} fill="#fff" stroke="rgba(0,0,0,.7)" strokeWidth="1.5" style={{ cursor: 'grab' }} {...handle(which)} />
      ))}
    </svg>
  );
}

export default function KeyframeEditor({ keyframe, nextKeyframe, components, labelOf, onUpdate }) {
  const shares = components.map((c) => Math.max(0, Number(keyframe.weights?.[c.source_id]) || 0));
  const total = shares.reduce((a, b) => a + b, 0);
  return (
    <div className="kf-editor" data-testid="kf-editor">
      <div className="min-w-[180px] flex-1 space-y-1">
        <div className="kf-sub">Shares at frame {uiFrameOf(keyframe)}</div>
        {components.map((c, i) => (
          <label key={c.source_id} className="block" data-testid={`kf-share-${i}`}>
            <span className="flex justify-between text-[11px] text-[var(--fg-dim)]">
              <span className="truncate">{labelOf(c.source_id)}</span>
              <span className="font-mono tnum">{total > 0 ? `${Math.round((shares[i] / total) * 100)}%` : '–'}</span>
            </span>
            <input type="range" min={0} max={100} step={1} value={Math.round(shares[i])} className="w-full accent-[var(--accent)]"
              aria-label={`Share of ${labelOf(c.source_id)} at frame ${uiFrameOf(keyframe)}`}
              onChange={(e) => onUpdate({ weights: { [c.source_id]: Number(e.target.value) } })} />
          </label>
        ))}
        {total <= 0 && <div className="text-[11px] text-[var(--warn)]">Every share is 0: this keyframe is ignored until one is above 0.</div>}
      </div>
      {keyframe.curve === 'cubic_bezier' && (
        <div>
          <div className="kf-sub">{nextKeyframe ? `Easing to frame ${uiFrameOf(nextKeyframe)}` : 'Easing (no next keyframe: unused)'}</div>
          <div className="flex items-start gap-2">
            <BezierBox bezier={keyframe.bezier || [...DEFAULT_BEZIER]} onChange={(b) => onUpdate({ bezier: b })} />
            <div className="space-y-1">
              {PRESETS.map(([name, b]) => <button key={name} type="button" className="chip !h-6 w-full justify-start" onClick={() => onUpdate({ bezier: b })}>{name}</button>)}
            </div>
          </div>
        </div>
      )}
      {keyframe.curve === 'hold' && <div className="max-w-[200px] text-[11px] text-[var(--fg-faint)]">Holds this identity until the next keyframe, then cuts to it: no in-between faces.</div>}
    </div>
  );
}
