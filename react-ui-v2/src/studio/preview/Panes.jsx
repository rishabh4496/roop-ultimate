import React, { useEffect, useRef } from 'react';
import { RotoLayer } from '../Overlays';
import { Stage, WipeHandle } from './Stage';
import { DIFF_GAIN } from './sample';

// Quad and Reference views. Every pane is a Stage registered with the same PreviewView, so zoom and pan
// move all of them together and they stay pixel-aligned.

/** The reference render at the same moment as `frame` (a still is shown as is). */
function RefMedia({ reference, frame, fps, className, ...rest }) {
  const v = useRef(null);
  useEffect(() => {
    if (v.current && Number.isFinite(fps) && fps > 0) {
      try { v.current.currentTime = Math.max(0, (frame - 1) / fps); } catch { /* not seekable yet */ }
    }
  }, [frame, fps, reference?.url]);
  return reference.kind === 'video' || /\.(mp4|mkv|webm|mov)$/i.test(reference.name || '')
    ? <video ref={v} src={reference.url} muted playsInline preload="auto" className={className} {...rest} />
    : <img src={reference.url} alt="Reference" className={className} draggable={false} {...rest} />;
}

const FILL = 'absolute inset-0 h-full w-full select-none';

/**
 * |a - b|, brightened. The gain sits on the isolated wrapper so it applies to the DIFFERENCE: on the upper
 * image it brightened that picture before subtracting, and identical pixels showed as bright.
 */
export function DiffLayers({ a, b }) {
  return (
    <div className="absolute inset-0" style={{ isolation: 'isolate', filter: `brightness(${DIFF_GAIN})` }} data-testid="pv-diff">
      <img src={a} alt="" className={FILL} draggable={false} data-pv-diff="a" />
      <img src={b} alt="" className={FILL} draggable={false} data-pv-diff="b" style={{ mixBlendMode: 'difference' }} />
    </div>
  );
}

export function QuadView({ view, nat, rawUrl, swapSrc, mask, hasRoto, frame, activePane }) {
  const panes = [
    ['orig', 'original', <img key="o" src={rawUrl} alt="" className={FILL} draggable={false} data-pv-src="orig" />],
    ['swap', 'swap', <img key="s" src={swapSrc} alt="" className={FILL} draggable={false} data-pv-src="swap" />],
    ['diff', 'difference', <DiffLayers key="d" a={rawUrl} b={swapSrc} />],
    ['mask', 'mask + roto', (
      <div key="m" className="absolute inset-0">
        <img src={rawUrl} alt="" className={`${FILL} opacity-60`} draggable={false} />
        {mask.dataUrl && <img src={mask.dataUrl} alt="" className={FILL} draggable={false} style={{ filter: 'drop-shadow(0 0 0 #fb7185) sepia(1) saturate(8) hue-rotate(-50deg)', opacity: 0.7 }} />}
        {hasRoto && <RotoLayer nat={nat} editing={false} frame={frame} />}
      </div>
    )],
  ];
  return (
    <div className="pv-quad" data-testid="quad">
      {panes.map(([id, label, node]) => (
        <div key={id} className="pv-pane" data-pv-pane={id} onPointerEnter={() => { activePane.current = id; }}>
          <Stage view={view} nat={nat}>{node}</Stage>
          <span className="hud pv-pane-tag">{label}</span>
          {id === 'mask' && !mask.dataUrl && !hasRoto && <span className="pv-pane-note">no mask or roto zone</span>}
        </div>
      ))}
    </div>
  );
}

export function ReferenceView({ view, nat, reference, frame, fps, swapSrc, wipe, orient, onWipe }) {
  return (
    <div className="pv-refwrap" data-testid="reference-view">
      <Stage view={view} nat={nat} data-pv-wipe="" data-pv-orient={orient} style={{ '--pv-wipe': `${wipe}%` }}>
        {reference && (
          <>
            <RefMedia reference={reference} frame={frame} fps={fps} className="absolute inset-0 h-full w-full bg-black object-contain" data-pv-src="ref" />
            <img src={swapSrc} alt="Live preview" className="pv-clip-b absolute inset-0 h-full w-full select-none object-contain" draggable={false} data-pv-src="swap" />
            <WipeHandle label="Reference wipe" orient={orient} value={wipe} onCommit={onWipe} />
          </>
        )}
      </Stage>
      {!reference && <div className="pv-empty">Pick a reference render in Tools → Ref</div>}
    </div>
  );
}
