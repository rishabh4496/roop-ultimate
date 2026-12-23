import React, { useEffect, useRef, useState } from 'react';
import { Pause, Play } from 'lucide-react';
import { ResizeBox } from './Splitter';
import { useZoomPan, ZoomBar } from './ZoomPan';
import { clamp } from './prefs';

// Before / after of the same media with a draggable wipe: the "before" layer is clipped to the left of the
// divider, the "after" layer shows through on the right. Both layers share one zoom/pan, so a detail can be
// inspected on both sides at once. For video, both clips play from one transport and are kept in step
// (the "after" clip carries the sound). The wipe position is written to a CSS variable while dragging.

const fmtTime = (s) => { const t = Math.max(0, Number(s) || 0); return `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, '0')}`; };

function Media({ item, vref, onMeta, onTime, onEnded }) {
  if (item.kind === 'video') {
    return <video ref={vref} src={item.url} className="h-full w-full object-contain" muted={item.muted} playsInline loop={false} preload="auto" onLoadedMetadata={onMeta} onTimeUpdate={onTime} onEnded={onEnded} />;
  }
  return <img src={item.url} alt={item.label} className="h-full w-full object-contain" draggable={false} />;
}

export function WipeHandle({ stageRef, pos, onCommit }) {
  const ref = useRef(null);
  const live = useRef(pos);
  useEffect(() => { live.current = pos; }, [pos]);
  const paint = (p) => { stageRef.current?.style.setProperty('--sb-wipe', `${p}%`); ref.current?.setAttribute('aria-valuenow', String(Math.round(p))); };
  const down = (e) => {
    if (e.button !== 0) return;
    e.preventDefault();
    e.stopPropagation();
    const el = ref.current;
    const stage = stageRef.current;
    if (!el || !stage) return;
    try { el.setPointerCapture(e.pointerId); } catch { /* pointer already gone */ }
    let raf = 0;
    let next = live.current;
    const move = (ev) => {
      const r = stage.getBoundingClientRect();
      next = clamp(((ev.clientX - r.left) / Math.max(1, r.width)) * 100, 0, 100);
      if (!raf) raf = requestAnimationFrame(() => { raf = 0; live.current = next; paint(next); });
    };
    const up = () => {
      cancelAnimationFrame(raf);
      el.removeEventListener('pointermove', move);
      el.removeEventListener('pointerup', up);
      el.removeEventListener('pointercancel', up);
      live.current = next; paint(next); onCommit(next);
    };
    el.addEventListener('pointermove', move);
    el.addEventListener('pointerup', up);
    el.addEventListener('pointercancel', up);
  };
  const key = (e) => {
    const step = e.shiftKey ? 10 : 2;
    let next = null;
    if (e.key === 'ArrowLeft') next = live.current - step; else if (e.key === 'ArrowRight') next = live.current + step; else if (e.key === 'Home') next = 0; else if (e.key === 'End') next = 100;
    if (next == null) return;
    e.preventDefault(); e.stopPropagation();
    next = clamp(next, 0, 100);
    live.current = next; paint(next); onCommit(next);
  };
  return (
    <div ref={ref} role="separator" tabIndex={0} aria-orientation="vertical" aria-label="Before and after wipe" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(pos)}
      data-nopan="" className="sb-wipe" style={{ left: 'var(--sb-wipe)' }} onPointerDown={down} onKeyDown={key} onDoubleClick={(e) => { e.stopPropagation(); paint(50); onCommit(50); }} data-testid="wipe-handle">
      <span className="sb-wipe-knob" aria-hidden="true">⟷</span>
    </div>
  );
}

export default function WipeCompare({ before, after, resetKey, boxId = 'compare', initialHeight = 420 }) {
  const [pos, setPos] = useState(50);
  const zp = useZoomPan({ resetKey });
  const stage = zp.box; // the zoom surface is also the wipe stage
  const video = before.kind === 'video' || after.kind === 'video';
  const vb = useRef(null);
  const va = useRef(null);
  const [playing, setPlaying] = useState(false);
  const [t, setT] = useState(0);
  const [dur, setDur] = useState(0);

  const setPosition = (p) => { stage.current?.style.setProperty('--sb-wipe', `${p}%`); setPos(p); };
  useEffect(() => { setPos(50); stage.current?.style.setProperty('--sb-wipe', '50%'); setPlaying(false); setT(0); }, [resetKey]);

  const videos = () => [va.current, vb.current].filter(Boolean);
  const onMeta = () => {
    const d = Math.min(...videos().map((clip) => clip.duration || Infinity));
    setDur(Number.isFinite(d) ? d : 0);
  };
  const pause = () => { videos().forEach((clip) => clip.pause()); setPlaying(false); };
  const onTime = () => {
    const master = va.current || vb.current;
    if (!master) return;
    setT(master.currentTime);
    const original = vb.current;
    if (va.current && original && Math.abs(original.currentTime - master.currentTime) > 0.2) original.currentTime = master.currentTime;
  };
  const scrub = (v) => { videos().forEach((clip) => { clip.currentTime = v; }); setT(v); };
  const toggle = async () => {
    const master = va.current || vb.current;
    if (!master) return;
    if (!master.paused) { pause(); return; }
    scrub(dur > 0 && master.currentTime >= dur ? 0 : master.currentTime);
    try { await Promise.all(videos().map((clip) => clip.play())); setPlaying(true); } catch { pause(); }
  };

  return (
    <div className="space-y-2" data-testid="wipe-compare">
      <div className="flex flex-wrap items-center gap-2">
        <div className="flex gap-1" role="group" aria-label="What to show">
          <button type="button" className={`chip !h-7 ${pos >= 99 ? 'on' : ''}`} onClick={() => setPosition(100)}>Before</button>
          <button type="button" className={`chip !h-7 ${pos > 1 && pos < 99 ? 'on' : ''}`} onClick={() => setPosition(50)}>Wipe</button>
          <button type="button" className={`chip !h-7 ${pos <= 1 ? 'on' : ''}`} onClick={() => setPosition(0)}>After</button>
        </div>
        <ZoomBar zoom={zp.zoom} zoomBy={zp.zoomBy} reset={zp.reset} className="ml-auto" />
      </div>
      <ResizeBox id={boxId} initial={initialHeight} min={180} max={1100} label="Resize the comparison">
        <div {...zp.surfaceProps} className="sb-cmp-stage" style={{ '--sb-wipe': `${pos}%` }} aria-label="Before and after comparison. Ctrl and wheel to zoom.">
          <div className="sb-cmp-layer"><div ref={zp.layerRef} className="sb-cmp-zoom"><Media item={{ ...after, muted: false }} vref={va} onMeta={onMeta} onTime={onTime} onEnded={pause} /></div></div>
          <div className="sb-cmp-layer sb-cmp-before"><div ref={zp.layerRef} className="sb-cmp-zoom"><Media item={{ ...before, muted: true }} vref={vb} onMeta={onMeta} onTime={after.kind === 'video' ? undefined : onTime} onEnded={pause} /></div></div>
          <span className="sb-cmp-tag left-2">Before</span>
          <span className="sb-cmp-tag right-2">After</span>
          <WipeHandle stageRef={stage} pos={pos} onCommit={setPos} />
        </div>
      </ResizeBox>
      {video && (
        <div className="flex items-center gap-2">
          <button type="button" className="btn btn-sm btn-icon" aria-label={playing ? 'Pause both clips' : 'Play both clips'} onClick={toggle}>{playing ? <Pause size={13} /> : <Play size={13} />}</button>
          <input type="range" className="range flex-1" aria-label="Scrub both clips" min={0} max={dur || 1} step={0.01} value={Math.min(t, dur || 1)} style={{ '--fill': `${dur ? (t / dur) * 100 : 0}%` }} onChange={(e) => scrub(Number(e.target.value))} />
          <span className="font-mono text-[11px] tnum text-[var(--fg-dim)]">{fmtTime(t)} / {fmtTime(dur)}</span>
        </div>
      )}
    </div>
  );
}
