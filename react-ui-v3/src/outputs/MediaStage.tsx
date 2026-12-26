// A finished picture or video, alone or against another one: a wipe between the two, or both side by side. The second video follows
// the first: play, pause, seek and speed are mirrored and drift is corrected.
import { useEffect, useImperativeHandle, useRef, useState, type KeyboardEvent, type PointerEvent, type ReactNode, type Ref, type RefObject } from 'react';
import { Maximize2, Pause, Play, Repeat, SkipBack, SkipForward, Volume2, VolumeX, ZoomIn, ZoomOut } from 'lucide-react';
import { clock } from '../engine/models/format';
import { clamp } from '../engine/models/prefs';
import { Button, dragPointer, IconButton, Select, Slider } from '../ui';

export interface StageHandle { toggle: () => void; step: (by: number) => void; pace: (by: number) => void; zoom: (by: number) => void; fit: () => void }
export interface Layer { url: string; label: string; /** Seconds into this one where the other starts. */ offsetS?: number }
export interface Measured { width?: number; height?: number; duration?: number; fps?: number }
export interface MediaStageProps {
  kind: 'video' | 'image'; main: Layer; other: Layer | null; mode: 'wipe' | 'side'; handle?: Ref<StageHandle>;
  onMeasure?: (m: Measured) => void; onLost?: (which: 'main' | 'other') => void;
  /** Drawn over the main one and zoomed with it: an svg with the file's own pixels as its viewBox. */
  overlay?: ReactNode;
}
const FIT = { s: 1, x: 0, y: 0 };
const RATES = [0.25, 0.5, 1, 1.5, 2, 4];
const COMMON = [23.976, 24, 25, 29.97, 30, 48, 50, 59.94, 60];
const seek = (el: HTMLVideoElement | null, time: number) => { if (el) el.currentTime = time; };
const setVideoRate = (el: HTMLVideoElement | null, rate: number) => { if (el) el.playbackRate = rate; };
const setMediaMode = (el: HTMLVideoElement | null, loop: boolean, muted: boolean) => { if (el) { el.loop = loop; el.muted = muted; } };
/** A measured rate, moved to the standard one it is next to. */
export const nearestRate = (fps: number): number => {
  const near = COMMON.reduce((a, b) => (Math.abs(b - fps) < Math.abs(a - fps) ? b : a));
  return Math.abs(near - fps) < 0.4 ? near : Math.round(fps * 100) / 100;
};

export function MediaStage({ kind, main, other, mode, handle, onMeasure, onLost, overlay }: MediaStageProps) {
  const stage = useRef<HTMLDivElement>(null);
  const video = useRef<HTMLVideoElement>(null);
  const second = useRef<HTMLVideoElement>(null);
  const picture = useRef<HTMLImageElement>(null);
  const deck = useRef<Pick<StageHandle, 'toggle' | 'step' | 'pace'>>(null);
  const [view, setView] = useState(FIT);
  const [wipe, setWipe] = useState(50);
  const zoomTo = (next: (s: number) => number, at?: { x: number; y: number; pane: DOMRect }) => setView((v) => {
    const s = clamp(next(v.s), 1, 24);
    if (s === 1) return FIT;
    const k = s / v.s;
    const [px, py] = at ? [at.x - at.pane.left - at.pane.width / 2, at.y - at.pane.top - at.pane.height / 2] : [0, 0];
    return { s, x: px - (px - v.x) * k, y: py - (py - v.y) * k };
  });
  // React listens to the wheel passively, and this one has to keep the page still.
  useEffect(() => {
    const el = stage.current;
    if (!el) return;
    const roll = (e: WheelEvent) => {
      const pane = (e.target as Element).closest('.stage-pane');
      if (!pane) return;
      e.preventDefault();
      zoomTo((s) => s * Math.exp(-e.deltaY * 0.0015), { x: e.clientX, y: e.clientY, pane: pane.getBoundingClientRect() });
    };
    el.addEventListener('wheel', roll, { passive: false });
    return () => el.removeEventListener('wheel', roll);
  }, []);
  useImperativeHandle(handle, () => ({
    toggle: () => deck.current?.toggle(), step: (by) => deck.current?.step(by), pace: (by) => deck.current?.pace(by),
    zoom: (by) => zoomTo((s) => s * by), fit: () => setView(FIT),
  }), []);
  const pan = (e: PointerEvent<HTMLDivElement>) => {
    if (e.button !== 0 || view.s === 1) return;
    const [x, y] = [e.clientX - view.x, e.clientY - view.y];
    const box = e.currentTarget.getBoundingClientRect();
    const [mx, my] = [(box.width * (view.s - 1)) / 2 + 40, (box.height * (view.s - 1)) / 2 + 40];
    const put = (p: { x: number; y: number }) => setView((v) => ({ ...v, x: clamp(p.x - x, -mx, mx), y: clamp(p.y - y, -my, my) }));
    dragPointer(e, { move: put, end: put, cancel: () => {} });
  };
  const slide = (e: PointerEvent<HTMLDivElement>) => {
    const box = stage.current?.getBoundingClientRect();
    if (e.button !== 0 || !box) return;
    e.stopPropagation();
    const put = (p: { x: number }) => setWipe(clamp(((p.x - box.left) / box.width) * 100, 0, 100));
    dragPointer(e, { move: put, end: put, cancel: () => {} });
  };
  const nudge = (e: KeyboardEvent) => {
    const to = { ArrowLeft: wipe - (e.shiftKey ? 10 : 1), ArrowRight: wipe + (e.shiftKey ? 10 : 1), Home: 0, End: 100 }[e.key];
    if (to === undefined) return;
    e.preventDefault();
    e.stopPropagation();
    setWipe(clamp(to, 0, 100));
  };
  const style = { transform: `translate(${view.x}px, ${view.y}px) scale(${view.s})` };
  const actual = () => {
    const el = kind === 'video' ? video.current : picture.current;
    const wide = el instanceof HTMLVideoElement ? el.videoWidth : el?.naturalWidth;
    const high = el instanceof HTMLVideoElement ? el.videoHeight : el?.naturalHeight;
    if (el && wide && high) zoomTo(() => wide / Math.min(el.clientWidth, (el.clientHeight * wide) / high));
  };
  const both = !!other;
  return (
    <div className="stage">
      <div ref={stage} className="stage-view" data-mode={both ? mode : undefined} data-zoomed={view.s > 1 || undefined}>
        {/* The other one is first, so it is on the left side by side; in a wipe it lies on top and is cut at the line. */}
        {other && (
          <div className="stage-pane" data-top onPointerDown={pan} style={mode === 'wipe' ? { clipPath: `inset(0 ${100 - wipe}% 0 0)` } : undefined}>
            {kind === 'video'
              ? <video key={other.url} ref={second} src={other.url} muted playsInline preload="auto" style={style} aria-label={other.label} onError={() => onLost?.('other')} />
              : <img src={other.url} alt={other.label} draggable={false} style={style} onError={() => onLost?.('other')} />}
          </div>
        )}
        <div className="stage-pane" onPointerDown={pan}>
          {kind === 'video'
            ? <video key={main.url} ref={video} src={`${main.url}#t=0.001`} playsInline preload="auto" style={style} aria-label={main.label} onError={() => onLost?.('main')} onLoadedMetadata={(e) => onMeasure?.({ width: e.currentTarget.videoWidth, height: e.currentTarget.videoHeight, duration: e.currentTarget.duration })}><track kind="captions" srcLang="en" label="No captions provided" src="data:text/vtt,WEBVTT" /></video>
            : <img ref={picture} src={main.url} alt={main.label} draggable={false} style={style} onError={() => onLost?.('main')} onLoad={(e) => onMeasure?.({ width: e.currentTarget.naturalWidth, height: e.currentTarget.naturalHeight })} />}
        </div>
        {overlay && <div className="stage-over" data-mode={both ? mode : undefined}><div style={style}>{overlay}</div></div>}
        {other && <span className="stage-tag" data-side="left">{other.label}</span>}
        {other && <span className="stage-tag" data-side="right">{main.label}</span>}
        {other && mode === 'wipe' && (
          <div className="stage-wipe" style={{ left: `${wipe}%` }} role="slider" tabIndex={0} aria-label="Wipe between the two" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(wipe)} aria-valuetext={`${Math.round(wipe)}% ${other.label}`} onPointerDown={slide} onKeyDown={nudge} />
        )}
      </div>
      <div className="stage-bar">
        {kind === 'video' && <Deck key={main.url} video={video} second={second} offsetS={other?.offsetS ?? 0} other={other?.url ?? ''} handle={deck} onMeasure={onMeasure} />}
        <span className="ml-auto flex items-center gap-1" role="group" aria-label="Zoom">
          <IconButton icon={ZoomOut} label="Zoom out" disabled={view.s <= 1} onClick={() => zoomTo((s) => s / 1.5)} />
          <span className="figures w-12 text-center">{Math.round(view.s * 100)}%</span>
          <IconButton icon={ZoomIn} label="Zoom in" disabled={view.s >= 24} onClick={() => zoomTo((s) => s * 1.5)} />
          <IconButton icon={Maximize2} label="Fit" disabled={view.s <= 1} onClick={() => setView(FIT)} />
          <Button variant="quiet" tip="One pixel of the file on one pixel of the screen" onClick={actual}>Actual size</Button>
        </span>
      </div>
    </div>
  );
}

interface DeckProps { video: RefObject<HTMLVideoElement | null>; second: RefObject<HTMLVideoElement | null>; offsetS: number; other: string; handle: Ref<Pick<StageHandle, 'toggle' | 'step' | 'pace'>>; onMeasure?: (m: Measured) => void }
/** Play, step, seek, speed, loop and sound of the video in `video`, with the one in `second` kept in step. */
function Deck({ video, second, offsetS, other, handle, onMeasure }: DeckProps) {
  const [at, setAt] = useState({ time: 0, length: 0, playing: false });
  const [fps, setFps] = useState(0);
  const [rate, setRate] = useState(1);
  const [loop, setLoop] = useState(false);
  const [muted, setMuted] = useState(false);
  useEffect(() => {
    const el = video.current;
    if (!el) return;
    const stop = new AbortController();
    const read = () => setAt({ time: el.currentTime, length: Number.isFinite(el.duration) ? el.duration : 0, playing: !el.paused });
    for (const name of ['play', 'pause', 'seeked', 'timeupdate', 'loadedmetadata', 'ended']) el.addEventListener(name, read, { signal: stop.signal });
    // 'timeupdate' comes four times a second; the mark moves smoother than that.
    const timer = window.setInterval(() => { if (!el.paused) read(); }, 80);
    return () => { stop.abort(); clearInterval(timer); };
  }, [video]);
  // No list gives the frame rate, so it is measured from the first frames shown at normal speed.
  useEffect(() => {
    const el = video.current;
    if (!el || !('requestVideoFrameCallback' in el)) return;
    let id = 0;
    let last: number | null = null;
    const gaps: number[] = [];
    const seen: VideoFrameRequestCallback = (_now, { mediaTime }) => {
      const steady = !el.paused && !el.seeking && el.playbackRate === 1;
      if (steady && last !== null && mediaTime - last > 0.002 && mediaTime - last < 0.2) gaps.push(mediaTime - last);
      last = steady ? mediaTime : null;
      if (gaps.length >= 8) { const f = nearestRate(1 / gaps.sort((a, b) => a - b)[4]); setFps(f); onMeasure?.({ fps: f }); return; }
      id = el.requestVideoFrameCallback(seen);
    };
    id = el.requestVideoFrameCallback(seen);
    return () => el.cancelVideoFrameCallback(id);
  }, [video, onMeasure]);
  useEffect(() => {
    const a = video.current;
    const b = second.current;
    if (!a || !b || !other) return;
    const stop = new AbortController();
    const align = (slack: number) => {
      if (a.readyState < 1 || b.readyState < 1) return;
      const want = clamp(a.currentTime + offsetS, 0, Number.isFinite(b.duration) ? b.duration : Infinity);
      if (Math.abs(b.currentTime - want) > slack) seek(b, want);
    };
    const still = () => align(0.002);
    const run = () => { still(); if (b.paused) b.play().catch(() => {}); };
    const halt = () => { b.pause(); still(); };
    const settle = () => { if (!a.paused && !a.seeking && a.readyState >= 3) run(); else still(); };
    const pace = () => setVideoRate(b, a.playbackRate);
    const on = { loadedmetadata: still, playing: run, pause: halt, waiting: halt, ended: halt, seeking: still, seeked: settle, timeupdate: () => align(a.paused ? 0.002 : 0.12), ratechange: pace };
    Object.entries(on).forEach(([name, fn]) => a.addEventListener(name, fn, { signal: stop.signal }));
    b.addEventListener('loadedmetadata', settle, { signal: stop.signal });
    pace();
    settle();
    return () => stop.abort();
  }, [video, second, other, offsetS]);

  const speed = (r: number) => { setVideoRate(video.current, r); setRate(r); };
  const act = {
    toggle: () => { const el = video.current; if (el?.paused) el.play().catch(() => {}); else el?.pause(); },
    // Until the rate is known a step is 1/30 s, which lands on another frame of anything up to 30 fps.
    step: (by: number) => { const el = video.current; if (!el) return; el.pause(); seek(el, clamp(el.currentTime + by / (fps || 30), 0, el.duration || 0)); },
    pace: (by: number) => speed(RATES[clamp(RATES.indexOf(rate) + by, 0, RATES.length - 1)]),
  };
  useImperativeHandle(handle, () => act);
  useEffect(() => { setMediaMode(video.current, loop, muted); }, [video, loop, muted]);
  return (
    <div className="flex min-w-0 flex-1 flex-wrap items-center gap-1" role="group" aria-label="Playback">
      <IconButton icon={at.playing ? Pause : Play} label={at.playing ? 'Pause' : 'Play'} onClick={act.toggle} />
      <IconButton icon={SkipBack} label="Previous frame" onClick={() => act.step(-1)} />
      <IconButton icon={SkipForward} label="Next frame" onClick={() => act.step(1)} />
      <Slider label="Position" hideLabel className="stage-seek" min={0} max={at.length || 1} step={0.01} value={Math.min(at.time, at.length || 1)} format={(t) => clock(t)} disabled={!at.length} onChange={(t) => seek(video.current, t)} />
      <span className="figures whitespace-nowrap">{clock(at.time)} of {clock(at.length)}{fps ? `, frame ${Math.round(at.time * fps) + 1}` : ''}</span>
      <Select label="Speed" hideLabel className="w-20" value={String(rate)} options={RATES.map((r) => ({ value: String(r), label: `${r}×` }))} onChange={(r) => speed(Number(r))} />
      <IconButton icon={Repeat} label="Loop" pressed={loop} onClick={() => setLoop(!loop)} />
      <IconButton icon={muted ? VolumeX : Volume2} label="Mute" pressed={muted} onClick={() => setMuted(!muted)} />
    </div>
  );
}
