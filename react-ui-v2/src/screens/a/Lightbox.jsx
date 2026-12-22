import React, { useCallback, useEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import {
  ChevronLeft, ChevronRight, Columns2, Copy, Download, ExternalLink, Film, FolderOpen, Image as ImageIcon, Maximize2, Pause, Play,
  PanelRight, RotateCcw, SkipBack, SkipForward, Trash2, X, ZoomIn, ZoomOut, Repeat, Volume2, VolumeX,
} from 'lucide-react';
import { useStudio } from '../../engine/studio';
import { notify } from '../../ui/controls';
import QualityReport from '../../ui/QualityReport';
import OutputCheck from './OutputCheck';
import SplitPane from './SplitPane';
import { oneOf, usePref } from './prefs';
import { bytes, clock, dur, when } from './format';
import { runSettings } from './historyModel';
import { copyText, exportPreset, reuseAsSource, reuseAsTarget, reveal } from './outputActions';

// ── The output viewer ────────────────────────────────────────────────────────
// A full-window dialog: the media on the left, a details sidebar on the right whose width is a draggable
// splitter. Left/Right move through the files; Esc closes; Space plays; "," and "." step one frame; "[" and
// "]" change speed; + - 0 F zoom an image; C compares with the original; I toggles the sidebar.
// Compare needs the original: the engine only keeps the source of the LATEST render (/api/output/source),
// so it is offered for that file alone.

const clamp = (v, lo, hi) => Math.min(Math.max(v, lo), hi);
const COMMON_FPS = [23.976, 24, 25, 29.97, 30, 48, 50, 59.94, 60];
const snapFps = (f) => {
  const near = COMMON_FPS.reduce((a, b) => (Math.abs(b - f) < Math.abs(a - f) ? b : a));
  return Math.abs(near - f) < 0.4 ? near : Math.round(f * 100) / 100;
};
const RATES = [0.25, 0.5, 1, 1.5, 2, 4];

function IconBtn({ label, onClick, disabled, pressed, children, testid }) {
  return (
    <button type="button" className="btn btn-ghost btn-sm btn-icon" aria-label={label} title={label} onClick={onClick}
      disabled={disabled} aria-pressed={pressed} data-testid={testid}>{children}</button>
  );
}

// ── Image: wheel / pinch-free zoom about the cursor, drag to pan, optional wipe against the original ──
function ImageStage({ file, original, wipe, onWipe, apiRef, onMeta, onOriginalError }) {
  const stage = useRef(null);
  const layer = useRef(null);
  const img = useRef(null);
  const view = useRef({ s: 1, x: 0, y: 0 });
  const raf = useRef(0);
  const pan = useRef(null);
  const [zoom, setZoom] = useState(1);
  const [failed, setFailed] = useState(false);

  const paint = useCallback(() => {
    cancelAnimationFrame(raf.current);
    raf.current = requestAnimationFrame(() => {
      const v = view.current;
      if (layer.current) layer.current.style.transform = `translate(${v.x}px, ${v.y}px) scale(${v.s})`;
    });
  }, []);
  const limitPan = () => {
    const v = view.current;
    const r = stage.current?.getBoundingClientRect();
    if (!r) return;
    const mx = (r.width * (v.s - 1)) / 2 + 40;
    const my = (r.height * (v.s - 1)) / 2 + 40;
    v.x = v.s === 1 ? 0 : clamp(v.x, -mx, mx);
    v.y = v.s === 1 ? 0 : clamp(v.y, -my, my);
  };
  const zoomTo = useCallback((s2, cx, cy) => {
    const r = stage.current?.getBoundingClientRect();
    const v = view.current;
    const next = clamp(s2, 1, 24);
    if (r) {
      const px = (cx ?? r.left + r.width / 2) - (r.left + r.width / 2);
      const py = (cy ?? r.top + r.height / 2) - (r.top + r.height / 2);
      const k = next / v.s;
      v.x = px - (px - v.x) * k;
      v.y = py - (py - v.y) * k;
    }
    v.s = next;
    limitPan();
    paint();
    setZoom(next);
  }, [paint]);

  useEffect(() => {
    view.current = { s: 1, x: 0, y: 0 };
    setZoom(1);
    paint();
  }, [file.name, paint]);

  useEffect(() => {
    apiRef.current = {
      toggle: () => {},
      zoomBy: (f) => zoomTo(view.current.s * f),
      fit: () => zoomTo(1),
      actual: () => {
        const el = img.current;
        if (el?.naturalWidth && el.clientWidth && el.clientHeight) zoomTo(el.naturalWidth / Math.min(el.clientWidth, (el.clientHeight * el.naturalWidth) / el.naturalHeight));
      },
    };
    return () => { apiRef.current = {}; };
  }, [apiRef, zoomTo]);

  useEffect(() => {
    const el = stage.current;
    if (!el) return undefined;
    const onWheel = (e) => { e.preventDefault(); zoomTo(view.current.s * Math.exp(-e.deltaY * 0.0015), e.clientX, e.clientY); };
    el.addEventListener('wheel', onWheel, { passive: false });
    return () => el.removeEventListener('wheel', onWheel);
  }, [zoomTo]);

  useEffect(() => () => cancelAnimationFrame(raf.current), []);

  const down = (e) => {
    if (e.button !== 0 || e.target.closest('.sa-stage-bar')) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    pan.current = { x: e.clientX, y: e.clientY, vx: view.current.x, vy: view.current.y };
  };
  const move = (e) => {
    const p = pan.current;
    if (!p || view.current.s === 1) return;
    view.current.x = p.vx + (e.clientX - p.x);
    view.current.y = p.vy + (e.clientY - p.y);
    limitPan();
    paint();
  };
  const up = () => { pan.current = null; };

  return (
    <div ref={stage} className="sa-stage" onPointerDown={down} onPointerMove={move} onPointerUp={up} onPointerCancel={up}
      onDoubleClick={(e) => { if (!e.target.closest('.sa-stage-bar')) zoomTo(view.current.s > 1 ? 1 : 2.5, e.clientX, e.clientY); }}
      data-testid="lightbox-image-stage" style={{ cursor: zoom > 1 ? 'grab' : 'default' }}>
      <div ref={layer} className="sa-zlayer">
        <img ref={img} src={file.url} alt={file.name} draggable={false} onError={() => setFailed(true)}
          onLoad={(e) => { setFailed(false); onMeta({ w: e.currentTarget.naturalWidth, h: e.currentTarget.naturalHeight }); }} />
        {original && (
          <>
            <img src={original.url} alt="Original" draggable={false} className="sa-zover" style={{ clipPath: `inset(0 ${100 - wipe}% 0 0)` }} onError={onOriginalError} />
            <span className="sa-wipe-line" style={{ left: `${wipe}%` }} aria-hidden="true" />
          </>
        )}
      </div>
      {original && <span className="sa-tag sa-tag-l">Original</span>}
      {original && <span className="sa-tag sa-tag-r">Result</span>}
      {failed && <span className="sa-tag sa-tag-l" role="alert">The image could not be loaded.</span>}
      <div className="sa-stage-bar">
        {original && (
          <input type="range" className="range sa-wipe" min={0} max={100} value={wipe} aria-label="Comparison position" onChange={(e) => onWipe(Number(e.target.value))} />
        )}
        <IconBtn label="Zoom out" onClick={() => apiRef.current.zoomBy?.(1 / 1.5)} disabled={zoom <= 1}><ZoomOut size={14} /></IconBtn>
        <span className="w-12 text-center font-mono text-[11px] text-[var(--fg-dim)]" data-testid="lightbox-zoom">{Math.round(zoom * 100)}%</span>
        <IconBtn label="Zoom in" onClick={() => apiRef.current.zoomBy?.(1.5)} disabled={zoom >= 24}><ZoomIn size={14} /></IconBtn>
        <IconBtn label="Fit to window" onClick={() => apiRef.current.fit?.()}><Maximize2 size={14} /></IconBtn>
        <button type="button" className="btn btn-ghost btn-sm" onClick={() => apiRef.current.actual?.()} title="One image pixel per screen pixel">100%</button>
      </div>
    </div>
  );
}

// ── Video: frame step, speed, loop, and a second video kept in step for the comparison ──
function VideoStage({ file, original, offset, apiRef, onMeta, startFps, onOriginalError }) {
  const v = useRef(null);
  const o = useRef(null);
  const seek = useRef(null);
  const label = useRef(null);
  const fps = useRef(startFps || 30);
  const [playing, setPlaying] = useState(false);
  const [rate, setRate] = useState(1);
  const [loop, setLoop] = useState(false);
  const [muted, setMuted] = useState(false);
  const [duration, setDuration] = useState(0);
  const [shownFps, setShownFps] = useState(startFps || null);
  const [failed, setFailed] = useState(false);
  const originalUrl = original?.url;

  const sync = useCallback(() => {
    const el = v.current;
    if (!el) return;
    if (seek.current && document.activeElement !== seek.current) seek.current.value = String(el.currentTime);
    if (label.current) label.current.textContent = `${clock(el.currentTime)} / ${clock(el.duration)} · frame ${Math.round(el.currentTime * fps.current)}`;
  }, []);

  useEffect(() => {
    const el = v.current;
    if (!el) return undefined;
    let raf = 0;
    const tick = () => { sync(); raf = requestAnimationFrame(tick); };
    const onPlay = () => { setPlaying(true); cancelAnimationFrame(raf); raf = requestAnimationFrame(tick); };
    const onPause = () => { setPlaying(false); cancelAnimationFrame(raf); sync(); };
    const onMetaLoaded = () => { setDuration(el.duration || 0); onMeta({ w: el.videoWidth, h: el.videoHeight, duration: el.duration }); sync(); };
    el.addEventListener('play', onPlay);
    el.addEventListener('pause', onPause);
    el.addEventListener('seeked', sync);
    el.addEventListener('timeupdate', sync);
    el.addEventListener('loadedmetadata', onMetaLoaded);
    if (el.readyState >= 1) onMetaLoaded();
    return () => {
      cancelAnimationFrame(raf);
      el.removeEventListener('play', onPlay); el.removeEventListener('pause', onPause); el.removeEventListener('seeked', sync);
      el.removeEventListener('timeupdate', sync); el.removeEventListener('loadedmetadata', onMetaLoaded);
    };
  }, [sync, onMeta]);

  // The frame rate is not in /api/output: measure it from the first frames that are presented.
  useEffect(() => {
    const el = v.current;
    if (!el || !el.requestVideoFrameCallback) return undefined;
    let id = 0; let last = null; let stopped = false;
    const deltas = [];
    const cb = (_now, md) => {
      if (stopped) return;
      if (!el.paused && !el.seeking && el.playbackRate === 1) {
        if (last != null) { const d = md.mediaTime - last; if (d > 0.002 && d < 0.2) deltas.push(d); }
        last = md.mediaTime;
      } else last = null;
      if (deltas.length >= 8) {
        deltas.sort((a, b) => a - b);
        fps.current = snapFps(1 / deltas[deltas.length >> 1]);
        setShownFps(fps.current); onMeta({ fps: fps.current }); sync();
        return;
      }
      id = el.requestVideoFrameCallback(cb);
    };
    id = el.requestVideoFrameCallback(cb);
    return () => { stopped = true; try { el.cancelVideoFrameCallback(id); } catch { /* element gone */ } };
  }, [onMeta, sync]);

  // The original follows the render: play, pause, seek and speed are mirrored, drift is corrected.
  useEffect(() => {
    const a = v.current; const b = o.current;
    if (!a || !b) return undefined;
    const align = (tolerance) => {
      if (a.readyState < 1 || b.readyState < 1) return;
      const want = clamp(a.currentTime + offset, 0, Number.isFinite(b.duration) ? b.duration : Infinity);
      if (Math.abs(b.currentTime - want) > tolerance) b.currentTime = want;
    };
    const alignNow = () => align(0.002);
    const onPlay = () => { alignNow(); if (b.paused) b.play().catch(() => {}); };
    const onPause = () => { b.pause(); alignNow(); };
    const onRate = () => { b.playbackRate = a.playbackRate; };
    const onTime = () => align(a.paused ? 0.002 : 0.12);
    const onReady = () => { if (!a.paused && !a.seeking && a.readyState >= 3) onPlay(); else alignNow(); };
    const events = {
      loadedmetadata: alignNow, playing: onPlay, pause: onPause, waiting: onPause, ended: onPause,
      seeking: alignNow, seeked: onReady, timeupdate: onTime, ratechange: onRate,
    };
    Object.entries(events).forEach(([event, fn]) => a.addEventListener(event, fn));
    b.addEventListener('loadedmetadata', onReady);
    onRate();
    onReady();
    return () => {
      Object.entries(events).forEach(([event, fn]) => a.removeEventListener(event, fn));
      b.removeEventListener('loadedmetadata', onReady);
    };
  }, [originalUrl, offset]);

  const toggle = useCallback(() => { const el = v.current; if (!el) return; if (el.paused) el.play().catch(() => {}); else el.pause(); }, []);
  const step = useCallback((dir) => {
    const el = v.current;
    if (!el) return;
    el.pause();
    el.currentTime = clamp(el.currentTime + dir / fps.current, 0, el.duration || 0);
  }, []);
  const setSpeed = useCallback((next) => { const r = clamp(next, 0.25, 4); if (v.current) v.current.playbackRate = r; setRate(r); }, []);
  useEffect(() => {
    apiRef.current = {
      toggle, step,
      faster: () => setSpeed(RATES[Math.min(RATES.length - 1, RATES.findIndex((r) => r >= (v.current?.playbackRate || 1) - 0.001) + 1)]),
      slower: () => setSpeed(RATES[Math.max(0, RATES.findIndex((r) => r >= (v.current?.playbackRate || 1) - 0.001) - 1)]),
      zoomBy: () => {}, fit: () => {}, actual: () => {},
    };
    return () => { apiRef.current = {}; };
  }, [apiRef, toggle, step, setSpeed]);

  const src = `${file.url}#t=0.001`;
  return (
    <div className="sa-vstage">
      <div className={`sa-vwrap ${original ? 'sa-vwrap-2' : ''}`}>
        {original && (
          <figure className="sa-vfig">
            <video key={originalUrl} ref={o} src={originalUrl} muted playsInline preload="auto" aria-label="Original video" onError={onOriginalError} />
            <figcaption className="sa-tag sa-tag-l">Original</figcaption>
          </figure>
        )}
        <figure className="sa-vfig">
          <video ref={v} src={src} playsInline preload="auto" loop={loop} muted={muted} onClick={toggle} aria-label={file.name} data-testid="lightbox-video" onError={() => setFailed(true)} />
          {failed && <figcaption className="sa-tag sa-tag-l" role="alert">The video could not be loaded.</figcaption>}
          {original && <figcaption className="sa-tag sa-tag-r">Result</figcaption>}
        </figure>
      </div>
      <div className="sa-vbar" role="group" aria-label="Playback">
        <IconBtn label={playing ? 'Pause' : 'Play'} onClick={toggle} testid="lightbox-play">{playing ? <Pause size={15} /> : <Play size={15} />}</IconBtn>
        <IconBtn label="Previous frame" onClick={() => step(-1)}><SkipBack size={14} /></IconBtn>
        <IconBtn label="Next frame" onClick={() => step(1)}><SkipForward size={14} /></IconBtn>
        <input ref={seek} type="range" className="range min-w-0 flex-1" min={0} max={duration || 0} step="any" defaultValue={0} aria-label="Seek"
          onInput={(e) => { if (v.current) v.current.currentTime = Number(e.currentTarget.value); }} />
        <span ref={label} className="whitespace-nowrap font-mono text-[11px] text-[var(--fg-dim)]" aria-live="off">0:00 / 0:00</span>
        <label className="flex items-center gap-1 text-[11px] text-[var(--fg-faint)]">
          <span className="sr-only">Playback speed</span>
          <select className="select !h-7 !py-0 !pl-2 !pr-6 text-[11.5px]" style={{ width: 'auto' }} value={rate} aria-label="Playback speed" onChange={(e) => setSpeed(Number(e.target.value))}>
            {RATES.map((r) => <option key={r} value={r}>{r}×</option>)}
          </select>
        </label>
        <IconBtn label="Loop" pressed={loop} onClick={() => setLoop((x) => !x)}><Repeat size={14} /></IconBtn>
        <IconBtn label={muted ? 'Unmute' : 'Mute'} pressed={muted} onClick={() => setMuted((x) => !x)}>{muted ? <VolumeX size={14} /> : <Volume2 size={14} />}</IconBtn>
        {shownFps && <span className="hidden font-mono text-[10.5px] text-[var(--fg-faint)] lg:inline" title="Measured from the presented frames">{shownFps} fps</span>}
      </div>
    </div>
  );
}

// ── Sidebar ──
const Row = ({ k, children }) => (
  <div className="flex items-baseline justify-between gap-3 border-b border-[var(--rule)] py-1.5 text-[12px] last:border-0">
    <dt className="shrink-0 text-[var(--fg-faint)]">{k}</dt>
    <dd className="min-w-0 truncate text-right font-mono text-[11.5px] text-[var(--fg)]" title={typeof children === 'string' ? children : undefined}>{children}</dd>
  </div>
);

function Details({ file, run, meta, presets, onDelete, onChanged }) {
  const [busy, setBusy] = useState('');
  const video = file.kind === 'video';
  const path = file.absolute_path || file.url;
  const withBusy = async (kind, fn) => { setBusy(kind); try { await fn(); } finally { setBusy(''); } };
  return (
    <div className="sa-details" data-testid="lightbox-details">
      <h3 className="selectable break-all text-[13.5px] font-semibold text-white">{file.name}</h3>
      <dl className="mt-2">
        <Row k="Type">{video ? 'Video' : file.kind === 'image' ? 'Image' : 'File'}</Row>
        <Row k="Size">{bytes(file.size)}</Row>
        <Row k="Modified">{when(file.mtime)}</Row>
        {meta.w ? <Row k="Resolution">{meta.w} × {meta.h}</Row> : null}
        {video && meta.duration ? <Row k="Duration">{clock(meta.duration)}</Row> : null}
        {video && meta.fps ? <Row k="Frame rate">{meta.fps} fps</Row> : null}
      </dl>
      <div className="mt-2 flex items-start gap-1.5">
        <div className="selectable min-w-0 flex-1 break-all rounded-lg border border-[var(--rule)] bg-black/40 p-1.5 font-mono text-[10.5px] text-[var(--fg-dim)]">{path}</div>
        <button type="button" className="btn btn-ghost btn-sm btn-icon" aria-label="Copy the path" title="Copy the path" onClick={() => copyText(path, 'Path copied')}><Copy size={13} /></button>
      </div>

      {run && (
        <section className="mt-3" aria-label="The run that made this file">
          <div className="field-label">Made by a run</div>
          <div className="flex flex-wrap gap-1.5">
            <span className="chip" title={when(run.time)}>{when(run.time)}</span>
            {run.frames ? <span className="chip"><b>{run.frames}</b> frames</span> : null}
            {run.fps ? <span className="chip"><b>{Number(run.fps).toFixed(1)}</b> fps</span> : null}
            {run.duration_s ? <span className="chip">{dur(run.duration_s)}</span> : null}
            {run.settings?.swap_model && <span className="chip" title="swap_model">{String(run.settings.swap_model)}</span>}
            {run.settings?.selected_enhancer && <span className="chip" title="selected_enhancer">{String(run.settings.selected_enhancer)}</span>}
          </div>
          {run.settings && (
            <button type="button" className="btn btn-sm mt-2" onClick={() => {
              const patch = runSettings(run.settings);
              if (!Object.keys(patch).length) { notify('This run has no saved Studio settings', 'warn'); return; }
              useStudio.getState().setSettings(patch);
              notify('Settings from that run applied');
            }}>
              <RotateCcw size={13} /> Apply this run's settings
            </button>
          )}
        </section>
      )}

      <section className="mt-3 grid grid-cols-2 gap-1.5" aria-label="Actions">
        <a className="btn btn-sm" href={file.url} target="_blank" rel="noreferrer"><ExternalLink size={13} /> Open</a>
        <a className="btn btn-sm" href={file.url} download={file.name}><Download size={13} /> Download</a>
        {file.absolute_path && <button type="button" className="btn btn-sm" onClick={() => reveal(file.absolute_path)}><FolderOpen size={13} /> Show in folder</button>}
        {file.kind !== 'file' && <button type="button" className="btn btn-sm" disabled={!!busy} onClick={() => withBusy('target', () => reuseAsTarget(file))}>{video ? <Film size={13} /> : <ImageIcon size={13} />} Use as target</button>}
        {file.kind === 'image' && <button type="button" className="btn btn-sm" disabled={!!busy} onClick={() => withBusy('source', () => reuseAsSource(file))}>Use as source</button>}
        <button type="button" className="btn btn-danger btn-sm" onClick={() => onDelete(file)} data-testid="lightbox-delete"><Trash2 size={13} /> Delete</button>
      </section>

      {video && presets.length > 0 && (
        <div className="mt-3">
          <label className="field-label" htmlFor="lb-export">Export a social crop</label>
          <select id="lb-export" className="select" value="" disabled={!!busy} onChange={async (e) => {
            const key = e.target.value;
            if (!key) return;
            await withBusy('export', async () => { if (await exportPreset(file.name, key)) onChanged(); });
          }}>
            <option value="">{busy === 'export' ? 'Exporting…' : 'Choose a format…'}</option>
            {presets.map((p) => <option key={p.key} value={p.key}>{p.label || p.key}</option>)}
          </select>
        </div>
      )}

      {file.absolute_path && <OutputCheck key={`${file.name}:${file.mtime}`} file={file} />}

      {file.absolute_path && <div className="mt-3"><QualityReport path={file.absolute_path} /></div>}

      <section className="mt-3 rounded-xl border border-[var(--rule)] bg-black/30 p-2.5 text-[11px] text-[var(--fg-dim)]" aria-label="Keyboard shortcuts">
        <div className="field-label">Keys</div>
        <ul className="grid grid-cols-2 gap-x-3 gap-y-0.5">
          <li><kbd>←</kbd> <kbd>→</kbd> previous / next</li>
          <li><kbd>Space</kbd> play / pause</li>
          <li><kbd>,</kbd> <kbd>.</kbd> frame step</li>
          <li><kbd>[</kbd> <kbd>]</kbd> speed</li>
          <li><kbd>+</kbd> <kbd>−</kbd> <kbd>0</kbd> zoom</li>
          <li><kbd>C</kbd> compare</li>
          <li><kbd>I</kbd> details</li>
          <li><kbd>Esc</kbd> close</li>
        </ul>
      </section>
    </div>
  );
}

// ── The dialog ──
function LightboxBody({ items, file, index, onName, onClose, onDelete, sourceOf, runOf, presets, onChanged }) {
  const root = useRef(null);
  const stageApi = useRef({});
  const [side, setSide] = usePref('lightbox.side', true, oneOf(true, false));
  const [compare, setCompare] = useState(false);
  const [wipe, setWipe] = useState(50);
  const [meta, setMeta] = useState({});
  const video = file.kind === 'video';
  const src = sourceOf(file);
  const canCompare = file.kind !== 'file' && !!src?.url && src.kind === file.kind;
  const comparing = compare && canCompare;
  const offset = src?.offsetS || 0;

  const onMeta = useCallback((m) => setMeta((p) => ({ ...p, ...m })), []);
  useEffect(() => { setMeta({}); }, [file.name]);

  useEffect(() => {
    const el = root.current;
    if (el && !el.contains(document.activeElement)) el.focus();
  }, [file.name, comparing, side]);

  const originalError = () => {
    setCompare(false);
    notify('The original could not be loaded for comparison', 'error');
  };

  const go = useCallback((d) => {
    const next = items[clamp(index + d, 0, items.length - 1)];
    if (next && next.name !== file.name) onName(next.name);
  }, [items, index, file.name, onName]);

  useEffect(() => {
    const prev = document.activeElement;
    root.current?.focus();
    return () => { if (prev && prev.isConnected) prev.focus?.(); };
  }, []);
  // Neighbouring images are fetched ahead so Left/Right feels instant.
  useEffect(() => {
    [items[index - 1], items[index + 1]].forEach((f) => { if (f && f.kind === 'image') new Image().src = f.url; });
  }, [items, index]);

  const onKeyDown = (e) => {
    if (e.defaultPrevented) return;
    const t = e.target;
    const tag = t.tagName;
    if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); onClose(); return; }
    if (e.key === 'Tab') {
      const f = [...root.current.querySelectorAll('a[href], button:not(:disabled), input:not(:disabled), select:not(:disabled), [tabindex="0"]')].filter((n) => n.offsetParent !== null);
      if (!f.length) return;
      const first = f[0]; const last = f[f.length - 1];
      if (e.shiftKey && (t === first || t === root.current)) { e.preventDefault(); last.focus(); }
      else if (!e.shiftKey && t === last) { e.preventDefault(); first.focus(); }
      return;
    }
    if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;
    if ((e.key === ' ' || e.key === 'Enter') && (tag === 'BUTTON' || tag === 'A')) return;
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const a = stageApi.current;
    const k = e.key.toLowerCase();
    if (e.key === 'ArrowLeft') go(-1);
    else if (e.key === 'ArrowRight') go(1);
    else if (e.key === ' ') { if (video) a.toggle?.(); }
    else if (e.key === ',') { if (video) a.step?.(-1); }
    else if (e.key === '.') { if (video) a.step?.(1); }
    else if (e.key === '[') { if (video) a.slower?.(); }
    else if (e.key === ']') { if (video) a.faster?.(); }
    else if (e.key === '+' || e.key === '=') { if (!video) a.zoomBy?.(1.5); }
    else if (e.key === '-') { if (!video) a.zoomBy?.(1 / 1.5); }
    else if (e.key === '0' || k === 'f') { if (!video) a.fit?.(); }
    else if (k === 'c') { if (canCompare) setCompare((x) => !x); }
    else if (k === 'i') setSide((x) => !x);
    else return;
    e.preventDefault();
    e.stopPropagation();
  };

  return createPortal(
    <div ref={root} className="sa-lightbox" role="dialog" aria-modal="true" aria-label={`Viewing ${file.name}`} tabIndex={-1} onKeyDown={onKeyDown} data-testid="lightbox">
      <header className="sa-lb-head">
        <IconBtn label="Close the viewer (Esc)" onClick={onClose} testid="lightbox-close"><X size={16} /></IconBtn>
        <div className="min-w-0 flex-1">
          <div className="truncate text-[13px] font-semibold text-white" title={file.name}>{file.name}</div>
          <div className="font-mono text-[10.5px] text-[var(--fg-faint)]" aria-live="polite">{index + 1} of {items.length}</div>
        </div>
        <IconBtn label="Previous file (Left arrow)" onClick={() => go(-1)} disabled={index <= 0} testid="lightbox-prev"><ChevronLeft size={16} /></IconBtn>
        <IconBtn label="Next file (Right arrow)" onClick={() => go(1)} disabled={index >= items.length - 1} testid="lightbox-next"><ChevronRight size={16} /></IconBtn>
        {canCompare && (
          <button type="button" className={`btn btn-sm ${comparing ? 'btn-primary' : ''}`} aria-pressed={comparing} onClick={() => setCompare((x) => !x)} title="Compare with the original (C)" data-testid="lightbox-compare">
            <Columns2 size={14} /> Compare
          </button>
        )}
        <IconBtn label={side ? 'Hide the details (I)' : 'Show the details (I)'} pressed={side} onClick={() => setSide((x) => !x)}><PanelRight size={15} /></IconBtn>
      </header>
      <SplitPane id="lightbox" open={side} defaultSize={340} min={260} max={640} minMain={360} className="sa-lb-split" mainClass="sa-lb-main" sideClass="sa-lb-side"
        label="Resize the details sidebar" sideLabel="File details"
        side={<Details file={file} run={runOf(file)} meta={meta} presets={presets} onDelete={onDelete} onChanged={onChanged} />}>
        {video
          ? <VideoStage key={file.name} file={file} original={comparing ? src : null} offset={offset} apiRef={stageApi} onMeta={onMeta}
            startFps={src?.fps > 0 ? src.fps : 0} onOriginalError={originalError} />
          : file.kind === 'image'
            ? <ImageStage key={file.name} file={file} original={comparing ? src : null} wipe={wipe} onWipe={setWipe}
              apiRef={stageApi} onMeta={onMeta} onOriginalError={originalError} />
            : <div className="sa-stage grid place-items-center text-[13px] text-[var(--fg-dim)]">No preview is available for this file.</div>}
      </SplitPane>
    </div>,
    document.body,
  );
}

export default function Lightbox({ items, name, onName, onClose, ...rest }) {
  const index = items.findIndex((f) => f.name === name);
  const last = useRef(0);
  useEffect(() => { if (index >= 0) last.current = index; }, [index]);
  // The open file was deleted or filtered away: land on its neighbour, or close when nothing is left.
  useEffect(() => {
    if (index >= 0) return;
    const next = items[Math.min(last.current, items.length - 1)];
    if (next) onName(next.name); else onClose();
  }, [index, items, onName, onClose]);
  if (index < 0) return null;
  return <LightboxBody items={items} file={items[index]} index={index} onName={onName} onClose={onClose} {...rest} />;
}
