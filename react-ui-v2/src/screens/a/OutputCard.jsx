import React, { useEffect, useRef, useState } from 'react';
import { ExternalLink, File, Film, Image as ImageIcon, Trash2 } from 'lucide-react';
import QualityReport from '../../ui/QualityReport';
import { CheckBox } from './Controls';
import { probeDurations, setDuration } from './durations';
import { bytes, clock, when } from './format';

// One output file as a grid card or a list row. A video is only mounted while its card is near the
// viewport (IntersectionObserver) and only plays while hovered, so a folder of long renders never loads
// all at once. The media area is one button: it opens the viewer.

const reduceMotion = () => window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;

function useInView(margin = '240px') {
  const ref = useRef(null);
  const [seen, setSeen] = useState(false);
  useEffect(() => {
    const el = ref.current;
    if (!el) return undefined;
    if (typeof IntersectionObserver === 'undefined') { setSeen(true); return undefined; }
    const io = new IntersectionObserver(([e]) => setSeen(e.isIntersecting), { rootMargin: margin });
    io.observe(el);
    return () => io.disconnect();
  }, [margin]);
  return [ref, seen];
}

function Thumb({ f, hover }) {
  const vid = useRef(null);
  const [ref, seen] = useInView();
  const video = f.kind === 'video';
  useEffect(() => {
    const el = vid.current;
    if (!el) return;
    if (hover && !reduceMotion()) el.play().catch(() => {});
    else { el.pause(); el.currentTime = 0; }
  }, [hover, seen]);
  return (
    <span ref={ref} className="sa-thumb">
      {!seen ? null : video
        ? <video ref={vid} src={`${f.url}#t=0.001`} muted loop playsInline preload="metadata" onLoadedMetadata={(e) => setDuration(f, e.currentTarget.duration)} />
        : f.kind === 'image' ? <img src={f.url} alt="" loading="lazy" decoding="async" /> : null}
    </span>
  );
}

export function GridCard({ f, selected, anySelected, duration, run, onActivate, onToggle, onDelete }) {
  const [hover, setHover] = useState(false);
  const video = f.kind === 'video';
  return (
    <article className={`tile sa-card group ${selected ? 'selected' : ''}`} data-testid="output-card" data-selected={selected ? 'true' : 'false'}
      onPointerEnter={() => setHover(true)} onPointerLeave={() => setHover(false)}>
      <button type="button" className="sa-card-media" aria-label={`View ${f.name}`} onClick={(e) => onActivate(f, e)}>
        <Thumb f={f} hover={hover} />
        <span className="absolute bottom-2 left-2 badge badge-dim !bg-black/80">{video ? <Film size={11} /> : f.kind === 'image' ? <ImageIcon size={11} /> : <File size={11} />} {f.kind}</span>
        {video && duration ? <span className="absolute bottom-2 right-2 badge badge-dim !bg-black/80 tnum">{clock(duration)}</span> : null}
      </button>
      <CheckBox className={`sa-card-check ${anySelected || selected ? 'sa-show' : ''}`} checked={selected} label={`Select ${f.name}`} onToggle={(e) => onToggle(f, e)} />
      <div className="sa-card-acts">
        <a className="btn btn-sm btn-icon bg-black/70" href={f.url} target="_blank" rel="noreferrer" aria-label={`Open ${f.name} in a new tab`} title="Open in a new tab"><ExternalLink size={13} /></a>
        <button type="button" className="btn btn-danger btn-sm btn-icon" aria-label={`Delete ${f.name}`} title="Delete" onClick={() => onDelete([f.name])}><Trash2 size={13} /></button>
      </div>
      <div className="p-2.5">
        <div className="truncate text-[12.5px] font-semibold text-white" title={f.name}>{f.name}</div>
        <div className="font-mono text-[10.5px] text-[var(--fg-faint)]">{bytes(f.size)} · {when(f.mtime)}{run?.fps ? ` · rendered at ${Number(run.fps).toFixed(1)} fps` : ''}</div>
        {/* The report samples frames and re-detects faces: only a video or an image has any. */}
        {f.absolute_path && (video || f.kind === 'image') && <div className="sa-qr mt-1.5"><QualityReport path={f.absolute_path} /></div>}
      </div>
    </article>
  );
}

export function ListRow({ f, selected, duration, run, onActivate, onToggle, onDelete }) {
  const video = f.kind === 'video';
  useEffect(() => { if (video) probeDurations([f]); }, [f, video]);
  return (
    <article className={`sa-lrow ${selected ? 'selected' : ''}`} data-testid="output-row" data-selected={selected ? 'true' : 'false'}>
      <CheckBox checked={selected} label={`Select ${f.name}`} onToggle={(e) => onToggle(f, e)} className="sa-show" />
      <button type="button" className="sa-lthumb" aria-label={`View ${f.name}`} onClick={(e) => onActivate(f, e)} tabIndex={-1}>
        {video ? <Film size={16} className="text-[var(--fg-faint)]" /> : f.kind === 'image' ? <img src={f.url} alt="" loading="lazy" decoding="async" /> : <File size={16} className="text-[var(--fg-faint)]" />}
      </button>
      <button type="button" className="sa-lname" onClick={(e) => onActivate(f, e)} title={f.name}>{f.name}</button>
      <span className="sa-lcell hidden md:block">{video ? 'Video' : f.kind === 'image' ? 'Image' : 'File'}</span>
      <span className="sa-lcell">{bytes(f.size)}</span>
      <span className="sa-lcell hidden md:block">{video ? (duration ? clock(duration) : '…') : '—'}</span>
      <span className="sa-lcell hidden lg:block" title={when(f.mtime)}>{when(f.mtime)}</span>
      <span className="sa-lcell hidden xl:block">{run?.fps ? `${Number(run.fps).toFixed(1)} fps` : '—'}</span>
      <span className="flex shrink-0 items-center gap-1">
        <a className="btn btn-ghost btn-sm btn-icon" href={f.url} target="_blank" rel="noreferrer" aria-label={`Open ${f.name} in a new tab`} title="Open in a new tab"><ExternalLink size={13} /></a>
        <button type="button" className="btn btn-ghost btn-sm btn-icon" aria-label={`Delete ${f.name}`} title="Delete" onClick={() => onDelete([f.name])}><Trash2 size={13} /></button>
      </span>
    </article>
  );
}
