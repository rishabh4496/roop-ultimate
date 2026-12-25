import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Trash2, FolderInput, Film, Image as ImageIcon, Link2, History, X, CopyX, WifiOff } from 'lucide-react';
import { useStudio } from '../../engine/studio';
import { useAway, useRun } from '../../engine/run';
import { inOutOf } from '../../engine/payload';
import { duplicateTargets, frameUrl, rangeBetween } from '../people';
import FrameImg from '../../ui/FrameImg';
import { Section } from './ui';
import { confirmFirst } from '../../engine/ask';
import { useStudioUi } from './uiStore';

const baseName = (p) => String(p).split(/[\\/]/).filter(Boolean).pop() || p;
const THUMB_W = { sm: 56, md: 72, lg: 112 };

// ── Media bin: the targets ───────────────────────────────────────────────────
export function TargetsPanel() {
  const targets = useStudio((s) => s.targets);
  const selected = useStudio((s) => s.selectedTarget);
  const busy = useStudio((s) => s.busy === 'targets');
  const online = useRun((r) => r.online);
  const away = useAway();
  const thumb = useStudioUi((s) => s.thumb);
  const recent = useStudioUi((s) => s.recentPaths);
  const input = useRef(null);
  const list = useRef(null);
  const anchor = useRef(null);
  const [path, setPath] = useState('');
  const [multi, setMulti] = useState(() => new Set());
  const [over, setOver] = useState(false);
  const dups = useMemo(() => duplicateTargets(targets), [targets]);
  useEffect(() => { setMulti((m) => (Array.from(m).some((i) => i >= targets.length) ? new Set(Array.from(m).filter((i) => i < targets.length)) : m)); }, [targets.length]);

  const addPaths = (raw) => {
    const paths = raw.split(/\r?\n|;/).map((p) => p.trim().replace(/^"|"$/g, '')).filter(Boolean);
    if (!paths.length) return;
    useStudioUi.getState().pushRecentPath(paths);
    useStudio.getState().addTargetPaths(paths);
  };
  const removeMany = async (indices) => {
    if (indices.length > 1 && !await confirmFirst({ title: `Remove ${indices.length} media from the bin?`, facts: ['The files themselves stay where they are.'], verb: 'Remove' })) return;
    setMulti(new Set());
    if (indices.length === 1) await useStudio.getState().removeTarget(indices[0]);
    else await useStudio.getState().removeTargets(indices);
  };
  const focusRow = (i) => list.current?.querySelector(`[data-target-row="${i}"]`)?.focus();
  const onClickRow = (e, i) => {
    if (e.shiftKey && anchor.current !== null) { setMulti(new Set(rangeBetween(anchor.current, i))); return; }
    if (e.ctrlKey || e.metaKey) { setMulti((m) => { const n = new Set(m); if (n.has(i)) n.delete(i); else n.add(i); return n; }); anchor.current = i; return; }
    anchor.current = i;
    setMulti(new Set());
    useStudio.getState().selectTarget(i);
  };
  const onKeyRow = (e, i) => {
    const step = { ArrowUp: -1, ArrowDown: 1 }[e.key];
    if (step !== undefined) {
      e.preventDefault();
      const to = Math.min(targets.length - 1, Math.max(0, i + step));
      if (e.shiftKey) { anchor.current ??= i; setMulti(new Set(rangeBetween(anchor.current, to))); }
      focusRow(to);
    } else if (e.key === 'Delete') {
      e.preventDefault();
      removeMany(multi.size ? Array.from(multi) : [i]);
    }
  };

  return (
    <Section id="targets" title="Media" accent={`${targets.length}`} data-testid="targets"
      actions={<button type="button" className="btn btn-ghost btn-sm" onClick={() => input.current?.click()} disabled={busy}><FolderInput size={14} /> {busy ? 'Adding…' : 'Add'}</button>}>
      {!online && <div className="st-note st-note-warn mb-2"><WifiOff size={12} aria-hidden="true" /> {away}: media cannot be added or removed.</div>}
      {multi.size > 0 && (
        <div className="st-bulk" role="group" aria-label="Selected media" data-testid="targets-bulk">
          <span>{multi.size} selected</span>
          <button type="button" className="btn btn-sm btn-danger" onClick={() => removeMany(Array.from(multi))} data-testid="targets-bulk-remove"><Trash2 size={12} /> Remove</button>
          <button type="button" className="btn btn-ghost btn-sm" onClick={() => setMulti(new Set())}>Clear</button>
        </div>
      )}
      <div ref={list} className={`st-targets ${over ? 'is-over' : ''}`}
        onDragOver={(e) => { if (e.dataTransfer?.types?.includes('Files')) { e.preventDefault(); setOver(true); } }} onDragLeave={() => setOver(false)}
        onDrop={(e) => { if (!e.dataTransfer?.files?.length) return; e.preventDefault(); setOver(false); useStudio.getState().addTargets(Array.from(e.dataTransfer.files)); }}>
        {targets.map((t, i) => {
          const video = (t.frames || 0) > 1;
          return (
            <div key={t.media_id || t.id || i} className={`tile group st-trow flex items-center gap-2.5 p-1.5 ${i === selected ? 'selected' : ''} ${multi.has(i) ? 'st-multi' : ''}`}>
              <button type="button" className="flex min-w-0 flex-1 items-center gap-2.5 text-left" data-target-row={i} onClick={(e) => onClickRow(e, i)} onKeyDown={(e) => onKeyRow(e, i)}
                aria-pressed={i === selected} title="Click to use · Ctrl or Shift+click to select several">
                <span className="relative shrink-0 overflow-hidden rounded-lg bg-black" style={{ width: THUMB_W[thumb], height: Math.round(THUMB_W[thumb] * 0.62) }}>
                  <FrameImg src={frameUrl(i, inOutOf(t).a, Math.max(160, THUMB_W[thumb] * 2))} loading="lazy" className="h-full w-full object-cover" />
                  <span className="absolute bottom-0.5 right-0.5 rounded bg-black/75 px-1 font-mono text-[9.5px] text-white">{video ? `${t.frames}f` : 'img'}</span>
                </span>
                <span className="min-w-0 flex-1">
                  <span className="st-tname text-[12.5px] font-semibold text-white" title={t.name}>{t.name}</span>
                  <span className="st-tmeta flex min-w-0 items-center gap-1 font-mono text-[10.5px] text-[var(--fg-faint)]" title={t.color_badge || undefined}>
                    {video ? <Film size={11} className="shrink-0" /> : <ImageIcon size={11} className="shrink-0" />}
                    <span className="truncate">{video ? `${t.fps ? Number(t.fps).toFixed(t.fps % 1 ? 2 : 0) : '?'} fps` : 'still'}{t.color_badge ? ` · ${t.color_badge}` : ''}</span>
                    {dups.includes(i) && <span className="st-dup st-dup-inline" title="Same name, length and frame rate as an earlier media">dup</span>}
                  </span>
                </span>
              </button>
              <button type="button" className="btn btn-ghost btn-sm btn-icon opacity-0 group-hover:opacity-100 focus:opacity-100" aria-label={`Remove ${t.name}`} onClick={() => removeMany([i])}><Trash2 size={14} /></button>
            </div>
          );
        })}
        {!targets.length && <div className="py-4 text-center text-[12px] text-[var(--fg-faint)]">Drop media on the viewport, or add it here.</div>}
      </div>
      {dups.length > 0 && (
        <div className="st-note st-note-warn mt-2" data-testid="targets-dups">
          <CopyX size={12} aria-hidden="true" /> {dups.length} media look{dups.length === 1 ? 's' : ''} like a repeat.
          <button type="button" className="btn btn-ghost btn-sm ml-auto" onClick={() => removeMany(dups)}>Remove repeats</button>
        </div>
      )}
      <form className="mt-2 flex gap-1.5" onSubmit={(e) => { e.preventDefault(); addPaths(path); setPath(''); }}>
        <label className="sr-only" htmlFor="target-path">Add by path</label>
        <input id="target-path" className="input !h-8 text-[12px]" placeholder="or paste a file path — no copy, no wait" value={path} onChange={(e) => setPath(e.target.value)} />
        <button type="submit" className="btn btn-sm btn-icon" aria-label="Add path" disabled={!path.trim()}><Link2 size={14} /></button>
      </form>
      {recent.length > 0 && (
        <div className="st-recent" role="group" aria-label="Recent paths" data-testid="recent-paths">
          <History size={11} aria-hidden="true" className="st-recent-icon" />
          {recent.slice(0, 5).map((p) => (
            <span key={p} className="st-recent-chip">
              <button type="button" className="st-recent-add" title={`Add again: ${p}`} onClick={() => addPaths(p)}>{baseName(p)}</button>
              <button type="button" className="st-recent-x" aria-label={`Forget ${baseName(p)}`} onClick={() => useStudioUi.getState().forgetRecentPath(p)}><X size={10} /></button>
            </span>
          ))}
        </div>
      )}
      <input ref={input} type="file" multiple accept="video/*,image/*" className="hidden" onChange={(e) => { useStudio.getState().addTargets(Array.from(e.target.files || [])); e.target.value = ''; }} />
    </Section>
  );
}
