import React, { useEffect, useMemo, useRef, useState } from 'react';
import { UserPlus, Library, Eraser, X, Check, ClipboardPaste, LayoutGrid, Trash2, CopyX, WifiOff, ChevronDown, RefreshCw, Loader2, Users, ExternalLink, Images, ScanFace } from 'lucide-react';
import { useStudio } from '../../engine/studio';
import { useLibrary } from '../../screens/a/useLibrary';
import { useAway, useRun } from '../../engine/run';
import { sourceNameAt } from '../../engine/payload';
import { duplicateSources, rangeBetween } from '../people';
import { notify } from '../../ui/controls';
import { Section } from './ui';
import { confirmFirst } from '../../engine/ask';
import { useStudioUi, THUMB_SIZES } from './uiStore';

/** Drag payload of a cast face (its index): the cast reorders on it, a person maps on it. */
export const SOURCE_MIME = 'application/x-roop-source';

const isSourceFile = (f) => f.type.startsWith('image/') || /\.(fsz3d|fsz|jpe?g|png|webp|bmp)$/i.test(f.name);
const EXT = { 'image/png': 'png', 'image/jpeg': 'jpg', 'image/webp': 'webp', 'image/bmp': 'bmp', 'image/gif': 'gif' };

/** Clipboard images as uniquely named Files the engine accepts (a pasted bitmap is always called image.png). */
function namedImages(blobs) {
  const stamp = Date.now();
  return blobs.filter((b) => b.type.startsWith('image/') && EXT[b.type]).map((b, i) => new File([b], `pasted-${stamp}-${i}.${EXT[b.type]}`, { type: b.type }));
}

const typing = (el) => !!el && (el.isContentEditable || el.tagName === 'TEXTAREA' || (el.tagName === 'INPUT' && el.type !== 'file' && el.type !== 'range' && el.type !== 'checkbox'));

const THUMB_LABEL = { sm: 'small', md: 'medium', lg: 'large' };

// ── The faceset library, inline in the cast ──────────────────────────────────
// Saved facesets (/api/faceset/library) as a strip under the cast: click one to load it into the cast
// without leaving the Studio. The list is fetched only while the strip is open; whether it is open is
// a per-browser convenience (localStorage, guarded).
const LIB_KEY = 'roop.v2.studio.castLibrary';
const readLibOpen = () => { try { return localStorage.getItem(LIB_KEY) === '1'; } catch { return false; } };
const writeLibOpen = (v) => { try { localStorage.setItem(LIB_KEY, v ? '1' : '0'); } catch { /* storage unavailable */ } };

function CastLibraryList({ onOpenLibrary }) {
  const lib = useLibrary();
  const [loading, setLoading] = useState(null);     // filename being loaded
  const [query, setQuery] = useState('');
  const shown = useMemo(() => {
    const q = query.trim().toLowerCase();
    return (lib.entries || []).filter((e) => !q || e.name.toLowerCase().includes(q));
  }, [lib.entries, query]);
  const load = async (e) => {
    if (loading) return;
    setLoading(e.filename);
    try { await lib.loadInto(e); } finally { setLoading(null); }
  };
  if (lib.entries === null) return <p className="st-note"><Loader2 size={12} className="animate-spin" aria-hidden="true" /> Reading the library…</p>;
  return (
    <div data-testid="cast-library-list">
      {lib.error && <div className="st-note st-note-warn mb-2">Could not read the library: {lib.error}</div>}
      {(lib.entries.length > 6) && (
        <input className="input !h-7 mb-2 w-full text-[11.5px]" placeholder="Filter facesets" aria-label="Filter facesets" value={query} onChange={(e) => setQuery(e.target.value)} />
      )}
      {!lib.entries.length && !lib.error ? (
        <p className="st-note">No saved facesets yet. Build one in the Editor, or save the cast from the Library screen.</p>
      ) : (
        <div className="st-lib-grid" role="list" aria-label="Saved facesets">
          {shown.map((e) => (
            <button key={e.filename} type="button" role="listitem" className="st-lib-tile" disabled={!!loading} onClick={() => load(e)}
              title={`Load “${e.name}” into the cast (${e.faces || 0} face${e.faces === 1 ? '' : 's'})`} data-testid="cast-library-entry">
              <span className="st-lib-thumb">
                {e.thumb ? <img src={e.thumb} alt="" /> : <Users size={16} className="text-[var(--fg-faint)]" />}
                {loading === e.filename && <span className="st-lib-busy"><Loader2 size={14} className="animate-spin" /></span>}
              </span>
              <span className="st-lib-name">{e.name}</span>
              <span className="st-lib-count">{e.faces || 0}</span>
            </button>
          ))}
        </div>
      )}
      <div className="mt-2 flex items-center gap-1.5">
        <button type="button" className="btn btn-ghost btn-sm" onClick={() => lib.reload()} title="Read the library again"><RefreshCw size={12} /> Refresh</button>
        {onOpenLibrary && <button type="button" className="btn btn-ghost btn-sm ml-auto" onClick={onOpenLibrary} title="Open the Library screen to rename, delete or import facesets"><ExternalLink size={12} /> Manage</button>}
      </div>
    </div>
  );
}

function CastLibrary({ onOpenLibrary }) {
  const [open, setOpen] = useState(readLibOpen);
  const toggle = () => setOpen((v) => { writeLibOpen(!v); return !v; });
  return (
    <div className="st-lib" data-testid="cast-library">
      <button type="button" className="st-lib-head" aria-expanded={open} onClick={toggle} data-testid="cast-library-toggle">
        <ChevronDown size={13} className={`transition-transform ${open ? '' : '-rotate-90'}`} aria-hidden="true" />
        <Library size={13} aria-hidden="true" /> Faceset library
      </button>
      {open && <CastLibraryList onOpenLibrary={onOpenLibrary} />}
    </div>
  );
}

// ── Cast: the source faces ───────────────────────────────────────────────────
export function CastPanel({ onOpenLibrary }) {
  const sources = useStudio((s) => s.sources);
  const info = useStudio((s) => s.sourcesInfo);
  const selected = useStudio((s) => s.selectedSource);
  const busy = useStudio((s) => s.busy === 'sources');
  const online = useRun((r) => r.online);
  const away = useAway();
  const thumb = useStudioUi((s) => s.thumb);
  const setThumb = useStudioUi((s) => s.setThumb);
  const input = useRef(null);
  const setInput = useRef(null);
  const grid = useRef(null);
  const anchor = useRef(null);
  const [over, setOver] = useState(false);          // files hovering over the cast
  const [dropAt, setDropAt] = useState(null);       // cast index a dragged face would land on
  const [multi, setMulti] = useState(() => new Set());
  const dups = useMemo(() => duplicateSources(sources, info), [sources, info]);
  const imageDups = Object.keys(dups).filter((i) => dups[i] === 'image').map(Number);

  // A removal or reorder can leave selected indices past the end.
  useEffect(() => { setMulti((m) => (Array.from(m).some((i) => i >= sources.length) ? new Set(Array.from(m).filter((i) => i < sources.length)) : m)); }, [sources.length]);

  const add = (files) => useStudio.getState().addSources(Array.from(files || []).filter(isSourceFile));

  // Ctrl+V anywhere in the Studio (outside a text field) adds a copied image as a face.
  useEffect(() => {
    const onPaste = (e) => {
      if (typing(e.target) || !document.querySelector('[data-testid="studio"]')) return;
      const files = namedImages(Array.from(e.clipboardData?.files || []));
      if (!files.length) return;
      e.preventDefault();
      useStudio.getState().addSources(files);
    };
    document.addEventListener('paste', onPaste);
    return () => document.removeEventListener('paste', onPaste);
  }, []);
  const pasteFromClipboard = async () => {
    try {
      const items = await navigator.clipboard.read();
      const blobs = [];
      for (const item of items) { const type = item.types.find((t) => t.startsWith('image/')); if (type) blobs.push(await item.getType(type)); }
      const files = namedImages(blobs);
      if (!files.length) { notify('There is no image on the clipboard', 'warn'); return; }
      useStudio.getState().addSources(files);
    } catch { notify('The browser would not let this page read the clipboard: click in the Studio and press Ctrl+V instead', 'warn'); }
  };

  const nameOf = (i) => info[i]?.name || `Face ${i + 1}`;
  const removeMany = async (list) => {
    if (list.length > 1 && !await confirmFirst({ title: `Remove ${list.length} faces from the cast?`, verb: 'Remove' })) return;
    setMulti(new Set());
    await useStudio.getState().removeSources(list);
  };
  const focusTile = (i) => grid.current?.querySelector(`[data-cast-tile="${i}"]`)?.focus();
  const cols = () => Math.max(1, getComputedStyle(grid.current).gridTemplateColumns.split(' ').length);

  const onClickTile = (e, i) => {
    if (e.shiftKey && anchor.current !== null) { setMulti(new Set(rangeBetween(anchor.current, i))); return; }
    if (e.ctrlKey || e.metaKey) {
      setMulti((m) => { const n = new Set(m); if (n.has(i)) n.delete(i); else n.add(i); return n; });
      anchor.current = i;
      return;
    }
    anchor.current = i;
    setMulti(new Set());
    useStudio.getState().selectSource(i);
  };
  const onKeyTile = async (e, i) => {
    const n = sources.length;
    const step = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -cols(), ArrowDown: cols() }[e.key];
    if (step !== undefined) {
      e.preventDefault();
      const to = Math.min(n - 1, Math.max(0, i + step));
      if (e.altKey) { if (to !== i && await useStudio.getState().moveSource(i, to)) setTimeout(() => focusTile(to), 60); return; }
      if (e.shiftKey) { anchor.current ??= i; setMulti(new Set(rangeBetween(anchor.current, to))); }
      focusTile(to);
    } else if (e.key === 'Home' || e.key === 'End') {
      e.preventDefault();
      focusTile(e.key === 'Home' ? 0 : n - 1);
    } else if (e.key === 'Delete' || e.key === 'Backspace') {
      e.preventDefault();
      removeMany(multi.size ? Array.from(multi) : [i]);
    }
  };

  const hasSource = (e) => e.dataTransfer?.types?.includes(SOURCE_MIME);
  const onDropTile = (e, i) => {
    if (!hasSource(e)) return;
    e.preventDefault(); e.stopPropagation();
    setDropAt(null);
    const from = Number(e.dataTransfer.getData(SOURCE_MIME));
    if (Number.isInteger(from)) useStudio.getState().moveSource(from, i);
  };

  return (
    <Section id="cast" title="Cast" accent={`${sources.length} source${sources.length === 1 ? '' : 's'}`} data-testid="cast"
      actions={<>
        <button type="button" className="btn btn-ghost btn-sm btn-icon" title={`Thumbnail size: ${THUMB_LABEL[thumb]} (click for ${THUMB_LABEL[THUMB_SIZES[(THUMB_SIZES.indexOf(thumb) + 1) % 3]]})`} aria-label="Thumbnail size"
          onClick={() => setThumb(THUMB_SIZES[(THUMB_SIZES.indexOf(thumb) + 1) % THUMB_SIZES.length])} data-testid="cast-thumb-size"><LayoutGrid size={15} /></button>
        <button type="button" className="btn btn-ghost btn-sm btn-icon" title="Paste an image from the clipboard as a source face (Ctrl+V)" aria-label="Paste a face from the clipboard" onClick={pasteFromClipboard} data-testid="cast-paste"><ClipboardPaste size={15} /></button>
        <button type="button" className="btn btn-ghost btn-sm btn-icon" title="Open the Library screen (rename, delete, import facesets)" aria-label="Open the Library screen" onClick={onOpenLibrary}><Library size={15} /></button>
        {sources.length > 0 && <button type="button" className="btn btn-ghost btn-sm btn-icon" title="Clear the cast" aria-label="Clear the cast" onClick={() => useStudio.getState().clearSources()}><Eraser size={15} /></button>}
      </>}>
      {!online && <div className="st-note st-note-warn mb-2"><WifiOff size={12} aria-hidden="true" /> {away}: changes here will not take effect until it is back.</div>}
      {multi.size > 0 && (
        <div className="st-bulk" role="group" aria-label="Selected faces" data-testid="cast-bulk">
          <span>{multi.size} selected</span>
          <button type="button" className="btn btn-sm btn-danger" onClick={() => removeMany(Array.from(multi))} data-testid="cast-bulk-remove"><Trash2 size={12} /> Remove</button>
          <button type="button" className="btn btn-ghost btn-sm" onClick={() => setMulti(new Set())}>Clear</button>
        </div>
      )}
      <div ref={grid} className={`st-cast-grid ${over ? 'is-over' : ''}`} data-thumb={thumb}
        onDragOver={(e) => { if (hasSource(e)) return; e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)}
        onDrop={(e) => { if (hasSource(e)) return; e.preventDefault(); setOver(false); add(e.dataTransfer.files); }}>
        {sources.map((src, i) => (
          <div key={info[i]?.id || i} className={`tile group aspect-square ${i === selected ? 'selected' : ''} ${multi.has(i) ? 'st-multi' : ''} ${dropAt === i ? 'st-drop' : ''}`}
            draggable onDragStart={(e) => { e.dataTransfer.setData(SOURCE_MIME, String(i)); e.dataTransfer.setData('text/plain', nameOf(i)); e.dataTransfer.effectAllowed = 'copyMove'; }}
            onDragEnd={() => setDropAt(null)}
            onDragOver={(e) => { if (hasSource(e)) { e.preventDefault(); e.stopPropagation(); setDropAt(i); } }} onDragLeave={() => setDropAt((d) => (d === i ? null : d))}
            onDrop={(e) => onDropTile(e, i)}>
            <button type="button" className="absolute inset-0" data-cast-tile={i} onClick={(e) => onClickTile(e, i)} onKeyDown={(e) => onKeyTile(e, i)}
              aria-pressed={i === selected} aria-label={`Use ${sourceNameAt({ sources, sourcesInfo: info }, i)} as the source${multi.has(i) ? ' (selected for bulk edit)' : ''}`}
              title="Click to use · Ctrl or Shift+click to select several · drag to reorder or onto a person · Alt+arrows reorder">
              <img src={src} alt="" className="h-full w-full object-cover" draggable={false} />
            </button>
            <span className="pointer-events-none absolute inset-x-0 bottom-0 truncate bg-gradient-to-t from-black/90 to-transparent px-1.5 pb-1 pt-4 text-[10.5px] font-medium text-white">{nameOf(i)}</span>
            {i === selected && <span className="pointer-events-none absolute left-1 top-1 grid h-4 w-4 place-items-center rounded-full bg-[var(--accent)] text-white"><Check size={11} /></span>}
            {multi.has(i) && <span className="st-multi-mark pointer-events-none"><Check size={10} /></span>}
            {dups[i] && <span className="st-dup pointer-events-none" title={dups[i] === 'image' ? 'The same image as an earlier face' : 'Same name as an earlier face'}>dup</span>}
            <button type="button" className="absolute right-1 top-1 grid h-6 w-6 place-items-center rounded-md bg-black/70 text-white opacity-0 transition-opacity group-hover:opacity-100 focus:opacity-100"
              aria-label={`Remove ${info[i]?.name || `face ${i + 1}`}`} onClick={() => removeMany([i])}><X size={12} /></button>
          </div>
        ))}
        <button type="button" className="dropzone aspect-square text-[11px]" onClick={() => input.current?.click()} disabled={busy} data-testid="cast-add">
          <UserPlus size={18} className="text-[var(--accent-2)]" />
          {busy ? 'Adding…' : 'Add face'}
        </button>
      </div>
      {!sources.length && <p className="st-note mt-2">Drop face photos here, paste one with Ctrl+V, or load a faceset from the library below.</p>}
      {imageDups.length > 0 && (
        <div className="st-note st-note-warn mt-2" data-testid="cast-dups">
          <CopyX size={12} aria-hidden="true" /> {imageDups.length} repeated image{imageDups.length === 1 ? '' : 's'} in the cast.
          <button type="button" className="btn btn-ghost btn-sm ml-auto" onClick={() => removeMany(imageDups)}>Remove repeats</button>
        </div>
      )}
      <div className="mt-2 flex flex-wrap gap-1.5">
        <button type="button" className="btn btn-ghost btn-sm" disabled={busy} onClick={() => setInput.current?.click()} data-testid="cast-add-set"
          title="Pick several photos of the SAME person: they become one face with several angles, and the swap picks the best angle per frame (instead of one cast face per photo)">
          <Images size={12} /> One person, several photos
        </button>
        {info.some((x) => Number(x?.count) > 1) && (
          <button type="button" className="btn btn-ghost btn-sm" onClick={() => useStudio.getState().frontalThumbs()} data-testid="cast-frontal-thumbs"
            title="Set each multi-angle face's thumbnail to its most frontal photo">
            <ScanFace size={12} /> Frontal thumbnails
          </button>
        )}
      </div>
      <input ref={input} type="file" multiple accept="image/*,.fsz,.fsz3d" className="hidden" onChange={(e) => { add(e.target.files); e.target.value = ''; }} data-testid="cast-add-input" />
      <input ref={setInput} type="file" multiple accept="image/*" className="hidden" aria-label="Photos of one person"
        onChange={(e) => { useStudio.getState().addSourceSet(Array.from(e.target.files || []).filter((f) => f.type.startsWith('image/'))); e.target.value = ''; }} data-testid="cast-add-set-input" />
      <CastLibrary onOpenLibrary={onOpenLibrary} />
    </Section>
  );
}
