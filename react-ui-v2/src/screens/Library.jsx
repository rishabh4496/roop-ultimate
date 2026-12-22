import React, { useMemo, useRef, useState } from 'react';
import { Check, Download, Library as LibraryIcon, PanelRight, Pencil, Save, Tag, Trash2, Upload, Users, X } from 'lucide-react';
import { useStudio } from '../engine/studio';
import { sourceNameAt } from '../engine/payload';
import { Panel, SplitText } from '../fx/effects';
import { notify } from '../ui/controls';
import { askFirst } from '../ui/TwoStep';
import { isTyping } from '../shell/shortcuts';
import { BulkBar, CheckBox, Empty, SearchBox, SizeSlider, ViewToggle } from './a/Controls';
import FacesetDrawer from './a/FacesetDrawer';
import SplitPane from './a/SplitPane';
import { ago, bytes } from './a/format';
import { numIn, oneOf, usePref } from './a/prefs';
import { useSelection } from './a/selection';
import { useFacesetTags, useLibrary } from './a/useLibrary';

// ── Library: saved identities ───────────────────────────────────────────────
// /api/faceset/library lists the .fsz files; load / save / rename / delete / import are the engine's.
// The rest is client-side: search (name and tags), tags (kept in this browser), sort, grid or list,
// a thumbnail-size slider, multi-select with bulk delete, and a resizable detail drawer that reads the
// archive's own faces and quality scores. A card's click opens the drawer; its checkbox (or Ctrl/Shift
// click) selects. "Load" puts a faceset into the Studio's cast.

const SORTS = [['name', 'Name A–Z'], ['new', 'Newest first'], ['size', 'Largest first'], ['faces', 'Most faces']];
const SORTERS = {
  name: (a, b) => a.name.localeCompare(b.name, undefined, { sensitivity: 'base', numeric: true }),
  new: (a, b) => (b.mtime || 0) - (a.mtime || 0),
  size: (a, b) => (b.size || 0) - (a.size || 0),
  faces: (a, b) => (b.faces || 0) - (a.faces || 0),
};

export default function Library() {
  const lib = useLibrary();
  const studio = useStudio();
  const tags = useFacesetTags(lib.entries, !lib.error);
  const [q, setQ] = useState('');
  const [tagFilter, setTagFilter] = useState('');
  const [view, setView] = usePref('library.view', 'grid', oneOf('grid', 'list'));
  const [size, setSize] = usePref('library.size', 190, numIn(120, 320));
  const [sort, setSort] = usePref('library.sort', 'name', oneOf(...SORTS.map((s) => s[0])));
  const [focus, setFocus] = useState('');                 // filename shown in the drawer
  const [renaming, setRenaming] = useState(null);
  const [newName, setNewName] = useState('');
  const [saveName, setSaveName] = useState('');
  const [bulkTag, setBulkTag] = useState('');
  const importInput = useRef(null);
  // The default name is the cast face's, without its file extension (a face loaded from the library is
  // called "raunak.fsz"; saved under that it became "raunak.fsz.fsz").
  const selName = (sourceNameAt(studio, studio.selectedSource) || '').replace(/\.(fsz3d|fsz|jpe?g|png|webp|bmp)$/i, '') || null;

  const entries = useMemo(() => {
    const needle = q.trim().toLowerCase();
    return (lib.entries || [])
      .filter((e) => (!tagFilter || tags.of(e.filename).includes(tagFilter))
        && (!needle || String(e.name).toLowerCase().includes(needle) || tags.of(e.filename).some((t) => t.includes(needle))))
      .sort(SORTERS[sort]);
  }, [lib.entries, q, tagFilter, sort, tags]);
  const keys = useMemo(() => entries.map((e) => e.filename), [entries]);
  const sel = useSelection(keys);
  const focused = (lib.entries || []).find((e) => e.filename === focus) || null;

  const entriesNow = useRef([]);
  entriesNow.current = lib.entries || [];
  const removeMany = (list) => {
    if (!list.length) return;
    const names = list.map((e) => e.filename);
    askFirst({
      title: list.length === 1 ? `Delete “${list[0].name}” from the library?` : `Delete ${list.length} facesets from the library?`,
      facts: [
        list.length > 1 && `${list.slice(0, 3).map((e) => e.name).join(', ')}${list.length > 3 ? ` and ${list.length - 3} more` : ''}`,
        `${bytes(list.reduce((n, e) => n + (e.size || 0), 0))} on disk, ${list.reduce((n, e) => n + (e.faces || 0), 0)} face(s)`,
        'The file is removed from disk. This cannot be undone.',
      ],
      verb: 'Delete',
      digest: () => JSON.stringify(entriesNow.current.filter((e) => names.includes(e.filename)).map((e) => [e.filename, e.size, e.mtime])),
      run: () => deleteAll(list),
    });
  };
  const deleteAll = async (list) => {
    let deleted = 0;
    for (const e of list) {
      if (!await lib.remove(e, list.length > 1)) continue;
      deleted += 1;
      setFocus((open) => open === e.filename ? '' : open);
    }
    if (deleted < list.length) throw new Error(list.length === 1 ? 'The engine did not delete it.' : `Deleted ${deleted} of ${list.length}. The engine did not delete the rest.`);
    if (list.length > 1) notify(`Deleted ${deleted} facesets`);
  };
  const renameTo = async (e, name) => {
    const before = new Set((lib.entries || []).map((x) => x.filename));
    const r = await lib.rename(e, name);
    const added = (r?.entries || []).filter((x) => !before.has(x.filename) && x.mtime === e.mtime && x.size === e.size);
    if (added.length === 1 && !r.entries.some((x) => x.filename === e.filename)) {
      tags.move(e.filename, added[0].filename);
      setFocus((open) => open === e.filename ? added[0].filename : open);
    }
    return r;
  };
  const activate = (e, ev) => {
    if (ev.shiftKey || ev.ctrlKey || ev.metaKey || sel.count > 0) { sel.toggle(e.filename, { shift: ev.shiftKey }); return; }
    setFocus((f) => (f === e.filename ? '' : e.filename));
  };
  const onGridKey = (ev) => {
    if (ev.defaultPrevented || isTyping(ev.target)) return;
    if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === 'a') { ev.preventDefault(); sel.all(); }
    else if (ev.key === 'Escape' && sel.count) { ev.stopPropagation(); sel.clear(); }
    else if (ev.key === 'Delete' && sel.count && !ev.repeat) { ev.preventDefault(); removeMany(entries.filter((e) => sel.has(e.filename))); }
  };

  const renameForm = (e) => (
    <form className="flex gap-1" onSubmit={async (ev) => {
      ev.preventDefault();
      if (newName.trim() && await renameTo(e, newName.trim())) setRenaming((current) => current === e.filename ? null : current);
    }}>
      <input className="input !h-7 text-[12px]" value={newName} autoFocus onChange={(ev) => setNewName(ev.target.value)} aria-label="New name"
        onKeyDown={(ev) => { if (ev.key === 'Escape') { ev.stopPropagation(); setRenaming(null); } }} />
      <button type="submit" className="btn btn-sm btn-icon !h-7" aria-label="Save name" disabled={!newName.trim()}><Check size={13} /></button>
      <button type="button" className="btn btn-ghost btn-sm btn-icon !h-7" aria-label="Cancel" onClick={() => setRenaming(null)}><X size={13} /></button>
    </form>
  );
  const beginRename = (e) => { setRenaming(e.filename); setNewName(e.name); };
  const chips = (e) => tags.of(e.filename).map((t) => (
    <button key={t} type="button" className="chip !h-5 !px-1.5 text-[10px]" onClick={() => setTagFilter(t)} title={`Show only “${t}”`}>{t}</button>
  ));

  const grid = view === 'grid';
  return (
    <div className="mx-auto max-w-[1600px] space-y-3" data-testid="library">
      <datalist id="sa-tag-list">{tags.all.map((t) => <option key={t} value={t} />)}</datalist>
      <div className="flex flex-wrap items-end gap-3">
        <div className="min-w-0">
          <h1 className="text-2xl font-semibold tracking-tight"><SplitText text="Faceset library" className="gradient-text" /></h1>
          <p className="text-[13px] text-[var(--fg-dim)]">Saved identities. Load one into the cast in a click — embeddings and geometry are cached, so it is ready to swap at once.</p>
        </div>
        <div className="ml-auto flex flex-wrap items-center gap-2">
          <SearchBox value={q} onChange={setQ} label="Search the library" placeholder="Search facesets" />
          <button type="button" className="btn" onClick={() => importInput.current?.click()}><Upload size={15} /> Import .fsz</button>
          <input ref={importInput} type="file" accept=".fsz,.fsz3d" className="hidden" onChange={(e) => {
            const f = e.target.files?.[0]; e.target.value = '';
            if (f) lib.importFile(f);
          }} />
        </div>
      </div>

      <Panel title="Save from the cast" bodyClass="p-3">
        <form className="flex flex-wrap items-end gap-2" onSubmit={async (e) => {
          e.preventDefault();
          if (selName && await lib.save(saveName.trim() || selName, studio.selectedSource)) setSaveName('');
        }}>
          <div className="min-w-[200px] flex-1">
            <label className="field-label" htmlFor="save-name">Name</label>
            <input id="save-name" className="input" placeholder={selName || 'Add a face to the cast first'} value={saveName} onChange={(e) => setSaveName(e.target.value)} />
          </div>
          <button type="submit" className="btn btn-primary" disabled={!selName}><Save size={15} /> Save “{selName || '—'}”</button>
        </form>
      </Panel>

      {(lib.entries || []).length > 0 && (
        <div className="sa-toolbar" role="toolbar" aria-label="Library controls">
          <CheckBox checked={sel.allSelected} mixed={sel.count > 0 && !sel.allSelected} label="Select all shown" onToggle={() => (sel.allSelected ? sel.clear() : sel.all())} className="sa-show" />
          <label className="flex items-center gap-1.5 text-[12px] text-[var(--fg-faint)]">
            <span>Sort</span>
            <select className="select !h-8 !py-0 text-[12px]" style={{ width: 'auto' }} value={sort} aria-label="Sort facesets" onChange={(e) => setSort(e.target.value)}>
              {SORTS.map(([v, l]) => <option key={v} value={v}>{l}</option>)}
            </select>
          </label>
          {tags.all.length > 0 && (
            <div className="flex flex-wrap items-center gap-1" role="group" aria-label="Filter by tag">
              <Tag size={13} className="text-[var(--fg-faint)]" aria-hidden="true" />
              <button type="button" className={`chip !h-7 ${!tagFilter ? 'on' : ''}`} aria-pressed={!tagFilter} onClick={() => setTagFilter('')}>All</button>
              {tags.all.map((t) => <button key={t} type="button" className={`chip !h-7 ${tagFilter === t ? 'on' : ''}`} aria-pressed={tagFilter === t} onClick={() => setTagFilter(tagFilter === t ? '' : t)}>{t}</button>)}
            </div>
          )}
          <div className="ml-auto flex items-center gap-3">
            {grid && <SizeSlider value={size} onChange={setSize} min={120} max={320} step={10} label="Thumbnail size" />}
            <ViewToggle value={view} onChange={setView} />
          </div>
        </div>
      )}

      <BulkBar count={sel.count} onClear={sel.clear}>
        <form className="flex items-center gap-1" onSubmit={(e) => { e.preventDefault(); tags.add([...sel.selected], bulkTag); setBulkTag(''); }}>
          <input className="input !h-8 !w-32 text-[12px]" list="sa-tag-list" placeholder="Tag selected" aria-label="Tag the selected facesets" value={bulkTag} onChange={(e) => setBulkTag(e.target.value)} maxLength={24} />
          <button type="submit" className="btn btn-sm" disabled={!bulkTag.trim()}><Tag size={12} /> Tag</button>
        </form>
        <button type="button" className="btn btn-danger btn-sm" onClick={() => removeMany(entries.filter((e) => sel.has(e.filename)))} data-testid="library-bulk-delete"><Trash2 size={13} /> Delete</button>
      </BulkBar>

      {lib.entries === null ? (
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-5 2xl:grid-cols-6">
          {Array.from({ length: 6 }, (_, i) => <div key={i} className="tile aspect-[4/5] animate-pulse" />)}
        </div>
      ) : entries.length === 0 ? (
        <Empty icon={LibraryIcon} title={q || tagFilter ? 'Nothing matches' : 'No saved facesets yet'}>
          {lib.error || (q || tagFilter ? 'Try another search or tag.' : 'Save a cast face above, or import a .fsz file.')}
        </Empty>
      ) : (
        <SplitPane id="library" open={!!focused} defaultSize={380} min={300} max={640} minMain={480} label="Resize the faceset details" sideLabel="Faceset details"
          side={focused ? <FacesetDrawer entry={focused} tags={tags} onClose={() => setFocus('')} onLoad={lib.loadInto} onRename={renameTo} onDelete={removeMany} onRebuild={lib.rebuildThumb} /> : null}>
          <div className={grid ? 'sa-fgrid' : 'sa-flist'} style={grid ? { '--sa-cell': `${size}px` } : undefined} data-testid="library-grid" onKeyDown={onGridKey}>
            {entries.map((e) => {
              const selected = sel.has(e.filename);
              const active = focus === e.filename;
              return grid ? (
                <article key={e.filename} className={`tile group flex flex-col ${selected ? 'selected' : ''} ${active ? 'sa-focus' : ''}`}>
                  <div className="relative aspect-square overflow-hidden bg-black">
                    <button type="button" className="sa-card-media !absolute inset-0 !aspect-auto h-full" aria-pressed={active} aria-label={`Details of ${e.name}`} onClick={(ev) => activate(e, ev)}>
                      {e.thumb ? <img src={e.thumb} alt="" className="h-full w-full object-cover transition-transform duration-500 group-hover:scale-105" /> : <Users size={32} className="m-auto text-[var(--fg-faint)]" />}
                    </button>
                    <span className="pointer-events-none absolute left-2 top-2 badge badge-dim bg-black/60">{e.faces ?? '?'} face{e.faces === 1 ? '' : 's'}</span>
                    <CheckBox className={`sa-card-check !left-auto !right-2 ${sel.count || selected ? 'sa-show' : ''}`} checked={selected} label={`Select ${e.name}`} onToggle={(ev) => sel.toggle(e.filename, { shift: ev.shiftKey })} />
                    <div className="absolute inset-x-2 bottom-2 flex translate-y-2 gap-1.5 opacity-0 transition-all duration-300 group-hover:translate-y-0 group-hover:opacity-100 focus-within:translate-y-0 focus-within:opacity-100">
                      <button type="button" className="btn btn-primary btn-sm flex-1" onClick={() => lib.loadInto(e)} data-testid="library-load"><Download size={13} /> Load</button>
                      <button type="button" className="btn btn-sm btn-icon bg-black/70" aria-label={`Rename ${e.name}`} onClick={() => beginRename(e)}><Pencil size={13} /></button>
                      <button type="button" className="btn btn-danger btn-sm btn-icon" aria-label={`Delete ${e.name}`} onClick={() => removeMany([e])}><Trash2 size={13} /></button>
                    </div>
                  </div>
                  <div className="p-2.5">
                    {renaming === e.filename ? renameForm(e) : <div className="truncate text-[13px] font-semibold text-white" title={e.name}>{e.name}</div>}
                    <div className="mt-0.5 font-mono text-[10.5px] text-[var(--fg-faint)]">{bytes(e.size)} · {ago(e.mtime)}</div>
                    {tags.of(e.filename).length > 0 && <div className="mt-1.5 flex flex-wrap gap-1">{chips(e)}</div>}
                  </div>
                </article>
              ) : (
                <article key={e.filename} className={`sa-frow ${selected ? 'selected' : ''} ${active ? 'sa-focus' : ''}`}>
                  <CheckBox className="sa-show" checked={selected} label={`Select ${e.name}`} onToggle={(ev) => sel.toggle(e.filename, { shift: ev.shiftKey })} />
                  <button type="button" className="sa-lthumb" aria-label={`Details of ${e.name}`} tabIndex={-1} onClick={(ev) => activate(e, ev)}>
                    {e.thumb ? <img src={e.thumb} alt="" /> : <Users size={16} className="text-[var(--fg-faint)]" />}
                  </button>
                  <div className="min-w-0">
                    {renaming === e.filename ? renameForm(e) : <button type="button" className="sa-lname" onClick={(ev) => activate(e, ev)} title={e.name}>{e.name}</button>}
                    {tags.of(e.filename).length > 0 && <div className="mt-0.5 flex flex-wrap gap-1">{chips(e)}</div>}
                  </div>
                  <span className="sa-lcell">{e.faces ?? '?'} face{e.faces === 1 ? '' : 's'}</span>
                  <span className="sa-lcell hidden md:block">{bytes(e.size)}</span>
                  <span className="sa-lcell hidden lg:block">{ago(e.mtime)}</span>
                  <span className="flex shrink-0 items-center gap-1">
                    <button type="button" className="btn btn-sm" onClick={() => lib.loadInto(e)} data-testid="library-load"><Download size={13} /> Load</button>
                    <button type="button" className="btn btn-ghost btn-sm btn-icon" aria-label={`Details of ${e.name}`} aria-pressed={active} title="Details" onClick={() => setFocus(active ? '' : e.filename)}><PanelRight size={13} /></button>
                    <button type="button" className="btn btn-ghost btn-sm btn-icon" aria-label={`Rename ${e.name}`} onClick={() => beginRename(e)}><Pencil size={13} /></button>
                    <button type="button" className="btn btn-ghost btn-sm btn-icon" aria-label={`Delete ${e.name}`} onClick={() => removeMany([e])}><Trash2 size={13} /></button>
                  </span>
                </article>
              );
            })}
          </div>
        </SplitPane>
      )}
    </div>
  );
}
