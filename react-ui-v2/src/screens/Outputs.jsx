import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Download, ExternalLink, FolderOpen, RefreshCw, Trash2 } from 'lucide-react';
import { getJSON } from '@engine/api';
import { outputSource } from '@engine/components/outputUrl';
import { useRun } from '../engine/run';
import { ARMED, SUBMITTING, useTwoStep } from '../engine/twoStep';
import { SplitText } from '../fx/effects';
import { notify } from '../ui/controls';
import { BulkBar, CheckBox, Empty, SearchBox, SizeSlider, ViewToggle } from './a/Controls';
import Lightbox from './a/Lightbox';
import OrphanSegments from './OrphanSegments';
import RecoveryDesk from './RecoveryDesk';
import ReviewDesk from './ReviewDesk.jsx';
import RenderObservatory from './RenderObservatory';
import Segments from './Segments';
import { GridCard, ListRow } from './a/OutputCard';
import VirtualGrid from './a/VirtualGrid';
import { getDuration, probeDurations, useDurations } from './a/durations';
import { isVideoFile } from './a/format';
import { deleteOutputs, listOutputs, listPresets, reveal } from './a/outputActions';
import { numIn, oneOf, usePref } from './a/prefs';
import { useSelection } from './a/selection';

// ── Outputs: the render folder as a media gallery ───────────────────────────
// /api/output lists the folder (the engine caps it at the newest 50). Everything else is client-side:
// search, type filter, five sorts, grid or list, a size slider, multi-select (click, Shift-range,
// Ctrl-toggle, Ctrl+A) with bulk open/download/delete, and a viewer with a resizable details sidebar.
// /api/history says which run made a file; the latest render's source (/api/progress output.source)
// powers the viewer's compare.

const SORTS = [
  ['new', 'Newest first'], ['old', 'Oldest first'], ['name', 'Name A–Z'], ['size', 'Largest first'], ['dur', 'Longest first'],
];
const TYPES = [['all', 'All'], ['video', 'Videos'], ['image', 'Images']];

// The listing's mtime is a floating-point timestamp; the progress version uses stat's nanoseconds.
function matchesOutput(file, output) {
  if (!output?.path || output.absolute_path !== file.absolute_path || output.name !== file.name) return false;
  const fields = /^([0-9a-f]+)-([0-9a-f]+)$/i.exec(output.version);
  return fields != null && parseInt(fields[1], 16) === file.size
    && Math.abs(parseInt(fields[2], 16) / 1e9 - file.mtime) < 1e-6;
}

const kindOf = (f) => (f.kind === 'video' || isVideoFile(f) ? 'video' : f.kind === 'image' || /\.(png|jpe?g|webp|bmp|gif|tiff?)$/i.test(f.name || '') ? 'image' : 'file');

const SORTERS = {
  new: (a, b) => (b.mtime || 0) - (a.mtime || 0),
  old: (a, b) => (a.mtime || 0) - (b.mtime || 0),
  name: (a, b) => a.name.localeCompare(b.name, undefined, { numeric: true, sensitivity: 'base' }),
  size: (a, b) => (b.size || 0) - (a.size || 0),
  dur: (a, b) => (getDuration(b) ?? -1) - (getDuration(a) ?? -1),
};

export default function Outputs() {
  const [data, setData] = useState(null);
  const [runs, setRuns] = useState([]);
  const [presets, setPresets] = useState([]);
  const [query, setQuery] = useState('');
  const [view, setView] = usePref('outputs.view', 'grid', oneOf('grid', 'list'));
  const [size, setSize] = usePref('outputs.size', 240, numIn(140, 420));
  const [sort, setSort] = usePref('outputs.sort', 'new', oneOf(...SORTS.map((s) => s[0])));
  const [type, setType] = usePref('outputs.type', 'all', oneOf(...TYPES.map((t) => t[0])));
  const [open, setOpen] = useState(null);          // { name, only: Set | null }
  const gridApi = useRef(null);
  const latest = useRun((s) => s.progress.output);
  const processing = useRun((s) => s.progress.processing);
  const durations = useDurations();

  const load = useCallback(async () => {
    await Promise.all([
      listOutputs().then(setData).catch((e) => setData((prev) => ({ ...prev, error: e.message }))),
      getJSON('/api/history').then((r) => setRuns(r.entries || [])).catch(() => setRuns([])),
    ]);
  }, []);
  useEffect(() => {
    load();
    listPresets().then(setPresets);
  }, [load]);

  const files = useMemo(() => (data?.files || []).map((f) => ({
    ...f, kind: kindOf(f),
    url: f.url === `/outputs/${f.name}` ? `/outputs/${encodeURIComponent(f.name)}` : f.url,
  })), [data]);
  const counts = useMemo(() => ({ all: files.length, video: files.filter((f) => f.kind === 'video').length, image: files.filter((f) => f.kind === 'image').length }), [files]);
  const runByName = useMemo(() => {
    const m = new Map();
    runs.forEach((r) => (r.outputs || []).forEach((n) => { if (!m.has(n)) m.set(n, r); }));
    return m;
  }, [runs]);

  useEffect(() => { if (sort === 'dur') probeDurations(files); }, [sort, files]);

  const list = useMemo(() => {
    const q = query.trim().toLowerCase();
    return files
      .filter((f) => (type === 'all' || f.kind === type) && (!q || f.name.toLowerCase().includes(q)))
      .sort(SORTERS[sort]);
  }, [files, query, type, sort, durations]);
  const keys = useMemo(() => list.map((f) => f.name), [list]);
  const sel = useSelection(keys);

  const performDelete = useCallback(async (names) => {
    const what = names.length === 1 ? `“${names[0]}”` : `${names.length} files`;
    const failed = await deleteOutputs(names);
    const deleted = names.length - failed.length;
    if (failed.length) notify(`${deleted ? `Deleted ${deleted} of ${names.length}. ` : ''}${failed.slice(0, 2).join('; ')}${failed.length > 2 ? '…' : ''}`, 'error');
    else notify(`Deleted ${what}`);
    await load();
  }, [load]);

  const removeFiles = useCallback(async (names) => {
    if (!names.length) return;
    const what = names.length === 1 ? `“${names[0]}”` : `${names.length} files`;
    if (!window.confirm(`Delete ${what}? This removes ${names.length === 1 ? 'the file' : 'them'} from the output folder on disk.`)) return;
    await performDelete(names);
  }, [performDelete]);

  // Bulk delete is two-step: the first click arms the selection (digest = the sorted names), the second
  // commits it only if the selection is unchanged. The commit runs in an effect once SUBMITTING is reached.
  const bulk = useTwoStep();
  const bulkDigest = () => JSON.stringify([...sel.selected].sort());
  const onBulkDelete = () => {
    if (!sel.count) return;
    if (bulk.state !== ARMED) { bulk.arm(bulkDigest()); return; }
    bulk.confirm(bulkDigest());
  };
  useEffect(() => {
    if (bulk.state !== SUBMITTING) return undefined;
    let live = true;
    performDelete(JSON.parse(bulk.digest)).then(() => { if (live) bulk.ack(); }, (e) => { if (live) bulk.fail(e.message); });
    return () => { live = false; };
  }, [bulk.state, bulk.digest, performDelete]);

  const activate = (f, e) => {
    if (e.shiftKey || e.ctrlKey || e.metaKey || sel.count > 0) { sel.toggle(f.name, { shift: e.shiftKey }); return; }
    setOpen({ name: f.name, only: null });
  };
  const openSelected = () => {
    const only = new Set(sel.selected);
    const first = list.find((f) => only.has(f.name));
    if (first) setOpen({ name: first.name, only });
  };
  const downloadSelected = async () => {
    for (const f of list.filter((x) => sel.has(x.name))) {
      const a = document.createElement('a');
      a.href = f.url; a.download = f.name;
      document.body.appendChild(a); a.click(); a.remove();
      await new Promise((r) => setTimeout(r, 250));
    }
  };

  const onPaneKey = (e) => {
    if (e.defaultPrevented) return;
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'a') { e.preventDefault(); sel.all(); }
    else if (e.key === 'Escape' && sel.count) { e.stopPropagation(); sel.clear(); }
    else if (e.key === 'Delete' && sel.count && !e.repeat) { e.preventDefault(); removeFiles([...sel.selected]); }
  };

  const lightboxItems = useMemo(() => (open?.only ? list.filter((f) => open.only.has(f.name)) : list), [open, list]);
  const sourceOf = useCallback((f) => {
    const source = !processing && matchesOutput(f, latest) ? outputSource(latest) : null;
    return source ? { ...source, fps: latest.source.fps } : null;
  }, [latest, processing]);
  const runOf = useCallback((f) => runByName.get(f.name) || null, [runByName]);
  const closeViewer = useCallback(() => setOpen(null), []);
  const openName = useCallback((name) => setOpen((o) => (o ? { ...o, name } : o)), []);
  useEffect(() => { if (open && gridApi.current) gridApi.current.scrollToIndex(Math.max(0, list.findIndex((f) => f.name === open.name))); }, [open, list]);

  const cardFor = (f) => {
    const common = { f, selected: sel.has(f.name), duration: getDuration(f), run: runByName.get(f.name), onActivate: activate, onDelete: removeFiles, onToggle: (file, e) => sel.toggle(file.name, { shift: e.shiftKey }) };
    return view === 'grid' ? <GridCard {...common} anySelected={sel.count > 0} /> : <ListRow {...common} />;
  };

  return (
    <div className="mx-auto max-w-[1700px] space-y-3" data-testid="outputs">
      <RenderObservatory />
      <RecoveryDesk />
      <ReviewDesk />
      <div className="flex flex-wrap items-end gap-3">
        <div className="min-w-0">
          <h1 className="text-2xl font-semibold tracking-tight"><SplitText text="Outputs" className="gradient-text" /></h1>
          <p className="text-[13px] text-[var(--fg-dim)]" aria-live="polite">
            {files.length} file{files.length === 1 ? '' : 's'}{data?.output_path ? <> in <span className="selectable font-mono">{data.output_path}</span></> : ''}.
            {list.length !== files.length ? ` ${list.length} shown.` : ''} Hover a video to play it; click to open the viewer.
          </p>
        </div>
        <div className="ml-auto flex items-center gap-2">
          {data?.output_path && <button type="button" className="btn" onClick={() => reveal(data.output_path)}><FolderOpen size={14} /> Open folder</button>}
          <button type="button" className="btn" onClick={load} data-testid="outputs-refresh"><RefreshCw size={14} /> Refresh</button>
        </div>
      </div>

      <Segments running={processing} />
      <OrphanSegments />

      {data !== null && files.length > 0 && (
        <div className="sa-toolbar" role="toolbar" aria-label="Gallery controls">
          <CheckBox checked={sel.allSelected} mixed={sel.count > 0 && !sel.allSelected} label="Select all shown" onToggle={() => (sel.allSelected ? sel.clear() : sel.all())} className="sa-show" testid="outputs-select-all" />
          <SearchBox value={query} onChange={setQuery} label="Search outputs" placeholder="Search outputs" className="w-52" />
          <div className="flex gap-1" role="group" aria-label="File type">
            {TYPES.map(([v, l]) => (
              <button key={v} type="button" className={`chip !h-8 ${type === v ? 'on' : ''}`} aria-pressed={type === v} onClick={() => setType(v)} data-testid={`outputs-type-${v}`}>{l} <b>{counts[v]}</b></button>
            ))}
          </div>
          <label className="flex items-center gap-1.5 text-[12px] text-[var(--fg-faint)]">
            <span>Sort</span>
            <select className="select !h-8 !py-0 text-[12px]" style={{ width: 'auto' }} value={sort} aria-label="Sort outputs" onChange={(e) => setSort(e.target.value)} data-testid="outputs-sort">
              {SORTS.map(([v, l]) => <option key={v} value={v}>{l}</option>)}
            </select>
          </label>
          <div className="ml-auto flex items-center gap-3">
            {view === 'grid' && <SizeSlider value={size} onChange={setSize} min={140} max={420} step={10} label="Thumbnail size" />}
            <ViewToggle value={view} onChange={setView} />
          </div>
        </div>
      )}

      {data?.error && files.length > 0 && <p className="text-[13px] text-[var(--warn)]" role="alert">Could not refresh outputs: {data.error}</p>}

      <BulkBar count={sel.count} onClear={sel.clear}>
        <button type="button" className="btn btn-sm" onClick={openSelected}><ExternalLink size={13} /> Open</button>
        <button type="button" className="btn btn-sm" onClick={downloadSelected}><Download size={13} /> Download</button>
        <button type="button" className="btn btn-danger btn-sm" onClick={onBulkDelete} onKeyDown={(e) => { if (e.key === 'Escape') { e.stopPropagation(); bulk.cancel(); } }} onBlur={bulk.cancel} disabled={bulk.state === SUBMITTING} aria-live="polite" data-testid="outputs-bulk-delete"><Trash2 size={13} /> {bulk.state === ARMED ? `Confirm delete ${sel.count}` : 'Delete'}</button>
      </BulkBar>

      {data === null ? (
        <div className="grid grid-cols-2 gap-3 md:grid-cols-3 xl:grid-cols-4">{Array.from({ length: 8 }, (_, i) => <div key={i} className="tile aspect-video animate-pulse" />)}</div>
      ) : files.length === 0 ? (
        <Empty icon={FolderOpen} title={data.error ? 'Could not load outputs' : 'No outputs yet'} testid="outputs-empty">{data.error || 'Finished renders land here. Start one in the Studio.'}</Empty>
      ) : list.length === 0 ? (
        <Empty icon={FolderOpen} title="Nothing matches">No file matches “{query}”{type !== 'all' ? ` among ${type}s` : ''}. <button type="button" className="underline" onClick={() => { setQuery(''); setType('all'); }}>Clear the filters</button></Empty>
      ) : (
        <>
          {view === 'list' && (
            <div className="sa-lhead" aria-hidden="true">
              <span /><span /><span>Name</span><span className="hidden md:block">Type</span><span>Size</span><span className="hidden md:block">Length</span><span className="hidden lg:block">Modified</span><span className="hidden xl:block">Render fps</span><span className="w-[60px]" />
            </div>
          )}
          <VirtualGrid items={list} getKey={(f) => f.name} mode={view} cell={size} gap={12} ratio={16 / 9} caption={130} listRow={56}
            apiRef={gridApi} testid="outputs-grid" label="Output files" onKeyDown={onPaneKey} renderItem={cardFor} />
        </>
      )}

      {open && (
        <Lightbox items={lightboxItems} name={open.name} onName={openName} onClose={closeViewer} onDelete={(f) => removeFiles([f.name])}
          sourceOf={sourceOf} runOf={runOf} presets={presets} onChanged={load} />
      )}
    </div>
  );
}
