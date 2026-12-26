// Saved faces. Find one, see which angles it covers, load it into the Studio.
import { useRef, useState } from 'react';
import { Copy, Download, EllipsisVertical, FolderOpen, Info, LayoutGrid, LibraryBig, List, RefreshCw, Trash2, Upload, UserPlus } from 'lucide-react';
import { useQueryClient } from '@tanstack/react-query';
import { notify } from '@state/notices';
import { keys } from '@state/queries';
import { messageOf, type FacesetEntry, type FacesetLibrary } from '../engine';
import { ago, bytes } from '../engine/models/format';
import { copyText } from '../engine/models/outputActions';
import { numIn, oneOf, usePref } from '../engine/models/prefs';
import { useSelection } from '../engine/models/selection';
import { useFacesetTags, useLibrary } from '../engine/useLibrary';
import { FacesetDetails, TagForm } from '../library/FacesetDetails';
import { askRemove, exportHref } from '../library/files';
import { SourceGallery } from '../library/SourceGallery';
import { openFolderOf } from '../outputs/files';
import { useCommands, useShortcuts, type Command, type ShortcutGroup } from '../shell/commands';
import { Button, CheckBox, Empty, ErrorState, FrameImg, IconButton, MediaCard, Menu, SearchBox, Select, Skeleton, Slider, VirtualGrid, VirtualList, type MenuItem } from '../ui';
import { Bench, useListKeys } from './desk';
import '../library/library.css';

type Order = 'name' | 'new' | 'size' | 'faces';
const ORDERS: { value: Order; label: string; by: (a: FacesetEntry, b: FacesetEntry) => number }[] = [
  { value: 'name', label: 'Name', by: (a, b) => a.name.localeCompare(b.name, undefined, { sensitivity: 'base', numeric: true }) },
  { value: 'new', label: 'Newest', by: (a, b) => b.mtime - a.mtime },
  { value: 'size', label: 'Largest', by: (a, b) => b.size - a.size },
  { value: 'faces', label: 'Most faces', by: (a, b) => (b.faces ?? 0) - (a.faces ?? 0) },
];
const SHORTCUTS: ShortcutGroup[] = [{ title: 'Library', items: [{ keys: ['Ctrl', 'A'], label: 'Select every faceset shown' }, { keys: ['Del'], label: 'Delete the selected facesets' }, { keys: ['Esc'], label: 'Clear the selection' }] }];
const facesOf = (e: FacesetEntry) => (e.faces == null ? 'faces not counted' : `${e.faces} face${e.faces === 1 ? '' : 's'}`);

export default function Library() {
  const client = useQueryClient();
  const lib = useLibrary();
  const tags = useFacesetTags(lib.entries, !lib.error);
  const [query, setQuery] = useState('');
  const [tag, setTag] = useState('');
  const [view, setView] = usePref<'grid' | 'list'>('library.view', 'grid', oneOf('grid', 'list'));
  const [size, setSize] = usePref('library.size', 160, numIn(120, 280));
  const [order, setOrder] = usePref<Order>('library.sort', 'name', oneOf(...ORDERS.map((o) => o.value)));
  const [open, setOpen] = useState('');
  const [loading, setLoading] = useState('');
  const picker = useRef<HTMLInputElement>(null);
  const read = () => client.getQueryData<FacesetLibrary>(keys.facesets)?.entries ?? [];
  const needle = query.trim().toLowerCase();
  const shown = (lib.entries ?? [])
    .filter((e) => (!tag || tags.of(e.filename).includes(tag)) && (!needle || e.name.toLowerCase().includes(needle) || tags.of(e.filename).some((t) => t.includes(needle))))
    .sort((ORDERS.find((o) => o.value === order) ?? ORDERS[0]).by);
  const sel = useSelection(shown.map((e) => e.filename));
  const picked = shown.filter((e) => sel.has(e.filename));
  const entry = lib.entries?.find((e) => e.filename === open);
  const remove = (list: readonly FacesetEntry[]) => askRemove(list, lib, read, (gone) => setOpen((was) => (was === gone ? '' : was)));
  const load = (e: FacesetEntry) => {
    setLoading(e.filename);
    void lib.loadInto(e).catch((error: unknown) => { notify(messageOf(error), 'error'); }).finally(() => setLoading(''));
  };
  // The engine answers with the new list; the renamed file is the one that was not there before. Its tags go with it.
  const rename = async (e: FacesetEntry, name: string) => {
    const before = new Set(read().map((x) => x.filename));
    const added = ((await lib.rename(e, name))?.entries ?? []).filter((x) => !before.has(x.filename));
    if (added.length === 1) { tags.move(e.filename, added[0].filename); setOpen((was) => (was === e.filename ? added[0].filename : was)); }
  };
  useListKeys({ count: sel.count, all: sel.all, clear: sel.clear, remove: () => remove(picked) });
  const commands: Command[] = [
    { id: 'library.import', label: 'Import a faceset', group: 'Library', run: () => picker.current?.click() },
    { id: 'library.folder', label: 'Open the faceset folder', group: 'Library', run: () => { void lib.openFolder(); } },
    { id: 'library.load', label: entry ? `Load “${entry.name}” into the Studio` : 'Load the open faceset into the Studio', group: 'Library', run: () => { if (entry) void load(entry); }, disabled: entry ? undefined : 'Open one first' },
  ];
  useCommands(commands);
  useShortcuts(SHORTCUTS);
  const actionsOf = (e: FacesetEntry): (MenuItem | '-')[] => [
    { label: 'Angles, name and tags', icon: Info, onSelect: () => setOpen(e.filename) },
    { label: 'Export', icon: Download, onSelect: () => { const a = document.createElement('a'); a.href = exportHref(e); a.download = e.filename; a.click(); } },
    { label: 'Show in its folder', icon: FolderOpen, onSelect: () => { void openFolderOf(e.path); } },
    { label: 'Copy the path', icon: Copy, onSelect: () => { void copyText(e.path, 'Path copied'); } },
    { label: 'Pick the thumbnail again', icon: RefreshCw, onSelect: () => { void lib.rebuildThumb(e); } },
    '-',
    { label: 'Delete', icon: Trash2, danger: true, onSelect: () => remove([e]) },
  ];
  const tick = (e: FacesetEntry) => <CheckBox label={<span className="sr-only">Select {e.name}</span>} checked={sel.has(e.filename)} onChange={() => sel.toggle(e.filename)} />;
  const buttons = (e: FacesetEntry) => (
    <>
      <IconButton icon={UserPlus} size="sm" label={`Load ${e.name} into the Studio`} busy={loading === e.filename} onClick={() => { void load(e); }} />
      <Menu label={`Actions for ${e.name}`} trigger={(t) => <IconButton {...t} icon={EllipsisVertical} size="sm" label={`Actions for ${e.name}`} />} items={actionsOf(e)} />
    </>
  );
  const show = (e: FacesetEntry) => setOpen(open === e.filename ? '' : e.filename);
  return (
    <div className="flex h-full min-h-0 bg-panel max-[1101px]:flex-col">
      <h1 className="sr-only">Library</h1>
      <SourceGallery lib={lib} />
      <Bench id="library" width={420} onClose={() => setOpen('')} side={entry ? { title: entry.name, padded: false, body: <FacesetDetails key={entry.filename} entry={entry} lib={lib} tags={tags} onRename={(name) => { void rename(entry, name); }} onDelete={() => remove([entry])} /> } : null}>
        <div className="toolbar">
          <CheckBox label={<span className="sr-only">Select every faceset shown</span>} checked={sel.allSelected} indeterminate={sel.count > 0 && !sel.allSelected} disabled={!shown.length} onChange={(on) => (on ? sel.all() : sel.clear())} />
          <SearchBox label="Search names and tags" className="w-56 max-w-full" value={query} onChange={setQuery} />
          <Select label="Order" hideLabel className="w-32" value={order} options={ORDERS} onChange={setOrder} />
          {tags.all.length > 0 && <Select label="Tag" hideLabel className="w-32" value={tag} options={[{ value: '', label: 'Any tag' }, ...tags.all.map((t) => ({ value: t, label: t }))]} onChange={setTag} />}
          <span className="count">{lib.entries && (shown.length === lib.entries.length ? `${shown.length} saved` : `${shown.length} of ${lib.entries.length}`)}</span>
          <span className="ml-auto flex items-center gap-1">
            {view === 'grid' && <Slider label="Picture size" hideLabel className="w-28 @max-4xl:hidden" min={120} max={280} step={20} value={size} onCommit={setSize} />}
            <IconButton icon={LayoutGrid} label="Show as pictures" pressed={view === 'grid'} onClick={() => setView('grid')} />
            <IconButton icon={List} label="Show as a list" pressed={view === 'list'} onClick={() => setView('list')} />
            <Button icon={Upload} onClick={() => picker.current?.click()}>Import</Button>
            <input ref={picker} type="file" accept=".fsz,.fsz3d" hidden aria-label="Faceset file" onChange={(e) => { const file = e.target.files?.[0]; e.target.value = ''; if (file) void lib.importFile(file); }} />
          </span>
        </div>
        {sel.count > 0 && (
          <div className="toolbar" role="group" aria-label="Selected facesets">
            <span className="count">{sel.count} selected</span>
            <TagForm label="Tag them" all={tags.all} onAdd={(t) => tags.add([...sel.selected], t)} />
            <Button variant="danger" icon={Trash2} onClick={() => remove(picked)}>Delete {sel.count}</Button>
            <Button variant="quiet" onClick={sel.clear}>Clear the selection</Button>
          </div>
        )}
        <div className="@container min-h-0 flex-1">
          {lib.entries === null ? <div className="p-3"><Skeleton lines={6} height={28} label="Reading the library" /></div>
            : lib.error ? <ErrorState title="The library could not be read" error={lib.error} onRetry={() => { void lib.reload(); }} />
              : !shown.length ? (lib.entries.length
                ? <Empty title="Nothing matches" action={<Button onClick={() => { setQuery(''); setTag(''); }}>Show all {lib.entries.length}</Button>} />
                : <Empty title="No saved faces yet" icon={LibraryBig} action={<Button onClick={() => picker.current?.click()}>Import a faceset</Button>}>Save a face that is loaded in the Studio, or import a .fsz3d file.</Empty>)
                : view === 'grid'
                  ? <VirtualGrid label="Facesets" items={shown} getKey={(e) => e.filename} minWidth={size} cellHeight={(w) => w + 46} render={(e) => <MediaCard title={e.name} meta={facesOf(e)} src={e.thumb || null} aspect="1" selected={open === e.filename} mark={tick(e)} actions={buttons(e)} onOpen={() => show(e)} />} />
                  : <VirtualList label="Facesets" className="facesets" items={shown} getKey={(e) => e.filename} rowHeight={48} render={(e) => (
                    <div className="roll-row" data-open={open === e.filename || undefined} data-picked={sel.has(e.filename) || undefined}>
                      {tick(e)}
                      <FrameImg src={e.thumb || null} alt="" className="size-9 rounded-control" />
                      <button type="button" className="roll-open" aria-pressed={open === e.filename} onClick={() => show(e)}><span>{e.name}</span>{tags.of(e.filename).length > 0 && <span>{tags.of(e.filename).join(', ')}</span>}</button>
                      <span className="figures num wide">{e.faces ?? ''}</span><span className="figures num wide">{bytes(e.size)}</span><span className="count num wide">{ago(e.mtime)}</span>
                      <span className="flex justify-end">{buttons(e)}</span>
                    </div>
                  )} />}
        </div>
      </Bench>
    </div>
  );
}
