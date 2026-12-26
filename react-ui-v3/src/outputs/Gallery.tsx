// The output folder as a contact sheet or a list, with the details of the open file beside it.
import { useEffect, useState } from 'react';
import { Copy, Download, EllipsisVertical, ExternalLink, Film, FolderOpen, Info, LayoutGrid, List, Maximize2, RefreshCw, SlidersHorizontal, Trash2 } from 'lucide-react';
import { useQueryClient } from '@tanstack/react-query';
import { keys, useHistory, useOutputs, useReviews } from '@state/queries';
import type { OutputFile, OutputList } from '../engine';
import { getDuration, probeDurations, useDurations } from '../engine/models/durations';
import { ago, bytes, clock } from '../engine/models/format';
import { copyText } from '../engine/models/outputActions';
import { numIn, oneOf, usePref } from '../engine/models/prefs';
import { useSelection } from '../engine/models/selection';
import { Bench, useListKeys } from '../screens/desk';
import { useCommands, useShortcuts, type ShortcutGroup } from '../shell/commands';
import { go, hrefOf, useRoute } from '../shell/router';
import { Button, CheckBox, Empty, ErrorState, IconButton, MediaCard, Menu, SearchBox, Segmented, Select, Skeleton, Slider, Tally, VirtualGrid, VirtualList, type MenuItem } from '../ui';
import { ORDERS, kindOf, receiptOf, type Order } from './facts';
import { FileDetails, useGrade } from './FileDetails';
import { askDelete, openFolderOf, srcOf } from './files';
import { Thumb } from './Thumb';
import { Viewer } from './Viewer';

type Kind = 'all' | 'video' | 'image';
const SHORTCUTS: ShortcutGroup[] = [{ title: 'Outputs', items: [
  { keys: ['Ctrl', 'A'], label: 'Select every file shown' }, { keys: ['Del'], label: 'Delete the selected files' }, { keys: ['Esc'], label: 'Clear the selection' },
  { keys: ['←', '→'], label: 'Previous and next file, in the viewer' }, { keys: ['C'], label: 'Compare, in the viewer' },
] }];
const lengthOf = (f: OutputFile) => { const s = getDuration(f); return s ? clock(s) : ''; };
const save = (f: OutputFile) => { const a = document.createElement('a'); a.href = srcOf(f); a.download = f.name; document.body.append(a); a.click(); a.remove(); };
const Grade = ({ file }: { file: OutputFile }) => { const grade = useGrade(file); return grade ? <span className="figures">grade {grade}</span> : null; };

export function Gallery() {
  const client = useQueryClient();
  const { query } = useRoute();
  const { data, error, refetch, isFetching } = useOutputs();
  const { data: runs } = useHistory();
  const { data: reviews } = useReviews();
  const durations = useDurations();
  const [search, setSearch] = useState('');
  const [kind, setKind] = usePref<Kind>('outputs.type', 'all', oneOf('all', 'video', 'image'));
  const [order, setOrder] = usePref<Order>('outputs.sort', 'new', oneOf(...ORDERS.map((o) => o.value)));
  const [view, setView] = usePref<'grid' | 'list'>('outputs.view', 'grid', oneOf('grid', 'list'));
  const [size, setSize] = usePref('outputs.size', 240, numIn(160, 420));
  const [open, setOpen] = useState(query.file ?? '');
  const [viewing, setViewing] = useState({ name: '', against: '' });
  const files = data?.files ?? [];
  const needle = search.trim().toLowerCase();
  // Reading `durations` here re-sorts the list as lengths are learned.
  const shown = files.filter((f) => (kind === 'all' || kindOf(f) === kind) && (!needle || f.name.toLowerCase().includes(needle))).sort((order === 'length' && durations ? ORDERS[4] : ORDERS.find((o) => o.value === order) ?? ORDERS[0]).by);
  const sel = useSelection(shown.map((f) => f.name));
  const picked = shown.filter((f) => sel.has(f.name));
  const file = files.find((f) => f.name === open);
  useEffect(() => { if (order === 'length') probeDurations((data?.files ?? []).map((f) => ({ ...f, url: srcOf(f), kind: kindOf(f) }))); }, [order, data]);
  const read = () => client.getQueryData<OutputList>(keys.outputs)?.files ?? [];
  const remove = (list: readonly OutputFile[]) => askDelete(list, read, refetch, () => {
    // The viewer goes on to the next file, or closes with the last one.
    const gone = new Set(list.map((f) => f.name));
    setOpen((was) => (gone.has(was) ? '' : was));
    setViewing((was) => { if (!gone.has(was.name)) return was; const at = shown.findIndex((f) => f.name === was.name); return { name: [...shown.slice(at + 1), ...shown.slice(0, at).reverse()].find((f) => !gone.has(f.name))?.name ?? '', against: '' }; });
  });
  const look = (f: OutputFile, against = '') => setViewing({ name: f.name, against });
  const download = async () => { for (const f of picked) { save(f); await new Promise((r) => setTimeout(r, 250)); } };
  const reviewOf = (f: OutputFile) => reviews?.find((r) => r.output.name === f.name)?.id ?? null;
  useListKeys({ count: sel.count, all: sel.all, clear: sel.clear, remove: () => remove(picked) });
  useCommands([
    { id: 'outputs.folder', label: 'Open the output folder', group: 'Outputs', run: () => { void openFolderOf(data?.output_path ?? undefined); } },
    { id: 'outputs.latest', label: 'View the newest output', group: 'Outputs', run: () => { const f = [...files].sort(ORDERS[0].by)[0]; if (f) look(f); }, disabled: files.length ? undefined : 'There are no files yet' },
    { id: 'outputs.review', label: 'Go through the last renders', group: 'Outputs', run: () => go('outputs', { tab: 'review' }) },
  ]);
  useShortcuts(SHORTCUTS);
  const actionsOf = (f: OutputFile): (MenuItem | '-')[] => [
    { label: 'Details', icon: Info, onSelect: () => setOpen(f.name) },
    ...(kindOf(f) === 'video' ? [{ label: 'Open in Editor', icon: SlidersHorizontal, onSelect: () => go('editor', { output: f.name }) }] : []),
    { label: 'Open in a new tab', icon: ExternalLink, onSelect: () => { window.open(srcOf(f), '_blank', 'noopener'); } },
    { label: 'Download', icon: Download, onSelect: () => save(f) },
    { label: 'Show in its folder', icon: FolderOpen, onSelect: () => { void openFolderOf(f.absolute_path); } },
    { label: 'Copy the path', icon: Copy, onSelect: () => { void copyText(f.absolute_path, 'Path copied'); } },
    '-',
    { label: 'Delete', icon: Trash2, danger: true, onSelect: () => remove([f]) },
  ];
  const tick = (f: OutputFile) => <CheckBox label={<span className="sr-only">Select {f.name}</span>} checked={sel.has(f.name)} onChange={() => sel.toggle(f.name)} />;
  const buttons = (f: OutputFile) => (
    <>
      <IconButton icon={Maximize2} size="sm" label={`View ${f.name}`} disabled={kindOf(f) === 'file'} onClick={() => look(f)} />
      <Menu label={`Actions for ${f.name}`} trigger={(t) => <IconButton {...t} icon={EllipsisVertical} size="sm" label={`Actions for ${f.name}`} />} items={actionsOf(f)} />
    </>
  );
  const show = (f: OutputFile) => setOpen(open === f.name ? '' : f.name);
  const run = file && runs?.find((r) => r.outputs?.includes(file.name));
  return (
    <>
      <Bench id="outputs" width={400} onClose={() => setOpen('')} side={file ? { title: file.name, padded: false, body: <FileDetails key={srcOf(file)} file={file} run={run ?? null} onView={() => look(file)} onDelete={() => remove([file])} reload={() => { void refetch(); }} /> } : null}>
        <div className="toolbar">
          <CheckBox label={<span className="sr-only">Select every file shown</span>} checked={sel.allSelected} indeterminate={sel.count > 0 && !sel.allSelected} disabled={!shown.length} onChange={(on) => (on ? sel.all() : sel.clear())} />
          <SearchBox label="Search the outputs" className="w-56 max-w-full" value={search} onChange={setSearch} />
          <Segmented label="Kind" hideLabel value={kind} onChange={setKind} options={[{ value: 'all', label: 'All' }, { value: 'video', label: 'Videos' }, { value: 'image', label: 'Pictures' }]} />
          <Select label="Order" hideLabel className="w-28" value={order} options={ORDERS} onChange={setOrder} />
          <span className="count">{data && (shown.length === files.length ? `${files.length} files, ${bytes(files.reduce((n, f) => n + f.size, 0))}` : `${shown.length} of ${files.length}`)}</span>
          <span className="ml-auto flex items-center gap-1">
            {view === 'grid' && <Slider label="Picture size" hideLabel className="w-28 @max-4xl:hidden" min={160} max={420} step={20} value={size} onCommit={setSize} />}
            <IconButton icon={LayoutGrid} label="Show as pictures" pressed={view === 'grid'} onClick={() => setView('grid')} />
            <IconButton icon={List} label="Show as a list" pressed={view === 'list'} onClick={() => setView('list')} />
            <IconButton icon={RefreshCw} label="Read the folder again" busy={isFetching} onClick={() => { void refetch(); }} />
            <Button icon={FolderOpen} onClick={() => { void openFolderOf(data?.output_path ?? undefined); }}>Open folder</Button>
          </span>
        </div>
        {sel.count > 0 && (
          <div className="toolbar" role="group" aria-label="Selected files">
            <span className="count">{sel.count} selected, {bytes(picked.reduce((n, f) => n + f.size, 0))}</span>
            {picked.length === 2 && kindOf(picked[0]) === kindOf(picked[1]) && kindOf(picked[0]) !== 'file' && <Button icon={Maximize2} onClick={() => look(picked[0], picked[1].name)}>Compare the two</Button>}
            <Button icon={Download} onClick={() => { void download(); }}>Download</Button>
            <Button variant="danger" icon={Trash2} onClick={() => remove(picked)}>Delete {sel.count}</Button>
            <Button variant="quiet" onClick={sel.clear}>Clear the selection</Button>
          </div>
        )}
        {error && files.length > 0 && <p className="warned px-3 py-2" role="status">The folder could not be read again: this list may be out of date.</p>}
        {files.length >= 50 && <p className="note border-b border-line px-3 py-2">The engine lists the newest 50 files. Older ones are in the folder.</p>}
        <div className="min-h-0 flex-1">
          {!data && error ? <ErrorState title="The output folder could not be read" error={error} retrying={isFetching} onRetry={() => { void refetch(); }} />
            : !data ? <div className="p-3"><Skeleton lines={6} height={28} label="Reading the output folder" /></div>
              : !files.length ? <Empty title="No finished files yet" icon={Film} action={<a className="push" data-variant="plain" href={hrefOf('studio')}>Open the Studio</a>}>Renders are saved here when they are done.</Empty>
                : !shown.length ? <Empty title="Nothing matches" action={<Button onClick={() => { setSearch(''); setKind('all'); }}>Show all {files.length}</Button>} />
                  : view === 'grid'
                    ? <VirtualGrid label="Finished files" items={shown} getKey={(f) => f.name} minWidth={size} cellHeight={(w) => (w * 9) / 16 + 46} activeIndex={shown.findIndex((f) => f.name === open)} render={(f) => (
                      <MediaCard title={f.name} meta={<span className="flex gap-2"><span>{[lengthOf(f), bytes(f.size), ago(f.mtime)].filter(Boolean).join(', ')}</span><Grade file={f} /></span>} media={<Thumb file={f} />} selected={open === f.name} mark={tick(f)} actions={buttons(f)} onOpen={() => show(f)} />
                    )} />
                    : <>
                      <div className="output-list roll-head" aria-hidden="true"><span /><span /><span>File</span><span className="wide">Receipt</span><span className="num wide">Length</span><span className="num wide">Size</span><span className="num wide">Finished</span><span /></div>
                      <div className="h-[calc(100%-28px)]">
                        <VirtualList label="Finished files" className="output-list" items={shown} getKey={(f) => f.name} rowHeight={48} activeIndex={shown.findIndex((f) => f.name === open)} render={(f) => {
                          const receipt = receiptOf(f.provenance_status);
                          return (
                            <div className="roll-row" data-open={open === f.name || undefined} data-picked={sel.has(f.name) || undefined}>
                              {tick(f)}
                              <span className="output-thumb"><Thumb file={f} /></span>
                              <button type="button" className="roll-open" aria-pressed={open === f.name} onClick={() => show(f)}><span>{f.name}</span></button>
                              <span className="wide min-w-0 truncate">{receipt && <Tally state={receipt[0]}>{receipt[1]}</Tally>}</span>
                              <span className="figures num wide">{lengthOf(f)}</span><span className="figures num wide">{bytes(f.size)}</span><span className="count num wide">{ago(f.mtime)}</span>
                              <span className="flex justify-end">{buttons(f)}</span>
                            </div>
                          );
                        }} />
                      </div>
                    </>}
        </div>
      </Bench>
      <Viewer files={shown.some((f) => f.name === viewing.name) ? shown : files} name={viewing.name} against={viewing.against} onName={(name) => setViewing((was) => ({ name, against: was.against === ':source' ? '' : was.against }))} onAgainst={(against) => setViewing((was) => ({ ...was, against }))} onClose={() => setViewing({ name: '', against: '' })} reviewOf={reviewOf} />
    </>
  );
}
