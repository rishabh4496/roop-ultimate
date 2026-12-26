// Completed runs, what changed between them, and the stage measurements each one recorded.
import { useEffect, useEffectEvent, useState } from 'react';
import { useMutation } from '@tanstack/react-query';
import { FileJson, FileSpreadsheet, FolderOpen, GitCompare, History as HistoryIcon, Pin, RotateCcw, Trash2, X } from 'lucide-react';
import { notify } from '@state/notices';
import { useExportPresets, useHistory, useOutputs, writes } from '@state/queries';
import { askFirst } from '@state/ask';
import type { ExportPreset, HistoryEntry, OutputFile, StageReport } from '../engine';
import { messageOf } from '../engine/api';
import { diffSettings, facesPerSec, facesSwapped, filterRuns, hydrateRun, runName, runSettings, runStatus, show, sortRuns, timeOf, toCsv } from '../engine/models/historyModel';
import { downloadText } from '../engine/models/format';
import { reveal } from '../engine/models/outputActions';
import { usePref } from '../engine/models/prefs';
import { queueRun, applyRun } from '../history/reuse';
import { useCommands, useShortcuts, type Command, type ShortcutGroup } from '../shell/commands';
import { go, useRoute } from '../shell/router';
import { useStudio } from '../engine/studio';
import { Button, CheckBox, Empty, ErrorState, LineChart, SearchBox, Select, Skeleton, Slider, Tally, VirtualList } from '../ui';
import { Bench, Facts, type Side } from './desk';
import './history.css';

type SortKey = 'time' | 'frames' | 'fps' | 'duration' | 'faces' | 'model';
const SORTS = [
  { value: 'time:desc', label: 'Newest first' }, { value: 'time:asc', label: 'Oldest first' },
  { value: 'fps:desc', label: 'Fastest' }, { value: 'fps:asc', label: 'Slowest' },
  { value: 'duration:desc', label: 'Longest render' }, { value: 'duration:asc', label: 'Shortest render' },
  { value: 'frames:desc', label: 'Most frames' }, { value: 'faces:desc', label: 'Most faces/s' }, { value: 'model:asc', label: 'Model A–Z' },
];
const SHORTCUTS: ShortcutGroup[] = [{ title: 'History', items: [
  { keys: ['Enter'], label: 'Open the focused run' }, { keys: ['R'], label: 'Queue a re-render of the open run' },
] }];
const number = (n: number | null | undefined, digits = 1) => (typeof n === 'number' && Number.isFinite(n) ? n.toLocaleString(undefined, { maximumFractionDigits: digits }) : '—');
const duration = (n: number | null | undefined) => (typeof n === 'number' && Number.isFinite(n) ? `${Math.floor(n / 60)}:${String(Math.floor(n % 60)).padStart(2, '0')}` : '—');
const stageName = (name: string) => name.replace(/^STAGE_\d+_/, '').replaceAll('_', ' ');
const stageRows = (run: HistoryEntry) => Object.entries(run.report?.stages ?? {}).flatMap(([name, stage]) => {
  const report = stage as StageReport | undefined;
  return report ? [{ name: stageName(name), report, seconds: typeof report.wall_s === 'number' && Number.isFinite(report.wall_s) ? report.wall_s : null }] : [];
});
const fileName = (path: string) => path.split(/[\\/]/).at(-1) || path;

function RunDetails({ run, pair, current, files, presets, onExport }: { run: HistoryEntry; pair: HistoryEntry[]; current: Record<string, unknown>; files: OutputFile[]; presets: ExportPreset[]; onExport: (name: string, preset: string) => void }) {
  const [at, setAt] = useState(0);
  const [preset, setPreset] = useState('');
  const presetKey = presets.some((p) => p.key === preset) ? preset : presets[0]?.key ?? '';
  const stages = stageRows(run);
  const focus = stages[Math.min(at, Math.max(0, stages.length - 1))];
  const a = pair[0];
  const b = pair[1];
  const before = a ? runSettings(a.settings) : runSettings(run.settings);
  const after = b ? runSettings(b.settings) : current;
  const changed = diffSettings(before, after);
  const outputs = (run.outputs ?? []).map((name) => ({ name, file: files.find((f) => f.name === fileName(name) || f.path === name || f.absolute_path === name) }));
  return (
    <div className="run-detail">
      <Facts rows={[
        ['Finished', timeOf(run) ? new Date(timeOf(run) * 1000).toLocaleString() : 'Time not recorded'],
        ['Frames', number(run.frames, 0)], ['Average FPS', number(run.fps, 2)], ['Render time', duration(run.duration_s)],
        ['Faces swapped', number(facesSwapped(run), 0)], ['Faces/s', number(facesPerSec(run), 2)],
      ]} />
      <section className="run-detail-section" aria-labelledby="run-reuse-title">
        <h3 id="run-reuse-title">Reuse this run</h3>
        <div className="flex flex-wrap gap-2"><Button icon={RotateCcw} onClick={() => { void applyRun(run); }}>Apply settings to Studio</Button><Button onClick={() => { void queueRun(run); }}>Queue re-render</Button></div>
      </section>
      <section className="run-detail-section" aria-labelledby="run-diff-title">
        <h3 id="run-diff-title">{b ? 'Settings between selected runs' : 'Settings against Studio'}</h3>
        {!changed.length ? <p className="text-text-3">No recorded settings differ.</p> : <div className="run-diff" role="table" aria-label="Settings differences">
          <div role="row" className="run-diff-head"><span role="columnheader">Setting</span><span role="columnheader">{b ? runName(a!) : 'Run'}</span><span role="columnheader">{b ? runName(b) : 'Studio'}</span></div>
          {changed.map((key) => <div role="row" key={key}><span role="cell">{key.replaceAll('_', ' ')}</span><span role="cell">{show(before[key])}</span><span role="cell">{show(after[key])}</span></div>)}
        </div>}
      </section>
      <section className="run-detail-section" aria-labelledby="run-replay-title">
        <h3 id="run-replay-title">Telemetry replay · recorded stages</h3>
        {stages.length ? <>
          <LineChart label="Recorded stage wall time in seconds" series={[{ name: 'Stage wall time', values: stages.map((s) => s.seconds) }]} xLabel={(i) => stages[i]?.name ?? 'Stage'} format={(v) => `${number(v, 2)} s`} height={132} />
          <Slider label="Replay stage" min={0} max={stages.length - 1} step={1} value={Math.min(at, stages.length - 1)} onCommit={setAt} />
          {focus && <Facts rows={[
            ['Stage', focus.name], ['State', focus.report.state ?? (focus.report.ok == null ? 'Not recorded' : focus.report.ok ? 'Passed' : 'Failed')],
            ['Wall time', focus.seconds === null ? null : `${number(focus.seconds, 2)} s`], ['Frames', number(focus.report.frames, 0)],
            ['Processing FPS', number(typeof focus.report.processing_fps === 'number' ? focus.report.processing_fps : typeof focus.report.fps === 'number' ? focus.report.fps : null, 2)],
          ]} />}
        </> : <p className="text-text-3">This run has no stage telemetry summary. Finished runs do not retain frame-by-frame telemetry.</p>}
      </section>
      <section className="run-detail-section" aria-labelledby="run-provenance-title">
        <h3 id="run-provenance-title">Provenance log</h3>
        {!outputs.length ? <p className="text-text-3">No output was recorded for this run.</p> : <ul className="provenance-list">
          {outputs.map(({ name, file }) => <li key={name}><span className="min-w-0 truncate">{fileName(name)}</span><span className="count">{file?.provenance_status ?? 'Unknown'}</span><span className="count">{file ? (file.content_verified ? 'Content verified' : 'Content not verified') : 'Output unavailable'}</span>{file && <><Button size="sm" icon={FolderOpen} aria-label={`Show ${file.name} in folder`} onClick={() => { void reveal(file.absolute_path); }} />{presets.length > 0 && <div className="flex gap-1"><Select label={`Export preset for ${file.name}`} value={presetKey} options={presets.map((p) => ({ value: p.key, label: p.label }))} onChange={setPreset} /><Button size="sm" disabled={!presetKey} onClick={() => onExport(file.name, presetKey)}>Export</Button></div>}</>}</li>)}
        </ul>}
      </section>
    </div>
  );
}

export default function History() {
  const { query } = useRoute();
  const history = useHistory();
  const outputs = useOutputs();
  const presets = useExportPresets();
  const current = useStudio((s) => s.settings) ?? {};
  const del = useMutation(writes.deleteHistory);
  const exportMutation = useMutation(writes.exportOutput);
  const [search, setSearch] = useState('');
  const [model, setModel] = useState('');
  const [enhancer, setEnhancer] = useState('');
  const [sort, setSort] = useState('time:desc');
  const [compare, setCompare] = useState<string[]>([]);
  const [from, setFrom] = useState('');
  const [to, setTo] = useState('');
  const [status, setStatus] = useState<'' | 'pinned' | 'verified' | 'problems' | 'unverified'>('');
  const [pinList, setPinList] = usePref<string[]>('history.pins', [], (v) => Array.isArray(v) && v.length <= 1000 && v.every((id) => typeof id === 'string'));
  const pins = new Set(pinList);
  const [open, setOpen] = useState(query.run ?? '');
  const entries = (history.data ?? []).map(hydrateRun).filter((r): r is NonNullable<typeof r> => r !== null);
  const models = [...new Set(entries.map((r) => r.settings.swap_model).filter((v) => v != null).map(String))].sort();
  const enhancers = [...new Set(entries.map((r) => r.settings.selected_enhancer).filter((v) => v != null).map(String))].sort();
  const [sortKey, sortDir] = sort.split(':') as [SortKey, 'asc' | 'desc'];
  const rows = sortRuns(filterRuns(entries, { query: search, model, enhancer, from, to, status }, pins), { key: sortKey, dir: sortDir });
  const pair = compare.map((id) => entries.find((r) => r.id === id)).filter((r): r is NonNullable<typeof r> => !!r);
  const selected = entries.find((r) => r.id === open) ?? pair.at(-1) ?? null;
  const totals = rows.reduce((sum, r) => ({ frames: sum.frames + (r.frames ?? 0), seconds: sum.seconds + (r.duration_s ?? 0) }), { frames: 0, seconds: 0 });
  const openRun = (run: HistoryEntry) => setOpen(run.id);
  const remove = (run: HistoryEntry) => askFirst({
    title: `Delete “${runName(run)}” from history?`, facts: ['Its saved settings and run record will be removed.', 'The output files remain in Outputs.'], verb: 'Delete',
    digest: () => `${run.id}:${run.time}:${(run.outputs ?? []).join('|')}`,
    run: async () => { await del.mutateAsync(run.id); setOpen((id) => id === run.id ? '' : id); setCompare((ids) => ids.filter((id) => id !== run.id)); setPinList((ids) => ids.filter((id) => id !== run.id)); },
  });
  const exportOutput = async (name: string, preset: string) => {
    try { const result = await exportMutation.mutateAsync({ source: name, preset }); notify(`Exported ${result.name}`); }
    catch (e) { notify(messageOf(e), 'error'); }
  };
  const commands: Command[] = [
    { id: 'history.refresh', label: 'Refresh run history', group: 'History', run: () => { void history.refetch(); } },
    { id: 'history.apply', label: 'Apply the open run to Studio', group: 'History', run: () => { if (selected) void applyRun(selected); }, disabled: selected ? undefined : 'Open a run first' },
    { id: 'history.rerender', label: 'Queue a re-render of the open run', group: 'History', run: () => { if (selected) void queueRun(selected); }, disabled: selected ? undefined : 'Open a run first' },
    { id: 'history.batch', label: 'Open Batch', group: 'History', run: () => go('batch') },
  ];
  useCommands(commands);
  useShortcuts(SHORTCUTS);
  const onKey = useEffectEvent((e: KeyboardEvent) => {
    if (!selected || e.key.toLowerCase() !== 'r' || e.ctrlKey || e.metaKey || e.altKey || e.shiftKey || e.defaultPrevented) return;
    if (e.target instanceof HTMLElement && e.target.closest('input,select,textarea,[contenteditable="true"],dialog[open]')) return;
    e.preventDefault();
    void queueRun(selected);
  });
  useEffect(() => {
    const listen = (e: KeyboardEvent) => onKey(e);
    window.addEventListener('keydown', listen);
    return () => window.removeEventListener('keydown', listen);
  }, []);
  const detail: Side | null = selected ? { title: pair.length === 2 ? 'Run comparison' : runName(selected), padded: true,
    body: <RunDetails key={`${selected.id}:${pair.map((r) => r.id).join(':')}`} run={selected} pair={pair} current={current} files={outputs.data?.files ?? []} presets={presets.data ?? []} onExport={(name, preset) => { void exportOutput(name, preset); }} /> } : null;
  return (
    <div className="flex h-full min-h-0 flex-col bg-panel">
      <h1 className="sr-only">History</h1>
      <header className="history-head">
        <div><h2>Render history</h2><p>{history.data ? `${rows.length} runs · ${totals.frames.toLocaleString()} frames · ${duration(totals.seconds)} total render time` : 'Recorded runs and stage telemetry'}</p></div>
        <div className="flex flex-wrap items-center gap-2">
          <SearchBox label="Search runs" value={search} onChange={setSearch} />
          <Select hideLabel label="Swapper" value={model} options={[{ value: '', label: 'All swappers' }, ...models.map((v) => ({ value: v, label: v }))]} onChange={setModel} />
          <Select hideLabel label="Restorer" value={enhancer} options={[{ value: '', label: 'All restorers' }, ...enhancers.map((v) => ({ value: v, label: v }))]} onChange={setEnhancer} />
          <label className="history-date">From <input aria-label="From date" type="date" className="slot" value={from} max={to || undefined} onChange={(e) => setFrom(e.target.value)} /></label>
          <label className="history-date">To <input aria-label="To date" type="date" className="slot" value={to} min={from || undefined} onChange={(e) => setTo(e.target.value)} /></label>
          <Select hideLabel label="Run status" value={status} options={[{ value: '', label: 'Any status' }, { value: 'pinned', label: 'Pinned' }, { value: 'verified', label: 'Verified' }, { value: 'problems', label: 'Has problems' }, { value: 'unverified', label: 'No report' }]} onChange={(value) => setStatus(value as typeof status)} />
          <Select hideLabel label="Sort runs" value={sort} options={SORTS} onChange={setSort} />
          <Button disabled={!rows.length} onClick={() => downloadText('roop-history.csv', toCsv(rows, pins), 'text/csv')}><FileSpreadsheet aria-hidden="true" /> CSV</Button>
          <Button disabled={!rows.length} onClick={() => downloadText('roop-history.json', JSON.stringify(rows, null, 2), 'application/json')}><FileJson aria-hidden="true" /> JSON</Button>
          {(from || to || status || search || model || enhancer) && <Button size="sm" variant="quiet" icon={X} onClick={() => { setFrom(''); setTo(''); setStatus(''); setSearch(''); setModel(''); setEnhancer(''); }}>Clear filters</Button>}
          <Button onClick={() => go('outputs')}>Outputs</Button>
        </div>
      </header>
      {entries.length > 1 && <details className="history-note"><summary className="cursor-pointer">Run trends · {rows.length} visible</summary><LineChart label="Recorded speed, render time and faces per second by run" series={[{ name: 'FPS', values: [...rows].reverse().map((r) => r.fps ?? null) }, { name: 'Render seconds', values: [...rows].reverse().map((r) => r.duration_s ?? null) }, { name: 'Faces/s', values: [...rows].reverse().map((r) => facesPerSec(r)) }]} xLabel={(i) => String(i + 1)} format={(v) => number(v, 2)} height={150} /></details>}
      <Bench id="history" side={detail} onClose={() => { setOpen(''); setCompare([]); }} width={460}>
        {history.isPending ? <div className="p-3"><Skeleton lines={5} height={44} label="Loading run history" /></div>
          : history.isError ? <ErrorState title="Run history is unavailable" error={history.error} onRetry={() => { void history.refetch(); }} />
            : !rows.length ? <Empty icon={HistoryIcon} title={entries.length ? 'No runs match' : 'No completed runs yet'}>{entries.length ? 'Clear the search or choose another filter.' : 'A run appears here after the engine records its summary.'}</Empty>
              : <>
                <div className="history-columns" aria-hidden="true"><span>Compare</span><span>Run</span><span>Model</span><span>Frames</span><span>FPS</span><span>Time</span><span>State</span><span /></div>
                <VirtualList label="Completed runs" items={rows} getKey={(r) => r.id} rowHeight={54} className="history-list" render={(run) => (
                  <div className="history-row" data-open={open === run.id || undefined}>
                    <CheckBox label={<span className="sr-only">Compare {runName(run)}</span>} checked={compare.includes(run.id)} onChange={(checked) => setCompare((ids) => checked ? [...ids.filter((id) => id !== run.id), run.id].slice(-2) : ids.filter((id) => id !== run.id))} />
                    <button type="button" className="history-run" onClick={() => openRun(run)}>
                      <span className="sr-only">Open run </span><span>{runName(run)}</span><span className="count">{timeOf(run) ? new Date(timeOf(run) * 1000).toLocaleString() : 'Time not recorded'}</span>
                    </button>
                    <span className="figures">{String(run.settings.swap_model ?? '—')}</span><span className="figures">{number(run.frames, 0)}</span><span className="figures">{number(run.fps, 2)}</span><span className="figures">{duration(run.duration_s)}</span>
                    <Tally state={runStatus(run) === 'verified' ? 'ready' : runStatus(run) === 'problems' ? 'program' : 'caution'}>{runStatus(run)}</Tally>
                    <Button size="sm" variant="quiet" icon={Pin} aria-label={`${pins.has(run.id) ? 'Unpin' : 'Pin'} run ${runName(run)}`} pressed={pins.has(run.id)} onClick={() => setPinList((ids) => ids.includes(run.id) ? ids.filter((id) => id !== run.id) : [...ids, run.id])} />
                    <Button size="sm" variant="quiet" icon={Trash2} aria-label={`Delete run ${runName(run)}`} busy={del.isPending && del.variables === run.id} onClick={() => remove(run)} />
                  </div>
                )} />
              </>}
      </Bench>
      {pair.length === 2 && <p className="history-note"><GitCompare aria-hidden="true" /><span>Comparing {runName(pair[0])} with {runName(pair[1])}; select either row to inspect its recorded stages.</span><Button size="sm" variant="quiet" icon={X} aria-label="Clear run comparison" onClick={() => setCompare([])} /></p>}
    </div>
  );
}
