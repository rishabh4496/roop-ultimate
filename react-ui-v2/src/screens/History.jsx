import React, { useCallback, useEffect, useMemo, useState } from 'react';
import { ArrowDown, ArrowUp, ChevronDown, ChevronRight, FileJson, FileSpreadsheet, GitCompare, History as HistoryIcon, X } from 'lucide-react';
import { getJSON, postJSON } from '@engine/api';
import { sendOnce } from '@engine/sendOnce';
import { useStudio } from '../engine/studio';
import { buildQueueJob, clipKeyOf, readiness } from '../engine/payload';
import { NumberTicker, Panel, SplitText } from '../fx/effects';
import { notify } from '../ui/controls';
import { askFirst } from '../ui/TwoStep';
import CompareDrawer from './a/CompareDrawer';
import { Empty, SearchBox } from './a/Controls';
import HistoryRow from './a/HistoryRow';
import LineChart from './a/LineChart';
import SplitPane from './a/SplitPane';
import { downloadText, dur } from './a/format';
import { distinct, filterRuns, METRICS, runName, runSettings, sortRuns, timeOf, toCsv, runClipFx, runSwapPairs, hydrateRun } from './a/historyModel';
import { isArray, isObject, oneOf, usePref } from './a/prefs';
import Projects from './Projects';

// ── History: every finished run, its numbers over time, its settings, and what changed between two ──
// /api/history (run_history.json, newest first, at most 200). Charts are plain SVG. Filters, sort, pins
// (roop.v2.sa.history.pins) and the compare selection are client-side. "Apply settings" merges a run's
// settings into the Studio's; "Queue a re-render" adds a job to the batch queue (POST /api/queue/add)
// built from the Studio's current target and source with the run's settings, leaving the Studio untouched.

const SORT_KEYS = ['time', 'frames', 'fps', 'duration', 'faces', 'model'];
const HEADS = [['time', 'Run'], ['model', 'Model'], ['frames', 'Frames'], ['fps', 'FPS'], ['duration', 'Took'], ['faces', 'Faces/s']];
const SORT_OPTIONS = [
  ['time:desc', 'Newest first'], ['time:asc', 'Oldest first'], ['fps:desc', 'Fastest'], ['fps:asc', 'Slowest'], ['duration:desc', 'Longest render'],
  ['duration:asc', 'Shortest render'], ['frames:desc', 'Most frames'], ['faces:desc', 'Most faces/s'], ['model:asc', 'Model A–Z'],
];
const RANGES = [['', 'All time'], ['1', '24 h'], ['7', '7 days'], ['30', '30 days']];
const EMPTY_FILTER = { query: '', from: '', to: '', since: 0, model: '', enhancer: '', status: '' };
const validSort = (v) => isObject(v) && SORT_KEYS.includes(v.key) && (v.dir === 'asc' || v.dir === 'desc');

export default function History() {
  const [entries, setEntries] = useState(null);
  const [outputPath, setOutputPath] = useState('');
  const [existing, setExisting] = useState(() => new Map());
  const [presets, setPresets] = useState([]);
  const [compare, setCompare] = useState([]);
  const [hot, setHot] = useState(null);
  const [filter, setFilter] = useState(EMPTY_FILTER);
  const [range, setRange] = useState('');
  const [sort, setSort] = usePref('history.sort', { key: 'time', dir: 'desc' }, validSort);
  const [chartsOpen, setChartsOpen] = usePref('history.charts', true, oneOf(true, false));
  const [pinList, setPinList] = usePref('history.pins', [], (v) => isArray(v) && v.length <= 1000 && v.every(Number.isFinite));
  const pins = useMemo(() => new Set(pinList), [pinList]);

  const load = useCallback(async () => {
    try { const r = await getJSON('/api/history'); setEntries((Array.isArray(r?.entries) ? r.entries : []).map(hydrateRun).filter(Boolean)); } catch (e) { notify(e.message, 'error'); setEntries([]); }
    try {
      const o = await getJSON('/api/output');
      setOutputPath(o.output_path || '');
      setExisting(new Map((o.files || []).map((f) => [f.name, f.kind])));
    } catch { /* reveal and thumbnails just stay off */ }
  }, []);
  useEffect(() => {
    load();
    getJSON('/api/export/presets').then((r) => setPresets(r.presets || [])).catch(() => setPresets([]));
  }, [load]);

  const all = useMemo(() => entries || [], [entries]);
  const models = useMemo(() => distinct(all, 'swap_model'), [all]);
  const enhancers = useMemo(() => distinct(all, 'selected_enhancer'), [all]);
  const rows = useMemo(() => sortRuns(filterRuns(all, filter, pins), sort), [all, filter, pins, sort]);
  const filtered = Object.entries(filter).some(([, v]) => v);

  const byId = useMemo(() => new Map(all.map((e) => [e.id, e])), [all]);
  const pair = compare.map((id) => byId.get(id)).filter(Boolean);
  const totals = useMemo(() => rows.reduce((a, e) => ({ frames: a.frames + (e.frames || 0), time: a.time + (e.duration_s || 0) }), { frames: 0, time: 0 }), [rows]);

  const points = (key) => rows.map((e) => ({ id: e.id, t: timeOf(e), v: METRICS[key](e), label: runName(e) })).filter((p) => p.v != null && p.t > 0);

  const setF = (k, v) => setFilter((f) => ({ ...f, [k]: v }));
  const quickRange = (days) => {
    setRange(days);
    setFilter((f) => ({ ...f, since: days ? Date.now() / 1000 - Number(days) * 86400 : 0, from: '', to: '' }));
  };
  const manualDate = (key, value) => {
    setRange('x');
    setFilter((f) => ({ ...f, [key]: value, since: 0 }));
  };
  const clearFilters = () => { setFilter(EMPTY_FILTER); setRange(''); };

  // Timeline tools and swap pairs belong to the run's clip.
  // A media id is new each time a clip is loaded, so it decides only while the
  // run's own entry is still in the media bin; after that the file name does.
  const sameClip = (e, st) => {
    const id = e.settings?.target_media_id;
    if (id && st.targets.some((t) => (t.media_id || t.id) === id)) return id === st.targetMediaId;
    return !!e.target && st.targets[st.selectedTarget]?.name === e.target;
  };
  const apply = (e) => {
    const patch = runSettings(e.settings);
    if (!Object.keys(patch).length) { notify('This run has no saved Studio settings', 'warn'); return; }
    const st = useStudio.getState();
    st.setSettings(patch);
    const { fx, audio, blend } = runClipFx(e.settings);
    if (blend) st.setIdentityBlend(blend);
    const clipBound = Object.keys(fx).length + Object.keys(audio).length;
    const isCurrent = sameClip(e, st);
    if (isCurrent) {
      if (clipBound) st.updateClipFx((cur) => ({ ...fx, audio: { ...cur.audio, ...audio } }));
      const pairs = runSwapPairs(e.settings, st);
      if (Object.keys(pairs).length) st.mapPeople(pairs);
    }
    const otherClip = !isCurrent && (clipBound || Object.keys(e.settings?.target_person_source_mapping || {}).length);
    notify(otherClip
      ? `Settings applied. Select “${e.target || 'the original clip'}” to restore its timeline and swap pairs.`
      : 'Settings from that run applied', otherClip ? 'warn' : undefined);
  };
  const rerender = async (e) => {
    const st = useStudio.getState();
    const { fx, audio, blend } = runClipFx(e.settings);
    const merged = { ...st, settings: { ...st.settings, ...runSettings(e.settings) } };
    if (blend) merged.identityBlend = blend;
    if (sameClip(e, st)) {
      const key = clipKeyOf(st);
      merged.clipFx = { ...st.clipFx, [key]: { roto: [], pins: [], overrides: [], curves: {}, ...st.clipFx[key], ...fx, audio: { ...st.clipFx[key]?.audio, ...audio } } };
      merged.faceMapping = { ...st.faceMapping, ...runSwapPairs(e.settings, st) };
    }
    const why = readiness(merged);
    if (why) { notify(`Cannot queue a re-render: ${why}`, 'error'); return; }
    try {
      const job = buildQueueJob(merged, { label: `Re-render of ${runName(e)}` });
      await sendOnce('/api/queue/add', job, (b) => postJSON('/api/queue/add', b));
      notify(`Queued “${job.target_name}” with that run's settings — see Batch`);
    } catch (err) { notify(err.message, 'error'); }
  };
  const remove = (e) => askFirst({
    title: `Delete “${runName(e)}” from the history?`,
    facts: ['Its numbers and settings go. The output file stays where it is.', 'This cannot be undone.'],
    verb: 'Delete',
    digest: () => String(e.id),
    run: async () => {
      await postJSON('/api/history/delete', { id: e.id });
      setEntries((x) => x.filter((y) => y.id !== e.id));
      setCompare((c) => c.filter((id) => id !== e.id));
      setPinList((p) => p.filter((id) => id !== e.id));
    },
  });
  const reveal = async (name) => { try { await postJSON('/api/reveal', { path: `${outputPath}/${name}` }); } catch (err) { notify(err.message, 'error'); } };
  const exportAs = async (name, preset) => {
    try { const r = await postJSON('/api/export/apply', { source: name, preset }, { timeout: 0 }); notify(`Exported ${r.name}`); }
    catch (err) { notify(err.message, 'error'); }
  };
  const toggleCompare = (id) => setCompare((c) => (c.includes(id) ? c.filter((x) => x !== id) : [...c, id].slice(-2)));
  const togglePin = (id) => setPinList((p) => (p.includes(id) ? p.filter((x) => x !== id) : [...p, id]));
  const focusRun = (id) => {
    setHot(id);
    const el = document.getElementById(`run-${id}`);
    const calm = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
    el?.scrollIntoView({ block: 'center', behavior: calm ? 'auto' : 'smooth' });
    setTimeout(() => setHot((h) => (h === id ? null : h)), 2200);
  };
  const headClick = (key) => setSort((s) => (s.key === key ? { key, dir: s.dir === 'desc' ? 'asc' : 'desc' } : { key, dir: key === 'model' ? 'asc' : 'desc' }));

  const drawerOpen = pair.length > 0;
  return (
    <div className="mx-auto max-w-[1500px] space-y-3" data-testid="history">
      <div className="flex flex-wrap items-end gap-3">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight"><SplitText text="History" className="gradient-text" /></h1>
          <p className="text-[13px] text-[var(--fg-dim)]">{rows.length} run{rows.length === 1 ? '' : 's'}{filtered ? ` of ${all.length}` : ''} · <NumberTicker value={totals.frames} /> frames · {dur(totals.time)} rendering. Tick a run to compare its settings.</p>
        </div>
        <div className="ml-auto flex items-center gap-2">
          <button type="button" className="btn" disabled={!rows.length} onClick={() => downloadText('roop-history.csv', toCsv(rows, pins), 'text/csv')} data-testid="history-export-csv"><FileSpreadsheet size={14} /> CSV</button>
          <button type="button" className="btn" disabled={!rows.length} onClick={() => downloadText('roop-history.json', JSON.stringify(rows, null, 1), 'application/json')} data-testid="history-export-json"><FileJson size={14} /> JSON</button>
        </div>
      </div>

      <Projects />

      {all.length > 0 && (
        <Panel title="Trends" accent={`${rows.length} run${rows.length === 1 ? '' : 's'}`} data-testid="history-charts"
          actions={<button type="button" className="btn btn-ghost btn-sm" aria-expanded={chartsOpen} onClick={() => setChartsOpen((o) => !o)}>{chartsOpen ? <ChevronDown size={14} /> : <ChevronRight size={14} />} {chartsOpen ? 'Hide' : 'Show'}</button>}>
          {chartsOpen ? (
            <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
              <LineChart id="fps" title="Speed per run" unit="fps" points={points('fps')} color="var(--accent-2)" onPick={focusRun} activeId={hot} />
              <LineChart id="duration" title="Render time per run" unit="" peakLabel="longest" points={points('duration')} color="var(--accent)" digits={0} onPick={focusRun} activeId={hot} format={(v) => dur(v)} />
              <LineChart id="faces" title="Faces swapped per second" unit="faces/s" points={points('faces')} color="var(--ok)" digits={2} onPick={focusRun} activeId={hot} />
            </div>
          ) : <p className="text-[12px] text-[var(--fg-faint)]">Charts hidden. They plot the visible runs; click a point to jump to its row.</p>}
        </Panel>
      )}

      {all.length > 0 && (
        <div className="sa-toolbar" role="search" aria-label="Filter the runs">
          <SearchBox value={filter.query} onChange={(v) => setF('query', v)} label="Search runs" placeholder="Search runs" className="w-52" />
          <div className="flex gap-1" role="group" aria-label="Time range">
            {RANGES.map(([v, l]) => <button key={v} type="button" className={`chip !h-8 ${range === v && !filter.to ? 'on' : ''}`} aria-pressed={range === v && !filter.to} onClick={() => quickRange(v)}>{l}</button>)}
          </div>
          <label className="flex items-center gap-1 text-[12px] text-[var(--fg-faint)]"><span>From</span>
            <input type="date" className="input !h-8 !w-[9.5rem] text-[12px]" value={filter.from} max={filter.to || undefined} onChange={(e) => manualDate('from', e.target.value)} aria-label="From date" /></label>
          <label className="flex items-center gap-1 text-[12px] text-[var(--fg-faint)]"><span>To</span>
            <input type="date" className="input !h-8 !w-[9.5rem] text-[12px]" value={filter.to} min={filter.from || undefined} onChange={(e) => manualDate('to', e.target.value)} aria-label="To date" /></label>
          <select className="select !h-8 !py-0 text-[12px]" style={{ width: 'auto' }} value={filter.model} onChange={(e) => setF('model', e.target.value)} aria-label="Swap model">
            <option value="">Any model</option>{models.map((m) => <option key={m} value={m}>{m}</option>)}
          </select>
          <select className="select !h-8 !py-0 text-[12px]" style={{ width: 'auto' }} value={filter.enhancer} onChange={(e) => setF('enhancer', e.target.value)} aria-label="Enhancer">
            <option value="">Any enhancer</option>{enhancers.map((m) => <option key={m} value={m}>{m}</option>)}
          </select>
          <select className="select !h-8 !py-0 text-[12px]" style={{ width: 'auto' }} value={filter.status} onChange={(e) => setF('status', e.target.value)} aria-label="Run status">
            <option value="">Any status</option><option value="pinned">Pinned</option><option value="verified">Verified</option><option value="problems">Has problems</option><option value="unverified">No report</option>
          </select>
          <select className="select !h-8 !py-0 text-[12px]" style={{ width: 'auto' }} value={`${sort.key}:${sort.dir}`} aria-label="Sort runs by"
            onChange={(e) => { const [key, dir] = e.target.value.split(':'); setSort({ key, dir }); }}>
            {!SORT_OPTIONS.some(([v]) => v === `${sort.key}:${sort.dir}`) && <option value={`${sort.key}:${sort.dir}`}>Custom order</option>}
            {SORT_OPTIONS.map(([v, l]) => <option key={v} value={v}>{l}</option>)}
          </select>
          {filtered && <button type="button" className="btn btn-ghost btn-sm" onClick={clearFilters}><X size={13} /> Clear</button>}
        </div>
      )}

      {entries === null ? (
        <div className="space-y-2">{Array.from({ length: 4 }, (_, i) => <div key={i} className="tile h-24 animate-pulse" />)}</div>
      ) : all.length === 0 ? (
        <Empty icon={HistoryIcon} title="No runs yet">Every finished render is recorded here with its settings.</Empty>
      ) : rows.length === 0 ? (
        <Empty icon={HistoryIcon} title="No run matches">Nothing in the history fits these filters. <button type="button" className="underline" onClick={clearFilters}>Clear the filters</button></Empty>
      ) : (
        <SplitPane id="history" open={drawerOpen} defaultSize={420} min={320} max={780} minMain={560} label="Resize the comparison" sideLabel="Run comparison" testid="history-split" className="sa-hist-split"
          side={pair.length ? <CompareDrawer a={pair[0]} b={pair[1] || null} onClear={() => setCompare([])} onSwap={() => setCompare((c) => [...c].reverse())} /> : null}>
          <div className="sa-hhead" role="group" aria-label="Sort the runs">
            <span className="sa-hhead-lead" />
            {HEADS.map(([k, l]) => (
              <button key={k} type="button" className={`sa-hsort sa-hsort-${k} ${sort.key === k ? 'on' : ''}`} onClick={() => headClick(k)} aria-label={`Sort by ${l}${sort.key === k ? (sort.dir === 'desc' ? ', descending' : ', ascending') : ''}`}>
                {l}{sort.key === k && (sort.dir === 'desc' ? <ArrowDown size={11} /> : <ArrowUp size={11} />)}
              </button>
            ))}
            <span className="sa-hhead-tail" />
          </div>
          <ol className="space-y-2" data-testid="history-list">
            {rows.map((e) => (
              <HistoryRow key={e.id} e={e} picked={compare.includes(e.id)} pinned={pins.has(e.id)} hot={hot === e.id} existing={existing} outputPath={outputPath} presets={presets}
                onPick={toggleCompare} onPin={togglePin} onApply={apply} onRerender={rerender} onDelete={remove} onReveal={reveal} onExport={exportAs} />
            ))}
          </ol>
          {compare.length === 1 && <div className="mt-2 text-center text-[12px] text-[var(--fg-faint)]"><GitCompare size={12} className="mr-1 inline" />Tick one more run to compare two; the drawer shows this run against the Studio's settings until then.</div>}
        </SplitPane>
      )}
    </div>
  );
}
