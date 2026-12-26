import React, { useMemo, useRef, useState } from 'react';
import { Play, Pause, Square, Trash2, RotateCcw, Copy, Ban, ListPlus, GripVertical, Eraser, Layers, Scissors, CheckCircle2, XCircle, Clock, Loader2, ArrowUp, ArrowDown, PanelRight } from 'lucide-react';
import useQueue, { jobState, QUEUE_STATE_LABEL, ACTIVE_STATES, TERMINAL_STATES } from '@engine/components/faceswap/useQueue';
import { useStudio } from '../engine/studio';
import { useRun } from '../engine/run';
import { MAX_SPLIT, buildQueueJob, planBlocked, readiness, renderPlan, splitSegmentJobs } from '../engine/payload';
import { currentTarget, isVideoTarget } from '../engine/studio';
import { Panel, NumberTicker } from '../fx/effects';
import { notify } from '../ui/controls';
import { askFirst } from '../ui/TwoStep';
import { BulkBar, CheckBox, Empty } from './a/Controls';
import JobDrawer from './a/JobDrawer';
import RunTelemetry from './a/RunTelemetry';
import SplitPane from './a/SplitPane';
import { CANCELLABLE, FILTERS, jobFrames, jobSources, jobStats, queueEta, queueFraction } from './a/batchModel';
import { clock, dur } from './a/format';
import { oneOf, usePref } from './a/prefs';
import { useSelection } from './a/selection';
import Segments from './Segments';

// ── Batch: the job queue ─────────────────────────────────────────────────────
// The queue's state and actions are React UI 1.0's useQueue hook (it owns the polling and the
// engine's ten-state job vocabulary); everything you see is 2.0's. Per job: progress, speed and ETA;
// for the whole queue: remaining time. Reorder by dragging a card or with its Move up / Move down
// buttons (POST /api/queue/reorder). Tick jobs for bulk Cancel / Retry / Duplicate / Remove; open one in
// the resizable drawer for its frozen request, timings, outputs and (while it runs) the log tail.

const TONE = {
  QUEUED: 'badge-dim', RECOVERABLE: 'badge-warn', PREPARING: 'badge-accent', PROCESSING: 'badge-accent',
  PAUSE_REQUESTED: 'badge-warn', PAUSED: 'badge-warn', CANCEL_REQUESTED: 'badge-warn', VERIFYING: 'badge-accent', COMPLETED: 'badge-ok', FAILED: 'badge-danger',
  CANCELLED: 'badge-dim', INTERRUPTED: 'badge-warn',
};
const ICON = { COMPLETED: CheckCircle2, FAILED: XCircle, QUEUED: Clock, PROCESSING: Loader2, PREPARING: Loader2, VERIFYING: Loader2, CANCEL_REQUESTED: Loader2 };
const FILTER_LABELS = [['all', 'All'], ['queued', 'Queued'], ['running', 'Running'], ['done', 'Done'], ['failed', 'Failed']];

export default function Batch() {
  const q = useQueue({ notify });
  const qNow = useRef(q);
  qNow.current = q;
  const studio = useStudio();
  const processing = useRun((r) => r.progress.processing);
  const [drag, setDrag] = useState(null);
  const [over, setOver] = useState(null);                 // { id, after }
  const [filter, setFilter] = usePref('batch.filter', 'all', oneOf(...FILTER_LABELS.map((f) => f[0])));
  const [drawerId, setDrawerId] = useState('');
  const [bulkBusy, setBulkBusy] = useState(false);
  const jobs = useMemo(() => q.jobs || [], [q.jobs]);
  const why = readiness(studio);

  const states = useMemo(() => new Map(jobs.map((j) => [j.id, jobState(j)])), [jobs]);
  const counts = useMemo(() => jobs.reduce((a, j) => { const s = states.get(j.id); a[s] = (a[s] || 0) + 1; return a; }, {}), [jobs, states]);
  const filterCounts = useMemo(() => Object.fromEntries(Object.entries(FILTERS).map(([k, f]) => [k, jobs.filter((j) => f(states.get(j.id))).length])), [jobs, states]);
  const shown = useMemo(() => jobs.filter((j) => FILTERS[filter](states.get(j.id))), [jobs, states, filter]);
  const keys = useMemo(() => shown.map((j) => j.id), [shown]);
  const sel = useSelection(keys);
  const eta = queueEta(jobs, studio.targets || []);
  const fraction = queueFraction(jobs);
  const drawerJob = jobs.find((j) => j.id === drawerId) || null;
  const busy = bulkBusy || q.busy;
  // What "Add current setup" would swap in: the mapped facesets of a Selected people setup, not just the selected one.
  const currentSources = useMemo(() => (studio.sources.length && studio.targets.length ? jobSources(buildQueueJob(studio)).short : ''), [studio]);
  // Queue every target opens each target in turn (its cast lives in the engine's per-target context);
  // a running render holds the target lock, so the switch would wait for the whole render.
  const everyBlocked = busy || processing || !studio.sources.length || studio.targets.length < 2;
  const everyTitle = processing ? 'Wait for the running render: queuing every target opens each one in turn'
    : 'One job per target in the media bin, each with its own people → faceset mapping (the selected faceset on the first face where no people were captured)';
  const queueEvery = async () => {
    setBulkBusy(true);
    try {
      const { jobs: list, mapped, automatic, skipped } = await useStudio.getState().stageEveryTarget();
      if (list.length && await q.addMany(list)) {
        const parts = [mapped && `${mapped} with ${mapped === 1 ? 'its' : 'their'} own cast`, automatic && `${automatic} automatic`].filter(Boolean);
        notify(`Queued ${list.length} target${list.length === 1 ? '' : 's'} (${parts.join(', ')})`);
      }
      if (skipped.length) notify(`Not queued: ${skipped.map((k) => `${k.name}: ${k.why}`).join('; ')}`, 'warn');
    } finally { setBulkBusy(false); }
  };
  const canReorder = filter === 'all' && !busy;

  // Split the selected video's In/Out range into N joinable slices.
  const [parts, setParts] = usePref('batch.split', 4, (v) => Number.isInteger(v) && v >= 2 && v <= MAX_SPLIT);
  const target = currentTarget(studio);
  const splitWhy = why || (!isVideoTarget(target) ? 'Splitting needs a video target' : '');
  const queueSplit = async () => {
    const state = useStudio.getState();
    const blocked = planBlocked(state, renderPlan(state));
    if (blocked) { notify(blocked, 'error'); return; }
    const list = splitSegmentJobs(state, parts);
    if (!list.length) { notify('The In to Out range is too short to split', 'warn'); return; }
    if (await q.addMany(list)) notify(`Queued ${list.length} parts of “${list[0].target_name}”: run the queue, then Join under Split renders`);
  };

  const reorder = (fromId, toId, after) => {
    if (!canReorder || !states.has(fromId) || !states.has(toId) || fromId === toId) return;
    if (ACTIVE_STATES.includes(states.get(fromId)) || ACTIVE_STATES.includes(states.get(toId))) return;
    const ids = jobs.map((j) => j.id).filter((id) => id !== fromId);
    ids.splice(ids.indexOf(toId) + (after ? 1 : 0), 0, fromId);
    q.reorder(ids);
  };
  const neighbour = (i, dir) => {
    for (let k = i + dir; k >= 0 && k < jobs.length; k += dir) if (!ACTIVE_STATES.includes(states.get(jobs[k].id))) return jobs[k];
    return null;
  };

  const each = async (list, fn, verb) => {
    setBulkBusy(true);
    try {
      let succeeded = 0;
      for (const { id } of list) if (await fn(id)) succeeded += 1;
      if (succeeded === list.length) notify(`${verb} ${succeeded} job${succeeded === 1 ? '' : 's'}`);
      else if (succeeded) notify(`${verb} ${succeeded} of ${list.length} jobs`, 'warn');
    } finally { setBulkBusy(false); }
  };
  const picked = shown.filter((j) => sel.has(j.id));
  const pickedBy = (pred) => picked.filter((j) => pred(states.get(j.id)));
  const cancellable = pickedBy((s) => CANCELLABLE.includes(s));
  const clearQueue = () => {
    const waiting = jobs.filter((j) => !TERMINAL_STATES.includes(jobState(j))).length;
    askFirst({
      title: `Remove all ${jobs.length} jobs from the queue?`,
      facts: [waiting ? `${waiting} not rendered yet: their frozen setups are lost` : 'Every job has already ended', 'Finished videos stay in the output folder.', 'This cannot be undone.'],
      verb: 'Remove all',
      digest: () => JSON.stringify((qNow.current.jobs || []).map((j) => [j.id, jobState(j)])),
      blocked: () => (qNow.current.running ? 'The queue is running.' : null),
      run: async () => { if (!await qNow.current.clear()) throw new Error('The engine did not clear the queue.'); },
    });
  };
  const retryable = pickedBy((s) => FILTERS.failed(s));
  const removable = pickedBy((s) => !ACTIVE_STATES.includes(s));

  return (
    <SplitPane id="batch" testid="batch" className="mx-auto max-w-[1500px]" open={!!drawerJob} defaultSize={380} min={300} max={620} minMain={680}
      label="Resize the job details" sideLabel="Job details"
      side={drawerJob ? <JobDrawer job={drawerJob} index={jobs.indexOf(drawerJob)} targets={studio.targets || []} current={q.current} busy={busy} onClose={() => setDrawerId('')}
        onCancel={(id) => q.cancel(id)} onRetry={(id) => q.retry(id)}
        onRemove={async (id) => { if (await q.remove(id)) setDrawerId((open) => open === id ? '' : open); }}
        onRename={(id, label) => q.update(id, { label })} /> : null}>
      <div className="grid grid-cols-1 gap-3 lg:grid-cols-[minmax(0,1fr)_300px]">
        <Panel title="Queue" accent={`${jobs.length} job${jobs.length === 1 ? '' : 's'}`} beam={q.running && !q.paused}
          actions={<>
            {!q.running && <button type="button" className="btn btn-primary btn-sm" onClick={() => q.start()} disabled={!q.pending?.length || busy} data-testid="queue-start"><Play size={14} /> Run queue</button>}
            {q.running && !q.paused && <button type="button" className="btn btn-sm" disabled={busy} onClick={() => q.pause()} data-testid="queue-pause"><Pause size={14} /> Pause</button>}
            {q.running && q.paused && <button type="button" className="btn btn-warn btn-sm" disabled={busy} onClick={() => q.resume()} data-testid="queue-resume"><Play size={14} /> Resume</button>}
            {q.running && <button type="button" className="btn btn-danger btn-sm" disabled={busy} onClick={() => q.stop()} data-testid="queue-stop"><Square size={13} /> Stop</button>}
            {q.retryable?.length > 0 && <button type="button" className="btn btn-ghost btn-sm" disabled={busy} onClick={() => q.retry()}><RotateCcw size={14} /> Retry failed</button>}
            {jobs.length > 0 && !q.running && <button type="button" className="btn btn-ghost btn-sm btn-icon" disabled={busy} aria-label="Clear the queue" title="Clear the queue" onClick={clearQueue}><Eraser size={14} /></button>}
          </>}>
          {jobs.length === 0 ? (
            <Empty icon={Layers} title="The queue is empty" testid="queue-empty">
              Set up a swap in the Studio and press <b>Batch</b>, or add it from here. Each job freezes its settings and people when it is queued.
              <span className="mt-3 flex flex-wrap items-center justify-center gap-2">
                <button type="button" className="btn btn-primary btn-sm" disabled={!!why || busy} title={why || undefined} data-testid="batch-empty-add"
                  onClick={async () => { const job = buildQueueJob(studio); if (await q.add(job)) notify(`Queued “${job.target_name}”`); }}><ListPlus size={14} /> Add current setup</button>
                <button type="button" className="btn btn-sm" disabled={everyBlocked} data-testid="batch-empty-all"
                  title={everyTitle} onClick={queueEvery}><Layers size={14} /> Queue every target ({studio.targets.length})</button>
              </span>
              {why && <span className="mt-2 block text-[12px] text-[var(--warn)]">{why}</span>}
            </Empty>
          ) : (
            <>
              <div className="sa-toolbar !border-0 !bg-transparent !p-0 mb-2" role="toolbar" aria-label="Queue filters">
                <CheckBox checked={sel.allSelected} mixed={sel.count > 0 && !sel.allSelected} label="Select all shown jobs" onToggle={() => (sel.allSelected ? sel.clear() : sel.all())} className="sa-show" />
                <div className="flex flex-wrap gap-1" role="group" aria-label="Show jobs">
                  {FILTER_LABELS.map(([v, l]) => (
                    <button key={v} type="button" className={`chip !h-7 ${filter === v ? 'on' : ''}`} aria-pressed={filter === v} onClick={() => setFilter(v)} data-testid={`queue-filter-${v}`}>{l} <b>{filterCounts[v]}</b></button>
                  ))}
                </div>
                {eta.waiting > 0 && (
                  <span className="ml-auto font-mono text-[11.5px] text-[var(--fg-dim)]" data-testid="queue-eta" title={eta.unknown ? `${eta.unknown} job${eta.unknown === 1 ? '' : 's'} could not be estimated yet` : undefined}>
                    {eta.waiting} left · {eta.seconds > 0 ? `${eta.unknown ? '≥ ' : '≈ '}${dur(eta.seconds)}` : 'time unknown'}
                  </span>
                )}
              </div>
              <BulkBar count={sel.count} onClear={sel.clear}>
                <button type="button" className="btn btn-sm" disabled={!cancellable.length || busy} onClick={() => each(cancellable, q.cancel, 'Requested cancellation for')}><Ban size={13} /> Cancel ({cancellable.length})</button>
                <button type="button" className="btn btn-sm" disabled={!retryable.length || busy} onClick={() => each(retryable, q.retry, 'Retried')}><RotateCcw size={13} /> Retry ({retryable.length})</button>
                <button type="button" className="btn btn-sm" disabled={!picked.length || busy} onClick={() => each(picked, q.duplicate, 'Duplicated')}><Copy size={13} /> Duplicate ({picked.length})</button>
                <button type="button" className="btn btn-danger btn-sm" disabled={!removable.length || busy} onClick={() => each(removable, q.remove, 'Removed')} data-testid="queue-bulk-remove"><Trash2 size={13} /> Remove ({removable.length})</button>
              </BulkBar>
              {shown.length === 0 && <div className="py-8 text-center text-[12.5px] text-[var(--fg-faint)]">No {filter} jobs. <button type="button" className="underline" onClick={() => setFilter('all')}>Show all</button></div>}
              <ol className="space-y-2">
                {shown.map((job) => {
                  const i = jobs.indexOf(job);
                  const s = jobStats(job);
                  const st = s.st;
                  const active = ACTIVE_STATES.includes(st);
                  const Ico = ICON[st] || Clock;
                  const up = canReorder && !active ? neighbour(i, -1) : null;
                  const down = canReorder && !active ? neighbour(i, 1) : null;
                  const guess = eta.estimates.get(job.id);
                  const frames = jobFrames(job, studio.targets || []);
                  return (
                    <li key={job.id} draggable={canReorder && !active}
                      onDragStart={(e) => { setDrag(job.id); e.dataTransfer.effectAllowed = 'move'; e.dataTransfer.setData('text/plain', job.id); }} onDragEnd={() => { setDrag(null); setOver(null); }}
                      onDragOver={(e) => {
                        if (!drag || !canReorder || active || drag === job.id) return;
                        e.preventDefault();
                        const r = e.currentTarget.getBoundingClientRect();
                        const after = e.clientY > r.top + r.height / 2;
                        setOver((o) => (o && o.id === job.id && o.after === after ? o : { id: job.id, after }));
                      }}
                      onDrop={(e) => {
                        if (!drag || !canReorder || active) return;
                        e.preventDefault();
                        const r = e.currentTarget.getBoundingClientRect();
                        reorder(drag, job.id, e.clientY > r.top + r.height / 2);
                        setDrag(null); setOver(null);
                      }}
                      className={`tile sa-job p-3 ${active ? 'beam selected' : ''} ${sel.has(job.id) ? 'selected' : ''} ${drag === job.id ? 'opacity-50' : ''} ${over?.id === job.id && drag !== job.id ? (over.after ? 'sa-drop-after' : 'sa-drop-before') : ''}`}
                      data-testid="queue-job" data-state={st}>
                      <div className="flex items-center gap-2.5">
                        <CheckBox className="sa-show" checked={sel.has(job.id)} label={`Select job ${i + 1}`} onToggle={(e) => sel.toggle(job.id, { shift: e.shiftKey })} />
                        {canReorder && !active ? <GripVertical size={16} className="shrink-0 cursor-grab text-[var(--fg-faint)]" aria-hidden="true" /> : <span className="w-4 shrink-0" aria-hidden="true" />}
                        <span className="w-6 shrink-0 text-center font-mono text-[11px] text-[var(--fg-faint)]">{i + 1}</span>
                        <div className="min-w-0 flex-1">
                          <div className="flex items-center gap-2">
                            <span className="truncate text-[13.5px] font-semibold text-white" title={job.target_name}>{job.label || job.target_name || 'job'}</span>
                            <span className={`badge ${TONE[st] || 'badge-dim'}`}><Ico size={11} className={st === 'PROCESSING' || st === 'PREPARING' ? 'animate-spin' : ''} />{QUEUE_STATE_LABEL[st] || st.toLowerCase()}</span>
                          </div>
                          <div className="mt-0.5 truncate font-mono text-[11px] text-[var(--fg-dim)]">
                            {jobSources(job).short} → {job.target_name}
                            {job.frame_start ? ` · frames ${job.frame_start}–${job.frame_end || 'end'}` : ''}
                            {job.segment ? ` · slice ${job.segment.index}/${job.segment.count}` : ''}
                          </div>
                          {job.error && <div className="mt-1 truncate text-[11.5px] text-[var(--danger)]" title={job.error}>{job.error}</div>}
                          {job.outputs?.length > 0 && <div className="mt-1 truncate font-mono text-[11px] text-[var(--ok)]" title={job.outputs.join('\n')}>→ {job.outputs[job.outputs.length - 1]}</div>}
                        </div>
                        <div className="flex shrink-0 items-center gap-0.5">
                          <button type="button" className="btn btn-ghost btn-sm btn-icon" aria-label="Move up" title={canReorder ? 'Move up' : 'Show all jobs to reorder'} disabled={!up} onClick={() => reorder(job.id, up.id, false)}><ArrowUp size={14} /></button>
                          <button type="button" className="btn btn-ghost btn-sm btn-icon" aria-label="Move down" title={canReorder ? 'Move down' : 'Show all jobs to reorder'} disabled={!down} onClick={() => reorder(job.id, down.id, true)}><ArrowDown size={14} /></button>
                          {CANCELLABLE.includes(st) && active && <button type="button" className="btn btn-ghost btn-sm btn-icon" disabled={busy} aria-label="Cancel this job" title="Cancel this job (the rest continue)" onClick={() => q.cancel(job.id)}><Ban size={14} /></button>}
                          {!active && <button type="button" className="btn btn-ghost btn-sm btn-icon" disabled={busy} aria-label="Duplicate" title="Duplicate" onClick={() => q.duplicate(job.id)}><Copy size={14} /></button>}
                          {FILTERS.failed(st) && <button type="button" className="btn btn-ghost btn-sm btn-icon" disabled={busy} aria-label="Retry" title="Retry" onClick={() => q.retry(job.id)}><RotateCcw size={14} /></button>}
                          {!active && <button type="button" className="btn btn-ghost btn-sm btn-icon" disabled={busy} aria-label="Remove" title="Remove" onClick={() => q.remove(job.id)}><Trash2 size={14} /></button>}
                          <button type="button" className="btn btn-ghost btn-sm btn-icon" aria-label="Job details" aria-pressed={drawerId === job.id} title="Details" onClick={() => setDrawerId((d) => (d === job.id ? '' : job.id))} data-testid="queue-job-details"><PanelRight size={14} /></button>
                        </div>
                      </div>
                      {!active && <RunTelemetry telemetry={job.telemetry} className="mt-1" />}
                      {(active || s.frac > 0) && <div className={`bar mt-2 ${active && s.frac == null ? 'indeterminate' : ''}`}><i style={{ width: `${(s.frac || 0) * 100}%` }} /></div>}
                      {(active || guess != null || (st === 'COMPLETED' && s.elapsed)) && (
                        <div className="mt-1 flex flex-wrap gap-x-3 font-mono text-[10.5px] text-[var(--fg-faint)]" data-testid="queue-job-stats">
                          {active && <span>{s.frac != null ? `${Math.round(s.frac * 100)}%` : 'starting'}</span>}
                          {active && s.done != null && s.total ? <span>{s.done}/{s.total} frames</span> : null}
                          {active && s.fps ? <span>{s.fps.toFixed(1)} fps</span> : null}
                          {active && s.eta != null ? <span>ETA {clock(s.eta)}</span> : null}
                          {guess != null && <span title="Estimated from the speed of jobs that already ran">≈ {dur(guess)}</span>}
                          {st === 'COMPLETED' && s.elapsed ? <span>took {dur(s.elapsed)}{frames ? ` · ${(frames / s.elapsed).toFixed(1)} fps` : ''}</span> : null}
                        </div>
                      )}
                    </li>
                  );
                })}
              </ol>
            </>
          )}
        </Panel>

        <div className="flex flex-col gap-3">
          <Panel title="Add">
            <div className="text-[12.5px] text-[var(--fg-dim)]">
              Queues what the Studio is set up to do now: <b className="text-white">{studio.sources[studio.selectedSource] ? currentSources : 'no source'}</b> → <b className="text-white">{studio.targets[studio.selectedTarget]?.name || 'no target'}</b>
            </div>
            {why && <div className="mt-2 text-[12px] text-[var(--warn)]">{why}</div>}
            <button type="button" className="btn mt-3 w-full" disabled={!!why || busy} data-testid="batch-add-current"
              onClick={async () => { const job = buildQueueJob(studio); if (await q.add(job)) notify(`Queued “${job.target_name}”`); }}>
              <ListPlus size={15} /> Add current setup
            </button>
            <button type="button" className="btn btn-ghost mt-2 w-full" disabled={everyBlocked} data-testid="batch-add-every"
              title={everyTitle} onClick={queueEvery}>
              <Layers size={15} /> Queue every target ({studio.targets.length})
            </button>
            <div className="mt-2 flex items-center gap-2">
              <button type="button" className="btn btn-ghost flex-1" disabled={!!splitWhy || busy} data-testid="batch-split"
                title={splitWhy || 'Render the In to Out range as several queued parts that join into one video'} onClick={queueSplit}>
                <Scissors size={14} /> Split into parts
              </button>
              <label className="sr-only" htmlFor="batch-split-count">Number of parts</label>
              <input id="batch-split-count" type="number" min={2} max={MAX_SPLIT} value={parts} data-testid="batch-split-count"
                className="input !w-16 text-center" onChange={(e) => setParts(Math.min(MAX_SPLIT, Math.max(2, Math.round(Number(e.target.value) || 2))))} />
            </div>
            {studio.settings?.selected_enhancer === 'UltraMax' && (
              <div className="mt-3 flex items-center justify-between gap-2 rounded-xl border border-[var(--rule)] bg-black/25 px-2.5 py-2 text-[11.5px] text-[var(--fg-dim)]">
                <span>UltraMax Realism uses Studio pipeline settings.</span>
                <a className="shrink-0 font-medium text-[var(--accent-2)] hover:underline" href="#/studio">Edit in Studio</a>
              </div>
            )}
          </Panel>
          <Panel title="Totals">
            <div className="grid grid-cols-2 gap-2">
              {[['Queued', (counts.QUEUED || 0) + (counts.RECOVERABLE || 0), 'var(--fg)'], ['Running', ACTIVE_STATES.reduce((a, s) => a + (counts[s] || 0), 0), 'var(--accent-2)'],
                ['Done', counts.COMPLETED || 0, 'var(--ok)'], ['Failed', (counts.FAILED || 0) + (counts.INTERRUPTED || 0), 'var(--danger)']].map(([k, v, c]) => (
                <div key={k} className="rounded-xl border border-[var(--rule)] bg-black/40 p-2.5">
                  <div className="text-[11px] font-medium text-[var(--fg-faint)]">{k}</div>
                  <div className="text-2xl font-semibold" style={{ color: c }}><NumberTicker value={v} /></div>
                </div>
              ))}
            </div>
            {fraction != null && (
              <div className="mt-3" data-testid="queue-progress">
                <div className="flex items-baseline justify-between text-[11.5px]"><span className="text-[var(--fg-faint)]">Whole queue</span><span className="font-mono text-[var(--fg-dim)]">{Math.round(fraction * 100)}%</span></div>
                <div className="bar mt-1"><i style={{ width: `${fraction * 100}%` }} /></div>
                {eta.waiting > 0 && <div className="mt-1 font-mono text-[11px] text-[var(--fg-dim)]">{eta.seconds > 0 ? `${eta.unknown ? 'at least ' : 'about '}${dur(eta.seconds)} left` : 'time left unknown yet'}</div>}
              </div>
            )}
            <div className="mt-2 text-[11.5px] text-[var(--fg-faint)]">{q.running ? (q.paused ? 'Queue paused.' : 'Queue running.') : 'Queue idle.'}{processing && !q.running ? ' A render is in progress.' : ''} Queue pause holds the batch between jobs; the render's own Pause (top bar) holds the current frame.</div>
          </Panel>
          <Segments running={!!q.running} />
        </div>
      </div>
    </SplitPane>
  );
}
