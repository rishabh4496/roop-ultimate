// The queue as a table: one 48 px row per job, dragged or moved by key into order, with bulk actions once something is ticked.
import { useState, type KeyboardEvent } from 'react';
import { ArrowDown, ArrowUp, Ban, Copy, EllipsisVertical, GripVertical, Layers, RotateCcw, Trash2 } from 'lucide-react';
import { notify } from '@state/notices';
import { jobState, messageOf, QUEUE_STATE_LABEL, type Queue, type QueueJob } from '../engine';
import { CANCELLABLE, FILTERS, jobFrames, jobSources, jobStats, queueEta, type JobFilter } from '../engine/models/batchModel';
import { baseName, clock, dur } from '../engine/models/format';
import { oneOf, usePref } from '../engine/models/prefs';
import { useSelection } from '../engine/models/selection';
import { useRun } from '../engine/run';
import { useStudio } from '../engine/studio';
import { Button, CheckBox, Empty, ErrorState, IconButton, Menu, Segmented, Tally, VirtualList, type MenuItem } from '../ui';
import { canRetry, isActive, jobName, movedOrder, neighbour, removeJobs, tallyOf } from './queue';

const NAMES: Record<JobFilter, string> = { all: 'All', queued: 'Waiting', running: 'Running', done: 'Done', failed: 'Failed' };
const SHOWN = Object.keys(NAMES) as JobFilter[];

export function QueuePane({ q, read, openId, onOpen, onAdd }: { q: Queue; read: () => Queue; openId: string; onOpen: (id: string) => void; onAdd: { run: () => void; why: string | null } }) {
  const targets = useStudio((s) => s.targets);
  const { online } = useRun();
  const [filter, setFilter] = usePref<JobFilter>('batch.filter', 'all', oneOf(...SHOWN));
  const [drag, setDrag] = useState<string | null>(null);
  const [over, setOver] = useState<{ id: string; after: boolean } | null>(null);
  const [working, setWorking] = useState(false);
  const { jobs } = q;
  const shown = jobs.filter((j) => FILTERS[filter](jobState(j)));
  const sel = useSelection(shown.map((j) => j.id));
  const picked = shown.filter((j) => sel.has(j.id));
  const busy = working || q.busy;
  const { estimates } = queueEta(jobs, targets);
  const whyFixed = filter !== 'all' ? 'Show all jobs to change the order' : busy ? 'Wait for the engine' : null;

  const move = (from: string, to: string, after: boolean) => {
    const ids = whyFixed ? null : movedOrder(jobs, from, to, after);
    if (ids) void q.reorder(ids);
  };
  const each = (list: readonly QueueJob[], act: (id: string) => Promise<unknown>, done: string) => {
    setWorking(true);
    void (async () => {
      let n = 0;
      for (const { id } of list) if (await act(id)) n += 1;
      if (n) notify(`${done} ${n === list.length ? n : `${n} of ${list.length}`} job${list.length === 1 ? '' : 's'}`, n === list.length ? 'success' : 'warn');
    })().catch((error: unknown) => notify(messageOf(error), 'error')).finally(() => setWorking(false));
  };
  const actionsOf = (job: QueueJob): (MenuItem | '-')[] => {
    const active = isActive(job);
    const [up, down] = [neighbour(jobs, job.id, -1), neighbour(jobs, job.id, 1)];
    return [
      { label: 'Move up', icon: ArrowUp, hint: 'Alt ↑', disabled: active || !!whyFixed || !up, why: active ? 'It is running' : whyFixed ?? 'It is first', onSelect: () => { if (up) move(job.id, up.id, false); } },
      { label: 'Move down', icon: ArrowDown, hint: 'Alt ↓', disabled: active || !!whyFixed || !down, why: active ? 'It is running' : whyFixed ?? 'It is last', onSelect: () => { if (down) move(job.id, down.id, true); } },
      '-',
      { label: 'Duplicate', icon: Copy, onSelect: () => { void q.duplicate(job.id); } },
      ...(canRetry(job) ? [{ label: 'Retry', icon: RotateCcw, onSelect: () => { void q.retry(job.id); } }] : []),
      ...(CANCELLABLE.includes(jobState(job)) ? [{ label: 'Cancel job', icon: Ban, onSelect: () => { void q.cancel(job.id); } }] : []),
      { label: 'Remove', icon: Trash2, danger: true, disabled: active, why: 'Cancel it first', onSelect: () => { void removeJobs([job], read, () => {}); } },
    ];
  };

  if (!jobs.length) {
    return online
      ? <Empty title="The queue is empty" icon={Layers} action={<Button disabled={!!onAdd.why} why={onAdd.why} onClick={onAdd.run}>Add what the Studio is set to</Button>}>Queue several clips here and render them one after another, unattended.</Empty>
      : <ErrorState title="The queue could not be read" error="The engine does not answer. The jobs are kept on its side and come back with it." onRetry={() => { void q.refresh(); }} />;
  }
  const [cancellable, retryable, removable] = [picked.filter((j) => CANCELLABLE.includes(jobState(j))), picked.filter(canRetry), picked.filter((j) => !isActive(j))];
  return (
    <div className="flex h-full min-h-0 flex-col">
      <div className="toolbar">
        <CheckBox label={<span className="sr-only">Select every job shown</span>} checked={sel.allSelected} indeterminate={sel.count > 0 && !sel.allSelected} onChange={(on) => (on ? sel.all() : sel.clear())} />
        <Segmented label="Show" hideLabel className="max-w-full overflow-x-auto" value={filter} onChange={setFilter} options={SHOWN.map((v) => ({ value: v, label: `${NAMES[v]} ${jobs.filter((j) => FILTERS[v](jobState(j))).length}` }))} />
        {sel.count > 0 && (
          <div className="ml-auto flex flex-wrap items-center gap-1" role="group" aria-label="Selected jobs">
            <span className="count">{sel.count} selected</span>
            <Button size="sm" variant="quiet" icon={Copy} busy={busy} onClick={() => { void each(picked, q.duplicate, 'Duplicated'); }}>Duplicate</Button>
            <Button size="sm" variant="quiet" icon={RotateCcw} busy={busy} disabled={!retryable.length} why="None of them failed or was stopped" onClick={() => { void each(retryable, q.retry, 'Put back'); }}>Retry</Button>
            <Button size="sm" variant="quiet" icon={Ban} busy={busy} disabled={!cancellable.length} why="They have all ended" onClick={() => { void each(cancellable, q.cancel, 'Asked to cancel'); }}>Cancel jobs</Button>
            <Button size="sm" variant="quiet" icon={Trash2} busy={busy} disabled={!removable.length} why="They are running" onClick={() => { void removeJobs(removable, read, sel.clear); }}>Remove</Button>
          </div>
        )}
      </div>
      {!shown.length && <Empty title={`No ${NAMES[filter].toLowerCase()} jobs`} action={<Button onClick={() => setFilter('all')}>Show all</Button>} />}
      {shown.length > 0 && (
        <div className="jobs flex min-h-0 flex-1 flex-col">
          <div className="roll-head" aria-hidden="true"><span /><span className="num count">No.</span><span>Job</span><span>State</span><span className="num job-frames">Frames</span><span className="num job-fps">Speed</span><span className="num job-time">Time</span><span /></div>
          <VirtualList label="Jobs" className="flex-1" items={shown} getKey={(j) => j.id} rowHeight={52} render={(job) => {
            const s = jobStats(job);
            const active = isActive(job);
            const guess = estimates.get(job.id);
            const frames = jobFrames(job, targets);
            const place = drag && drag !== job.id && over?.id === job.id ? (over.after ? 'after' : 'before') : undefined;
            const keys = (e: KeyboardEvent) => {
              const dir = e.altKey ? ({ ArrowUp: -1, ArrowDown: 1 } as const)[e.key] : undefined;
              if (!dir) return;
              e.preventDefault();
              const next = neighbour(jobs, job.id, dir);
              if (next) move(job.id, next.id, dir === 1);
            };
            return (
              <div className="roll-row" data-open={openId === job.id || undefined} data-picked={sel.has(job.id) || undefined} data-place={place} draggable={!whyFixed && !active}
                onDragStart={(e) => { setDrag(job.id); e.dataTransfer.effectAllowed = 'move'; e.dataTransfer.setData('text/plain', job.id); }}
                onDragEnd={() => { setDrag(null); setOver(null); }}
                onDragOver={(e) => {
                  if (!drag || active) return;
                  e.preventDefault();
                  const box = e.currentTarget.getBoundingClientRect();
                  const after = e.clientY > box.top + box.height / 2;
                  if (over?.id !== job.id || over.after !== after) setOver({ id: job.id, after });
                }}
                onDrop={(e) => { e.preventDefault(); if (drag && over) move(drag, over.id, over.after); setDrag(null); setOver(null); }}>
                <span className="flex items-center gap-2">
                  <label className="tick"><input type="checkbox" aria-label={`Select ${jobName(job)}`} checked={sel.has(job.id)} onChange={() => {}} onClick={(event) => { event.stopPropagation(); sel.toggle(job.id, { shift: event.shiftKey }); }} /><span className="sr-only">Select {jobName(job)}</span></label>
                  <GripVertical aria-hidden="true" className={active || whyFixed ? 'invisible' : 'text-text-3'} />
                </span>
                <span className="count num">{jobs.indexOf(job) + 1}</span>
                <button type="button" className="roll-open" aria-pressed={openId === job.id} onClick={() => onOpen(openId === job.id ? '' : job.id)} onKeyDown={keys}>
                  <span className="font-medium">{jobName(job)}</span>
                  <span>{jobSources(job).short} onto {job.target_name ?? 'its clip'}{job.segment ? `, part ${job.segment.index} of ${job.segment.count}` : ''}</span>
                </button>
                <span className="job-state">
                  <Tally state={tallyOf(s.st)}>{QUEUE_STATE_LABEL[s.st] ?? s.st.toLowerCase()}</Tally>
                  {active && <progress max={1} value={s.frac ?? undefined} aria-label={`Progress of ${jobName(job)}`} />}
                  {!active && job.error && <span className="note truncate text-program" title={job.error}>{job.error}</span>}
                  {!active && !job.error && !!job.outputs?.length && <span className="note truncate" title={job.outputs.join('\n')}>{baseName(job.outputs.at(-1))}</span>}
                </span>
                <span className="figures num job-frames">{active && s.done != null && s.total ? `${s.done.toLocaleString()} / ${s.total.toLocaleString()}` : job.frame_start ? `${job.frame_start} – ${job.frame_end ?? 'end'}` : frames ? frames.toLocaleString() : ''}</span>
                <span className="figures num job-fps">{active && s.fps ? `${s.fps.toFixed(1)} fps` : s.st === 'COMPLETED' && s.elapsed && frames ? `${(frames / s.elapsed).toFixed(1)} fps` : ''}</span>
                <span className="figures num job-time" title={guess != null ? 'From the speed of jobs that already ran' : undefined}>{active && s.eta != null ? `${clock(s.eta)} left` : guess != null ? `about ${dur(guess)}` : s.st === 'COMPLETED' && s.elapsed ? dur(s.elapsed) : ''}</span>
                <span className="flex justify-end">
                  {canRetry(job) && <IconButton icon={RotateCcw} size="sm" label={`Retry ${jobName(job)}`} busy={busy} onClick={() => { void q.retry(job.id); }} />}
                  {active && <IconButton icon={Ban} size="sm" label={`Cancel ${jobName(job)}. The others go on`} disabled={!CANCELLABLE.includes(s.st)} why="It is already ending" onClick={() => { void q.cancel(job.id); }} />}
                  <Menu label={`Actions for ${jobName(job)}`} trigger={(t) => <IconButton {...t} icon={EllipsisVertical} size="sm" label={`Actions for ${jobName(job)}`} />} items={actionsOf(job)} />
                </span>
              </div>
            );
          }} />
        </div>
      )}
    </div>
  );
}
