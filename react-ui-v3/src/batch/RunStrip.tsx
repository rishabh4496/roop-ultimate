// The top of the Batch screen: what the queue is doing, how far it is, and the one button that starts it. Under it, what the
// Studio is set up to do now, ready to be queued.
import { useState } from 'react';
import { Eraser, Layers, ListPlus, Pause, Play, RotateCcw, Scissors, Square } from 'lucide-react';
import { notify } from '@state/notices';
import { messageOf, type Queue } from '../engine';
import { jobSources, queueEta, queueFraction } from '../engine/models/batchModel';
import { dur } from '../engine/models/format';
import { usePref } from '../engine/models/prefs';
import { buildQueueJob, MAX_SPLIT, planBlocked, readiness, renderPlan, splitSegmentJobs } from '../engine/payload';
import { useRun } from '../engine/run';
import { currentTarget, isVideoTarget, useStudio } from '../engine/studio';
import { hrefOf } from '../shell/router';
import { Button, Meter, NumberInput, Tally } from '../ui';
import { resumeQueue } from './queue';

export function RunStrip({ q, onClear }: { q: Queue; onClear: () => void }) {
  const targets = useStudio((s) => s.targets);
  const rendering = useRun((r) => r.progress.processing);
  const { busy: starting, start } = useRun();
  const eta = queueEta(q.jobs, targets);
  const fraction = queueFraction(q.jobs);
  const left = !eta.waiting ? '' : eta.seconds > 0 ? `${eta.unknown ? 'At least' : 'About'} ${dur(eta.seconds)} left` : 'Time left not known yet';
  const why = !q.pending.length ? 'Nothing is waiting. Add a job first.' : rendering ? 'A render is already running' : null;
  return (
    <div className="strip">
      <Tally state={q.running ? (q.paused ? 'caution' : 'program') : 'idle'}>{q.running ? (q.paused ? 'Queue paused' : 'Queue running') : rendering ? 'A single render is running' : 'Queue idle'}</Tally>
      <div className="min-w-40 flex-1 basis-60">
        <Meter kind="progress" label={left || 'Whole queue'} value={fraction ?? 0} tone={q.running && !q.paused ? 'program' : 'idle'} text={fraction === null ? 'No jobs' : undefined} />
      </div>
      <span className="count">{q.pending.length} waiting · {q.finished.length} done · {q.retryable.length} stopped or failed</span>
      <div className="flex flex-wrap items-center gap-2">
        {q.retryable.length > 0 && <Button variant="quiet" icon={RotateCcw} busy={q.busy} onClick={() => { void q.retry(); }}>Retry all failed</Button>}
        {q.jobs.length > 0 && <Button variant="quiet" icon={Eraser} disabled={q.running || q.busy} why="Stop the queue first" onClick={onClear}>Clear queue</Button>}
        {q.running && <Button variant="danger" icon={Square} busy={q.busy} tip="Ends the batch. Jobs that have not run stay in the list." onClick={() => { void q.stop(); }}>Stop queue</Button>}
        {q.running && !q.paused && <Button size="lg" icon={Pause} busy={q.busy} tip="Holds between jobs. Pause in the header holds the frame being rendered." onClick={() => { void q.pause(); }}>Pause queue</Button>}
        {q.running && q.paused && <Button variant="key" icon={Play} busy={q.busy} onClick={() => { void resumeQueue(q); }}>Resume queue</Button>}
        {!q.running && <Button variant="key" icon={Play} busy={starting === 'start' || q.busy} disabled={!!why} why={why} onClick={() => { void start(); }}>Start queue</Button>}
      </div>
    </div>
  );
}

export function useIntake(q: Queue) {
  const studio = useStudio();
  const processing = useRun((r) => r.progress.processing);
  const [staging, setStaging] = useState(false);
  const why = readiness(studio);
  const target = currentTarget(studio);
  const clips = studio.targets.length;
  const busy = staging || q.busy;
  const add = async () => {
    const job = buildQueueJob(useStudio.getState());
    if (await q.add(job)) notify(`Queued “${job.target_name}”`);
  };
  // Queuing every clip opens each one in turn, because its people live in the engine's own context for it.
  const every = () => {
    setStaging(true);
    void (async () => {
      const { jobs, mapped, automatic, skipped } = await useStudio.getState().stageEveryTarget();
      if (jobs.length && await q.addMany(jobs)) {
        const parts = [mapped && `${mapped} with ${mapped === 1 ? 'its' : 'their'} own cast`, automatic && `${automatic} automatic`].filter(Boolean);
        notify(`Queued ${jobs.length} clip${jobs.length === 1 ? '' : 's'} (${parts.join(', ')})`);
      }
      if (skipped.length) notify(`Not queued: ${skipped.map((k) => `${k.name}: ${k.why}`).join('; ')}`, 'warn');
    })().catch((error: unknown) => notify(messageOf(error), 'error')).finally(() => setStaging(false));
  };
  const split = async (parts: number) => {
    const state = useStudio.getState();
    const blocked = planBlocked(state, renderPlan(state));
    if (blocked) { notify(blocked, 'error'); return; }
    const jobs = splitSegmentJobs(state, parts);
    if (!jobs.length) { notify('The In to Out range is too short to split', 'warn'); return; }
    if (await q.addMany(jobs)) notify(`Queued ${jobs.length} parts of “${jobs[0].target_name}”. When they are done, join them under Split renders.`);
  };
  return {
    add, every, split, busy, staging, clips, why,
    whyEvery: processing ? 'Wait for the render that is running: this opens each clip in turn' : !studio.sources.length ? 'Add a source face in the Studio first' : clips < 2 ? 'Needs two clips or more in the Studio' : null,
    whySplit: why ?? (isVideoTarget(target) ? null : 'Splitting needs a video'),
    from: studio.sources.length && target ? jobSources({ id: '', ...buildQueueJob(studio) }).short : 'no source face',
    to: target?.name ?? 'no clip',
    ultra: studio.settings?.selected_enhancer === 'UltraMax',
  };
}
type Intake = ReturnType<typeof useIntake>;

export function IntakeBar({ intake }: { intake: Intake }) {
  const [parts, setParts] = usePref('batch.split', 4, (v) => Number.isInteger(v) && (v as number) >= 2 && (v as number) <= MAX_SPLIT);
  const { why, busy } = intake;
  return (
    <div className="strip bg-raised">
      <div className="min-w-0 flex-1 basis-72">
        <p className="m-0 truncate"><span className="text-text-3">Studio now</span> {intake.from} <span className="text-text-3">onto</span> {intake.to}</p>
        {why ? <p className="note">{why}. <a className="link" href={hrefOf('studio')}>Open the Studio</a></p>
          : <p className="note">A job keeps the settings and people it was queued with{intake.ultra && <>. UltraMax reads its own settings from the <a className="link" href={hrefOf('studio')}>Studio</a></>}</p>}
      </div>
      <div className="flex flex-wrap items-center gap-2">
        <Button icon={ListPlus} disabled={!!why} why={why} busy={busy && !intake.staging} onClick={() => { void intake.add(); }}>Add to queue</Button>
        <Button variant="quiet" icon={Layers} disabled={!!intake.whyEvery} why={intake.whyEvery} busy={intake.staging} tip="One job per clip, each with its own people" onClick={() => { void intake.every(); }}>Add every clip</Button>
        <span className="flex items-center gap-1">
          <Button variant="quiet" icon={Scissors} disabled={!!intake.whySplit} why={intake.whySplit} busy={busy && !intake.staging} tip="Render In to Out as parts that join into one video" onClick={() => { void intake.split(parts); }}>Split in</Button>
          <NumberInput label="Number of parts" hideLabel className="w-16" value={parts} min={2} max={MAX_SPLIT} onCommit={setParts} />
        </span>
      </div>
    </div>
  );
}
