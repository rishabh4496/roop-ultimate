// The render queue: what waits, what runs, and what was cut short.
import { useEffect, useRef, useState } from 'react';
import { useOrphanSegments, useProjects, useSegments } from '@state/queries';

import { askClear, jobName } from '../batch/queue';
import { JobDetails } from '../batch/JobDetails';
import { ProjectDetails, ProjectsPane } from '../batch/Projects';
import { wasStopped } from '../batch/projectRules';
import { QueuePane } from '../batch/QueuePane';
import { IntakeBar, RunStrip, useIntake } from '../batch/RunStrip';
import { SplitRenders } from '../batch/SplitRenders';
import { useQueue } from '../engine';
import { useRun } from '../engine/run';
import { useCommands, useShortcuts, type Command, type ShortcutGroup } from '../shell/commands';
import { go, useRoute } from '../shell/router';
import { Tabs } from '../ui';
import { Bench, type Side } from './desk';
import '../batch/batch.css';

type Tab = 'queue' | 'split' | 'projects';
const SHORTCUTS: ShortcutGroup[] = [{ title: 'Batch', note: 'With a job focused', items: [{ keys: ['Alt', '↑'], label: 'Move it up' }, { keys: ['Alt', '↓'], label: 'Move it down' }] }];

export default function Batch() {
  const q = useQueue();
  const now = useRef(q);
  useEffect(() => { now.current = q; });
  const read = () => now.current;
  const { query } = useRoute();
  const tab: Tab = query.tab === 'split' || query.tab === 'projects' ? query.tab : 'queue';
  const [open, setOpen] = useState('');
  const intake = useIntake(q);
  const processing = useRun((r) => r.progress.processing);
  const projects = useProjects().data ?? [];
  const groups = useSegments().data ?? [];
  const orphans = useOrphanSegments().data ?? [];
  const job = q.jobs.find((j) => j.id === open);
  const project = projects.find((p) => p.id === open);
  const close = () => setOpen('');
  const side: Side | null = tab === 'queue' && job ? { title: jobName(job), padded: false, body: <JobDetails key={job.id} job={job} q={q} read={read} onClose={close} /> }
    : tab === 'projects' && project ? { title: project.name || project.id, padded: false, body: <ProjectDetails key={project.id} project={project} /> } : null;
  const commands: Command[] = [
    { id: 'batch.start', label: 'Start the queue', group: 'Batch', run: () => { void useRun.getState().start(); }, disabled: q.running || processing ? 'A render is running' : q.pending.length ? undefined : 'Nothing is waiting' },
    { id: 'batch.add', label: 'Add the Studio’s setup to the queue', group: 'Batch', run: () => { void intake.add(); }, disabled: intake.why ?? undefined },
    { id: 'batch.every', label: 'Add every clip to the queue', group: 'Batch', run: () => { void intake.every(); }, disabled: intake.whyEvery ?? undefined },
    { id: 'batch.retry', label: 'Retry every failed job', group: 'Batch', run: () => { void q.retry(); }, disabled: q.retryable.length ? undefined : 'No job failed' },
    { id: 'batch.clear', label: 'Clear the queue', group: 'Batch', run: () => askClear(read), disabled: q.running ? 'Stop the queue first' : q.jobs.length ? undefined : 'It is empty' },
    { id: 'batch.split', label: 'Show split renders', group: 'Batch', run: () => go('batch', { tab: 'split' }) },
    { id: 'batch.projects', label: 'Show saved projects', group: 'Batch', run: () => go('batch', { tab: 'projects' }) },
  ];
  useCommands(commands);
  useShortcuts(SHORTCUTS);
  return (
    <div className="flex h-full min-h-0 flex-col bg-panel max-md:h-auto max-md:min-h-full">
      <h1 className="sr-only">Batch</h1>
      <RunStrip q={q} onClear={() => askClear(read)} />
      <IntakeBar intake={intake} />
      <Bench id="batch" side={side} onClose={close}>
        <Tabs label="Batch" className="@container flex-1 max-md:min-h-[420px]" value={tab} onChange={(id) => { setOpen(''); go('batch', id === 'queue' ? {} : { tab: id }); }}
          tabs={[{ id: 'queue', label: 'Queue', count: q.jobs.length }, { id: 'split', label: 'Split renders', count: groups.length + (orphans.length ? 1 : 0) }, { id: 'projects', label: 'Saved projects', count: projects.filter(wasStopped).length || undefined }]}>
          {tab === 'queue' && <QueuePane q={q} read={read} openId={open} onOpen={setOpen} onAdd={{ run: () => { void intake.add(); }, why: intake.why }} />}
          {tab === 'split' && <SplitRenders running={q.running || processing} />}
          {tab === 'projects' && <ProjectsPane openId={open} onOpen={setOpen} />}
        </Tabs>
      </Bench>
    </div>
  );
}
