// Every render keeps a record on disk. One that was cut short is resumed after its last finished part, or loaded into the Studio.
import { useState } from 'react';
import { FolderClock, Play, ShieldCheck, ShieldOff, Trash2, Upload } from 'lucide-react';
import { useMutation, useQueryClient } from '@tanstack/react-query';
import { askFirst } from '@state/ask';
import { notify } from '@state/notices';
import { keys, useProjects, writes, type ProjectAction } from '@state/queries';
import { messageOf, type ProjectSummary } from '../engine';
import { confirmAuthorization } from '../engine/consent';
import { ago, bytes, when } from '../engine/models/format';
import { oneOf, usePref } from '../engine/models/prefs';
import { useRun } from '../engine/run';
import { Facts } from '../screens/desk';
import { Button, Empty, ErrorState, Segmented, Skeleton, Tally, VirtualList, type TallyState } from '../ui';
import { canDiscard, canResume, wasStopped, whyNot } from './projectRules';

const lightOf = (p: ProjectSummary): TallyState => (p.state === 'COMPLETED' ? 'ready' : p.state === 'FAILED' ? 'program' : wasStopped(p) ? 'caution' : 'idle');
const stateOf = (p: ProjectSummary): string => (canResume(p) ? 'Can be resumed' : wasStopped(p) ? 'Cannot be resumed' : p.state.charAt(0) + p.state.slice(1).toLowerCase());

export function ProjectsPane({ openId, onOpen }: { openId: string; onOpen: (id: string) => void }) {
  const { data: projects, error, refetch, isFetching } = useProjects();
  const [filter, setFilter] = usePref<'stopped' | 'all'>('batch.projects', 'stopped', oneOf('stopped', 'all'));
  if (error && !projects) return <ErrorState title="The saved projects could not be read" error={error} retrying={isFetching} onRetry={() => { void refetch(); }} />;
  if (!projects) return <div className="p-3"><Skeleton lines={5} label="Loading the saved projects" /></div>;
  const stopped = projects.filter(wasStopped);
  const shown = filter === 'stopped' ? stopped : projects;
  if (!projects.length) return <Empty title="No saved projects" icon={FolderClock}>Every render keeps a record here. If the app closes in the middle of one, it is resumed from its last finished part.</Empty>;
  return (
    <div className="flex h-full min-h-0 flex-col">
      <div className="toolbar"><Segmented label="Show" hideLabel value={filter} onChange={setFilter} options={[{ value: 'stopped', label: `Cut short ${stopped.length}` }, { value: 'all', label: `All ${projects.length}` }]} /></div>
      {!shown.length && <Empty title="No render was cut short" action={<Button onClick={() => setFilter('all')}>Show all projects</Button>} />}
      {shown.length > 0 && (
        <div className="min-h-0 flex-1">
          <VirtualList label="Saved projects" className="projects" items={shown} getKey={(p) => p.id} rowHeight={52} render={(p) => (
            <div className="roll-row" data-open={openId === p.id || undefined}>
              <button type="button" className="roll-open" aria-pressed={openId === p.id} onClick={() => onOpen(openId === p.id ? '' : p.id)}>
                <span className="font-medium">{p.name || p.id}</span>
                <span>{canResume(p) ? (p.next_frame != null ? `Resumes at frame ${p.next_frame.toLocaleString()}` : 'Starts again from its first frame') : whyNot(p) || `${p.segments} part${p.segments === 1 ? '' : 's'} saved`}</span>
              </button>
              <Tally state={lightOf(p)}>{stateOf(p)}</Tally>
              <span className="count num">{typeof p.updated_at === 'number' ? ago(p.updated_at) : when(p.updated_at)}</span>
            </div>
          )} />
        </div>
      )}
    </div>
  );
}

export function ProjectDetails({ project: p }: { project: ProjectSummary }) {
  const client = useQueryClient();
  const processing = useRun((r) => r.progress.processing);
  const act = useMutation(writes.project);
  const [said, setSaid] = useState<{ id: string; ok: boolean; text: string } | null>(null);
  const name = p.name || p.id;
  const parts = `${p.segments} finished part${p.segments === 1 ? '' : 's'}`;
  const perform = async (action: ProjectAction) => {
    try {
      const r = await act.mutateAsync({ id: p.id, action, ...(action === 'resume' ? { consent_attested: true as const } : {}) });
      const differs = r.warnings?.length ? `Not the same as when it was saved: ${r.warnings.join('; ')}` : '';
      setSaid(differs ? { id: p.id, ok: false, text: differs } : action === 'validate' ? { id: p.id, ok: true, text: 'It can be resumed on this PC' } : null);
      if (action === 'load') notify(`Loaded “${name}” into the Studio`, differs ? 'warn' : 'success');
      if (action === 'resume') notify(`Resumed “${name}”`);
      if (action === 'discard') notify(`Deleted ${r.files ?? 0} parts of “${name}”, ${bytes(r.bytes)}`);
      if (action === 'consent/revoke') notify(`Permission withdrawn for “${name}”`);
    } catch (e) {
      // The engine's own reasons: "cannot be resumed" without why helps nobody.
      setSaid({ id: p.id, ok: false, text: messageOf(e) });
      throw e;
    }
  };
  const quietly = (action: ProjectAction) => { perform(action).catch((e: unknown) => notify(messageOf(e), 'error')); };
  const ask = (action: ProjectAction, title: string, verb: string, facts: string[], safe = false) => askFirst({
    title, verb, facts, safe,
    digest: () => { const now = client.getQueryData<ProjectSummary[]>(keys.projects)?.find((x) => x.id === p.id); return JSON.stringify(now && [now.id, now.state, now.segments, now.next_frame]); },
    blocked: () => (action !== 'consent/revoke' && useRun.getState().progress.processing ? 'A render is running.' : null),
    run: () => perform(action),
  });
  const resume = async () => {
    const goes = p.segments > 0 ? `The ${parts} on disk are kept and the render continues after them` : 'No part was finished before it stopped, so it renders from the start';
    if (await confirmAuthorization(`resuming “${name}”`, [`${goes}. It starts at once, and its source, clip and settings replace the ones in the Studio.`])) quietly('resume');
  };
  const running = processing ? 'A render is running' : null;
  const reason = said?.id === p.id ? said.text : canResume(p) ? '' : whyNot(p);
  return (
    <div className="grid gap-3 p-3">
      <Tally state={lightOf(p)}>{stateOf(p)}</Tally>
      {reason && <p className={said?.ok ? 'm-0' : 'warned'} role="status">{reason}</p>}
      <div className="flex flex-wrap gap-2">
        {canResume(p) && <Button variant="key" icon={Play} busy={act.isPending} disabled={!!running} why={running} onClick={() => { void resume(); }}>Resume render</Button>}
        <Button icon={Upload} busy={act.isPending} disabled={!!running} why={running} onClick={() => ask('load', `Load “${name}” into the Studio?`, 'Load', ['Its media, sources, settings and timeline replace the current ones', 'Nothing renders until you press Start'], true)}>Load into Studio</Button>
        <Button variant="quiet" icon={ShieldCheck} busy={act.isPending} onClick={() => quietly('validate')}>Check</Button>
      </div>
      <Facts rows={[
        ['Updated', p.updated_at ? when(p.updated_at) : null], ['Parts saved', <span key="n" className="figures">{p.segments}</span>],
        ['Finished up to frame', p.safe_frame != null ? <span className="figures">{p.safe_frame.toLocaleString()}</span> : null],
        ['Resumes at frame', p.next_frame != null ? <span className="figures">{p.next_frame.toLocaleString()}</span> : null],
        ['Permission on record', p.permission ? 'Yes' : 'No'], ['Job', p.job_id && <span className="figures">{p.job_id}</span>],
        ['Project', <span key="id" className="figures">{p.id}</span>], ['File', <span key="f" className="figures">{p.project_file}</span>],
      ]} />
      <div className="flex flex-wrap gap-2">
        {canDiscard(p) && <Button variant="danger" size="sm" icon={Trash2} disabled={!!running} why={running} onClick={() => ask('discard', `Delete the finished parts of “${name}”?`, 'Delete parts', [`The ${parts} are removed from disk. This cannot be undone.`, 'The project stays and would render from the start', 'Your sources, the original clip and finished videos are not touched'])}>Delete finished parts</Button>}
        {/* Not held back by a render: withdrawing permission is one way to stop it. */}
        {p.permission && <Button variant="danger" size="sm" icon={ShieldOff} onClick={() => ask('consent/revoke', `Withdraw permission for “${name}”?`, 'Withdraw permission', ['A render of this project that is running is stopped, its queued jobs are turned off, and the live camera stops', 'It cannot be resumed or repaired until you give permission again', 'Videos already made are not deleted'])}>Withdraw permission</Button>}
      </div>
    </div>
  );
}
