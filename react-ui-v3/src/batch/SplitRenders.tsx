// A long clip rendered in parts. A bad part is rendered again on its own; when every part is there they are joined into one file.
import { useState } from 'react';
import { Combine, Download, Puzzle, RotateCcw, Trash2 } from 'lucide-react';
import { useMutation, useQueryClient } from '@tanstack/react-query';
import { askFirst } from '@state/ask';
import { notify } from '@state/notices';
import { keys, useOrphanSegments, useSegments, writes } from '@state/queries';
import { canRerender, groupSummary, joinDisabledReason, messageOf, verifyLabel, wornPill, type OrphanSegments, type Segment, type SegmentGroup } from '../engine';
import { confirmAuthorization } from '../engine/consent';
import { ago, bytes } from '../engine/models/format';
import { Button, Empty, ErrorState, Section, Skeleton, Tally, type TallyState } from '../ui';

const LIGHT: Record<string, TallyState> = { queued: 'idle', rendering: 'program', completed: 'ready', failed: 'program' };

function Group({ group, running }: { group: SegmentGroup; running: boolean }) {
  const [open, setOpen] = useState<number | null>(null);
  const again = useMutation(writes.rerenderSegment);
  const join = useMutation(writes.joinSegments);
  const part = group.segments.find((s) => s.index === open);
  const verify = verifyLabel(group.joined?.result?.verify);
  const blocked = joinDisabledReason(group, join.isPending);
  const rerender = async (s: Segment) => {
    const scope = `${group.target_name}, part ${s.index} of ${group.count}: frames ${s.start_frame} to ${s.end_frame}. It replaces ${s.name} when it is done; the other parts are not touched.`;
    if (!await confirmAuthorization(`rendering part ${s.index} again`, [scope])) return;
    // While the queue runs the part waits its turn; otherwise it starts at once.
    again.mutate({ id: s.job_id, start: !running, consent_attested: true }, {
      onSuccess: () => notify(running ? `Part ${s.index} is queued again` : `Rendering part ${s.index} again`),
      onError: (e) => notify(messageOf(e), 'error'),
    });
  };
  const joinAll = () => {
    const run = () => join.mutate(group.group, {
      onSuccess: (r) => (r.ok === false ? notify(r.error || 'The parts could not be joined', 'error') : notify(`Joined into “${r.name}”`)),
      onError: (e) => notify(messageOf(e), 'error'),
    });
    if (group.joined?.exists) {
      askFirst({
        title: `Replace “${group.joined.name}”?`,
        facts: ['Joining again overwrites the existing joined output file for this clip.', 'The individual rendered parts stay in place.'],
        verb: 'Join and replace',
        safe: false,
        digest: () => `${group.group}:${group.joined?.name ?? ''}`,
        run: async () => { run(); },
      });
      return;
    }
    run();
  };
  return (
    <Section title={group.target_name || group.group} aside={<span className="count">{groupSummary(group)}</span>}>
      <div className="parts flex-wrap" role="group" aria-label={`Parts of ${group.target_name}`}>
        {group.segments.map((s) => {
          const worn = wornPill(s);
          return (
            <button key={s.job_id} type="button" className="part" style={{ flexGrow: Math.max(1, s.frames) }} aria-pressed={open === s.index} onClick={() => setOpen(open === s.index ? null : s.index)}>
              <span className="figures">{s.index}</span>
              <Tally state={LIGHT[worn.key] ?? 'idle'}>{worn.label}{worn.key === 'rendering' && s.fraction > 0 ? ` ${Math.round(s.fraction * 100)}%` : ''}</Tally>
            </button>
          );
        })}
      </div>
      {part && (
        <div className="flex flex-wrap items-center gap-2">
          <p className="figures m-0 min-w-0 flex-1 basis-60 truncate" title={part.name}>{part.name}, frames {part.start_frame} – {part.end_frame}{part.exists ? `, ${bytes(part.bytes)}` : ''}</p>
          <Button size="sm" icon={RotateCcw} busy={again.isPending} disabled={!canRerender(part)} why="It has to finish or fail first" onClick={() => { void rerender(part); }}>Render part {part.index} again</Button>
          {(wornPill(part).note || part.error) && <p className="wrong w-full">{wornPill(part).note || part.error}</p>}
        </div>
      )}
      <div className="flex flex-wrap items-center gap-2">
        <Button icon={Combine} busy={join.isPending} disabled={!!blocked} why={blocked} onClick={joinAll}>{group.joined?.exists ? 'Join again' : 'Join parts'}</Button>
        {blocked && !join.isPending && <p className="note min-w-0 flex-1">{blocked}</p>}
        {group.joined?.exists && group.joined.url && <a className="push" data-variant="quiet" href={group.joined.url} download><Download aria-hidden="true" />{group.joined.name}</a>}
        {verify && <Tally state={verify.ok === null ? 'idle' : verify.ok ? 'ready' : 'program'}>{verify.text}</Tally>}
      </div>
      {join.data?.ok === false && <p className="wrong" role="alert">{join.data.error}</p>}
    </Section>
  );
}

function Leftovers({ rows }: { rows: OrphanSegments[] }) {
  const client = useQueryClient();
  const remove = useMutation(writes.deleteOrphans);
  const total = rows.reduce((n, r) => n + (r.bytes || 0), 0);
  const ask = () => askFirst({
    title: `Delete ${rows.length} leftover folder${rows.length === 1 ? '' : 's'} of parts?`,
    facts: [`${bytes(total)} on disk`, 'Their renders are no longer in the queue, so the app cannot join them any more', 'This cannot be undone'],
    verb: 'Delete parts',
    digest: () => JSON.stringify((client.getQueryData<OrphanSegments[]>(keys.orphans) ?? []).map((r) => [r.name, r.bytes, r.files])),
    run: async () => {
      const r = await remove.mutateAsync(rows.map((x) => x.name));
      if (r.failed?.length) throw new Error(`${r.failed.length} still in use: ${r.failed.join(', ')}`);
      notify(`Deleted ${r.removed.length} folder${r.removed.length === 1 ? '' : 's'} of parts`);
    },
  });
  return (
    <Section title="Leftover parts" aside={<span className="count">{bytes(total)}</span>}>
      <p className="note">Parts on disk whose split render was removed from the queue. Nothing in the app can use them.</p>
      <table className="ledger">
        <thead><tr><th scope="col">Folder</th><th scope="col" data-num>Files</th><th scope="col" data-num>Size</th><th scope="col">Written</th></tr></thead>
        <tbody>{rows.map((r) => <tr key={r.name}><td className="figures">{r.name}</td><td className="figures" data-num>{r.files}</td><td className="figures" data-num>{bytes(r.bytes)}</td><td>{ago(r.modified)}</td></tr>)}</tbody>
      </table>
      <div><Button variant="danger" icon={Trash2} busy={remove.isPending} onClick={ask}>Delete leftover parts</Button></div>
    </Section>
  );
}

export function SplitRenders({ running }: { running: boolean }) {
  const { data: groups, error, refetch, isFetching } = useSegments();
  const orphans = useOrphanSegments();
  if (error && !groups) return <ErrorState title="The split renders could not be read" error={error} retrying={isFetching} onRetry={() => { void refetch(); }} />;
  if (!groups) return <div className="p-3"><Skeleton lines={4} label="Loading the split renders" /></div>;
  return (
    <>
      {groups.map((g) => <Group key={g.group} group={g} running={running} />)}
      {!!orphans.data?.length && <Leftovers rows={orphans.data} />}
      {orphans.error && <p className="wrong p-3">Leftover parts could not be read: {messageOf(orphans.error)}</p>}
      {!groups.length && !orphans.data?.length && <Empty title="No split renders" icon={Puzzle}>Split a long clip into parts above. A part that goes wrong is rendered again on its own, and the parts are joined when they are all done.</Empty>}
    </>
  );
}
