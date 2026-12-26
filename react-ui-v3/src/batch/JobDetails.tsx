// One job in full: the request it was frozen with, its times and measurements, its files, and the log while it renders.
import { Ban, Copy, ExternalLink, FolderOpen, RotateCcw, Trash2 } from 'lucide-react';
import { ACTIVE_STATES, labelFor, QUEUE_STATE_LABEL, fmtWithUnit, type Queue, type QueueJob } from '../engine';
import { CANCELLABLE, jobFrames, jobSources, jobStats, outputHref, payloadSummary } from '../engine/models/batchModel';
import { baseName, clock, dur, when } from '../engine/models/format';
import { copyText } from '../engine/models/outputActions';
import { useRun } from '../engine/run';
import { useStudio } from '../engine/studio';
import { openFolderOf } from '../outputs/files';
import { Facts } from '../screens/desk';
import { Button, IconButton, Meter, Section, Tally, TextInput } from '../ui';
import { canRename, canRetry, removeJobs, tallyOf } from './queue';

const figure = (v: unknown, unit = '', digits = 0): string | null => (typeof v === 'number' && Number.isFinite(v) ? `${v.toFixed(digits)}${unit}` : null);

function Log() {
  const log = useRun((s) => s.progress.log);
  const lines = log.slice(-60).map((l) => l.msg ?? '').filter(Boolean);
  return lines.length ? <pre className="log max-h-60">{lines.join('\n')}</pre> : <p className="note">No lines yet</p>;
}

export function JobDetails({ job, q, read, onClose }: { job: QueueJob; q: Queue; read: () => Queue; onClose: () => void }) {
  const targets = useStudio((s) => s.targets);
  const s = jobStats(job);
  const active = ACTIVE_STATES.includes(s.st);
  const frames = jobFrames(job, targets);
  const { short, people } = jobSources(job);
  const summary = payloadSummary(job.payload);
  const json = JSON.stringify(job.payload ?? {}, null, 2);
  const t = job.telemetry ?? {};
  return (
    <>
      <div className="grid gap-3 border-b border-line p-3">
        <div className="flex flex-wrap items-center gap-2">
          <Tally state={tallyOf(s.st)}>{QUEUE_STATE_LABEL[s.st] ?? s.st.toLowerCase()}</Tally>
          <span className="flex-1" />
          {canRetry(job) && <Button size="sm" icon={RotateCcw} busy={q.busy} onClick={() => { void q.retry(job.id); }}>Retry</Button>}
          {CANCELLABLE.includes(s.st) && <Button size="sm" icon={Ban} busy={q.busy} onClick={() => { void q.cancel(job.id); }}>Cancel job</Button>}
          {!active && <Button size="sm" variant="danger" icon={Trash2} busy={q.busy} onClick={() => { void removeJobs([job], read, onClose); }}>Remove</Button>}
        </div>
        {active && <Meter kind="progress" tone="program" label={s.done != null && s.total ? `${s.done.toLocaleString()} of ${s.total.toLocaleString()} frames` : 'Starting'} value={s.frac} text={[s.fps && `${s.fps.toFixed(1)} fps`, s.eta != null && `${clock(s.eta)} left`].filter(Boolean).join(', ')} />}
        {job.error && <p className="wrong" role="alert">{job.error}</p>}
        {canRename(job) && <TextInput label="Name in the queue" value={job.label ?? ''} placeholder={job.target_name} maxLength={80} onCommit={(v) => { if (v.trim() !== (job.label ?? '')) void q.update(job.id, { label: v.trim() }); }} />}
      </div>
      <Section title="Job">
        <Facts rows={[
          ['Source', people ? <ul className="m-0 list-none p-0">{people.map((p) => <li key={p.person}>Person {p.person}: {p.name ?? 'left as is'}</li>)}</ul> : short],
          ['Clip', job.target_name],
          ['Frames', job.frame_start != null || job.frame_end != null ? <span className="figures">{job.frame_start ?? 1} – {job.frame_end ?? 'end'}{frames ? ` (${frames.toLocaleString()})` : ''}</span> : frames ? <span className="figures">all {frames.toLocaleString()}</span> : null],
          ['Split render', job.segment ? `Part ${job.segment.index} of ${job.segment.count}` : null],
          ['Added', when(job.added)], ['Started', when(job.started)], ['Finished', when(job.finished)],
          ['Took', s.elapsed != null && !active ? dur(s.elapsed) : null],
          ['Project', job.project_id && <span className="figures">{job.project_id}</span>],
          ['Job', <span key="id" className="figures">{job.id}</span>],
          ['Request', typeof job.request_id === 'string' ? <span className="figures">{job.request_id}</span> : null],
        ]} />
      </Section>
      {!!job.outputs?.length && (
        <Section title="Files">
          {job.outputs.map((o) => (
            <div key={o} className="flex items-center gap-1">
              <span className="figures min-w-0 flex-1 truncate" title={o}>{baseName(o)}</span>
              <IconButton icon={ExternalLink} size="sm" label={`Open ${baseName(o)}`} onClick={() => window.open(outputHref(o), '_blank', 'noopener')} />
              <IconButton icon={FolderOpen} size="sm" label={`Show ${baseName(o)} in its folder`} onClick={() => { void openFolderOf(o); }} />
            </div>
          ))}
        </Section>
      )}
      {job.telemetry && (
        <Section title="Measured">
          <Facts rows={[['Average speed', figure(t.average_fps, ' fps', 1)], ['Peak video memory', figure(t.peak_vram_gb, ' GB', 1)], ['Dropped frames', figure(t.dropped_frames)], ['Fallbacks', figure(t.fallback_count)]]} />
        </Section>
      )}
      <Section title="Frozen settings" aside={<IconButton icon={Copy} size="sm" label="Copy every setting as JSON" onClick={() => { void copyText(json, 'Copied the settings of the job'); }} />}>
        {summary.length ? <Facts rows={summary.slice(0, 16).map(([k, v]) => [labelFor(k), fmtWithUnit(k, v)] as const)} /> : <p className="note">This job carries no settings of its own</p>}
      </Section>
      <Section title="Everything sent, as JSON" defaultOpen={false}><pre className="log max-h-80">{json}</pre></Section>
      {q.current === job.id && <Section title="Log"><Log /></Section>}
    </>
  );
}
