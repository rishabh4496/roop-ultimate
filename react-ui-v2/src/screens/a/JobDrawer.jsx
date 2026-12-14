import React, { useEffect, useState } from 'react';
import { Ban, Check, Copy, ExternalLink, RotateCcw, Trash2, X } from 'lucide-react';
import { ACTIVE_STATES, QUEUE_STATE_LABEL, RETRYABLE_STATES, RUNNABLE_STATES } from '@engine/components/faceswap/useQueue';
import { useRun } from '../../engine/run';
import { CANCELLABLE, jobFrames, jobSources, jobStats, outputHref, payloadSummary } from './batchModel';
import { clock, dur, when } from './format';
import RunTelemetry from './RunTelemetry';

// The Batch job drawer: a job's frozen request (the payload the engine will render with), its timing and
// progress, its outputs, and - for the running job only - the engine's live log tail (/api/progress.log;
// the engine keeps no per-job log, so a finished job has none to show).

const Row = ({ k, children }) => (children == null || children === '' ? null : (
  <div className="flex items-baseline justify-between gap-3 border-b border-[var(--rule)] py-1.5 text-[12px] last:border-0">
    <dt className="shrink-0 text-[var(--fg-faint)]">{k}</dt>
    <dd className="selectable min-w-0 break-all text-right font-mono text-[11.5px] text-[var(--fg)]">{children}</dd>
  </div>
));

function LogTail({ live }) {
  const log = useRun((s) => s.progress.log);
  const lines = (Array.isArray(log) ? log : []).slice(-60).map((l) => (typeof l === 'string' ? l : l?.text || l?.msg || l?.message || JSON.stringify(l)));
  if (!live) return <p className="text-[11.5px] text-[var(--fg-faint)]">The engine keeps one live log, for the job that is rendering. This job is not running.</p>;
  if (!lines.length) return <p className="text-[11.5px] text-[var(--fg-faint)]">No log lines yet.</p>;
  return <pre className="selectable sa-scroll max-h-56 overflow-auto rounded-lg border border-[var(--rule)] bg-black/50 p-2 font-mono text-[10.5px] leading-snug text-[var(--fg-dim)]" data-testid="job-log">{lines.join('\n')}</pre>;
}

export default function JobDrawer({ job, index, targets, current, busy, onClose, onCancel, onRetry, onRemove, onRename }) {
  const s = jobStats(job);
  const editable = RUNNABLE_STATES.includes(s.st);
  const [label, setLabel] = useState(job.label || '');
  useEffect(() => { setLabel(job.label || ''); }, [job.id, job.label]);
  const frames = jobFrames(job, targets);
  const summary = payloadSummary(job.payload);
  const seg = job.segment;
  return (
    <div className="sa-drawer rounded-xl border border-[var(--rule)] bg-black/30 p-3" data-testid="job-drawer">
      <div className="flex items-start gap-2">
        <div className="min-w-0 flex-1">
          <div className="text-[10.5px] font-mono text-[var(--fg-faint)]">job {index + 1} · {job.id}</div>
          <div className="break-all text-[14px] font-semibold text-white">{job.label || job.target_name || 'job'}</div>
          <span className="badge badge-dim mt-1">{QUEUE_STATE_LABEL[s.st] || s.st}</span>
        </div>
        <button type="button" className="btn btn-ghost btn-sm btn-icon" aria-label="Close the job details" onClick={onClose}><X size={14} /></button>
      </div>

      {(s.frac != null || ACTIVE_STATES.includes(s.st)) && (
        <div className="mt-3">
          <div className={`bar ${ACTIVE_STATES.includes(s.st) && s.frac == null ? 'indeterminate' : ''}`}><i style={{ width: `${(s.frac || 0) * 100}%` }} /></div>
          <div className="mt-1 font-mono text-[11px] text-[var(--fg-dim)]">
            {s.frac != null ? `${Math.round(s.frac * 100)}%` : 'starting'}{s.done != null && s.total ? ` · ${s.done}/${s.total} frames` : ''}{s.fps ? ` · ${s.fps.toFixed(1)} fps` : ''}{s.eta != null ? ` · ETA ${clock(s.eta)}` : ''}
          </div>
        </div>
      )}
      {job.error && <div className="mt-2 text-[11.5px] text-[var(--danger)]" role="alert">{job.error}</div>}

      <dl className="mt-3">
        {jobSources(job).people
          ? <Row k="People">{jobSources(job).people.map((x) => `Person ${x.person} → ${x.name || 'untouched'}`).join(' · ')}</Row>
          : <Row k="Source">{job.source_name}</Row>}
        <Row k="Target">{job.target_name}</Row>
        <Row k="Frames">{job.frame_start != null || job.frame_end != null ? `${job.frame_start ?? 0} – ${job.frame_end ?? 'end'}${frames ? ` (${frames})` : ''}` : frames ? `all (${frames})` : null}</Row>
        {seg && <Row k="Split render">slice {seg.index} of {seg.count} · {seg.group}</Row>}
        <Row k="Added">{job.added ? when(job.added) : null}</Row>
        <Row k="Started">{job.started ? when(job.started) : null}</Row>
        <Row k="Finished">{job.finished ? when(job.finished) : null}</Row>
        <Row k="Took">{s.elapsed != null && !ACTIVE_STATES.includes(s.st) ? dur(s.elapsed) : null}</Row>
        <Row k="Project">{job.project_id}</Row>
        <Row k="Request">{job.request_id}</Row>
      </dl>

      <div className="mt-3 flex flex-wrap gap-1.5">
        {CANCELLABLE.includes(s.st) && <button type="button" className="btn btn-sm" disabled={busy} onClick={() => onCancel(job.id)}><Ban size={13} /> Cancel</button>}
        {RETRYABLE_STATES.includes(s.st) && <button type="button" className="btn btn-sm" disabled={busy} onClick={() => onRetry(job.id)}><RotateCcw size={13} /> Retry</button>}
        {!ACTIVE_STATES.includes(s.st) && <button type="button" className="btn btn-danger btn-sm" disabled={busy} onClick={() => onRemove(job.id)}><Trash2 size={13} /> Remove</button>}
      </div>

      {editable && (
        <form className="mt-3" onSubmit={(e) => { e.preventDefault(); if (!busy && label.trim() !== (job.label || '')) onRename(job.id, label.trim()); }}>
          <label className="field-label" htmlFor="job-label">Label</label>
          <div className="flex gap-1.5">
            <input id="job-label" className="input !h-8 text-[12.5px]" value={label} placeholder={job.target_name} onChange={(e) => setLabel(e.target.value)} maxLength={80} />
            <button type="submit" className="btn btn-sm btn-icon" aria-label="Save the label" disabled={busy || label.trim() === (job.label || '')}><Check size={13} /></button>
          </div>
        </form>
      )}

      {job.telemetry && (
        <section className="mt-3" aria-label="Render telemetry">
          <div className="field-label">Render telemetry</div>
          <RunTelemetry telemetry={job.telemetry} />
        </section>
      )}

      {(job.outputs || []).length > 0 && (
        <section className="mt-3" aria-label="Outputs">
          <div className="field-label">Outputs</div>
          <ul className="space-y-1">
            {job.outputs.map((o) => (
              <li key={o} className="flex items-center gap-1 rounded-lg border border-[var(--rule)] bg-black/40 py-0.5 pl-2 pr-0.5 font-mono text-[11px]">
                <span className="min-w-0 flex-1 truncate" title={o}>{String(o).split(/[\\/]/).pop()}</span>
                <a className="btn btn-ghost btn-sm btn-icon !h-6 !w-6" href={outputHref(o)} target="_blank" rel="noreferrer" aria-label={`Open ${o}`}><ExternalLink size={12} /></a>
              </li>
            ))}
          </ul>
        </section>
      )}

      <section className="mt-3" aria-label="Request">
        <div className="field-label">Frozen request <span className="text-[var(--fg-faint)]">({Object.keys(job.payload || {}).length} settings)</span></div>
        {summary.length ? (
          <dl className="rounded-lg border border-[var(--rule)] bg-black/30 px-2">
            {summary.slice(0, 16).map(([k, v]) => <Row key={k} k={k}>{String(v)}</Row>)}
          </dl>
        ) : <p className="text-[11.5px] text-[var(--fg-faint)]">This job carries no settings of its own.</p>}
        <details className="mt-1.5 text-[11px] text-[var(--fg-dim)]">
          <summary className="cursor-pointer">Full payload (JSON)</summary>
          <div className="relative">
            <button type="button" className="btn btn-ghost btn-sm btn-icon absolute right-1 top-1 !h-6 !w-6" aria-label="Copy the payload" onClick={() => navigator.clipboard?.writeText(JSON.stringify(job.payload || {}, null, 2)).catch(() => {})}><Copy size={12} /></button>
            <pre className="selectable sa-scroll mt-1 max-h-60 overflow-auto rounded-lg border border-[var(--rule)] bg-black/50 p-2 font-mono text-[10.5px]">{JSON.stringify(job.payload || {}, null, 2)}</pre>
          </div>
        </details>
      </section>

      <section className="mt-3" aria-label="Log">
        <div className="field-label">Log tail</div>
        <LogTail live={current === job.id} />
      </section>
    </div>
  );
}
