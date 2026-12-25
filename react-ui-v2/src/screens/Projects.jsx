import React, { useCallback, useEffect, useRef, useState } from 'react';
import { FolderClock, Play, Trash2, Upload, ShieldCheck, ShieldOff, Loader2, PanelRight, RefreshCw, X } from 'lucide-react';
import { getJSON, postJSON, timeoutFor } from '@engine/api';
import { useStudio } from '../engine/studio';
import { useRun } from '../engine/run';
import { forgetAuthorizations } from '../engine/consent';
import { Panel } from '../fx/effects';
import { notify } from '../ui/controls';
import { askFirst } from '../ui/TwoStep';
import SplitPane from './a/SplitPane';
import { ago, when } from './a/format';

// ── Projects: every render's durable record (app/projects/<id>.json) ──
// The engine writes one on EVERY /api/swap and checkpoints it as each output segment is committed,
// so an interrupted run (app closed, crash, shutdown) leaves a record with a safe frame on disk.
//   Check   - POST /validate: may this record still be resumed on this machine?
//   Load    - POST /load: put its media, sources and settings back into the Studio.
//   Resume  - POST /resume: reload it and continue after its last committed segment.
//   Delete finished parts - POST /discard: remove those segments; the project, its media and finished videos stay.
// Whether a project MAY resume is the server's call (project_checkpoint.validate): a record whose
// provider, precision, models, hardware or inputs moved is not the same render, so Resume is offered
// only on records the server calls recoverable, and its refusal reasons are shown as sent.
// The list is on the left; a project's full record opens in a resizable drawer on the right.

const RESUMABLE = ['PAUSED', 'INTERRUPTED', 'RECOVERABLE'];
const UNFINISHED = [...RESUMABLE, 'FAILED'];
const TONE = {
  PROCESSING: 'var(--accent-2)', PREPARING: 'var(--accent-2)', PAUSED: 'var(--warn)', COMPLETED: 'var(--ok)',
  FAILED: 'var(--danger)', CANCELLED: 'var(--fg-faint)', INTERRUPTED: 'var(--warn)', RECOVERABLE: 'var(--accent-2)', QUEUED: 'var(--fg-faint)',
};

/** Put a loaded project's zones, pins, scene keys, markers, audio choice and blend back on its clip. */
function restoreClip(res) {
  const st = useStudio.getState();
  const { roto, pins, overrides, curves, markers, audio } = res?.clip_fx || {};
  if (res?.clip_fx) {
    st.updateClipFx(() => ({
      roto: roto || [], pins: pins || [], overrides: overrides || [], curves: curves || {}, markers: markers || [], audio: audio || {},
    }));
  }
  if (res?.identity_blend) st.setIdentityBlend(res.identity_blend);
}

function Actions({ p, busy, processing, act }) {
  const canResume = p.recoverable && RESUMABLE.includes(p.state);
  const spin = (kind) => busy === `${kind}:${p.id}`;
  return (
    <>
      <button type="button" className="btn btn-ghost btn-sm" disabled={!!busy} onClick={() => act('validate', p)} data-testid="project-validate">
        {spin('validate') ? <Loader2 size={12} className="animate-spin" /> : <ShieldCheck size={12} />} Check
      </button>
      <button type="button" className="btn btn-sm" disabled={!!busy || processing} onClick={() => act('load', p)} data-testid="project-load">
        {spin('load') ? <Loader2 size={12} className="animate-spin" /> : <Upload size={12} />} Load
      </button>
      {canResume && (
        <button type="button" className="btn btn-primary btn-sm" disabled={!!busy || processing} onClick={() => act('resume', p)} data-testid="project-resume">
          {spin('resume') ? <Loader2 size={12} className="animate-spin" /> : <Play size={12} />} Resume
        </button>
      )}
      {p.segments > 0 && UNFINISHED.includes(p.state) && (
        <button type="button" className="btn btn-ghost btn-sm" disabled={!!busy || processing} onClick={() => act('discard', p)} data-testid="project-discard">
          {spin('discard') ? <Loader2 size={12} className="animate-spin" /> : <Trash2 size={12} />} Delete finished parts
        </button>
      )}
      {p.permission && (
        // Not disabled during a render: withdrawing permission is how you stop one.
        <button type="button" className="btn btn-ghost btn-sm" disabled={!!busy} onClick={() => act('consent/revoke', p)} data-testid="project-withdraw">
          {spin('consent/revoke') ? <Loader2 size={12} className="animate-spin" /> : <ShieldOff size={12} />} Withdraw permission
        </button>
      )}
    </>
  );
}

function Drawer({ p, why, busy, processing, act, onClose }) {
  const field = (k, v) => (v == null || v === '' ? null : (
    <div className="flex items-baseline justify-between gap-3 border-b border-[var(--rule)] py-1.5 last:border-0">
      <dt className="shrink-0 text-[var(--fg-faint)]">{k}</dt><dd className="selectable min-w-0 break-all text-right text-[var(--fg)]">{String(v)}</dd>
    </div>
  ));
  return (
    <div className="sa-drawer rounded-xl border border-[var(--rule)] bg-black/30 p-3" data-testid="project-drawer">
      <div className="flex items-start gap-2">
        <div className="min-w-0 flex-1">
          <div className="break-all text-[13px] font-semibold text-white">{p.name || p.id}</div>
          <span className="badge mt-1" style={{ color: TONE[p.state] || 'var(--fg-dim)' }}>{String(p.state || '').toLowerCase()}</span>
        </div>
        <button type="button" className="btn btn-ghost btn-sm btn-icon" aria-label="Close the project details" onClick={onClose}><X size={14} /></button>
      </div>
      <dl className="mt-2 font-mono text-[11px]">
        {field('Updated', p.updated_at ? `${when(p.updated_at)} (${ago(p.updated_at)})` : null)}
        {field('Segments saved', p.segments ?? 0)}
        {field('Safe to frame', p.safe_frame)}
        {field('Continues at frame', p.next_frame)}
        {field('Can resume', p.recoverable ? 'yes' : 'no')}
        {field('Job', p.job_id)}
        {field('Project id', p.id)}
        {field('Record', p.project_file)}
      </dl>
      {p.error && <div className="mt-2 text-[11.5px] text-[var(--danger)]" role="alert">{p.error}</div>}
      {why && <div className="mt-2 rounded-lg border border-[color-mix(in_oklab,var(--warn)_40%,transparent)] p-2 text-[11.5px] text-[var(--warn)]" data-testid="project-drawer-why">{why}</div>}
      {(p.validation_errors || []).length > 0 && (
        <ul className="mt-2 list-disc pl-4 text-[11.5px] text-[var(--warn)]">{p.validation_errors.map((r) => <li key={r}>{r}</li>)}</ul>
      )}
      <div className="mt-3 flex flex-wrap gap-1.5"><Actions p={p} busy={busy} processing={processing} act={act} /></div>
    </div>
  );
}

export default function Projects() {
  const [list, setList] = useState(null);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState('');
  const [open, setOpen] = useState('');
  const [reasons, setReasons] = useState({});     // id -> server's refusal text
  const [filter, setFilter] = useState('resumable');
  const processing = useRun((r) => r.progress.processing);

  const refresh = useCallback(async () => {
    try { const r = await getJSON('/api/projects', { timeout: 30000 }); setList(Array.isArray(r?.projects) ? r.projects : []); setError(''); }
    catch (e) { setError(e.message); setList((l) => l || []); }
  }, []);
  useEffect(() => { refresh(); }, [refresh]);
  useEffect(() => {
    if (!processing) return undefined;
    const id = setInterval(() => { if (!document.hidden) refresh(); }, 4000);
    return () => clearInterval(id);
  }, [processing, refresh]);

  const now = useRef(list);
  now.current = list;
  const act = (kind, p) => {
    if (kind === 'validate') { perform(kind, p).catch((e) => notify(e.message, 'error')); return; }
    const label = p.name || p.id;
    askFirst({
      ...(kind === 'resume' ? {
        title: `Resume “${label}”?`, verb: 'Resume the render',
        facts: [
          p.segments > 0 ? `The ${p.segments} segment(s) already written stay on disk and the render continues after them.`
            : 'Nothing was committed to disk before it stopped, so its range renders from the start.',
          'The render starts at once and uses the GPU.',
          'The Studio’s current source, target and settings are replaced by this project’s.',
        ],
      } : kind === 'discard' ? {
        title: `Delete the finished parts of “${label}”?`, verb: 'Delete the parts',
        facts: [
          `The ${p.segments} segment(s) already rendered are removed from disk. This cannot be undone.`,
          'The project stays, and would render from the start.',
          'Your source faces, the original video and finished videos are not touched.',
        ],
      } : kind === 'consent/revoke' ? {
        title: `Withdraw permission for “${label}”?`, verb: 'Withdraw permission',
        facts: [
          'A render of this project that is running is stopped, and its queued jobs are turned off. The live camera stops.',
          'It cannot be resumed or repaired unless you give permission again.',
          'Videos already made are not deleted or recalled.',
        ],
      } : {
        title: `Load “${label}” into the Studio?`, verb: 'Load',
        facts: ['Its media, sources, settings and timeline replace the current ones.', 'Nothing renders until you press Start.'],
      }),
      safe: kind !== 'discard' && kind !== 'consent/revoke',
      digest: () => { const q = (now.current || []).find((x) => x.id === p.id); return JSON.stringify(q ? [q.id, q.state, q.segments, q.next_frame] : null); },
      blocked: () => (kind !== 'consent/revoke' && useRun.getState().progress.processing ? 'A render is running.' : null),
      run: () => perform(kind, p),
    });
  };
  const perform = async (kind, p) => {
    const label = p.name || p.id;
    setBusy(`${kind}:${p.id}`);
    // A settings edit still waiting for its debounce would otherwise land on top of the project's values.
    if (kind === 'load' || kind === 'resume') await useStudio.getState().settle();
    const path = `/api/projects/${encodeURIComponent(p.id)}/${kind}`;
    const done = kind === 'consent/revoke' ? `Permission withdrawn for “${label}”` : '';
    try {
      const res = await postJSON(path, {}, { timeout: timeoutFor('POST', path) });
      if (kind === 'consent/revoke') forgetAuthorizations();
      const warnings = Array.isArray(res?.warnings) ? res.warnings : [];
      setReasons((r) => ({ ...r, [p.id]: warnings.join('; ') }));
      if (warnings.length) notify(`Loaded with differences from when it was saved: ${warnings.join('; ')}`, 'warn');
      if (kind === 'discard') notify(`Deleted ${res.files} part(s) of “${label}” (${(res.bytes / 1048576).toFixed(0)} MB)`);
      if (done) notify(done);
      if (kind === 'validate') notify(`“${label}” can be resumed on this machine`);
      if (kind === 'load' || kind === 'resume') {
        // The engine replaced the media, sources and settings: re-read all of them.
        await useStudio.getState().boot().catch(() => {});
        // After the re-read: the clip's tool state is keyed by the media id the engine just assigned.
        if (kind === 'load') restoreClip(res);
        notify(kind === 'load' ? `Loaded “${label}” into the Studio` : `Resumed “${label}”`);
      }
    } catch (e) {
      // A 409 carries the server's own reasons: "cannot resume" without why is not actionable.
      setReasons((r) => ({ ...r, [p.id]: e.message || `${kind} failed` }));
      setOpen(p.id);
      throw new Error(e.message || `${kind} failed`);
    } finally { setBusy(''); refresh(); }
  };

  const projects = list || [];
  const resumable = projects.filter((p) => p.recoverable && RESUMABLE.includes(p.state));
  const shown = filter === 'resumable' ? resumable : projects;
  const selected = projects.find((p) => p.id === open) || null;
  const whyOf = (p) => reasons[p.id] || (p.validation_errors || []).join('; ') || p.error || '';

  // Arrow keys walk the "details" buttons, so the list is usable without a mouse.
  const onListKey = (e) => {
    if (e.key !== 'ArrowDown' && e.key !== 'ArrowUp') return;
    const btns = [...e.currentTarget.querySelectorAll('[data-pj-open]')];
    const i = btns.indexOf(document.activeElement);
    if (i < 0) return;
    e.preventDefault();
    btns[Math.max(0, Math.min(btns.length - 1, i + (e.key === 'ArrowDown' ? 1 : -1)))]?.focus();
  };

  return (
    <Panel title="Projects" accent={list ? `${list.length}` : '…'} data-testid="projects"
      actions={<>
        <div className="flex gap-1" role="tablist" aria-label="Which projects">
          {[['resumable', `Resumable (${resumable.length})`], ['all', 'All']].map(([v, l]) => (
            <button key={v} type="button" role="tab" aria-selected={filter === v} className={`chip !h-7 ${filter === v ? 'on' : ''}`} onClick={() => setFilter(v)} data-testid={`projects-filter-${v}`}>{l}</button>
          ))}
        </div>
        <button type="button" className="btn btn-ghost btn-sm btn-icon" aria-label="Refresh the projects" title="Refresh" onClick={refresh}><RefreshCw size={13} /></button>
      </>}>
      <p className="mb-2 text-[11.5px] text-[var(--fg-dim)]">Every render keeps a checkpointed record. An interrupted one can be resumed after its last saved segment, or loaded back into the Studio.</p>
      {error && (
        <div className="mb-2 flex items-center gap-2 text-[12px] text-[var(--danger)]" role="alert">
          <span className="min-w-0 flex-1 truncate" title={error}>Could not read the projects: {error}</span>
          <button type="button" className="btn btn-sm" onClick={refresh}>Retry</button>
        </div>
      )}
      {list === null ? (
        <div className="space-y-1.5" aria-busy="true" aria-label="Loading the projects">{[0, 1].map((i) => <div key={i} className="tile h-14 animate-pulse" />)}</div>
      ) : (
        <SplitPane id="projects" open={!!selected} defaultSize={320} min={260} max={560} minMain={460} label="Resize the project details" sideLabel="Project details"
          side={selected ? <Drawer p={selected} why={whyOf(selected)} busy={busy} processing={processing} act={act} onClose={() => setOpen('')} /> : null}>
          <div className="max-h-[420px] space-y-1.5 overflow-y-auto pr-1" onKeyDown={onListKey}>
            {shown.map((p) => {
              // RECOVERABLE is the state the engine gives every run it found unfinished at startup; whether it
              // can actually resume is `recoverable` (its checkpoint files may be gone). The badge said
              // "recoverable" on records the server refuses, with the reason hidden until Check.
              const blocked = RESUMABLE.includes(p.state) && !p.recoverable;
              const why = reasons[p.id] || (blocked ? whyOf(p) : '');
              const isOpen = open === p.id;
              return (
                <div key={p.id} className={`rounded-xl border bg-black/25 p-2 ${isOpen ? 'border-[color-mix(in_oklab,var(--accent)_55%,transparent)]' : 'border-[var(--rule)]'}`} data-testid="project">
                  <div className="flex items-center gap-2">
                    <button type="button" className="btn btn-ghost btn-sm btn-icon !h-6 !w-6" data-pj-open aria-pressed={isOpen} aria-label={isOpen ? 'Hide details' : 'Show details'} title="Details" onClick={() => setOpen(isOpen ? '' : p.id)}>
                      <PanelRight size={13} />
                    </button>
                    <FolderClock size={14} className="shrink-0 text-[var(--fg-faint)]" />
                    <span className="min-w-0 flex-1 truncate text-[12.5px] font-semibold text-white" title={p.name || p.id}>{p.name || p.id}</span>
                    <span className="badge shrink-0" style={{ color: blocked ? 'var(--warn)' : (TONE[p.state] || 'var(--fg-dim)') }} data-testid="project-state">{String(p.state || '').toLowerCase()}{blocked ? ' · can’t resume' : ''}</span>
                    <span className="hidden shrink-0 font-mono text-[10.5px] text-[var(--fg-faint)] sm:inline">{ago(p.updated_at)}</span>
                  </div>
                  <div className="mt-1 pl-8 font-mono text-[10.5px] text-[var(--fg-dim)]">{p.segments ?? 0} segment(s) saved{p.safe_frame != null ? ` · safe to frame ${p.safe_frame}` : ''}</div>
                  {why && <div className="mt-1 pl-8 text-[11px] text-[var(--warn)]" data-testid="project-why">{why}</div>}
                  <div className="mt-1.5 flex flex-wrap gap-1.5 pl-8"><Actions p={p} busy={busy} processing={processing} act={act} /></div>
                </div>
              );
            })}
            {!shown.length && (
              <div className="py-5 text-center text-[12px] text-[var(--fg-faint)]">
                {filter !== 'resumable' ? 'No projects yet: one is recorded for every render.'
                  : projects.some((p) => RESUMABLE.includes(p.state)) ? 'Nothing to resume: the interrupted renders can’t be continued (see All for why).'
                    : 'Nothing to resume: no render was interrupted.'}
                {filter === 'resumable' && projects.length > 0 && <> <button type="button" className="underline" onClick={() => setFilter('all')}>Show all {projects.length}</button></>}
              </div>
            )}
          </div>
        </SplitPane>
      )}
    </Panel>
  );
}
