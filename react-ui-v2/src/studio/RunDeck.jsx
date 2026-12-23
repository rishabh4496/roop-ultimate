import React, { useState } from 'react';
import { useShallow } from 'zustand/react/shallow';
import { Play, Pause, Square, ListPlus, Loader2, AlertTriangle, Timer, Gauge, Film, Check, Scissors, Clapperboard } from 'lucide-react';
import { useTelemetryStore, selectRenderProgress } from '@engine/store/telemetryStore';
import useQueue from '@engine/components/faceswap/useQueue';
import { useStudio, currentTarget } from '../engine/studio';
import { useRun, outputLabel, outputPath } from '../engine/run';
import { useRunPrefs, setNotifyOptIn } from '../engine/runStats';
import QualityReport from '../ui/QualityReport';
import { readiness, buildQueueJob, clipFxOf, inOutOf, renderPlan, sourceNameAt } from '../engine/payload';
import { NumberTicker } from '../fx/effects';
import { notify, Switch } from '../ui/controls';
import Preflight from './Preflight';
import { RunEstimate, ClipAdvisor } from './Estimate';
import { peopleOf, mappedSource } from './people';
import { Section, Ctl } from './panels/ui';
import OutputControls from './panels/OutputControls';
import { LiveStats, LastRun } from './panels/RunLive';
import { RunMonitor, TimingReportButton, useCollectFrameTiming } from './panels/RunMonitor';

const fmtEta = (ms) => {
  if (!ms || ms < 0) return '—';
  const s = Math.round(ms / 1000);
  const m = Math.floor(s / 60);
  return m >= 60 ? `${Math.floor(m / 60)}h ${m % 60}m` : `${m}m ${String(s % 60).padStart(2, '0')}s`;
};

/** Progress ring: an SVG arc in the accent gradient. */
function Ring({ fraction, still = false, size = 84 }) {
  const r = size / 2 - 6;
  const c = 2 * Math.PI * r;
  const f = fraction == null ? 0.25 : Math.max(0, Math.min(1, fraction));
  return (
    <svg width={size} height={size} className={fraction == null && !still ? 'animate-spin' : ''} style={{ animationDuration: '2.4s' }} aria-hidden="true">
      <defs>
        <linearGradient id="ring-grad" x1="0" x2="1" y1="0" y2="1">
          <stop offset="0" stopColor="var(--accent)" /><stop offset="1" stopColor="var(--accent-2)" />
        </linearGradient>
      </defs>
      <circle cx={size / 2} cy={size / 2} r={r} fill="none" stroke="rgba(255,255,255,.08)" strokeWidth="6" />
      <circle cx={size / 2} cy={size / 2} r={r} fill="none" stroke="url(#ring-grad)" strokeWidth="6" strokeLinecap="round"
        strokeDasharray={`${c * f} ${c}`} transform={`rotate(-90 ${size / 2} ${size / 2})`}
        style={{ transition: 'stroke-dasharray .5s var(--ease)', filter: 'drop-shadow(0 0 6px var(--accent-2))' }} />
    </svg>
  );
}

/** Pause / Resume / Stop for the running render - used by the deck and the top bar. */
export function RunControls({ compact = false }) {
  const p = useRun((r) => r.progress);
  const busy = useRun((r) => r.busy);
  const control = useRun((r) => r.control);
  if (!p.processing) return null;
  const paused = p.paused || p.pause_requested;
  const size = compact ? 'btn-sm' : '';
  return (
    <div className="flex items-center gap-1.5" data-testid={compact ? 'run-controls-compact' : 'run-controls'}>
      {paused ? (
        <button type="button" className={`btn ${size} btn-warn`} onClick={() => control('resume')} disabled={!!busy || p.stop_requested} data-testid="run-resume">
          <Play size={14} /> Resume
        </button>
      ) : (
        <button type="button" className={`btn ${size}`} onClick={() => control('pause')} disabled={!!busy || p.stop_requested} data-testid="run-pause">
          <Pause size={14} /> Pause
        </button>
      )}
      <button type="button" className={`btn ${size} btn-danger`} onClick={() => control('stop')} disabled={!!busy || p.stop_requested} data-testid="run-stop">
        <Square size={13} /> {p.stop_requested ? 'Stopping…' : 'Stop'}
      </button>
    </div>
  );
}

// ── What gets rendered: the In/Out range or the whole clip ──────────────────
// Both are real engine writes (POST /api/target/set_frame, the same call the timeline's In / Out make).
// Choosing "Whole clip" remembers the range it replaced, so "Current range" can put it back.
const rangeBefore = new Map();    // media id -> { a, b }

function RangePicker() {
  const target = useStudio(currentTarget);
  const mediaId = useStudio((s) => s.targetMediaId);
  const [working, setWorking] = useState(false);
  if (!target || (target.frames || 0) <= 1) return null;
  const { a, b, total } = inOutOf(target);
  const whole = a === 1 && b === total;
  const remembered = rangeBefore.get(mediaId);
  const fps = Number(target.fps) > 0 ? Number(target.fps) : 30;
  const frames = b - a + 1;
  const seconds = frames / fps;
  const write = async (from, to) => {
    setWorking(true);
    try { await useStudio.getState().setRange('start', from); await useStudio.getState().setRange('end', to); } finally { setWorking(false); }
  };
  const chooseWhole = () => { if (!whole) { rangeBefore.set(mediaId, { a, b }); write(1, total); } };
  const chooseRange = () => { if (whole && remembered) write(remembered.a, remembered.b); };
  return (
    <Ctl label="Range In Out whole clip">
      <div className="st-range" data-testid="run-range">
        <div className="st-seg" role="radiogroup" aria-label="What to render">
          <button type="button" role="radio" aria-checked={!whole} disabled={working || (whole && !remembered)} onClick={chooseRange}
            title={whole && !remembered ? 'Set In and Out on the timeline (I and O keys) to render only a part' : 'Render only between In and Out'} data-testid="run-range-current"><Scissors size={12} aria-hidden="true" /> Current range</button>
          <button type="button" role="radio" aria-checked={whole} disabled={working} onClick={chooseWhole} title="Render every frame of the clip" data-testid="run-range-whole"><Clapperboard size={12} aria-hidden="true" /> Whole clip</button>
        </div>
        <div className="st-range-text" data-testid="run-range-text">
          Frames <b>{a}–{b}</b> · {frames.toLocaleString()} of {total.toLocaleString()}{whole ? '' : ` (${Math.round((frames / total) * 100)}%)`} · {seconds >= 60 ? `${Math.floor(seconds / 60)}m ${String(Math.round(seconds % 60)).padStart(2, '0')}s` : `${seconds.toFixed(1)}s`} of video
        </div>
      </div>
    </Ctl>
  );
}

// ── The checklist before Start ───────────────────────────────────────────────
function Checklist({ view, target }) {
  const people = peopleOf(view);
  const mode = view.settings?.face_detection_mode;
  const mapped = people.filter((p) => { const m = mappedSource(view, p.id); return m != null && m >= 0; }).length;
  const left = people.filter((p) => mappedSource(view, p.id) === -1).length;
  const { a, b } = inOutOf(target);
  const video = (target?.frames || 0) > 1;
  const st = view.settings || {};
  const swap = mode === 'Selected face' || mode === 'Selected people'
    ? `${mode}${people.length ? ` · ${people.length} ${people.length === 1 ? 'person' : 'people'}${mapped ? `, ${mapped} mapped` : ''}${left ? `, ${left} left` : ''}` : ''}`
    : mode;
  const rows = [
    ['Source', sourceNameAt(view, view.selectedSource), !!view.sources.length],
    ['Target', target?.name, !!target],
    ['Faces', swap, !!mode],
    ['Range', video ? `frames ${a}–${b} (${(b - a + 1).toLocaleString()})` : 'still image', true],
    ['Pipeline', `${st.swap_model || '—'} · ${st.selected_enhancer || 'no restorer'}`, true],
    ['Output', video ? `${st.output_video_format || 'mp4'} · ${st.output_video_codec || '—'} · CRF ${st.video_quality ?? '—'}` : (st.output_image_format || 'png'), true],
  ];
  return (
    <dl className="st-check" aria-label="Before you start" data-testid="run-summary">
      {rows.map(([k, v, ok]) => (
        <div key={k} data-ok={ok ? 'true' : 'false'}>
          <dt>{ok ? <Check size={11} aria-hidden="true" /> : <AlertTriangle size={11} aria-hidden="true" />}{k}</dt>
          <dd title={v || undefined}>{v || 'missing'}</dd>
        </div>
      ))}
    </dl>
  );
}

function NotifyToggle() {
  const on = useRunPrefs((s) => s.notifyDone);
  return (
    <Ctl label="Notify when done">
      <div className="st-notify" data-testid="run-notify">
        <Switch label="Notify when done" hint="A desktop notification when a render ends while this tab is in the background" checked={on}
          onChange={async (v) => {
            const r = await setNotifyOptIn(v);
            if (v && !r.on) notify(r.reason, 'warn');
            else notify(v ? 'You will get a notification when a render ends' : 'Notifications are off', 'info');
          }} />
      </div>
    </Ctl>
  );
}

export default function RunDeck() {
  const view = useStudio(useShallow((s) => ({
    sources: s.sources, sourcesInfo: s.sourcesInfo, selectedSource: s.selectedSource, targets: s.targets, selectedTarget: s.selectedTarget,
    settings: s.settings, targetGroups: s.targetGroups, targetPersonIds: s.targetPersonIds, targetNames: s.targetNames, targetFaces: s.targetFaces,
    targetFacesInfo: s.targetFacesInfo, faceMapping: s.faceMapping, selTargetFace: s.selTargetFace, selectedTargetPersonId: s.selectedTargetPersonId,
    targetMediaId: s.targetMediaId, selectedReferenceFaceId: s.selectedReferenceFaceId,
  })));
  // The plan is only worked out for a clip that has overrides or curves: this runs on every store change.
  const clears = useStudio((s) => {
    if (!s.settings?.clear_output) return false;
    const fx = clipFxOf(s);
    return !(fx.overrides?.length || Object.keys(fx.curves || {}).length) || !renderPlan(s).has;
  });
  const queue = useQueue({ notify });
  const p = useRun((r) => r.progress);
  useCollectFrameTiming(!!p.processing);
  const busy = useRun((r) => r.busy);
  const start = useRun((r) => r.start);
  const fraction = useTelemetryStore((s) => selectRenderProgress(s).fraction);
  const label = useTelemetryStore((s) => selectRenderProgress(s).label);
  const done = useTelemetryStore((s) => selectRenderProgress(s).done);
  const total = useTelemetryStore((s) => selectRenderProgress(s).total);
  const fps = useTelemetryStore((s) => selectRenderProgress(s).fpsNow);
  const etaMs = useTelemetryStore((s) => selectRenderProgress(s).etaMs);
  const online = useRun((r) => r.online);
  const heardAt = useRun((r) => r.heardAt);
  const why = readiness(view);
  const target = view.targets[view.selectedTarget] || null;

  const addToBatch = async () => {
    if (why) { notify(why, 'warn'); return; }
    const job = buildQueueJob(useStudio.getState());
    if (await queue.add(job)) {
      notify(`Queued “${job.target_name}” — open Batch to run the queue`);
    }
  };

  if (p.processing) {
    const paused = p.paused || p.pause_requested;
    const now = !online ? 'no answer' : p.stop_requested ? 'stopping' : p.paused ? 'paused' : p.pause_requested ? 'pausing' : 'live';
    return (
      <Section id="run" title="Render" pinned accent={`${now}${fraction != null ? ` ${Math.round(fraction * 100)}%` : ''}`} beam={now === 'live'} data-testid="run-deck">
        {!online && <div className="st-note st-note-warn mb-2" role="status" data-testid="run-stale">These numbers are old: the engine was last heard at {heardAt ? new Date(heardAt).toLocaleTimeString() : 'an unknown time'}. The render may still be running.</div>}
        <div className="st-run-head">
          <div className="relative grid place-items-center">
            <Ring fraction={fraction} still={now !== 'live'} />
            <span className="absolute font-mono text-[15px] font-semibold text-white">
              {fraction == null ? '…' : <NumberTicker value={fraction * 100} suffix="%" />}
            </span>
          </div>
          <div className="min-w-0 flex-1">
            <div className="truncate text-[15px] font-semibold text-white">{paused ? (p.paused ? 'Paused' : 'Pause requested…') : label || 'Rendering'}</div>
            <div className="mt-0.5 truncate text-[12px] text-[var(--fg-dim)]" title={p.desc}>{p.desc || '…'}</div>
            <div className="mt-2 grid grid-cols-3 gap-2 font-mono text-[11px]">
              <span className="flex items-center gap-1 text-[var(--fg-dim)]" title="Frames done"><Film size={12} /> {done != null ? <><NumberTicker value={done} />/{total}</> : '—'}</span>
              <span className="flex items-center gap-1 text-[var(--fg-dim)]" title="Frames per second right now"><Gauge size={12} /> {fps ? <NumberTicker value={fps} decimals={1} suffix=" fps" /> : '—'}</span>
              <span className="flex items-center gap-1 text-[var(--fg-dim)]" title="Time left"><Timer size={12} /> {fmtEta(etaMs)}</span>
            </div>
          </div>
        </div>
        <div className={`bar mt-3 ${fraction == null ? 'indeterminate' : ''}`} role="progressbar" aria-label="Render progress"
          aria-valuenow={fraction == null ? undefined : Math.round(fraction * 100)} aria-valuetext={label}>
          <i style={{ width: `${(fraction || 0) * 100}%` }} />
        </div>
        <LiveStats />
        <RunMonitor />
        <div className="mt-3 flex flex-wrap items-center justify-between gap-2"><NotifyToggle /><RunControls /></div>
      </Section>
    );
  }

  const range = target && (target.frames || 0) > 1 ? inOutOf(target) : null;
  return (
    <Section id="run" title="Render" data-testid="run-deck">
      {why && !queue.pending.length && (
        <div className="mb-3 flex items-start gap-2 rounded-xl border border-[color-mix(in_oklab,var(--warn)_35%,transparent)] bg-[color-mix(in_oklab,var(--warn)_8%,transparent)] p-2.5 text-[12px] text-[var(--warn)]" data-testid="readiness">
          <AlertTriangle size={14} className="mt-0.5 shrink-0" /> {why}
        </div>
      )}
      {(view.sources.length > 0 || target) && <Checklist view={view} target={target} />}
      <RangePicker />
      {!why && <RunEstimate />}
      {!why && <Preflight />}
      {p.error && !why && <div className="mb-3 rounded-xl border border-[var(--rule-strong)] p-2 text-[12px] text-[var(--danger)]">Last render: {p.error}</div>}
      {/* A batch, and a render cut into pieces, run as queue jobs, and those never empty the folder. */}
      {!why && !queue.pending.length && clears && (
        <div className="st-note st-note-warn mb-3" role="note" data-testid="run-clears">
          <span className="min-w-0 flex-1">Start deletes your earlier renders first: the output folder is emptied.</span>
          <button type="button" className="btn btn-sm" onClick={() => useStudio.getState().setSetting('clear_output', false)}>Keep my files</button>
        </div>
      )}
      <Ctl label="Start render">
        <div className="flex flex-wrap gap-2">
          <button type="button" className="btn btn-primary btn-lg flex-1" onClick={start} disabled={!!busy || queue.busy || queue.running || (!!why && !queue.pending.length)} data-testid="run-start"
            title={range ? `Renders frames ${range.a}–${range.b}` : undefined}>
            {busy === 'start' ? <Loader2 size={16} className="animate-spin" /> : <Play size={16} />}
            {queue.running ? 'Batch running' : queue.pending.length ? `Start batch (${queue.pending.length})` : 'Start render'}
          </button>
          <button type="button" className="btn btn-lg" onClick={addToBatch} disabled={!!why || queue.busy} title="Add this setup to the batch queue" data-testid="run-queue">
            <ListPlus size={16} /> Batch
          </button>
        </div>
      </Ctl>
      <OutputControls />
      <NotifyToggle />
      <div className="flex flex-wrap items-center gap-2"><LastRun /><TimingReportButton /></div>
      {outputLabel(p.output) && <div className="mt-2 truncate font-mono text-[11px] text-[var(--fg-faint)]" title={outputLabel(p.output)}>last output · {outputLabel(p.output)}</div>}
      {outputPath(p.output) && <div className="mt-2"><QualityReport path={outputPath(p.output)} /></div>}
      <Ctl label="Suggest settings"><ClipAdvisor /></Ctl>
    </Section>
  );
}
