// The render: its live state, and Start / Pause / Resume / Stop.
//
// Two feeds keep it current, as in React UI 1.0: the /ws/telemetry socket (per-frame numbers,
// into 1.0's telemetry store so its progress selectors work unchanged) and a /api/progress poll -
// every 2 s while rendering, every 6 s idle - which also carries the log tail and output, and is
// how this window notices a render it did not start (the batch queue, another window).
import { useCallback, useEffect, useRef } from 'react';
import { create } from 'zustand';
import { notify } from '@state/notices';
import { termLog } from '@state/termFeed';
import { setTransient } from '@state/transientStore';
import { ingestFrame, ingestPipelineStatus } from '../telemetry/TelemetryStream';
import { getJSON, isEngineError, messageOf, postJSON, sendOnce, timeoutFor } from './api';
import {
  clearEngineTelemetry, setDashboardTelemetry, setPipelineTelemetry, setRunTelemetry, usePipelineStatus, usePipelineStatusSocket, useTelemetrySocket,
} from './feeds';
import type { RunTelemetry, TelemetryFrame } from './feeds';
import { RUNNABLE_STATES, jobState } from './legacy';
import type { EngineLogLine, QueueSnapshot } from './legacy';
import { useStudio } from './studio';
import { buildEnginePayload, readiness, renderPlan, planJobs, planBlocked } from './payload';
import { announceRunEnd } from './runStats';
import { acceptSnapshot } from './transactions';
import type { Snapshot } from './transactions';
import { confirmJobs } from './consent';

export { consentScope, confirmAuthorization } from './consent';

// P5A: the newest status accepted so far, from the poll or the socket (the engine numbers both in one
// sequence). One that arrives after a newer one is not merged over fresher state.
let heldSnapshot: Snapshot | null = null;
const isNewest = (status: { snapshot_seq?: number; snapshot_epoch?: number }): boolean => {
  if (!Number.isInteger(status.snapshot_seq)) return true; // older backend without a seq
  const next = acceptSnapshot(heldSnapshot, { seq: status.snapshot_seq, generation: status.snapshot_epoch });
  if (next) heldSnapshot = next;
  return !!next;
};

// Spelled out (not `/api/${action}`) so every endpoint this client calls can be found by name.
export type RunAction = 'pause' | 'resume' | 'stop';
const CONTROL_PATH: Record<RunAction, string> = { pause: '/api/pause', resume: '/api/resume', stop: '/api/stop' };

/** A finished output as /api/progress names it: a path on some engine paths, an object once a render ends. */
export type RunOutput = string | {
  path?: string; kind?: string; version?: string | number; source?: string; url?: string; name?: string; absolute_path?: string; [key: string]: unknown;
};
export interface RunPart { index: number; first: number; last: number; bytes: number; done?: boolean; inherited?: boolean; [key: string]: unknown }
/** The state of the render: /api/progress, merged with what the socket says. */
export interface RunProgress extends Partial<RunTelemetry> {
  processing: boolean;
  paused: boolean;
  pause_requested: boolean;
  stop_requested: boolean;
  desc: string;
  progress: number;
  log: EngineLogLine[];
  error: string | null;
  output: RunOutput | null;
  started_at: number;
  duration_s?: number;
  parts?: RunPart[];
  snapshot_seq?: number;
  snapshot_epoch?: number;
  runtime?: { frame_progress?: { done?: number; total?: number; live_seq?: number; [key: string]: unknown }; [key: string]: unknown };
}
export interface RunState {
  progress: RunProgress;
  online: boolean;
  /** Offline because it does not reply in time (it takes connections, so it is busy), not because it is gone. */
  stalled: boolean;
  /** Set when the engine goes silent: when it was last heard. */
  heardAt: number;
  socket: boolean;
  busy: '' | 'start' | RunAction;
  merge: (patch: Partial<RunProgress>) => void;
  /** Starts the queue, or this render after asking for permission. False = nothing was started, and a notice says why. */
  start: () => Promise<boolean>;
  control: (action: RunAction) => Promise<void>;
}

const IDLE: RunProgress = { processing: false, paused: false, pause_requested: false, stop_requested: false, desc: '', progress: 0, log: [], error: null, output: null, started_at: 0 };

// /api/progress.output is a string on some engine paths and an object
// ({path, kind, version, source, url, name, absolute_path}) once a render finishes. Never render it raw.
export function outputLabel(o: unknown): string {
  if (!o) return '';
  if (typeof o === 'string') return o;
  if (typeof o === 'object') { const f = o as Exclude<RunOutput, string>; return String(f.name || f.path || f.absolute_path || f.url || ''); }
  return String(o);
}

/** The finished output's file path (absolute on the engine), for routes that take one; '' if unknown. */
export function outputPath(o: unknown): string {
  if (!o) return '';
  if (typeof o === 'string') return o;
  if (typeof o === 'object') { const f = o as Exclude<RunOutput, string>; return String(f.absolute_path || f.path || ''); }
  return '';
}

// When the engine last answered, by the poll or the socket. Kept outside the store: it changes with every message.
let heard = 0;

export const useRun = create<RunState>()((set, get) => ({
  progress: IDLE,
  online: true,
  stalled: false,
  heardAt: 0,
  socket: false,
  busy: '',

  merge: (patch) => set((s) => ({ progress: { ...s.progress, ...patch } })),

  start: async () => {
    if (get().busy || get().progress.processing) return false;
    set({ busy: 'start' });
    try {
      // The engine reads some settings from its own copy, so nothing starts on one it does not have.
      const unsaved = await useStudio.getState().settle();
      if (unsaved.length) {
        notify(`Not started: ${unsaved.join(', ')} not saved. Press Start to try again, or undo the change.`, 'error');
        return false;
      }
      const st = useStudio.getState();
      const queue = await getJSON<Partial<QueueSnapshot>>('/api/queue');
      if (queue.running) return false;
      if (queue.jobs?.some((job) => RUNNABLE_STATES.includes(jobState(job)))) {
        const jobs = queue.jobs.filter((job) => RUNNABLE_STATES.includes(jobState(job)));
        if (!await confirmJobs('starting the queued render(s)', jobs, st)) return false;
        await postJSON('/api/queue/start', { consent_attested: true });
        return true;
      }
      const why = readiness(st);
      if (why) { notify(why, 'warn'); return false; }
      // Scene overrides / parameter curves that change something inside In/Out: the range goes out as
      // one queued job per piece (each with its own patched payload) and the queue runs them in order.
      const plan = renderPlan(st);
      if (plan.has) {
        const blocked = planBlocked(st, plan);
        if (blocked) { notify(blocked, 'error'); return false; }
        const jobs = planJobs(st, plan).map((job) => ({
          ...job,
          payload: { ...job.payload, consent_attested: true },
        }));
        if (!await confirmJobs('rendering the queued pieces', jobs, st)) return false;
        await sendOnce('/api/queue/add_batch', { jobs }, (b) => postJSON('/api/queue/add_batch', b));
        await postJSON('/api/queue/start', { consent_attested: true });
        termLog(`render queued as ${plan.pieces.length} piece(s) for scene overrides / curves`, 'ok', 'run');
        notify(`Rendering in ${plan.pieces.length} piece${plan.pieces.length === 1 ? '' : 's'} (scene overrides / curves) - see Batch`);
        return true;
      }
      const body = buildEnginePayload(st);
      if (!await confirmJobs('rendering this target', [body], st)) return false;
      const res = await sendOnce('/api/swap', { ...body, consent_attested: true }, (b) => postJSON<{ replayed?: boolean } | null>('/api/swap', b, { timeout: 0 }));
      if (res?.replayed) {
        notify('The engine had already started this render, so it was not started twice', 'info');
        return true;
      }
      get().merge({ processing: true, paused: false, pause_requested: false, stop_requested: false, error: null, desc: 'Starting…' });
      termLog(`render started · ${st.targets[st.selectedTarget]?.name || 'target'} · ${st.settings?.swap_model}`, 'ok', 'run');
      return true;
    } catch (e) { notify(messageOf(e), 'error'); return false; } finally { set({ busy: '' }); }
  },
  control: async (action) => {
    const { busy, progress: before } = get();
    const path = CONTROL_PATH[action];
    if (busy || !before.processing || !path) return;
    if (action === 'resume') {
      const studio = useStudio.getState();
      const resumeBody = buildEnginePayload(studio);
      if (!await confirmJobs('resuming this render', [resumeBody], studio)) return;
      const now = get();
      if (now.busy || !now.progress.processing || now.progress.started_at !== before.started_at) return; // it ended while the question was open
    }
    set({ busy: action });
    try {
      const body = action === 'resume' ? { consent_attested: true } : {};
      const res = await postJSON<{ status?: string; stop_requested?: boolean; pause?: { requested?: boolean; acknowledged?: boolean } } | null>(path, body, { timeout: timeoutFor('POST', path) });
      const current = get().progress;
      if (!current.processing || (before.started_at && current.started_at && before.started_at !== current.started_at)) return;
      // Pause/Stop can legitimately return idle if the render just finished.
      // Let telemetry report the outcome and output rather than inventing a completion here.
      if (res?.status === 'idle') return;
      if (action === 'pause' && res?.pause?.requested) {
        const paused = current.paused || !!res.pause.acknowledged;
        get().merge({ pause_requested: true, paused, desc: paused ? 'Paused' : 'Pause requested…' });
        notify(paused ? 'Render paused' : 'Pause requested - the engine holds at the next safe checkpoint', 'info');
      } else if (action === 'resume' && res?.status === 'resumed') {
        get().merge({ pause_requested: false, paused: false, desc: 'Resuming…' });
        notify('Resumed');
      } else if (action === 'stop' && res?.stop_requested) {
        get().merge({ stop_requested: true, pause_requested: false, paused: false, desc: 'Stopping…' });
        notify('Stopping - the output is finalized as a playable video', 'info');
      } else {
        return;
      }
      termLog(`${action} requested`, 'info', 'run');
    } catch (e) {
      notify(messageOf(e), 'error');
    } finally { set({ busy: '' }); }
  },
}));

/** Why the engine does not answer: a build of a model engine blocks every reply, so busy is not gone. */
export const awayText = (r: { online: boolean; stalled: boolean }): string | null => (r.online ? null : r.stalled ? 'The engine is busy, most likely preparing a model for its first use' : 'The engine is not answering');
export const useAway = () => useRun(awayText);

// The canvases and the 3D stage read this outside React: the engine has the GPU while it is true.
useRun.subscribe((s, before) => {
  if (s.progress.processing !== before.progress.processing) setTransient({ renderActive: !!s.progress.processing });
});

/** Mount once (App): socket + poll. */
export function useRunSync() {
  const structural = useRef('');
  const telemetryRevision = useRef(0);
  const onFrame = useCallback((frame: TelemetryFrame) => {
    if (!frame || !['progress', 'hello', 'heartbeat'].includes(frame.event)) return;
    heard = Date.now();
    if (!isNewest(frame)) return;
    telemetryRevision.current += 1;
    setRunTelemetry(frame);
    setPipelineTelemetry(frame);
    setDashboardTelemetry(frame);
    ingestFrame(frame);
    const patch: Partial<RunProgress> = {
      processing: frame.processing, paused: frame.paused, error: frame.error, started_at: frame.started_at,
      ...(frame.pause_requested !== undefined ? { pause_requested: frame.pause_requested } : {}),
      ...(frame.stop_requested !== undefined ? { stop_requested: frame.stop_requested } : {}),
    };
    const key = JSON.stringify(patch);
    if (key !== structural.current) {
      structural.current = key;
      useRun.getState().merge({ ...patch, desc: frame.desc, progress: frame.progress });
    }
  }, []);
  const { connected } = useTelemetrySocket(onFrame, true);
  usePipelineStatusSocket();
  const pipelineStatus = usePipelineStatus();
  useEffect(() => {
    const active = pipelineStatus.active.map((stage) => ({ stage: stage.model || stage.kind, kind: stage.kind, elapsed_s: stage.elapsedS }));
    const events = pipelineStatus.lastCompile
      ? [{ stage: pipelineStatus.lastCompile.model, kind: 'compile', elapsed_s: pipelineStatus.lastCompile.elapsedS, state: pipelineStatus.lastCompile.ok ? 'finished' : 'failed' }]
      : [];
    ingestPipelineStatus({ active, events });
  }, [pipelineStatus]);
  useEffect(() => {
    useRun.setState({ socket: connected });
    if (!connected) clearEngineTelemetry();
  }, [connected]);

  const processing = useRun((s) => s.progress.processing);
  useEffect(() => {
    let alive = true;
    let fails = 0;
    let polling = false;
    const tick = async () => {
      if (polling) return;
      polling = true;
      const revision = telemetryRevision.current;
      try {
        const pr = await getJSON<RunProgress>('/api/progress', { timeout: 8000 });
        if (!alive) return;
        fails = 0;
        heard = Date.now();
        useRun.setState({ online: true });
        const current = useRun.getState().progress;
        const behind = !isNewest(pr) || revision !== telemetryRevision.current;
        // The socket is ahead: only what it does not carry is taken from the poll.
        if (behind && pr.started_at === current.started_at && pr.processing === current.processing) {
          const { log, parts, runtime, output, duration_s } = pr;
          useRun.getState().merge({ log, parts, runtime, output, duration_s });
        } else if (!behind) {
          const counts = pr.runtime?.frame_progress;
          setRunTelemetry(pr.processing ? {
            ...pr,
            current_frame: pr.current_frame ?? counts?.done ?? 0,
            total_frames: pr.total_frames ?? counts?.total ?? 0,
          } : { ...pr, current_frame: 0, total_frames: 0, fps: 0, fps_now: null });
          useRun.getState().merge(pr);
        }
      } catch (e) {
        if (!alive) return;
        fails += 1;
        if (fails >= 3) useRun.setState({ online: false, stalled: isEngineError(e) && e.kind === 'timeout', heardAt: heard });
      }
      polling = false;
    };
    tick();
    const h = setInterval(tick, processing ? 2000 : 6000);
    const onVis = () => { if (!document.hidden) tick(); };
    document.addEventListener('visibilitychange', onVis);
    return () => { alive = false; clearInterval(h); document.removeEventListener('visibilitychange', onVis); };
  }, [processing]);

  // Edges, for the terminal, a toast, and (opt-in) a browser notification when a render ends.
  const was = useRef(false);
  const startedLocal = useRef(0);
  const err = useRun((s) => s.progress.error);
  const output = useRun((s) => outputLabel(s.progress.output));
  useEffect(() => {
    if (processing && !was.current) {
      startedLocal.current = Date.now();
      termLog('render running — ambient animation held while the engine has the GPU', 'ok', 'run');
    }
    if (!processing && was.current) {
      const secs = startedLocal.current ? Math.round((Date.now() - startedLocal.current) / 1000) : 0;
      const took = secs > 0 ? (secs >= 60 ? `${Math.floor(secs / 60)}m ${String(secs % 60).padStart(2, '0')}s` : `${secs}s`) : '';
      const stopped = /^stopped/i.test(useRun.getState().progress.desc || '');
      if (err) {
        termLog(`render ended: ${err}`, 'error', 'run'); notify(`Render ended: ${err}`, 'error');
        announceRunEnd({ title: 'Render failed', body: String(err) });
      } else if (stopped) {
        termLog(`render stopped${took ? ` after ${took}` : ''}`, 'info', 'run'); notify(`Render stopped${took ? ` after ${took}` : ''}`, 'info');
        announceRunEnd({ title: 'Render stopped', body: took ? `Stopped after ${took}` : 'Stopped' });
      } else {
        const reported = output
          ? `The engine reported output (not artifact-verified): ${output}`
          : 'No output label was available to the UI when processing ended';
        termLog(`render ended · ${reported}${took ? ` · ${took}` : ''}`, output ? 'ok' : 'info', 'run');
        notify(`${reported}${took ? ` · ${took}` : ''}`, output ? 'success' : 'info');
        announceRunEnd({ title: 'Render ended', body: `${reported}${took ? ` · ${took}` : ''}` });
      }
    }
    was.current = !!processing;
  }, [processing, err, output]);
}
