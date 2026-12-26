import { ACTIVE_STATES, jobState, RETRYABLE_STATES, RUNNABLE_STATES, type QueueJob, type QueueState } from '../legacy';
import type { TargetMedia } from '../types';

// Pure queue maths for the Batch screen. A job (app/routes_queue.py) carries state, added/started/finished
// (epoch s), frame_start/frame_end, outputs[] and progress {fraction, frames_done, frames_total, fps,
// eta_s, phase}; the running job's progress is the live one. Everything unknown stays null - an ETA
// is only shown when it can be derived from numbers the engine reported.

export const CANCELLABLE: readonly QueueState[] = ['QUEUED', 'RECOVERABLE', 'PREPARING', 'PROCESSING', 'PAUSE_REQUESTED', 'PAUSED', 'INTERRUPTED'];
export type JobFilter = 'all' | 'queued' | 'running' | 'done' | 'failed';
export const FILTERS: Record<JobFilter, (state: QueueState) => boolean> = {
  all: () => true,
  queued: (st) => RUNNABLE_STATES.includes(st),
  running: (st) => ACTIVE_STATES.includes(st),
  done: (st) => st === 'COMPLETED',
  failed: (st) => RETRYABLE_STATES.includes(st),
};

const num = (v: unknown): number | null => { if (v == null || v === '') return null; const n = Number(v); return Number.isFinite(n) ? n : null; };
/** `v` as a number above `floor`, else null. */
const above = (v: number | null, floor: number): v is number => v != null && v > floor;
const clamp01 = (v: number | null) => (v == null ? null : Math.min(1, Math.max(0, v)));

export interface JobStats { st: QueueState; frac: number | null; done: number | null; total: number | null; fps: number | null; eta: number | null; elapsed: number | null }
type Bin = ReadonlyArray<Pick<TargetMedia, 'name' | 'frames' | 'id' | 'media_id'>>;
export function jobStats(job: QueueJob, now = Date.now() / 1000): JobStats {
  const st = jobState(job);
  const p: unknown = job.progress;
  let frac: number | null = null; let done: number | null = null; let total: number | null = null; let fps: number | null = null; let eta: number | null = null;
  if (typeof p === 'number') frac = p > 1 ? p / 100 : p;
  else if (p && typeof p === 'object') {
    const q = p as Record<string, unknown>;
    done = num(q.frames_done ?? q.done ?? q.current);
    total = num(q.frames_total ?? q.total);
    fps = num(q.fps);
    eta = num(q.eta_s);
    frac = num(q.fraction);
    if (frac == null && done != null && above(total, 0)) frac = done / total;
  }
  if (st === 'COMPLETED') frac = 1;
  const startedAt = num(job.started);
  const finishedAt = num(job.finished);
  const started = above(startedAt, 0) ? startedAt : null;
  const finished = above(finishedAt, 0) ? finishedAt : null;
  const active = ACTIVE_STATES.includes(st);
  const elapsed = started ? Math.max(0, (finished || (active ? now : started)) - started) : null;
  if (active && eta == null && above(frac, 0.01) && above(elapsed, 0)) eta = (elapsed * (1 - frac)) / frac;
  if (!active || (eta != null && eta <= 0)) eta = null;
  return { st, frac: clamp01(frac), done, total, fps: above(fps, 0) ? fps : null, eta, elapsed: finished || active ? elapsed : null };
}

/** How many frames a job will render, from its range, its progress, or the media bin; null if unknown. */
export function jobFrames(job: QueueJob, targets: Bin = []): number | null {
  const a = num(job.frame_start); const b = num(job.frame_end);
  if (a != null && b != null && b >= a) return b - a + 1;
  const t = num(job.progress?.frames_total);
  if (above(t, 0)) return t;
  const id = job.target_media_id;
  const matches = targets.filter((x) => id ? (x.media_id || x.id) === id : x.name === job.target_name);
  const n = matches.length === 1 ? num(matches[0]!.frames) : null;
  return above(n, 0) ? n : null;
}

/**
 * Time left for the whole queue. A running job contributes its own ETA; a waiting job is estimated from
 * its frame count at the running speed (or the average speed of finished jobs), else the mean finished
 * job duration. `unknown` counts the jobs nothing could be estimated for.
 */
export function queueEta(jobs: readonly QueueJob[], targets: Bin = [], now = Date.now() / 1000): { seconds: number; unknown: number; waiting: number; estimates: Map<string, number> } {
  let doneSecs = 0; let doneFrames = 0; let doneCount = 0; let measuredSecs = 0; let liveFps: number | null = null;
  for (const j of jobs) {
    const s = jobStats(j, now);
    if (s.st === 'COMPLETED' && above(s.elapsed, 0)) {
      doneSecs += s.elapsed; doneCount += 1;
      const f = jobFrames(j, targets);
      if (f) { doneFrames += f; measuredSecs += s.elapsed; }
    } else if (ACTIVE_STATES.includes(s.st) && s.fps) liveFps = s.fps;
  }
  const perFrame = liveFps ? 1 / liveFps : doneFrames > 0 ? measuredSecs / doneFrames : null;
  const meanJob = doneCount ? doneSecs / doneCount : null;
  let seconds = 0; let unknown = 0; let waiting = 0;
  const estimates = new Map<string, number>();
  for (const j of jobs) {
    const s = jobStats(j, now);
    if (ACTIVE_STATES.includes(s.st)) {
      waiting += 1;
      if (s.eta != null) seconds += s.eta; else unknown += 1;
    } else if (RUNNABLE_STATES.includes(s.st)) {
      waiting += 1;
      const e = estimateJob(j, targets, perFrame, meanJob);
      if (e != null) { seconds += e; estimates.set(j.id, e); } else unknown += 1;
    }
  }
  return { seconds, unknown, waiting, estimates };
}

function estimateJob(job: QueueJob, targets: Bin, perFrame: number | null, meanJob: number | null): number | null {
  const f = jobFrames(job, targets);
  if (f && perFrame) return f * perFrame;
  return meanJob ?? null;
}

/** Overall completion of the queue, counting a running job by its fraction. Cancelled jobs are ignored. */
export function queueFraction(jobs: readonly QueueJob[]): number | null {
  const live = jobs.filter((j) => jobState(j) !== 'CANCELLED');
  if (!live.length) return null;
  return live.reduce((a, j) => a + (jobStats(j).frac || 0), 0) / live.length;
}

export const outputHref = (o: string): string => (/[\\/]/.test(String(o)) ? `/api/file?path=${encodeURIComponent(o)}` : `/outputs/${encodeURIComponent(o)}`);

const PAYLOAD_FIRST = ['swap_model', 'selected_enhancer', 'mask_engine', 'detector_engine', 'face_detection_mode', 'subsample_upscale', 'output_method', 'video_quality', 'max_threads'];
/** Scalar settings of a job's frozen payload, the well-known ones first. */
export function payloadSummary(payload: Record<string, unknown> | null | undefined): Array<[string, string | number | boolean]> {
  const entries = Object.entries(payload || {}).filter((e): e is [string, string | number | boolean] => ['string', 'number', 'boolean'].includes(typeof e[1]));
  const rank = (k: string) => { const i = PAYLOAD_FIRST.indexOf(k); return i < 0 ? 999 : i; };
  return entries.sort((a, b) => rank(a[0]) - rank(b[0]) || a[0].localeCompare(b[0]));
}

/**
 * What a job swaps in, for the card and the drawer: per person for a "Selected people" job (its
 * source_mapping_names, one per target person, null = left untouched), else the one faceset it names.
 * A multi-person job used to show only its source_name - the faceset that happened to be selected when
 * it was queued - so a job swapping sycamore and birch read "oak.fsz → clip".
 * Returns { short, people: [{ person, name }] | null }.
 */
export function jobSources(job: QueueJob | null | undefined): { short: string; people: Array<{ person: number; name: string | null }> | null } {
  const p: Record<string, unknown> = job?.payload || {};
  const names = Array.isArray(p.source_mapping_names) ? p.source_mapping_names as Array<string | null> : [];
  if (p.face_detection_mode === 'Selected people' && names.some(Boolean)) {
    const people = names.map((name, i) => ({ person: i + 1, name: name || null }));
    const used = [...new Set(names.filter(Boolean))];
    return { short: used.join(' + '), people };
  }
  return { short: job?.source_name || 'source', people: null };
}
