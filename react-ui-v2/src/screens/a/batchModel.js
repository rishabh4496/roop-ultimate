import { ACTIVE_STATES, jobState, RETRYABLE_STATES, RUNNABLE_STATES } from '@engine/components/faceswap/useQueue';

// Pure queue maths for the Batch screen. A job (app/routes_queue.py) carries state, added/started/finished
// (epoch s), frame_start/frame_end, outputs[] and progress {fraction, frames_done, frames_total, fps,
// eta_s, phase}; the running job's progress is the live one. Everything unknown stays null - an ETA
// is only shown when it can be derived from numbers the engine reported.

export const CANCELLABLE = ['QUEUED', 'RECOVERABLE', 'PREPARING', 'PROCESSING', 'PAUSE_REQUESTED', 'PAUSED', 'INTERRUPTED'];
export const FILTERS = {
  all: () => true,
  queued: (st) => RUNNABLE_STATES.includes(st),
  running: (st) => ACTIVE_STATES.includes(st),
  done: (st) => st === 'COMPLETED',
  failed: (st) => RETRYABLE_STATES.includes(st),
};

const num = (v) => { if (v == null || v === '') return null; const n = Number(v); return Number.isFinite(n) ? n : null; };
const clamp01 = (v) => (v == null ? null : Math.min(1, Math.max(0, v)));

export function jobStats(job, now = Date.now() / 1000) {
  const st = jobState(job);
  const p = job.progress;
  let frac = null; let done = null; let total = null; let fps = null; let eta = null;
  if (typeof p === 'number') frac = p > 1 ? p / 100 : p;
  else if (p && typeof p === 'object') {
    done = num(p.frames_done ?? p.done ?? p.current);
    total = num(p.frames_total ?? p.total);
    fps = num(p.fps);
    eta = num(p.eta_s);
    frac = num(p.fraction);
    if (frac == null && done != null && total > 0) frac = done / total;
  }
  if (st === 'COMPLETED') frac = 1;
  const started = num(job.started) > 0 ? num(job.started) : null;
  const finished = num(job.finished) > 0 ? num(job.finished) : null;
  const active = ACTIVE_STATES.includes(st);
  const elapsed = started ? Math.max(0, (finished || (active ? now : started)) - started) : null;
  if (active && eta == null && frac > 0.01 && elapsed > 0) eta = (elapsed * (1 - frac)) / frac;
  if (!active || (eta != null && eta <= 0)) eta = null;
  return { st, frac: clamp01(frac), done, total, fps: fps > 0 ? fps : null, eta, elapsed: finished || active ? elapsed : null };
}

/** How many frames a job will render, from its range, its progress, or the media bin; null if unknown. */
export function jobFrames(job, targets = []) {
  const a = num(job.frame_start); const b = num(job.frame_end);
  if (a != null && b != null && b >= a) return b - a + 1;
  const t = num(job.progress?.frames_total);
  if (t > 0) return t;
  const id = job.target_media_id;
  const matches = targets.filter((x) => id ? (x.media_id || x.id) === id : x.name === job.target_name);
  const n = matches.length === 1 ? num(matches[0].frames) : null;
  return n > 0 ? n : null;
}

/**
 * Time left for the whole queue. A running job contributes its own ETA; a waiting job is estimated from
 * its frame count at the running speed (or the average speed of finished jobs), else the mean finished
 * job duration. `unknown` counts the jobs nothing could be estimated for.
 */
export function queueEta(jobs, targets = [], now = Date.now() / 1000) {
  let doneSecs = 0; let doneFrames = 0; let doneCount = 0; let measuredSecs = 0; let liveFps = null;
  for (const j of jobs) {
    const s = jobStats(j, now);
    if (s.st === 'COMPLETED' && s.elapsed > 0) {
      doneSecs += s.elapsed; doneCount += 1;
      const f = jobFrames(j, targets);
      if (f) { doneFrames += f; measuredSecs += s.elapsed; }
    } else if (ACTIVE_STATES.includes(s.st) && s.fps) liveFps = s.fps;
  }
  const perFrame = liveFps ? 1 / liveFps : doneFrames > 0 ? measuredSecs / doneFrames : null;
  const meanJob = doneCount ? doneSecs / doneCount : null;
  let seconds = 0; let unknown = 0; let waiting = 0;
  const estimates = new Map();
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

function estimateJob(job, targets, perFrame, meanJob) {
  const f = jobFrames(job, targets);
  if (f && perFrame) return f * perFrame;
  return meanJob ?? null;
}

/** Overall completion of the queue, counting a running job by its fraction. Cancelled jobs are ignored. */
export function queueFraction(jobs) {
  const live = jobs.filter((j) => jobState(j) !== 'CANCELLED');
  if (!live.length) return null;
  return live.reduce((a, j) => a + (jobStats(j).frac || 0), 0) / live.length;
}

export const outputHref = (o) => (/[\\/]/.test(String(o)) ? `/api/file?path=${encodeURIComponent(o)}` : `/outputs/${encodeURIComponent(o)}`);

const PAYLOAD_FIRST = ['swap_model', 'selected_enhancer', 'mask_engine', 'detector_engine', 'face_detection_mode', 'subsample_upscale', 'output_method', 'video_quality', 'max_threads'];
/** Scalar settings of a job's frozen payload, the well-known ones first. */
export function payloadSummary(payload) {
  const entries = Object.entries(payload || {}).filter(([, v]) => ['string', 'number', 'boolean'].includes(typeof v));
  const rank = (k) => { const i = PAYLOAD_FIRST.indexOf(k); return i < 0 ? 999 : i; };
  return entries.sort((a, b) => rank(a[0]) - rank(b[0]) || a[0].localeCompare(b[0]));
}

/**
 * What a job swaps in, for the card and the drawer: per person for a "Selected people" job (its
 * source_mapping_names, one per target person, null = left untouched), else the one faceset it names.
 * A multi-person job used to show only its source_name - the faceset that happened to be selected when
 * it was queued - so a job swapping simran and akansha read "raunak.fsz → clip".
 * Returns { short, people: [{ person, name }] | null }.
 */
export function jobSources(job) {
  const p = job?.payload || {};
  const names = Array.isArray(p.source_mapping_names) ? p.source_mapping_names : [];
  if (p.face_detection_mode === 'Selected people' && names.some(Boolean)) {
    const people = names.map((name, i) => ({ person: i + 1, name: name || null }));
    const used = [...new Set(names.filter(Boolean))];
    return { short: used.join(' + '), people };
  }
  return { short: job?.source_name || 'source', people: null };
}
