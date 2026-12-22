// Canonical job and preview transaction rules. Pure, so the Studio, Batch and run code read the
// same answers. The backend queue states (routes_queue.py, mirrored in components/faceswap/useQueue)
// map onto the phases below; a finished job stays "completed_unverified" until a verifier receipt exists.

const BACKEND_PHASE = {
  QUEUED: 'queued',
  RECOVERABLE: 'queued',
  PREPARING: 'preparing',
  PROCESSING: 'executing',
  PAUSE_REQUESTED: 'pausing',
  PAUSED: 'paused',
  CANCEL_REQUESTED: 'cancelling',
  VERIFYING: 'verifying',
  CANCELLED: 'cancelled',
  FAILED: 'failed',
  INTERRUPTED: 'interrupted',
  COMPLETED: 'completed_unverified',
};

/** The job phase for a backend queue state; null for anything unknown (never guess "complete"). */
export const jobPhase = (state) => BACKEND_PHASE[state] ?? null;

/**
 * The snapshot to hold after `next` arrives, or null when `next` is stale and must be dropped. `generation` is one
 * engine process: a restarted engine counts from 1 again, so a new generation is followed and the ones it replaced are not.
 */
export function acceptSnapshot(held, next) {
  if (!next || !Number.isInteger(next.seq)) return null;
  const past = held?.past || [];
  if (next.generation === held?.generation) return next.seq > held.seq ? { ...next, past } : null;
  if (past.includes(next.generation)) return null;
  return { ...next, past: held ? [...past, held.generation] : past };
}

const PREVIEW_FIELDS = ['targetId', 'frame', 'selectionVersion', 'generation', 'request'];

/** A preview key: the state a preview request was asked under. `request` is what the engine is asked to draw. */
export const previewKey = (s, request = null) => ({
  targetId: s.targetMediaId ?? null,
  frame: s.frame,
  selectionVersion: s.selectionVersion,
  generation: s.previewRevision,
  request,
});

/** True only when every field of the asked key still equals the current one. */
export const previewIsCurrent = (asked, current) => PREVIEW_FIELDS.every((k) => asked[k] === current[k]);
