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
  CANCELLED: 'cancelled',
  FAILED: 'failed',
  INTERRUPTED: 'interrupted',
  COMPLETED: 'completed_unverified',
};

/** The job phase for a backend queue state; null for anything unknown (never guess "complete"). */
export const jobPhase = (state) => BACKEND_PHASE[state] ?? null;

/**
 * Accept a full job snapshot only if it is newer than the one held, in the same job generation.
 * A new explicit start resets `held` to null first, so a new generation is accepted.
 */
export function acceptSnapshot(held, next) {
  if (!next || !Number.isInteger(next.seq)) return false;
  if (!held) return true;
  return next.generation === held.generation && next.seq > held.seq;
}

const PREVIEW_FIELDS = ['targetId', 'frame', 'selectionVersion', 'generation'];

/** A preview key: the state a preview request was asked under. */
export const previewKey = (s) => ({
  targetId: s.targetMediaId ?? null,
  frame: s.frame,
  selectionVersion: s.selectionVersion,
  generation: s.previewRevision,
});

/** True only when every field of the asked key still equals the current one. */
export const previewIsCurrent = (asked, current) => PREVIEW_FIELDS.every((k) => asked[k] === current[k]);
