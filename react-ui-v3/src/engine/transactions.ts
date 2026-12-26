// Canonical job and preview transaction rules. Pure, so the Studio, Batch and run code read the
// same answers. The backend queue states (routes_queue.py, mirrored in components/faceswap/useQueue)
// map onto the phases below; a finished job stays "completed_unverified" until a verifier receipt exists.

export type JobPhase = 'queued' | 'preparing' | 'executing' | 'pausing' | 'paused' | 'cancelling' | 'verifying'
  | 'cancelled' | 'failed' | 'interrupted' | 'completed_unverified';

const BACKEND_PHASE: Record<string, JobPhase | undefined> = {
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
export const jobPhase = (state: string): JobPhase | null => BACKEND_PHASE[state] ?? null;

export interface Snapshot { seq: number; generation: string | number; past?: Array<string | number> }

/**
 * The snapshot to hold after `next` arrives, or null when `next` is stale and must be dropped. `generation` is one
 * engine process: a restarted engine counts from 1 again, so a new generation is followed and the ones it replaced are not.
 */
export function acceptSnapshot(held: Snapshot | null | undefined, next: { seq?: unknown; generation?: string | number } | null | undefined): Snapshot | null {
  if (!next || !Number.isInteger(next.seq)) return null;
  const taken = next as Snapshot;
  const past = held?.past || [];
  if (held && taken.generation === held.generation) return taken.seq > held.seq ? { ...taken, past } : null;
  if (past.includes(taken.generation)) return null;
  return { ...taken, past: held ? [...past, held.generation] : past };
}

export interface PreviewKey { targetId: string | null; frame: number; selectionVersion: number | null; generation: number; request: string | null }
const PREVIEW_FIELDS = ['targetId', 'frame', 'selectionVersion', 'generation', 'request'] as const;

/** A preview key: the state a preview request was asked under. `request` is what the engine is asked to draw. */
export const previewKey = (
  s: { targetMediaId?: string | null; frame: number; selectionVersion: number | null; previewRevision: number }, request: string | null = null,
): PreviewKey => ({
  targetId: s.targetMediaId ?? null,
  frame: s.frame,
  selectionVersion: s.selectionVersion,
  generation: s.previewRevision,
  request,
});

/** True only when every field of the asked key still equals the current one. */
export const previewIsCurrent = (asked: PreviewKey, current: PreviewKey): boolean => PREVIEW_FIELDS.every((k) => asked[k] === current[k]);
