// Render Observatory numbers. Each figure is shown only when the engine's counters support it: a ratio needs integer counts with
// total > 0, and elapsed time is measured from the engine's started_at so a reconnect does not restart it.

import type { DashboardFrame } from '../feeds';

export function frameRatio({ done, total }: { done?: unknown; total?: unknown } = {}): number | null {
  if (!Number.isInteger(done) || !Number.isInteger(total)) return null;
  const [d, t] = [done as number, total as number];
  return t <= 0 || d < 0 || d > t ? null : d / t;
}

export function elapsedSeconds(startedAtEpoch: unknown, nowMs: number): number | null {
  const start = Number(startedAtEpoch);
  const d = nowMs / 1000 - start;
  return Number.isFinite(start) && start > 0 && Number.isFinite(d) && d >= 0 ? d : null;
}

/** What the job is doing, in words. Every frame done is not a finished file: it is still written, muxed and checked. */
export function activity(p: { stop_requested?: boolean; paused?: boolean; pause_requested?: boolean }, ratio: number | null, stages: NonNullable<DashboardFrame['stages']> = {}): string {
  if (p.stop_requested) return 'Stopping';
  if (p.paused) return 'Paused';
  if (p.pause_requested) return 'Pausing at the next safe point';
  if (stages.S4?.state === 'RUNNING') return 'Writing and checking the file';
  if (ratio === 1 && stages.S3?.state !== 'RUNNING' && stages.S3?.state) return 'Frames done, finishing the file';
  const running = (Object.keys(stages) as Array<keyof typeof stages>).find((id) => stages[id]?.state === 'RUNNING');
  return running ? ({ S1: 'Reading the clip', S2: 'Finding and following faces', S3: 'Swapping' } as Partial<Record<string, string>>)[running] || 'Working' : 'Preparing';
}
