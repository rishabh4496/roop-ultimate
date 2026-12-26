// One pipeline stage as the engine reports it (dashboard.stages S1..S4), for the render card and the stage rack.
import type { StageId } from '../feeds';

export const STAGE_NAME: Record<StageId, string> = { S1: 'Probe', S2: 'Analysis', S3: 'Swap', S4: 'Finalize' };

/** `pct` is null when the engine has not said how far the stage is; it is never guessed. */
export function stageStatus({ state, pct }: { state: string; pct?: number | string | null }): { pct: number | null; text: string } {
  const done = state === 'DONE' || state === 'RESTORED' || state === 'SKIPPED';
  const p = done ? 100 : pct != null && Number.isFinite(Number(pct)) ? Number(pct) : null;
  return { pct: p, text: done ? (state === 'DONE' ? 'done' : state.toLowerCase()) : p !== null ? `${Math.round(p)}%` : state === 'PENDING' ? 'wait' : '…' };
}
