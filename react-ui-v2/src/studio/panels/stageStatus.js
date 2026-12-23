// One pipeline stage as the engine reports it (dashboard.stages S1..S4), for the render card and the stage rack.
export const STAGE_NAME = { S1: 'Probe', S2: 'Analysis', S3: 'Swap', S4: 'Finalize' };

/** `pct` is null when the engine has not said how far the stage is; it is never guessed. */
export function stageStatus({ state, pct }) {
  const done = state === 'DONE' || state === 'RESTORED' || state === 'SKIPPED';
  const p = done ? 100 : pct != null && Number.isFinite(Number(pct)) ? Number(pct) : null;
  return { pct: p, text: done ? (state === 'DONE' ? 'done' : state.toLowerCase()) : p !== null ? `${Math.round(p)}%` : state === 'PENDING' ? 'wait' : '…' };
}
