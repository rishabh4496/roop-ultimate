// Render Observatory numbers. Each figure is shown only when the engine's counters support it: a ratio needs integer counts with
// total > 0, and elapsed time is measured from the engine's started_at so a reconnect does not restart it.

export function frameRatio({ done, total } = {}) {
  if (!Number.isInteger(done) || !Number.isInteger(total) || total <= 0 || done < 0 || done > total) return null;
  return done / total;
}

export function elapsedSeconds(startedAtEpoch, nowMs) {
  const start = Number(startedAtEpoch);
  const d = nowMs / 1000 - start;
  return Number.isFinite(start) && start > 0 && Number.isFinite(d) && d >= 0 ? d : null;
}

/** What the job is doing, in words. Every frame done is not a finished file: it is still written, muxed and checked. */
export function activity(p, ratio, stages = {}) {
  if (p.stop_requested) return 'Stopping';
  if (p.paused) return 'Paused';
  if (p.pause_requested) return 'Pausing at the next safe point';
  if (stages.S4?.state === 'RUNNING') return 'Writing and checking the file';
  if (ratio === 1 && stages.S3?.state !== 'RUNNING' && stages.S3?.state) return 'Frames done, finishing the file';
  const running = Object.keys(stages).find((id) => stages[id]?.state === 'RUNNING');
  return running ? { S1: 'Reading the clip', S2: 'Finding and following faces', S3: 'Swapping' }[running] || 'Working' : 'Preparing';
}
