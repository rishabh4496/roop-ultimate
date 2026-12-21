// Render Observatory numbers. Each figure is shown only when the engine's counters support it: a ratio
// needs integer committed/total with total > 0, an ETA needs a measured positive rate, and elapsed time
// is measured from the backend's started_at epoch so a reconnect does not restart it.

export function frameRatio({ done, total } = {}) {
  const c = Number(done);
  const t = Number(total);
  if (!Number.isInteger(c) || !Number.isInteger(t) || t <= 0 || c < 0 || c > t) return null;
  return c / t;
}

export function etaSeconds(remaining, rate) {
  const r = Number(remaining);
  const k = Number(rate);
  return Number.isFinite(r) && Number.isFinite(k) && r > 0 && k > 0 ? r / k : null;
}

export function elapsedSeconds(startedAtEpoch, nowMs) {
  const start = Number(startedAtEpoch);
  const d = nowMs / 1000 - start;
  return Number.isFinite(start) && start > 0 && Number.isFinite(d) && d >= 0 ? d : null;
}
