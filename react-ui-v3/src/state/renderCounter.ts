// Counts React renders per component so the render checks can prove a hot path causes none. Off unless a test turns it on.
declare global { interface Window { __ROOP_RENDERS__?: Record<string, number> } }

export function countRender(name: string): void {
  const counts = typeof window === 'undefined' ? undefined : window.__ROOP_RENDERS__;
  if (counts) counts[name] = (counts[name] ?? 0) + 1;
}
