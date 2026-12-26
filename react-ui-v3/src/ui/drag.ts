// One pointer drag, ported from 2.0: captured, at most one move per animation frame, and ended exactly once - by the release, or by
// `cancel` when the browser takes the pointer away, the element goes, or the tab is hidden.
export interface Point { x: number; y: number }

/** Start on pointerdown. */
export function dragPointer(e: React.PointerEvent<Element>, on: { move: (p: Point) => void; end: (p: Point) => void; cancel: () => void }): void {
  const { pointerId, currentTarget: el } = e;
  const stopAll = new AbortController();
  const { signal } = stopAll;
  let raf = 0;
  let last: Point | null = null;
  const flush = () => { raf = 0; if (last) on.move(last); last = null; };
  const stop = () => { stopAll.abort(); cancelAnimationFrame(raf); };
  const lost = (ev: PointerEvent) => { if (ev.pointerId === pointerId) { stop(); on.cancel(); } };
  try { el.setPointerCapture(pointerId); } catch { /* the pointer is already up: the listeners below still end the drag */ }
  window.addEventListener('pointermove', (ev) => {
    if (ev.pointerId !== pointerId) return;
    last = { x: ev.clientX, y: ev.clientY };
    raf ||= requestAnimationFrame(flush);
  }, { signal });
  window.addEventListener('pointerup', (ev) => { if (ev.pointerId === pointerId) { stop(); on.end({ x: ev.clientX, y: ev.clientY }); } }, { signal });
  window.addEventListener('pointercancel', lost, { signal });
  document.addEventListener('lostpointercapture', lost, { signal, capture: true });
  document.addEventListener('visibilitychange', () => { if (document.hidden) { stop(); on.cancel(); } }, { signal });
}
