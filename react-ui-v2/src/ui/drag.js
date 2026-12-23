// One pointer drag: captured, at most one move per animation frame, and always ended exactly once - by the release (`end`), or by
// `cancel` when the browser takes the pointer away, the capture is lost (the element is gone) or the tab is hidden.

/** Start on pointerdown. Callbacks get { x, y } in CSS pixels; `cancel` gets nothing. Returns a function that cancels the drag. */
export function dragPointer(e, { move, end, cancel }) {
  const { pointerId, currentTarget: el } = e;
  let raf = 0;
  let last = null;
  const flush = () => { raf = 0; const p = last; last = null; if (p) move(p); };
  const onMove = (ev) => {
    if (ev.pointerId !== pointerId) return;
    last = { x: ev.clientX, y: ev.clientY };
    if (!raf) raf = requestAnimationFrame(flush);
  };
  const stop = () => {
    window.removeEventListener('pointermove', onMove);
    window.removeEventListener('pointerup', onUp);
    window.removeEventListener('pointercancel', onLost);
    document.removeEventListener('lostpointercapture', onLost, true);
    document.removeEventListener('visibilitychange', onHide);
    cancelAnimationFrame(raf);
  };
  const onUp = (ev) => { if (ev.pointerId !== pointerId) return; stop(); end({ x: ev.clientX, y: ev.clientY }); };
  const give = () => { stop(); cancel(); };
  const onLost = (ev) => { if (ev.pointerId === pointerId) give(); };
  const onHide = () => { if (document.hidden) give(); };
  try { el.setPointerCapture(pointerId); } catch { /* the pointer is already up: the listeners below still end the drag */ }
  window.addEventListener('pointermove', onMove);
  window.addEventListener('pointerup', onUp);
  window.addEventListener('pointercancel', onLost);
  document.addEventListener('lostpointercapture', onLost, true);
  document.addEventListener('visibilitychange', onHide);
  return give;
}
