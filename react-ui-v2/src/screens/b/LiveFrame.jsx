import React, { useCallback, useEffect, useRef, useState } from 'react';

// The swapped frame, fetched one at a time: the next request is only made once the last frame has loaded,
// so a slow engine is never buried in requests (a fixed timer stacked them), and the browser measures what
// it actually got: delivered frames per second and the round trip of one frame fetch. Both are about the
// PREVIEW, not the engine's processing rate (that is /api/livecam/status stats).
const MIN_GAP_MS = 50;

export default function LiveFrame({ imgRef, mirror, onMeasure }) {
  const [src, setSrc] = useState(() => `/api/livecam/frame?t=${Date.now()}`);
  const [ready, setReady] = useState(false);
  const m = useRef({ asked: performance.now(), last: 0, fps: 0, rtt: 0, timer: 0 });

  const next = useCallback((delay) => {
    clearTimeout(m.current.timer);
    m.current.timer = setTimeout(() => {
      if (document.hidden) { next(500); return; }
      m.current.asked = performance.now();
      setSrc(`/api/livecam/frame?t=${Date.now()}`);
    }, delay);
  }, []);

  const onLoad = () => {
    const now = performance.now();
    const x = m.current;
    x.rtt = now - x.asked;
    if (x.last) { const inst = 1000 / Math.max(1, now - x.last); x.fps = x.fps ? x.fps * 0.8 + inst * 0.2 : inst; }
    x.last = now;
    setReady(true);
    next(Math.max(0, MIN_GAP_MS - x.rtt));
  };
  const onError = () => { m.current.last = 0; m.current.fps = 0; setReady(false); next(400); };

  useEffect(() => {
    const x = m.current;
    const id = setInterval(() => onMeasure?.({ fps: x.last && performance.now() - x.last < 2500 ? x.fps : 0, rtt: x.rtt }), 1000);
    return () => { clearInterval(id); clearTimeout(x.timer); };
  }, [onMeasure]);

  return (
    <>
      <img ref={imgRef} src={src} alt="Live swapped camera" className="h-full w-full object-contain" draggable={false}
        style={{ visibility: ready ? 'visible' : 'hidden', transform: mirror ? 'scaleX(-1)' : undefined }} onLoad={onLoad} onError={onError} />
      {!ready && <div className="absolute inset-0 grid place-items-center text-[13px] text-[var(--fg-dim)]" role="status">Waiting for the first frame…</div>}
    </>
  );
}
