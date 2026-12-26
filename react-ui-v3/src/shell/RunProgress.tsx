import { useEffect, useRef } from 'react';
import { selectProg, useTelemetryStore } from '@engine/store/telemetryStore';

const TITLE = 'Roop Ultimate';

/** While a render runs: its percentage in the header and the window title, and a question before the window is closed. Written to the page directly, so progress costs no render. */
export function RunProgress({ processing, paused }: { processing: boolean; paused: boolean }) {
  const figure = useRef<HTMLSpanElement>(null);
  const bar = useRef<HTMLSpanElement>(null);
  useEffect(() => {
    if (!processing) return;
    const paint = () => {
      const at: number = selectProg(useTelemetryStore.getState());
      const text = `${Math.round(at * 100)}%`;
      if (figure.current && figure.current.textContent !== text) figure.current.textContent = text;
      if (bar.current) bar.current.style.transform = `scaleX(${at.toFixed(4)})`;
      const title = `${paused ? 'Paused ' : ''}${text} - ${TITLE}`;
      if (document.title !== title) document.title = title;
    };
    paint();
    const off = useTelemetryStore.subscribe(paint);
    return () => { off(); document.title = TITLE; };
  }, [processing, paused]);
  useEffect(() => {
    if (!processing) return;
    // The render lives in the engine, but its live view and its Stop button do not survive a reload.
    const ask = (e: BeforeUnloadEvent) => e.preventDefault();
    window.addEventListener('beforeunload', ask);
    return () => window.removeEventListener('beforeunload', ask);
  }, [processing]);
  if (!processing) return null;
  return <><span ref={figure} className="figures" /><span ref={bar} className="head-run" aria-hidden="true" /></>;
}
