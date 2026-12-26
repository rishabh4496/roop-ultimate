import { useEffect, useMemo, useRef, useState } from 'react';
import type { StudioViewportProps } from '@state/contracts';
import { countRender } from '@state/renderCounter';
import { FrameStreamAdapter } from './FrameStreamAdapter';
import { ViewportController } from './ViewportController';
import { ViewportProvider } from './useViewport';
import { ViewportSurface } from './ViewportSurface';
import { GpuFramePresenter } from './GpuFramePresenter';
import './viewport.css';

export default function StudioViewportHost(props: StudioViewportProps) {
  countRender('StudioViewportHost');
  const controller = useMemo(() => new ViewportController(), []);
  const presenter = useRef<GpuFramePresenter | null>(null);
  const wipeRef = useRef<HTMLDivElement>(null);
  const registrations = useRef(new Map<number, () => void>());
  const [streamFailure, setStreamFailure] = useState<{ key: string; message: string } | null>(null);
  const { original, swap, reference, diagnostic, mode, faces, live, playing, targetIndex, range, frameWidth, frameHeight } = props;
  const sources = useMemo(() => {
    if (mode === 'original') return [original];
    if (mode === 'swap') return [swap || original];
    if (mode === 'compare') return [original, swap];
    if (mode === 'reference') return [reference];
    if (mode === 'quad' || mode === 'grid') return [original, swap, reference, diagnostic ?? null];
    return [original];
  }, [diagnostic, mode, original, reference, swap]);
  const canvasMode = mode === 'compare' ? 'compare' : mode === 'quad' || mode === 'grid' ? 'quad' : 'single';
  const dynamic = live || playing;
  const frameStart = range[0];
  const frameEnd = range[1];
  const streamKey = JSON.stringify([live, playing, targetIndex, frameStart, frameEnd, frameWidth, frameHeight]);
  const streamError = dynamic && streamFailure?.key === streamKey ? streamFailure.message : null;

  useEffect(() => {
    controller.resume();
    return () => controller.destroy();
  }, [controller]);

  useEffect(() => {
    if (!dynamic) return;
    const adapter = new FrameStreamAdapter(async (frame) => {
      controller.setFrameSize(frame.width, frame.height);
      const surface = presenter.current;
      if (!surface) { frame.bitmap.close(); return; }
      await surface.draw([frame.bitmap], { mode: 'single', ...controller.transform, wipeRatio: controller.wipeRatio });
    }, props.onPlayEnd, (reason) => setStreamFailure({ key: streamKey, message: reason }));
    if (live) adapter.startLive();
    else adapter.startPlay({ index: targetIndex, range: [frameStart, frameEnd], width: frameWidth || 960 });
    return () => adapter.dispose();
  }, [controller, dynamic, frameEnd, frameHeight, frameStart, frameWidth, live, props.onPlayEnd, streamKey, targetIndex]);

  useEffect(() => {
    const node = wipeRef.current;
    if (!node) return;
    const paint = () => {
      node.style.left = `${controller.wipeRatio * 100}%`;
      node.setAttribute('aria-valuenow', String(Math.round(controller.wipeRatio * 100)));
    };
    paint();
    return controller.subscribe(paint);
  }, [controller, mode]);

  const registerFace = (index: number, bbox: readonly [number, number, number, number], element: HTMLButtonElement | null) => {
    registrations.current.get(index)?.();
    registrations.current.delete(index);
    if (element) registrations.current.set(index, controller.registerFace(element, bbox));
  };

  const updateWipe = (event: React.PointerEvent<HTMLDivElement>) => {
    const rect = event.currentTarget.parentElement?.getBoundingClientRect();
    if (rect) controller.setWipeAt(event.clientX, rect.left, rect.width);
  };
  const onWipeKey = (event: React.KeyboardEvent<HTMLDivElement>) => {
    const step = event.shiftKey ? 0.05 : 0.01;
    const values: Record<string, number> = { ArrowLeft: -step, ArrowRight: step, Home: -1, End: 1 };
    const delta = values[event.key];
    if (delta === undefined) return;
    event.preventDefault();
    controller.setWipeAt((controller.wipeRatio + delta) * (wipeRef.current?.parentElement?.clientWidth ?? 1), 0, wipeRef.current?.parentElement?.clientWidth ?? 1);
  };

  return <ViewportProvider value={controller}>
    <section className="viewport-host viewport-host--studio" data-testid="StudioViewportHost" aria-label="Studio viewport">
      <ViewportSurface controller={controller} sources={sources} mode={canvasMode} frameWidth={frameWidth} frameHeight={frameHeight} dynamic={dynamic} busy={props.busy} error={streamError || props.error} presenterRef={presenter}>
        {faces.map((face) => <button
          key={face.index}
          ref={(element) => registerFace(face.index, face.bbox, element)}
          type="button"
          className="viewport__face"
          aria-label={`${face.label || `Face ${face.index + 1}`}${face.becomes ? `, becomes ${face.becomes}` : ', unchanged'}`}
          aria-pressed={face.state === 'selected'}
          onClick={() => props.onPickFace(face.index)}
        >
          <span className="viewport__face-label">{face.label || `Face ${face.index + 1}`}{face.becomes && <small>→ {face.becomes}</small>}</span>
        </button>)}
        {mode === 'compare' && <div
          ref={wipeRef}
          className="viewport__wipe"
          role="slider"
          tabIndex={0}
          aria-label="Original and swapped picture wipe"
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={50}
          onPointerDown={(event) => { event.stopPropagation(); event.currentTarget.setPointerCapture(event.pointerId); updateWipe(event); }}
          onPointerMove={(event) => { if (event.currentTarget.hasPointerCapture(event.pointerId)) updateWipe(event); }}
          onKeyDown={onWipeKey}
        ><span className="viewport__wipe-handle" aria-hidden="true">↔</span></div>}
        {props.children}
      </ViewportSurface>
    </section>
  </ViewportProvider>;
}
