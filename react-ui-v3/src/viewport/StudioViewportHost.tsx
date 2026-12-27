import { useEffect, useMemo, useRef, useState } from 'react';
import type { StudioViewportProps } from '@state/contracts';
import { countRender } from '@state/renderCounter';
import { FrameStreamAdapter } from './FrameStreamAdapter';
import { ViewportController } from './ViewportController';
import { transientStore } from '@state/transientStore';
import { frameSocket } from '../engine/feeds';
import { ViewportProvider } from './useViewport';
import { ViewportSurface } from './ViewportSurface';
import { GpuFramePresenter } from './GpuFramePresenter';
import './viewport.css';

export default function StudioViewportHost(props: StudioViewportProps) {
  countRender('StudioViewportHost');
  const controller = useMemo(() => new ViewportController(), []);
  const presenter = useRef<GpuFramePresenter | null>(null);
  const registrations = useRef(new Map<number, () => void>());
  const [streamFailure, setStreamFailure] = useState<{ key: string; message: string } | null>(null);
  const { original, swap, reference, diagnostic, mode, faces, live, playing, targetIndex, range, fps, frameWidth, frameHeight } = props;
  const sources = useMemo(() => {
    if (mode === 'original') return [original];
    if (mode === 'swap') return [swap || original, original];
    if (mode === 'compare') return [original, swap];
    if (mode === 'reference') return [reference];
    if (mode === 'quad' || mode === 'grid') return [original, swap, reference, diagnostic ?? null];
    return [original];
  }, [diagnostic, mode, original, reference, swap]);
  const canvasMode = mode === 'compare' ? 'compare' : mode === 'quad' || mode === 'grid' ? 'quad' : 'single';
  const dynamic = live || playing;
  const frameStart = range[0];
  const frameEnd = range[1];
  const streamKey = JSON.stringify([live, playing, targetIndex, frameStart, frameEnd, fps, frameWidth, frameHeight]);
  const streamError = dynamic && streamFailure?.key === streamKey ? streamFailure.message : null;

  useEffect(() => {
    controller.resume();
    return () => controller.destroy();
  }, [controller]);

  // Open before Play is pressed: a socket that is still connecting sends the whole playback over HTTP.
  useEffect(() => frameSocket.hold(), []);

  useEffect(() => {
    if (!dynamic) return;
    const adapter = new FrameStreamAdapter(async (frame) => {
      // A played frame can be smaller than its clip; face boxes are in the clip's own pixels.
      if (live || !frameWidth) controller.setFrameSize(frame.width, frame.height);
      const surface = presenter.current;
      if (!surface) { frame.bitmap.close(); return; }
      await surface.draw([frame.bitmap], { mode: 'single', ...controller.transform, wipeRatio: controller.wipeRatio });
    }, props.onPlayEnd, (reason) => setStreamFailure({ key: streamKey, message: reason }));
    if (live) adapter.startLive();
    else {
      const at = transientStore.getState().playheadFrame;
      adapter.startPlay({ index: targetIndex, range: [at > frameStart && at < frameEnd ? at : frameStart, frameEnd], fps, width: Math.min(frameWidth || 960, 1920) });
    }
    return () => adapter.dispose();
  }, [controller, dynamic, fps, frameEnd, frameHeight, frameStart, frameWidth, live, props.onPlayEnd, streamKey, targetIndex]);

  const registerFace = (index: number, bbox: readonly [number, number, number, number], element: HTMLButtonElement | null) => {
    registrations.current.get(index)?.();
    registrations.current.delete(index);
    if (element) registrations.current.set(index, controller.registerFace(element, bbox));
  };

  return <ViewportProvider value={controller}>
    <section className="viewport-host viewport-host--studio" data-testid="StudioViewportHost" aria-label="Studio viewport">
      <ViewportSurface controller={controller} sources={sources} mode={canvasMode} frameWidth={frameWidth} frameHeight={frameHeight} dynamic={dynamic} busy={props.busy} error={streamError || props.error} presenterRef={presenter} allowFlicker={mode === 'swap' && !dynamic} allowPeek={!dynamic && !!original} peekSourceSlot={mode === 'swap' ? 1 : 0}>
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
        {props.children}
      </ViewportSurface>
    </section>
  </ViewportProvider>;
}
