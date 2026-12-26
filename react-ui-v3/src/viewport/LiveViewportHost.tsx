import { useEffect, useMemo, useRef } from 'react';
import type { LiveViewportProps } from '@state/contracts';
import { countRender } from '@state/renderCounter';
import { FrameStreamAdapter } from './FrameStreamAdapter';
import { GpuFramePresenter } from './GpuFramePresenter';
import { ViewportController } from './ViewportController';
import { ViewportProvider } from './useViewport';
import { ViewportSurface } from './ViewportSurface';
import './viewport.css';

export default function LiveViewportHost({ active, fallbackUrl, label }: LiveViewportProps) {
  countRender('LiveViewportHost');
  const controller = useMemo(() => new ViewportController(), []);
  const sources = useMemo(() => [fallbackUrl], [fallbackUrl]);
  const presenter = useRef<GpuFramePresenter | null>(null);

  useEffect(() => {
    controller.resume();
    return () => controller.destroy();
  }, [controller]);

  useEffect(() => {
    if (!active) return;
    const adapter = new FrameStreamAdapter(async (frame) => {
      controller.setFrameSize(frame.width, frame.height);
      const surface = presenter.current;
      if (!surface) { frame.bitmap.close(); return; }
      await surface.draw([frame.bitmap], { mode: 'single', ...controller.transform, wipeRatio: controller.wipeRatio });
    });
    adapter.startLive();
    return () => adapter.dispose();
  }, [active, controller]);

  return <ViewportProvider value={controller}>
    <section className="viewport-host viewport-host--live" data-testid="LiveViewportHost" aria-label={label}>
      <ViewportSurface controller={controller} sources={sources} mode="single" frameWidth={1280} frameHeight={720} dynamic={active} presenterRef={presenter}>
        <span className="viewport-grid__label">{label}{active ? ' · Live' : ''}</span>
      </ViewportSurface>
    </section>
  </ViewportProvider>;
}
