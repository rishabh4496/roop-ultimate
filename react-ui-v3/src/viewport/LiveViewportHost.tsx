import { useEffect, useMemo, useRef, useState } from 'react';
import type { LiveViewportProps } from '@state/contracts';
import { countRender } from '@state/renderCounter';
import { FrameStreamAdapter } from './FrameStreamAdapter';
import { GpuFramePresenter } from './GpuFramePresenter';
import { ViewportController } from './ViewportController';
import { ViewportProvider } from './useViewport';
import { ViewportSurface } from './ViewportSurface';
import { notify } from '@state/notices';
import './viewport.css';

export default function LiveViewportHost({ active, fallbackUrl, label, mirror = false, onMirrorChange, onMeasure }: LiveViewportProps & { mirror?: boolean; onMirrorChange?: () => void; onMeasure?: (measure: { fps: number; drawMs: number }) => void }) {
  countRender('LiveViewportHost');
  const controller = useMemo(() => new ViewportController(), []);
  const sources = useMemo(() => [fallbackUrl], [fallbackUrl]);
  const presenter = useRef<GpuFramePresenter | null>(null);
  const [frameReady, setFrameReady] = useState(false);

  useEffect(() => {
    controller.resume();
    return () => controller.destroy();
  }, [controller]);

  useEffect(() => {
    if (!active) return;
    let lastFrame = 0;
    let fps = 0;
    let drawMs = 0;
    const report = window.setInterval(() => { if (!document.hidden) onMeasure?.({ fps: lastFrame && performance.now() - lastFrame < 2500 ? fps : 0, drawMs }); }, 1000);
    const adapter = new FrameStreamAdapter(async (frame) => {
      controller.setFrameSize(frame.width, frame.height);
      const surface = presenter.current;
      if (!surface) { frame.bitmap.close(); return; }
      const started = performance.now();
      await surface.draw([frame.bitmap], { mode: 'single', ...controller.transform, wipeRatio: controller.wipeRatio });
      const now = performance.now();
      setFrameReady(true);
      drawMs = now - started;
      if (lastFrame) { const instant = 1000 / Math.max(1, now - lastFrame); fps = fps ? fps * 0.8 + instant * 0.2 : instant; }
      lastFrame = now;
    });
    adapter.startLive();
    return () => { clearInterval(report); adapter.dispose(); };
  }, [active, controller, onMeasure]);

  return <ViewportProvider value={controller}>
    <section className="viewport-host viewport-host--live" data-testid="LiveViewportHost" aria-label={label} data-mirror={mirror}>
      <ViewportSurface controller={controller} sources={sources} mode="single" frameWidth={1280} frameHeight={720} dynamic={active} presenterRef={presenter} showToolbar={false}>
        <span className="viewport-grid__label">{label}{active ? ' · Live' : ''}</span>
        {active && frameReady && <div className="viewport__live-actions" aria-label="Live picture actions">
          <button type="button" aria-label="Mirror the preview" aria-pressed={mirror} onClick={onMirrorChange}>↔</button>
          <button type="button" aria-label="Save the current frame" onClick={() => {
            const canvas = presenter.current?.paintedCanvas();
            if (!canvas) { notify('There is no frame to save yet', 'warn'); return; }
            canvas.toBlob((blob) => {
              if (!blob) { notify('Could not encode the frame', 'error'); return; }
              const url = URL.createObjectURL(blob);
              const link = document.createElement('a'); link.href = url; link.download = `live-${new Date().toISOString().replace(/[:.]/g, '-')}.png`; link.click();
              window.setTimeout(() => URL.revokeObjectURL(url), 1000);
            }, 'image/png');
          }}>Save frame</button>
          <button type="button" aria-label="Fullscreen preview" onClick={() => {
            const section = presenter.current?.element.closest('.viewport-host--live');
            if (section?.requestFullscreen) void section.requestFullscreen().catch(() => notify('The browser refused fullscreen', 'warn'));
          }}>Fullscreen</button>
        </div>}
      </ViewportSurface>
    </section>
  </ViewportProvider>;
}
