import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react';
import { setTransient, transientStore } from '@state/transientStore';
import { GpuFramePresenter, type CanvasViewMode, type PresenterOptions } from './GpuFramePresenter';
import type { ViewportController } from './ViewportController';
import './viewport.css';

interface Props {
  controller: ViewportController;
  sources: readonly (string | null)[];
  mode: CanvasViewMode;
  frameWidth: number;
  frameHeight: number;
  dynamic?: boolean;
  busy?: boolean;
  error?: string | null;
  presenterRef?: { current: GpuFramePresenter | null };
  children?: ReactNode;
}
type LoadState = { key: string; state: 'ready' } | { key: string; state: 'error'; message: string };

async function loadLocalBitmap(source: string): Promise<ImageBitmap> {
  const url = new URL(source, window.location.href);
  if (url.origin !== window.location.origin && url.protocol !== 'data:') throw new Error('Only local preview images can be shown here');
  const response = await fetch(url, { credentials: 'same-origin' });
  if (!response.ok) throw new Error(`Preview image returned HTTP ${response.status}`);
  const blob = await response.blob();
  if (!blob.type.includes('svg')) {
    try { return await createImageBitmap(blob); } catch { /* fall through to Image decode for SVG/non-standard blobs */ }
  }
  const objectUrl = URL.createObjectURL(blob);
  try {
    const img = new Image();
    img.decoding = 'sync';
    await new Promise<void>((resolve, reject) => {
      img.onload = () => resolve();
      img.onerror = () => reject(new Error('The source image could not be decoded.'));
      img.src = objectUrl;
    });
    const width = Math.max(1, img.naturalWidth || 1280);
    const height = Math.max(1, img.naturalHeight || 720);
    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    const context = canvas.getContext('2d');
    if (!context) throw new Error('2D canvas is unavailable');
    context.drawImage(img, 0, 0, width, height);
    return await createImageBitmap(canvas);
  } finally {
    URL.revokeObjectURL(objectUrl);
  }
}

function presenterOptions(controller: ViewportController, mode: CanvasViewMode): PresenterOptions {
  return { mode, ...controller.transform, wipeRatio: controller.wipeRatio };
}

export function ViewportSurface({ controller, sources, mode, frameWidth, frameHeight, dynamic = false, busy = false, error = null, presenterRef, children }: Props) {
  const hostRef = useRef<HTMLDivElement>(null);
  const zoomRef = useRef<HTMLSpanElement>(null);
  const presenter = useRef<GpuFramePresenter | null>(null);
  const drag = useRef<{ pointerId: number; x: number; y: number } | null>(null);
  const [loadState, setLoadState] = useState<LoadState | null>(null);
  const [loupe, setLoupe] = useState(false);
  const [scopes, setScopes] = useState(false);
  const sourceKey = `${mode}\u0000${sources.join('\u0000')}`;
  const matchingLoadState = loadState?.key === sourceKey ? loadState : null;
  const loading = !dynamic && sources.some(Boolean) && matchingLoadState === null;
  const loadError = matchingLoadState?.state === 'error' ? matchingLoadState.message : null;

  useEffect(() => {
    const host = hostRef.current;
    if (!host) return;
    const surface = new GpuFramePresenter(host);
    presenter.current = surface;
    if (presenterRef) presenterRef.current = surface;
    const resize = new ResizeObserver(([entry]) => controller.setViewportSize(entry.contentRect.width, entry.contentRect.height));
    resize.observe(host);
    return () => {
      resize.disconnect();
      surface.dispose();
      presenter.current = null;
      if (presenterRef) presenterRef.current = null;
    };
  }, [controller, presenterRef]);

  useEffect(() => {
    controller.setFrameSize(frameWidth, frameHeight);
  }, [controller, frameWidth, frameHeight]);

  useEffect(() => controller.subscribe(() => {
    presenter.current?.update(presenterOptions(controller, mode));
    if (zoomRef.current) zoomRef.current.textContent = `${Math.round(controller.transform.zoom * 100)}%`;
  }), [controller, mode]);

  useEffect(() => {
    if (dynamic || !sources.some(Boolean)) return;
    let cancelled = false;
    void (async () => {
      const results = await Promise.allSettled(sources.map((source) => source ? loadLocalBitmap(source) : Promise.resolve(null)));
      const images = results.map((result) => result.status === 'fulfilled' ? result.value : null);
      if (cancelled) { images.forEach((image) => image?.close()); return; }
      const failed = results.find((result): result is PromiseRejectedResult => result.status === 'rejected');
      if (failed) {
        images.forEach((image) => image?.close());
        throw failed.reason;
      }
      await presenter.current?.draw(images, presenterOptions(controller, mode));
      if (!cancelled) setLoadState({ key: sourceKey, state: 'ready' });
    })()
      .catch((reason: unknown) => { if (!cancelled) setLoadState({ key: sourceKey, state: 'error', message: reason instanceof Error ? reason.message : String(reason) }); });
    return () => { cancelled = true; };
  }, [controller, dynamic, mode, sourceKey, sources]);

  const screenPoint = useCallback((event: PointerEvent | React.PointerEvent<HTMLDivElement>) => {
    const rect = hostRef.current?.getBoundingClientRect();
    return rect ? { x: event.clientX - rect.left, y: event.clientY - rect.top } : { x: 0, y: 0 };
  }, []);

  useEffect(() => {
    const host = hostRef.current;
    if (!host) return;
    const onWheel = (event: WheelEvent) => {
      event.preventDefault();
      controller.zoomAt({ x: event.clientX - host.getBoundingClientRect().left, y: event.clientY - host.getBoundingClientRect().top }, Math.exp(-event.deltaY * 0.0015));
    };
    host.addEventListener('wheel', onWheel, { passive: false });
    return () => host.removeEventListener('wheel', onWheel);
  }, [controller]);

  const onPointerDown = (event: React.PointerEvent<HTMLDivElement>) => {
    if (event.button !== 0 || (event.target instanceof Element && event.target.closest('.viewport__toolbar,.viewport__face,.viewport__wipe,.roto-canvas,.st-mask'))) return;
    drag.current = { pointerId: event.pointerId, x: event.clientX, y: event.clientY };
    event.currentTarget.setPointerCapture(event.pointerId);
  };
  const onPointerMove = (event: React.PointerEvent<HTMLDivElement>) => {
    if (drag.current?.pointerId === event.pointerId) {
      const delta = { x: event.clientX - drag.current.x, y: event.clientY - drag.current.y };
      drag.current.x = event.clientX;
      drag.current.y = event.clientY;
      controller.panBy(delta);
      return;
    }
    const local = screenPoint(event);
    const world = controller.screenToWorld(local);
    if (world.x >= 0 && world.y >= 0 && world.x < frameWidth && world.y < frameHeight) {
      setTransient({ hoverPixel: { x: Math.floor(world.x), y: Math.floor(world.y) } });
    } else {
      setTransient({ hoverPixel: null });
    }
  };
  const onPointerUp = (event: React.PointerEvent<HTMLDivElement>) => {
    if (drag.current?.pointerId === event.pointerId) drag.current = null;
  };

  return <div className="viewport" ref={hostRef} onPointerDown={onPointerDown} onPointerMove={onPointerMove} onPointerUp={onPointerUp} onPointerCancel={onPointerUp} onPointerLeave={() => setTransient({ hoverPixel: null })}>
    <div className="viewport__picture" />
    <div className="viewport__overlay">{children}</div>
    <div className="viewport__toolbar" aria-label="Viewport controls">
      <button type="button" onClick={() => controller.fit()}>Fit</button>
      <button type="button" onClick={() => controller.oneToOne()}>100%</button>
      <button type="button" aria-label="Zoom out" onClick={() => controller.zoomAt({ x: (hostRef.current?.clientWidth ?? 0) / 2, y: (hostRef.current?.clientHeight ?? 0) / 2 }, 1 / 1.2)}>−</button>
      <button type="button" aria-label="Zoom in" onClick={() => controller.zoomAt({ x: (hostRef.current?.clientWidth ?? 0) / 2, y: (hostRef.current?.clientHeight ?? 0) / 2 }, 1.2)}>+</button>
      <span ref={zoomRef} className="viewport__zoom">{Math.round(controller.transform.zoom * 100)}%</span>
      <span className="viewport__toolbar-gap" />
      <button type="button" aria-pressed={loupe} onClick={() => setLoupe((value) => !value)}>Loupe</button>
      <button type="button" aria-pressed={scopes} onClick={() => setScopes((value) => !value)}>Scopes</button>
    </div>
    {(busy || loading) && <div className="viewport__status" role="status">{busy ? 'Waiting for frame' : 'Loading picture'}</div>}
    {(error || loadError) && <div className="viewport__status viewport__status--error" role="alert">{error || loadError}</div>}
    {!busy && !loading && !error && !loadError && !dynamic && !sources.some(Boolean) && <div className="viewport__empty">No picture loaded</div>}
    {loupe && <Loupe presenter={presenter} controller={controller} />}
    {scopes && <Scopes presenter={presenter} />}
  </div>;
}

function Loupe({ presenter, controller }: { presenter: { current: GpuFramePresenter | null }; controller: ViewportController }) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    let active = true;
    let last = 0;
    const paint = async () => {
      const point = transientStore.getState().hoverPixel;
      const surface = presenter.current;
      const canvas = canvasRef.current;
      if (!active || !point || !surface || !canvas || performance.now() - last < 90) return;
      last = performance.now();
      try {
        const frame = await surface.capturePixels();
        if (!active) return;
        const source = document.createElement('canvas');
        source.width = frame.width;
        source.height = frame.height;
        const context = source.getContext('2d');
        if (!context) return;
        context.putImageData(new ImageData(new Uint8ClampedArray(frame.data), frame.width, frame.height), 0, 0);
        const screen = controller.worldToScreen(point);
        const ratio = frame.width / Math.max(1, surface.element.clientWidth);
        const x = Math.round(screen.x * ratio), y = Math.round(screen.y * ratio);
        const out = canvas.getContext('2d');
        if (!out) return;
        out.imageSmoothingEnabled = false;
        out.clearRect(0, 0, canvas.width, canvas.height);
        out.drawImage(source, Math.max(0, x - 8), Math.max(0, y - 8), 16, 16, 0, 0, canvas.width, canvas.height);
      } catch { /* a lost surface is already falling back */ }
    };
    const timer = window.setInterval(() => { if (transientStore.getState().hoverPixel) void paint(); }, 90);
    const off = transientStore.subscribe((state, previous) => { if (state.hoverPixel !== previous.hoverPixel) void paint(); });
    return () => { active = false; clearInterval(timer); off(); };
  }, [controller, presenter]);
  return <canvas ref={canvasRef} className="viewport__loupe" width={144} height={144} aria-label="Pixel loupe" />;
}

function Scopes({ presenter }: { presenter: { current: GpuFramePresenter | null } }) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    let active = true;
    const sample = async () => {
      const surface = presenter.current;
      const canvas = canvasRef.current;
      if (!surface || !canvas) return;
      try {
        const frame = await surface.capturePixels();
        if (!active) return;
        const context = canvas.getContext('2d');
        if (!context) return;
        drawScopes(context, frame.data, frame.width, frame.height, canvas.width, canvas.height);
      } catch { /* the surface may be changing backend */ }
    };
    void sample();
    const timer = window.setInterval(() => { void sample(); }, 250);
    return () => { active = false; clearInterval(timer); };
  }, [presenter]);
  return <canvas ref={canvasRef} className="viewport__scopes" width={384} height={150} aria-label="Waveform, RGB parade and vectorscope" />;
}

function drawScopes(context: CanvasRenderingContext2D, pixels: Uint8ClampedArray, sourceWidth: number, sourceHeight: number, width: number, height: number): void {
  context.clearRect(0, 0, width, height);
  const styles = getComputedStyle(context.canvas);
  context.fillStyle = styles.getPropertyValue('--well');
  context.fillRect(0, 0, width, height);
  const labels = ['Waveform', 'RGB parade', 'Vectorscope'];
  context.font = '11px var(--font-mono)';
  context.fillStyle = styles.getPropertyValue('--text-2');
  labels.forEach((label, index) => context.fillText(label, 8 + index * width / 3, 14));
  const cell = width / 3;
  const step = Math.max(4, Math.floor(Math.max(sourceWidth, sourceHeight) / 100));
  const colours = [styles.getPropertyValue('--series-1'), styles.getPropertyValue('--series-2'), styles.getPropertyValue('--series-3')];
  for (let x = 0; x < sourceWidth; x += step) {
    for (let y = 0; y < sourceHeight; y += step) {
      const offset = (y * sourceWidth + x) * 4;
      const r = pixels[offset], g = pixels[offset + 1], b = pixels[offset + 2];
      const luma = (r * 0.2126 + g * 0.7152 + b * 0.0722) / 255;
      context.fillStyle = colours[0];
      context.fillRect(8 + x / sourceWidth * (cell - 16), height - 8 - luma * (height - 30), 1.5, 1.5);
      for (let channel = 0; channel < 3; channel += 1) {
        context.fillStyle = colours[channel];
        const value = pixels[offset + channel] / 255;
        context.fillRect(cell + 8 + channel * (cell - 16) / 3 + x / sourceWidth * (cell - 16) / 3, height - 8 - value * (height - 30), 1, 1);
      }
      const cb = (b - luma * 255) / 255, cr = (r - luma * 255) / 255;
      context.fillStyle = colours[2];
      context.fillRect(cell * 2 + cell / 2 + cr * (cell - 24), height / 2 - cb * (height - 32), 1.3, 1.3);
    }
  }
}
