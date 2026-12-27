import { useCallback, useEffect, useEffectEvent, useRef, useState, type ReactNode } from 'react';
import { countRender } from '@state/renderCounter';
import { setTransient, transientStore } from '@state/transientStore';
import { notify } from '@state/notices';
import { usePref } from '../engine/models/prefs';
import { GpuFramePresenter, type CanvasViewMode, type CompareStyle, type PresenterOptions, type ViewBackdrop } from './GpuFramePresenter';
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
  showToolbar?: boolean;
  allowFlicker?: boolean;
  allowPeek?: boolean;
  peekSourceSlot?: 0 | 1;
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

interface ViewOptions { compare: CompareStyle; blend: number; orientation: 'vertical' | 'horizontal'; backdrop: ViewBackdrop; guides: boolean; thirds: boolean; cross: boolean; action: boolean; title: boolean; aspect: 'off' | '16:9' | '9:16' | '1:1' | '4:5' | '2.39:1'; labels: boolean; minimap: boolean; loupe: boolean; loupeZoom: 3.5 | 8; scopes: boolean; scopeKind: 'parade' | 'luma' | 'vector'; scopeSide: 'swap' | 'orig'; flickerHz: 1 | 2 | 3 }
const DEFAULT_VIEW: ViewOptions = { compare: 'wipe', blend: 50, orientation: 'vertical', backdrop: 'void', guides: true, thirds: false, cross: false, action: false, title: false, aspect: 'off', labels: true, minimap: true, loupe: false, loupeZoom: 3.5, scopes: false, scopeKind: 'parade', scopeSide: 'swap', flickerHz: 2 };
const validView = (value: unknown): value is ViewOptions => {
  if (!value || typeof value !== 'object') return false;
  const v = value as Partial<ViewOptions>;
  return ['wipe', 'blend', 'diff'].includes(v.compare ?? '') && typeof v.blend === 'number' && v.blend >= 0 && v.blend <= 100
    && ['vertical', 'horizontal'].includes(v.orientation ?? '') && ['void', 'black', 'grey', 'checker'].includes(v.backdrop ?? '')
    && ['off', '16:9', '9:16', '1:1', '4:5', '2.39:1'].includes(v.aspect ?? '')
    && ['guides', 'thirds', 'cross', 'action', 'title', 'labels', 'minimap', 'loupe', 'scopes'].every((key) => typeof v[key as keyof ViewOptions] === 'boolean')
    && [3.5, 8].includes(v.loupeZoom ?? 0) && ['parade', 'luma', 'vector'].includes(v.scopeKind ?? '') && ['swap', 'orig'].includes(v.scopeSide ?? '') && [1, 2, 3].includes(v.flickerHz ?? 0);
};
function presenterOptions(controller: ViewportController, mode: CanvasViewMode, view: ViewOptions, singleSlot: 0 | 1 = 0): PresenterOptions {
  return { mode, ...controller.transform, wipeRatio: controller.wipeRatio, compareStyle: view.compare, blendPct: view.blend, wipeOrientation: view.orientation, backdrop: view.backdrop, singleSlot };
}

export function ViewportSurface({ controller, sources, mode, frameWidth, frameHeight, dynamic = false, busy = false, error = null, presenterRef, showToolbar = true, allowFlicker = false, allowPeek = false, peekSourceSlot = 0, children }: Props) {
  countRender('ViewportSurface');
  const hostRef = useRef<HTMLDivElement>(null);
  const zoomRef = useRef<HTMLSpanElement>(null);
  const zoomInputRef = useRef<HTMLInputElement>(null);
  const mapRef = useRef<HTMLDivElement>(null);
  const mapWindowRef = useRef<HTMLSpanElement>(null);
  const presenter = useRef<GpuFramePresenter | null>(null);
  const drag = useRef<{ pointerId: number; x: number; y: number } | null>(null);
  const [loadState, setLoadState] = useState<LoadState | null>(null);
  const [view, setView] = usePref<ViewOptions>('viewport.view', DEFAULT_VIEW, validView);
  const [viewMenu, setViewMenu] = useState(false);
  const [fullscreen, setFullscreen] = useState(false);
  const [flicker, setFlicker] = useState(false);
  const [flickerOriginal, setFlickerOriginal] = useState(false);
  const [peekOriginal, setPeekOriginal] = useState(false);
  const peekRef = useRef(false);
  const updateView = useCallback((patch: Partial<ViewOptions>) => setView((current) => ({ ...current, ...patch })), [setView]);
  // Read when the pictures arrive: a changed option repaints them, it does not load them again.
  const options = useEffectEvent(() => presenterOptions(controller, peekOriginal ? 'single' : mode, view, peekOriginal ? peekSourceSlot : 0));
  const liveOptions = useCallback(() => presenterOptions(controller, peekOriginal ? 'single' : mode, view, peekOriginal ? peekSourceSlot : allowFlicker && flicker && flickerOriginal ? 1 : 0), [allowFlicker, controller, flicker, flickerOriginal, mode, peekOriginal, peekSourceSlot, view]);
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
    presenter.current?.update(liveOptions());
    if (zoomRef.current) zoomRef.current.textContent = `${Math.round(controller.scalePercent)}%`;
    if (zoomInputRef.current && document.activeElement !== zoomInputRef.current) zoomInputRef.current.value = String(Math.round(controller.scalePercent));
  }), [controller, mode, liveOptions]);

  useEffect(() => { presenter.current?.update(liveOptions()); }, [liveOptions]);

  useEffect(() => {
    const paint = () => {
      const map = mapRef.current;
      const windowBox = mapWindowRef.current;
      const host = hostRef.current;
      if (!map || !windowBox || !host) return;
      const rect = controller.imageRect();
      const width = host.clientWidth;
      const height = host.clientHeight;
      map.hidden = controller.transform.zoom <= 1;
      windowBox.style.left = `${Math.max(0, -rect.left / Math.max(rect.width, width) * 100)}%`;
      windowBox.style.top = `${Math.max(0, -rect.top / Math.max(rect.height, height) * 100)}%`;
      windowBox.style.width = `${Math.min(100, width / Math.max(rect.width, width) * 100)}%`;
      windowBox.style.height = `${Math.min(100, height / Math.max(rect.height, height) * 100)}%`;
    };
    paint();
    return controller.subscribe(paint);
  }, [controller]);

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
      await presenter.current?.draw(images, options());
      if (!cancelled) setLoadState({ key: sourceKey, state: 'ready' });
    })()
      .catch((reason: unknown) => { if (!cancelled) setLoadState({ key: sourceKey, state: 'error', message: reason instanceof Error ? reason.message : String(reason) }); });
    return () => { cancelled = true; };
  }, [controller, dynamic, mode, sourceKey, sources]);

  useEffect(() => {
    const onFullscreen = () => setFullscreen(document.fullscreenElement === hostRef.current);
    document.addEventListener('fullscreenchange', onFullscreen);
    return () => document.removeEventListener('fullscreenchange', onFullscreen);
  }, []);

  const toggleFullscreen = useCallback(async () => {
    const host = hostRef.current;
    const request = document.fullscreenElement ? document.exitFullscreen() : host?.requestFullscreen();
    if (!request) return;
    try { await request; }
    catch { notify('The browser refused fullscreen', 'warn'); }
  }, []);

  useEffect(() => {
    if (!showToolbar) return;
    const active = () => { const host = hostRef.current; return !!host && (host.matches(':hover') || host.contains(document.activeElement)); };
    const setPeek = (value: boolean) => {
      if (peekRef.current === value) return;
      peekRef.current = value;
      setPeekOriginal(value);
    };
    const onKey = (event: KeyboardEvent) => {
      if (event.ctrlKey || event.metaKey || event.altKey || event.defaultPrevented || event.target instanceof HTMLElement && event.target.closest('input,select,textarea,[contenteditable="true"],[role="slider"],[role="combobox"],[role="dialog"],dialog[open]')) return;
      if (!active()) return;
      if (allowPeek && (event.key === '\\' || event.code === 'Backslash')) { if (!event.repeat) setPeek(true); event.preventDefault(); return; }
      const centre = { x: (hostRef.current?.clientWidth ?? 0) / 2, y: (hostRef.current?.clientHeight ?? 0) / 2 };
      if (event.key === '0') controller.fit();
      else if (event.key === '9') controller.fill();
      else if (event.key === '1') controller.setScale(100);
      else if (event.key === '2') controller.setScale(200);
      else if (event.key === '4') controller.setScale(400);
      else if (event.key === '+' || event.key === '=') controller.zoomAt(centre, 1.25);
      else if (event.key === '-') controller.zoomAt(centre, 1 / 1.25);
      else if (event.key.toLowerCase() === 'l') updateView({ loupe: !view.loupe });
      else if (event.key.toLowerCase() === 'g') updateView({ guides: !view.guides });
      else if (event.shiftKey && event.key.toLowerCase() === 'f') { event.preventDefault(); void toggleFullscreen(); }
      else return;
      event.preventDefault();
    };
    const onKeyUp = (event: KeyboardEvent) => { if (allowPeek && (event.key === '\\' || event.code === 'Backslash') && peekRef.current) { setPeek(false); event.preventDefault(); } };
    const onBlur = () => setPeek(false);
    window.addEventListener('keydown', onKey);
    window.addEventListener('keyup', onKeyUp);
    window.addEventListener('blur', onBlur);
    return () => { window.removeEventListener('keydown', onKey); window.removeEventListener('keyup', onKeyUp); window.removeEventListener('blur', onBlur); peekRef.current = false; };
  }, [allowPeek, controller, showToolbar, view, updateView, toggleFullscreen]);

  useEffect(() => {
    if (!allowFlicker || !flicker) return;
    const timer = window.setInterval(() => setFlickerOriginal((value) => !value), 1000 / (view.flickerHz * 2));
    return () => clearInterval(timer);
  }, [allowFlicker, flicker, view.flickerHz]);

  const saveFrame = () => {
    const canvas = presenter.current?.element;
    if (!canvas || !sources.some(Boolean) || !dynamic && matchingLoadState?.state !== 'ready') { notify('There is no frame to save yet', 'warn'); return; }
    presenter.current?.paintedCanvas().toBlob((blob) => {
      if (!blob) { notify('Could not encode the frame', 'error'); return; }
      const url = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = url; link.download = `frame-${new Date().toISOString().replace(/[:.]/g, '-')}.png`;
      document.body.append(link); link.click(); link.remove(); window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    }, 'image/png');
  };
  const copyFrame = async () => {
    const canvas = presenter.current?.element;
    if (!canvas || !dynamic && matchingLoadState?.state !== 'ready') { notify('There is no frame to copy yet', 'warn'); return; }
    if (!navigator.clipboard?.write || typeof ClipboardItem === 'undefined') { notify('Copying a frame is not supported by this browser', 'warn'); return; }
    const blob = await new Promise<Blob | null>((resolve) => presenter.current ? presenter.current.paintedCanvas().toBlob(resolve, 'image/png') : resolve(null));
    if (!blob) { notify('Could not encode the frame', 'error'); return; }
    try { await navigator.clipboard.write([new ClipboardItem({ 'image/png': blob })]); notify('Frame copied', 'success'); }
    catch { notify('The browser refused clipboard access', 'warn'); }
  };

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
    if (event.button !== 0 || (event.target instanceof Element && event.target.closest('.viewport__toolbar,.viewport__options,.viewport__face,.viewport__wipe,.roto-canvas,.st-mask'))) return;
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

  const showMap = view.minimap;
  return <div className="viewport" ref={hostRef} data-compare-style={view.compare} data-backdrop={view.backdrop} data-guides={view.guides} data-labels={view.labels} data-peeking-original={peekOriginal} onPointerDown={onPointerDown} onPointerMove={onPointerMove} onPointerUp={onPointerUp} onPointerCancel={onPointerUp} onPointerLeave={() => setTransient({ hoverPixel: null })}>
    <div className="viewport__picture" />
    <div className="viewport__overlay">{children}
      {showToolbar && view.guides && <div className="viewport__guides" aria-hidden="true">
        {view.thirds && <div className="viewport__guide-thirds" />}{view.cross && <div className="viewport__guide-cross" />}
        {view.action && <div className="viewport__guide-safe" style={{ inset: '3.5%' }} />}{view.title && <div className="viewport__guide-safe" style={{ inset: '5%' }} />}
      </div>}
    </div>
    {showToolbar && <div className="viewport__toolbar" aria-label="Viewport controls">
      <button type="button" onClick={() => controller.fit()} title="Fit (0)">Fit</button>
      <button type="button" onClick={() => controller.fill()} title="Fill (9)">Fill</button>
      <button type="button" onClick={() => controller.oneToOne()}>100%</button>
      <button type="button" aria-label="Zoom out" onClick={() => controller.zoomAt({ x: (hostRef.current?.clientWidth ?? 0) / 2, y: (hostRef.current?.clientHeight ?? 0) / 2 }, 1 / 1.2)}>−</button>
      <button type="button" aria-label="Zoom in" onClick={() => controller.zoomAt({ x: (hostRef.current?.clientWidth ?? 0) / 2, y: (hostRef.current?.clientHeight ?? 0) / 2 }, 1.2)}>+</button>
      <span ref={zoomRef} className="viewport__zoom">{Math.round(controller.scalePercent)}%</span>
      <span className="viewport__toolbar-gap" />
      <button type="button" aria-pressed={view.loupe} onClick={() => updateView({ loupe: !view.loupe })} title={`Loupe (${view.loupeZoom}x, L)`}>Loupe</button>
      <button type="button" aria-pressed={view.scopes} onClick={() => updateView({ scopes: !view.scopes })}>Scopes</button>
      {allowFlicker && <button type="button" aria-pressed={flicker} onClick={() => setFlicker((value) => !value)}>Flicker</button>}
      <button type="button" aria-pressed={viewMenu} aria-expanded={viewMenu} onClick={() => setViewMenu((value) => !value)}>View options</button>
    </div>}
    {showToolbar && viewMenu && <div className="viewport__options" role="dialog" aria-label="Guides and view options">
      <label>Compare as<select aria-label="Compare as" value={view.compare} onChange={(event) => updateView({ compare: event.target.value as CompareStyle })}><option value="wipe">Split wipe</option><option value="blend">Alpha blend</option><option value="diff">Difference</option></select></label>
      <div className="viewport__zoom-options">
        <label>Zoom percent<input ref={zoomInputRef} aria-label="Zoom percent" type="number" min="10" max="800" defaultValue={Math.round(controller.scalePercent)} onKeyDown={(event) => { if (event.key === 'Enter') { event.preventDefault(); controller.setScale(Number(event.currentTarget.value)); } }} /></label>
        <button type="button" onClick={() => { const value = Number(zoomInputRef.current?.value); if (Number.isFinite(value)) controller.setScale(value); }}>Set zoom</button>
        <div role="group" aria-label="Zoom presets">{[25, 50, 100, 200, 400, 800].map((value) => <button key={value} type="button" onClick={() => { controller.setScale(value); if (zoomInputRef.current) zoomInputRef.current.value = String(value); }}>{value}%</button>)}</div>
      </div>
      {view.compare === 'blend' && <label>Blend amount<input aria-label="Blend amount" type="range" min="0" max="100" value={view.blend} onChange={(event) => updateView({ blend: Number(event.target.value) })} /></label>}
      {view.compare === 'wipe' && <label>Wipe direction<select aria-label="Wipe direction" value={view.orientation} onChange={(event) => updateView({ orientation: event.target.value as ViewOptions['orientation'] })}><option value="vertical">Vertical</option><option value="horizontal">Horizontal</option></select></label>}
      <label>Backdrop<select aria-label="Backdrop" value={view.backdrop} onChange={(event) => updateView({ backdrop: event.target.value as ViewBackdrop })}><option value="void">Dark</option><option value="checker">Checker</option><option value="black">Black</option><option value="grey">Grey</option></select></label>
      <label>Aspect frame<select aria-label="Aspect frame" value={view.aspect} onChange={(event) => updateView({ aspect: event.target.value as ViewOptions['aspect'] })}><option value="off">Off</option><option>16:9</option><option>9:16</option><option>1:1</option><option>4:5</option><option>2.39:1</option></select></label>
      <label>Loupe magnification<select aria-label="Loupe magnification" value={view.loupeZoom} onChange={(event) => updateView({ loupeZoom: Number(event.target.value) as ViewOptions['loupeZoom'] })}><option value="3.5">3.5×</option><option value="8">8×</option></select></label>
      <label>Scope view<select aria-label="Scope view" value={view.scopeKind} onChange={(event) => updateView({ scopeKind: event.target.value as ViewOptions['scopeKind'] })}><option value="parade">RGB parade</option><option value="luma">Waveform</option><option value="vector">Vectorscope</option></select></label>
      <label>Scope source<select aria-label="Scope source" value={view.scopeSide} onChange={(event) => updateView({ scopeSide: event.target.value as ViewOptions['scopeSide'] })}><option value="swap">Swap</option><option value="orig">Original</option></select></label>
      {allowFlicker && <label>Flicker rate<select aria-label="Flicker rate" value={view.flickerHz} onChange={(event) => updateView({ flickerHz: Number(event.target.value) as ViewOptions['flickerHz'] })}><option value="1">1 Hz</option><option value="2">2 Hz</option><option value="3">3 Hz</option></select></label>}
      {(['guides', 'thirds', 'cross', 'action', 'title', 'labels', 'minimap', 'loupe', 'scopes'] as const).map((key) => <label key={key} className="viewport__option-toggle"><input type="checkbox" checked={view[key]} onChange={(event) => updateView({ [key]: event.target.checked })} />{({ guides: 'Show guides', thirds: 'Rule of thirds', cross: 'Centre cross', action: 'Action safe', title: 'Title safe', labels: 'Face labels', minimap: 'Navigator', loupe: 'Pixel loupe', scopes: 'Scopes' } as const)[key]}</label>)}
      <div role="group" aria-label="Frame actions">
        <button type="button" onClick={saveFrame}>Save frame</button>
        <button type="button" onClick={() => { void copyFrame(); }}>Copy frame</button>
        <button type="button" onClick={() => { void toggleFullscreen(); }}>{fullscreen ? 'Exit fullscreen' : 'Fullscreen'}</button>
      </div>
      <button type="button" onClick={() => setViewMenu(false)}>Close</button>
    </div>}
    {showToolbar && mode === 'compare' && view.compare === 'wipe' && <Wipe controller={controller} orientation={view.orientation} />}
    {(busy || loading) && <div className="viewport__status" role="status">{busy ? 'Waiting for frame' : 'Loading picture'}</div>}
    {(error || loadError) && <div className="viewport__status viewport__status--error" role="alert">{error || loadError}</div>}
    {!busy && !loading && !error && !loadError && !dynamic && !sources.some(Boolean) && <div className="viewport__empty">No picture loaded</div>}
    {showToolbar && view.aspect !== 'off' && <div className="viewport__aspect" style={{ aspectRatio: view.aspect.replace(':', ' / '), width: view.aspect.startsWith('9:') || view.aspect.startsWith('4:') ? 'min(100%, 40%)' : 'min(100%, 100%)' }} aria-label={`${view.aspect} aspect frame`} />}
    {showToolbar && view.loupe && <Loupe presenter={presenter} controller={controller} zoom={view.loupeZoom} />}
    {showToolbar && view.scopes && <Scopes presenter={presenter} kind={view.scopeKind} side={view.scopeSide} slot={mode === 'compare' ? (view.scopeSide === 'orig' ? 0 : 1) : sources.length > 1 && view.scopeSide === 'orig' ? 1 : 0} />}
    {showToolbar && showMap && <div ref={mapRef} className="viewport__minimap" aria-label="Viewport navigator" hidden><span ref={mapWindowRef} /></div>}
  </div>;
}

/** The line between the two pictures. It moves outside React, like every other thing that follows the pointer. */
function Wipe({ controller, orientation }: { controller: ViewportController; orientation: ViewOptions['orientation'] }) {
  const line = useRef<HTMLDivElement>(null);
  const across = orientation === 'vertical';
  useEffect(() => {
    const node = line.current;
    if (!node) return;
    const paint = () => {
      const percent = controller.wipeRatio * 100;
      node.style.left = across ? `${percent}%` : '';
      node.style.top = across ? '' : `${percent}%`;
      node.setAttribute('aria-valuenow', String(Math.round(percent)));
    };
    paint();
    return controller.subscribe(paint);
  }, [controller, across]);
  const move = (event: React.PointerEvent<HTMLDivElement>) => {
    const box = event.currentTarget.parentElement?.getBoundingClientRect();
    if (box) controller.setWipeAt(...(across ? [event.clientX, box.left, box.width] as const : [event.clientY, box.top, box.height] as const));
  };
  return <div ref={line} className={`viewport__wipe viewport__wipe--${orientation}`} role="slider" tabIndex={0} aria-label="Original and swapped picture wipe" aria-orientation={across ? 'horizontal' : 'vertical'} aria-valuemin={0} aria-valuemax={100} aria-valuenow={50}
    onPointerDown={(event) => { event.stopPropagation(); event.currentTarget.setPointerCapture(event.pointerId); move(event); }}
    onPointerMove={(event) => { if (event.currentTarget.hasPointerCapture(event.pointerId)) move(event); }}
    onKeyDown={(event) => {
      const step = event.shiftKey ? 0.05 : 0.01;
      const delta = ({ ArrowLeft: -step, ArrowRight: step, ArrowUp: -step, ArrowDown: step, Home: -1, End: 1 } as Record<string, number>)[event.key];
      if (delta === undefined) return;
      event.preventDefault();
      setTransient({ wipeRatio: Math.max(0, Math.min(1, controller.wipeRatio + delta)) });
    }}><span className="viewport__wipe-handle" aria-hidden="true">{across ? '↔' : '↕'}</span></div>;
}

function Loupe({ presenter, controller, zoom }: { presenter: { current: GpuFramePresenter | null }; controller: ViewportController; zoom: number }) {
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
        const crop = canvas.width / zoom * ratio;
        out.drawImage(source, Math.max(0, x - crop / 2), Math.max(0, y - crop / 2), crop, crop, 0, 0, canvas.width, canvas.height);
      } catch { /* a lost surface is already falling back */ }
    };
    const timer = window.setInterval(() => { if (transientStore.getState().hoverPixel) void paint(); }, 90);
    const off = transientStore.subscribe((state, previous) => { if (state.hoverPixel !== previous.hoverPixel) void paint(); });
    return () => { active = false; clearInterval(timer); off(); };
  }, [controller, presenter, zoom]);
  return <canvas ref={canvasRef} className="viewport__loupe" width={144} height={144} aria-label="Pixel loupe" />;
}

function Scopes({ presenter, kind, side, slot }: { presenter: { current: GpuFramePresenter | null }; kind: ViewOptions['scopeKind']; side: ViewOptions['scopeSide']; slot: number }) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    let active = true;
    const sample = async () => {
      const surface = presenter.current;
      const canvas = canvasRef.current;
      if (!surface || !canvas) return;
      try {
        const frame = await surface.captureSourcePixels(slot);
        if (!active) return;
        const context = canvas.getContext('2d');
        if (!context) return;
        drawScopes(context, frame.data, frame.width, frame.height, canvas.width, canvas.height, kind);
      } catch { /* the surface may be changing backend */ }
    };
    void sample();
    const timer = window.setInterval(() => { void sample(); }, 250);
    return () => { active = false; clearInterval(timer); };
  }, [presenter, kind, slot]);
  const label = kind === 'luma' ? 'Waveform' : kind === 'vector' ? 'Vectorscope' : 'RGB parade';
  return <canvas ref={canvasRef} className="viewport__scopes" width={384} height={150} aria-label={`${label} for ${side === 'orig' ? 'original' : 'swapped'} picture`} />;
}

function drawScopes(context: CanvasRenderingContext2D, pixels: Uint8ClampedArray, sourceWidth: number, sourceHeight: number, width: number, height: number, kind: ViewOptions['scopeKind']): void {
  context.clearRect(0, 0, width, height);
  const styles = getComputedStyle(context.canvas);
  context.fillStyle = styles.getPropertyValue('--well');
  context.fillRect(0, 0, width, height);
  const label = kind === 'luma' ? 'Waveform' : kind === 'vector' ? 'Vectorscope' : 'RGB parade';
  context.font = '11px var(--font-mono)';
  context.fillStyle = styles.getPropertyValue('--text-2');
  context.fillText(label, 8, 14);
  const cell = width / 3;
  const step = Math.max(4, Math.floor(Math.max(sourceWidth, sourceHeight) / 100));
  const colours = [styles.getPropertyValue('--series-1'), styles.getPropertyValue('--series-2'), styles.getPropertyValue('--series-3')];
  for (let x = 0; x < sourceWidth; x += step) {
    for (let y = 0; y < sourceHeight; y += step) {
      const offset = (y * sourceWidth + x) * 4;
      const r = pixels[offset], g = pixels[offset + 1], b = pixels[offset + 2];
      const luma = (r * 0.2126 + g * 0.7152 + b * 0.0722) / 255;
      if (kind === 'luma') {
        context.fillStyle = colours[0];
        context.fillRect(8 + x / sourceWidth * (width - 16), height - 8 - luma * (height - 30), 1.5, 1.5);
      } else if (kind === 'parade') {
        for (let channel = 0; channel < 3; channel += 1) {
          context.fillStyle = colours[channel];
          const value = pixels[offset + channel] / 255;
          context.fillRect(channel * cell + 8 + x / sourceWidth * (cell - 16), height - 8 - value * (height - 30), 1, 1);
        }
      } else {
        const cb = (b - luma * 255) / 255, cr = (r - luma * 255) / 255;
        context.fillStyle = colours[2];
        context.fillRect(width / 2 + cr * (width - 24) / 2, height / 2 - cb * (height - 32) / 2, 1.3, 1.3);
      }
    }
  }
}
