import { useEffect, useRef, useState } from 'react';
import { analyse, columnsToRaster, phosphor } from '../engine/models/scopeMath';
import { frameUrl } from '../engine/models/people';
import { fileUrl } from '../engine/api';
import { setTransient, transientStore } from '../state/transientStore';
import { Button, Segmented } from '../ui';
import type { OutputFile } from '../engine/server';

type View = 'wipe' | 'split' | 'loupe' | 'scopes' | 'diff';

function drawScope(dest: HTMLCanvasElement, sample: HTMLImageElement | HTMLVideoElement): void {
  try {
    const input = document.createElement('canvas'); input.width = 256; input.height = 144;
    const context = input.getContext('2d', { willReadFrequently: true });
    const output = dest.getContext('2d');
    if (!context || !output) return;
    context.drawImage(sample, 0, 0, input.width, input.height);
    const counts = analyse(context.getImageData(0, 0, input.width, input.height).data, input.width, input.height);
    const raster = columnsToRaster(counts.wave, input.width);
    const rgba = new Uint8ClampedArray(input.width * 256 * 4);
    phosphor(rgba, raster, [232, 195, 60]);
    output.putImageData(new ImageData(rgba, input.width, 256), 0, 0);
  } catch { dest.dataset.readable = 'false'; }
}

function Scope({ sample }: { sample: HTMLImageElement | HTMLVideoElement | null }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const draw = () => {
      const dest = canvas.current;
      if (!dest || !sample) return;
      drawScope(dest, sample);
    };
    draw();
    sample?.addEventListener('load', draw);
    sample?.addEventListener('loadeddata', draw);
    sample?.addEventListener('seeked', draw);
    return () => {
      sample?.removeEventListener('load', draw);
      sample?.removeEventListener('loadeddata', draw);
      sample?.removeEventListener('seeked', draw);
    };
  }, [sample]);
  return <canvas ref={canvas} className="ed-scope" width={256} height={256} role="img" aria-label="Luma waveform scope" />;
}

export function CompareStage({ output, targetIndex, frameCount, fps }: { output: OutputFile | null; targetIndex: number; frameCount: number; fps: number }) {
  const source = useRef<HTMLImageElement>(null);
  const diffSource = useRef<HTMLImageElement>(null);
  const resultImage = useRef<HTMLImageElement>(null);
  const resultVideo = useRef<HTMLVideoElement>(null);
  const layer = useRef<HTMLDivElement>(null);
  const stage = useRef<HTMLDivElement>(null);
  const readout = useRef<HTMLOutputElement>(null);
  const range = useRef<HTMLInputElement>(null);
  const zoom = useRef<HTMLInputElement>(null);
  const wipe = useRef<HTMLInputElement>(null);
  const zoomReadout = useRef<HTMLOutputElement>(null);
  const wipeReadout = useRef<HTMLOutputElement>(null);
  const [view, setView] = useState<View>('wipe');
  const [sampleEl, setSampleEl] = useState<HTMLImageElement | HTMLVideoElement | null>(null);
  const url = output ? fileUrl(output.path) : '';
  const total = Math.max(1, frameCount);

  useEffect(() => {
    const update = (frame: number) => {
      const safe = Math.max(1, Math.min(total, Math.round(frame || 1)));
      const src = frameUrl(targetIndex, safe);
      const abs = new URL(src, window.location.href).href;
      if (source.current && source.current.src !== abs) source.current.src = src;
      if (diffSource.current && diffSource.current.src !== abs) diffSource.current.src = src;
      if (readout.current) readout.current.value = `Frame ${safe} of ${total}`;
      if (range.current) range.current.value = String(safe);
      if (resultVideo.current && Number.isFinite(resultVideo.current.duration)) {
        const at = Math.min(Math.max(0, (safe - 1) / Math.max(1, fps)), Math.max(0, resultVideo.current.duration - 0.001));
        if (Math.abs(resultVideo.current.currentTime - at) > 0.01) resultVideo.current.currentTime = at;
      }
      const held = transientStore.getState();
      if (layer.current) layer.current.style.clipPath = view === 'wipe' ? `inset(0 ${100 - held.wipeRatio * 100}% 0 0)` : '';
      if (stage.current) stage.current.style.setProperty('--ed-zoom', String(held.zoom));
      if (wipe.current) wipe.current.value = String(held.wipeRatio);
      if (wipeReadout.current) wipeReadout.current.value = `${Math.round(held.wipeRatio * 100)}%`;
      if (zoom.current) zoom.current.value = String(held.zoom);
      if (zoomReadout.current) zoomReadout.current.value = `${held.zoom.toFixed(1)}×`;
    };
    update(transientStore.getState().playheadFrame);
    const offFrame = transientStore.subscribe((s) => s.playheadFrame, update);
    const offWipe = transientStore.subscribe((s) => s.wipeRatio, () => update(transientStore.getState().playheadFrame));
    const offZoom = transientStore.subscribe((s) => s.zoom, () => update(transientStore.getState().playheadFrame));
    return () => { offFrame(); offWipe(); offZoom(); };
  }, [targetIndex, total, fps, view]);

  useEffect(() => {
    setSampleEl(output?.kind === 'video' ? resultVideo.current : resultImage.current);
    setTransient({ zoom: 1, wipeRatio: 0.5 });
  }, [url, output?.kind]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.altKey || e.ctrlKey || e.metaKey || e.defaultPrevented) return;
      if (e.target instanceof HTMLElement && e.target.closest('input,select,textarea,[contenteditable="true"],[role="slider"],[role="combobox"],[role="menu"],[role="dialog"],dialog[open],[popover]:popover-open')) return;
      if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
        e.preventDefault();
        const delta = (e.shiftKey ? 10 : 1) * (e.key === 'ArrowLeft' ? -1 : 1);
        setTransient({ playheadFrame: Math.max(1, Math.min(total, Math.round(transientStore.getState().playheadFrame + delta))) });
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [total]);

  const setFrame = (frame: number) => setTransient({ playheadFrame: Math.max(1, Math.min(total, Math.round(frame))) });
  const step = (amount: number) => setFrame(transientStore.getState().playheadFrame + amount);
  const syncVideoTime = () => {
    const el = resultVideo.current;
    if (!el || !Number.isFinite(el.duration)) return;
    const safe = Math.max(1, Math.min(total, Math.round(transientStore.getState().playheadFrame || 1)));
    const at = Math.min(Math.max(0, (safe - 1) / Math.max(1, fps)), Math.max(0, el.duration - 0.001));
    if (Math.abs(el.currentTime - at) > 0.01) el.currentTime = at;
  };
  const imageOrVideo = (side: 'source' | 'output', isDiff = false) => side === 'source'
    ? <img ref={isDiff ? diffSource : source} className="ed-picture" alt="Source frame from the selected clip" />
    : output?.kind === 'video'
      ? <video ref={resultVideo} className="ed-picture" src={url} muted playsInline aria-label="Finished output frame" onLoadedMetadata={syncVideoTime} onLoadedData={() => setSampleEl(resultVideo.current)} />
      : <img ref={resultImage} className="ed-picture" src={url} alt="Finished output still" onLoad={() => setSampleEl(resultImage.current)} />;

  return (
    <div className="ed-compare" id="editor-compare" tabIndex={-1}>
      <div className="ed-viewrow">
        <Segmented label="Comparison view" layout="stack" value={view} onChange={setView} options={[
          { value: 'wipe', label: 'Wipe' }, { value: 'split', label: 'Split' }, { value: 'loupe', label: 'Loupe' }, { value: 'scopes', label: 'Scopes' }, { value: 'diff', label: 'Pixel diff' },
        ]} />
        {view === 'loupe' && <label className="ed-control"><span>Loupe</span><input ref={zoom} className="ed-range" type="range" min={1} max={4} step={0.1} defaultValue={1} aria-label="Loupe" onInput={(e) => setTransient({ zoom: Number(e.currentTarget.value) })} /><output ref={zoomReadout} className="figures">1.0×</output></label>}
        {view === 'wipe' && <label className="ed-control"><span>Wipe position</span><input ref={wipe} className="ed-range" type="range" min={0} max={1} step={0.01} defaultValue={0.5} aria-label="Wipe position" onInput={(e) => setTransient({ wipeRatio: Number(e.currentTarget.value) })} /><output ref={wipeReadout} className="figures">50%</output></label>}
      </div>
      <div ref={stage} className="ed-stage" data-view={view}>
        {view === 'split' ? <div className="ed-split">{imageOrVideo('source')}{imageOrVideo('output')}</div> : <>
          <div className="ed-base">{imageOrVideo('source')}</div>
          <div ref={layer} className="ed-layer">{view === 'diff' ? <div className="ed-diff">{imageOrVideo('source', true)}{imageOrVideo('output')}</div> : imageOrVideo('output')}</div>
        </>}
        {view === 'scopes' && <div className="ed-scope-float">{sampleEl ? <Scope sample={sampleEl} /> : <span>Waiting for a decoded output frame</span>}</div>}
        <span className="ed-tag ed-tag-source">Source</span><span className="ed-tag ed-tag-output">Output</span>
      </div>
      <div className="ed-transport">
        <Button size="sm" tip="Previous frame" onClick={() => step(-1)}>−1<span className="sr-only"> frame (previous)</span></Button>
        <Button size="sm" tip="Previous ten frames" onClick={() => step(-10)}>−10<span className="sr-only"> frames (previous)</span></Button>
        <input ref={range} className="ed-frame" type="range" min={1} max={total} defaultValue={Math.max(1, Math.min(total, transientStore.getState().playheadFrame))} aria-label="Frame" onInput={(e) => setFrame(Number(e.currentTarget.value))} />
        <Button size="sm" tip="Next ten frames" onClick={() => step(10)}>+10<span className="sr-only"> frames (next)</span></Button>
        <Button size="sm" tip="Next frame" onClick={() => step(1)}>+1<span className="sr-only"> frame (next)</span></Button>
        <output ref={readout} className="figures">Frame 1 of {total}</output>
      </div>
      {view === 'loupe' && <p className="ed-muted">Zoom follows the shared viewport scale. Use the browser pointer over the stage to inspect detail.</p>}
    </div>
  );
}
