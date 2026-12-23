import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Film, ImagePlus, ScanFace, Users, RefreshCw, TriangleAlert } from 'lucide-react';
import { MaskCanvas, RotoLayer } from './Overlays';
import { pinFace } from './Tools';
import { clipFxOf, maskKeyOf, maskOf, sourceNameAt } from '../engine/payload';
import { useStudio, currentTarget } from '../engine/studio';
import { useRun } from '../engine/run';
import { peopleOf, hueOf, mappedSource, timecode, frameUrl, isSelectedPerson, asCorners, personOfPreviewId } from './people';
import { Meteors } from '../fx/effects';
import { notify } from '../ui/controls';
import FrameImg from '../ui/FrameImg';
import { PreviewView } from './preview/view';
import { usePvPrefs, anyGuide } from './preview/prefs';
import { Stage, WipeHandle, useViewSel } from './preview/Stage';
import { QuadView, ReferenceView, DiffLayers } from './preview/Panes';
import { GridBar, GridView } from './preview/GridView';
import { useGridPanes, useGridPrefs, kindOf, optionsFor } from './preview/grid';
import { SweepView } from './preview/SweepView';
import { useSweep } from './preview/sweep';
import Toolbar from './preview/Toolbar';
import { InspectorBar, MaskOverlay, TrackerHud, DiagLegend } from './preview/Diagnostics';
import Guides from './preview/Guides';
import Loupe from './preview/Loupe';
import { RAW_WIDTH, frameSize } from './preview/pixelMath';
import Scopes from './preview/Scopes';
import Minimap from './preview/Minimap';
import Rulers from './preview/Rulers';
import { useStyle } from '../ui/workstations';
import { useGestures } from './preview/gestures';
import { useViewportKeys } from './preview/keys';
import { captureBlob, canCopyImage, copyBlob, downloadBlob, DIFF_GAIN } from './preview/sample';

// ── The viewport ────────────────────────────────────────────────────────────
// The picture the engine will render, for the frame under the playhead:
//   * Swap      - the swapped frame from /api/preview, with every detected face reticled;
//   * Original  - the untouched frame and its faces (what you pick people on);
//   * Compare   - original and swap with a wipe divider you drag (vertical or horizontal);
//   * Quad / Ref - four aligned panes / the swap against a reference render.
//   * Grid      - the frame once per chosen enhancer / mask engine / swapper / upscaler (1.0's grids).
// While the playhead is being dragged it shows raw frames (a cheap JPEG GET) and asks for the swap once
// you let go, so scrubbing never queues swap inference. Clicking a face makes it a target person (or
// selects the person it already is).
//
// The component fills whatever box its parent gives it (width/height 100%) and measures the picture
// area itself. Zoom / pan live in PreviewView (preview/view.js), which writes transforms directly - a
// resize or a wheel notch never re-renders this component and never refetches a frame.

const FILL = 'absolute inset-0 h-full w-full select-none';

function ZoomText({ view }) {
  const pct = useViewSel(view, (v) => v.info.pct);
  const mode = useViewSel(view, (v) => v.info.mode);
  return <span className="tnum" data-testid="pv-hud-zoom">{mode === 'fit' ? 'Fit ' : mode === 'fill' ? 'Fill ' : ''}{pct}%</span>;
}

export default function Viewport({ scrubbing }) {
  const target = useStudio(currentTarget);
  return target ? <Loaded scrubbing={scrubbing} target={target} /> : <EmptyViewport />;
}

function EmptyViewport() {
  const [over, setOver] = useState(false);
  const fileInput = useRef(null);
  return (
    <div className={`viewport dropzone pv-empty-root ${over ? 'over' : ''}`}
      onDragOver={(e) => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)}
      onDrop={(e) => { e.preventDefault(); setOver(false); const files = Array.from(e.dataTransfer.files || []); if (files.length) useStudio.getState().addTargets(files); }}
      data-testid="viewport-empty">
      <Meteors count={14} />
      <div className="relative grid h-16 w-16 place-items-center rounded-2xl border border-[var(--rule-strong)] bg-black/60">
        <Film size={28} strokeWidth={1.6} className="text-[var(--accent-2)]" />
      </div>
      <div className="relative text-lg font-semibold text-white">Drop a video or image to begin</div>
      <div className="relative max-w-md text-[13px] text-[var(--fg-dim)]">It becomes the target. Then add a source face to the cast and click the person to swap.</div>
      <button type="button" className="btn btn-primary relative mt-2" onClick={() => fileInput.current?.click()}>
        <ImagePlus size={16} /> Choose media
      </button>
      <input ref={fileInput} type="file" multiple accept="video/*,image/*" className="hidden"
        onChange={(e) => { useStudio.getState().addTargets(Array.from(e.target.files || [])); e.target.value = ''; }} />
    </div>
  );
}

function Loaded({ scrubbing, target }) {
  const s = useStudio();
  const processing = useRun((r) => r.progress.processing);
  const { preview, previewMode, frame, selectedTarget } = s;
  const mask = maskOf(s);
  const prefs = usePvPrefs();
  const [view] = useState(() => new PreviewView());
  const rootRef = useRef(null);
  const canvasRef = useRef(null);
  const space = useRef({ held: false, used: false });
  const activePane = useRef('swap');
  const pointer = useRef({ x: null, y: null });
  const [nat, setNat] = useState({ w: 0, h: 0 });
  const [wipe, setWipe] = useState(50);
  const [over, setOver] = useState(false);
  const [hoverFace, setHoverFace] = useState(null);
  const [peek, setPeek] = useState(false);
  const [flicker, setFlicker] = useState(false);
  const [phase, setPhase] = useState(false);
  const [fs, setFs] = useState(false);
  const [idle, setIdle] = useState(false);
  const [latency, setLatency] = useState(null);
  const [rawNonce, setRawNonce] = useState(0);
  const [rawFailed, setRawFailed] = useState(false);
  // The Grid mode's 3x3 sweep shows nine same-size face crops, not the frame: it has its own zoom model,
  // and while it is up the toolbar, the zoom keys and the gestures drive that one (`zv`).
  const [sweepView] = useState(() => new PreviewView());
  const gridKindId = useGridPrefs((g) => g.kind);
  const sweepOn = previewMode === 'grid' && gridKindId === 'sweep' && !scrubbing;
  const zv = sweepOn ? sweepView : view;
  const pannable = useViewSel(zv, (v) => v.info.pannable);

  useEffect(() => () => view.dispose(), [view]);
  useEffect(() => () => sweepView.dispose(), [sweepView]);

  // One scheduler for target changes, scrubbing and the end of a render.
  const deps = JSON.stringify([s.previewRevision, frame, selectedTarget, previewMode, s.targetMediaId, s.faceMapping, s.selectedTargetPersonId, s.selTargetFace,
    s.selectedSource, s.sources.length, s.sourcesInfo.map((i) => i.id), s.targetPersonIds, s.settings, mask.version, clipFxOf(s), s.identityBlend, s.diagView]);
  useEffect(() => {
    // The sweep makes its own nine swaps; the frame's swap preview would only queue in front of them.
    if (scrubbing || processing || sweepOn) return undefined;
    const studio = useStudio.getState();
    const h = setTimeout(() => {
      if (!useRun.getState().progress.processing) studio.requestPreview();
    }, 220);
    return () => { clearTimeout(h); studio.cancelPreview(); };
  }, [deps, scrubbing, processing, sweepOn]);

  // A different target starts at Fit.
  const lastTarget = useRef(selectedTarget);
  useEffect(() => {
    if (lastTarget.current === selectedTarget) return;
    lastTarget.current = selectedTarget;
    view.setMode('fit');
  }, [selectedTarget, view]);

  // How long the last swap preview took (request start -> image in).
  const t0 = useRef(0);
  useEffect(() => {
    if (preview.loading) { if (!t0.current) t0.current = performance.now(); return; }
    if (t0.current) { setLatency(preview.error ? null : Math.round(performance.now() - t0.current)); t0.current = 0; }
  }, [preview.loading, preview.error]);

  const rawUrl = frameUrl(selectedTarget, frame, RAW_WIDTH) + (rawNonce ? `&r=${rawNonce}` : '');
  const showRaw = scrubbing || !preview.image;
  const mainSrc = showRaw ? rawUrl : preview.image;
  const { rulers } = useStyle();
  const quad = previewMode === 'quad' && !showRaw;
  const refView = previewMode === 'reference' && !showRaw;
  const compare = previewMode === 'compare' && !showRaw;
  // The grid does not wait for the main swap: its panes make their own requests (upscale aside, which
  // upscales the main swap). While scrubbing it gives way to raw frames, as every mode does.
  const grid = previewMode === 'grid' && !scrubbing;
  const showOrig = previewMode === 'swap' && !showRaw && (peek || (flicker && phase));
  // The diagnostic layers belong to THIS frame's swap; a held original or a stale frame hides them.
  const diagOn = s.diagView !== 'none' && previewMode === 'swap' && !showRaw && !showOrig && preview.frame === frame;
  const people = useMemo(() => peopleOf(s), [s.targetPersonIds, s.targetGroups, s.targetNames, s.targetFaces]); // eslint-disable-line react-hooks/exhaustive-deps
  // Preview faces carry the engine's person RANK, not the stable id (people.personOfPreviewId).
  const personAt = useCallback((i) => personOfPreviewId(people, s, preview.personIds?.[i]), [people, s.targetGroups, s.targetPersonIds, preview.personIds]); // eslint-disable-line react-hooks/exhaustive-deps
  // Quad / Ref / Grid draw their own panes; the stage's reticles and tags would float over them.
  const faces = !showRaw && preview.frame === frame && !quad && !refView && !grid ? (preview.faces || []).map(asCorners) : [];

  // ── comparison grid ────────────────────────────────────────────────────────
  const gridKind = kindOf(gridKindId);
  const gridSel = useGridPrefs((g) => g.sel);
  const gridValues = useMemo(() => {
    const legal = optionsFor(gridKind, s.meta);
    return (gridSel[gridKind.id] || []).filter((v) => legal.includes(v));
  }, [gridKind, gridSel, s.meta]);
  // Upscale panes upscale the viewport's own preview of THIS frame (1.0: one swap, then N upscales).
  const gridBase = preview.image && preview.frame === frame && !preview.loading ? preview.image : null;
  const gridPanes = useGridPanes({ enabled: grid && !sweepOn && !processing, kind: gridKind, values: gridValues, frame, deps, base: gridBase });
  const sweep = useSweep({ enabled: sweepOn && !processing, frame, deps });

  const onNat = (e) => {
    const { naturalWidth, naturalHeight } = e.currentTarget;
    if (!naturalWidth || !naturalHeight) return;
    // Everything drawn over the picture is in frame pixels, also while the picture is a reduced raw frame.
    const { w, h } = frameSize(naturalWidth, naturalHeight, target);
    setNat((n) => (n.w === w && n.h === h ? n : { w, h }));
    view.setNat(w, h);
  };

  const onPickFace = useCallback((i) => {
    if (useStudio.getState().tool === 'pin') { pinFace(i); return; }
    const p = personAt(i);
    if (p) {
      useStudio.getState().selectPerson(p.id, p.faceIndex);
    } else {
      useStudio.getState().captureFace({ faceIndex: i });
    }
  }, [personAt]);

  // ── flicker A/B ────────────────────────────────────────────────────────────
  useEffect(() => {
    if (!flicker || previewMode !== 'swap') { setPhase(false); return undefined; }
    const h = setInterval(() => setPhase((p) => !p), 500 / prefs.flickerHz);
    return () => clearInterval(h);
  }, [flicker, previewMode, prefs.flickerHz]);
  const prefetchOriginal = useCallback(() => { if (rawUrl) new Image().src = rawUrl; }, [rawUrl]);

  // ── snapshot / copy ────────────────────────────────────────────────────────
  const grab = useCallback(async (copy) => {
    try {
      // The pane under the pointer, in the mode it belongs to (the ref outlives a switch between Quad and Grid).
      const last = activePane.current || '';
      const pane = quad ? (['orig', 'swap', 'diff', 'mask'].includes(last) ? last : 'swap')
        : sweepOn ? (/^s[0-8]$/.test(last) ? last : 's0')
          : grid ? (/^g[0-3]$/.test(last) ? last : 'g0') : null;
      const blob = await captureBlob(canvasRef.current, { pane, x: pointer.current.x, y: pointer.current.y });
      if (copy) {
        await copyBlob(blob);
        notify('Frame copied to the clipboard');
      } else {
        const base = String(target.name || 'frame').replace(/\.[^.]+$/, '').replace(/[^\w.-]+/g, '_');
        const name = `roop-${base}-f${frame}-${pane ? `${previewMode}-${pane}` : previewMode}.png`;
        downloadBlob(blob, name);
        notify(`Saved ${name}`);
      }
    } catch (e) {
      notify(e?.message || 'Could not capture the frame', 'error');
    }
  }, [quad, grid, sweepOn, previewMode, frame, target.name]);

  // ── fullscreen ─────────────────────────────────────────────────────────────
  const canFullscreen = typeof document !== 'undefined' && !!document.fullscreenEnabled;
  const toggleFullscreen = useCallback(() => {
    const el = rootRef.current;
    if (document.fullscreenElement) { document.exitFullscreen?.(); return; }
    el?.requestFullscreen?.().catch(() => notify('The browser blocked fullscreen', 'warn'));
  }, []);
  useEffect(() => {
    const on = () => setFs(document.fullscreenElement === rootRef.current);
    document.addEventListener('fullscreenchange', on);
    return () => document.removeEventListener('fullscreenchange', on);
  }, []);
  useEffect(() => {
    if (!fs) { setIdle(false); return undefined; }
    const root = rootRef.current;
    let t = 0;
    const bump = () => { setIdle(false); clearTimeout(t); t = setTimeout(() => setIdle(true), 2500); };
    bump();
    root.addEventListener('pointermove', bump);
    window.addEventListener('keydown', bump);
    return () => { clearTimeout(t); root.removeEventListener('pointermove', bump); window.removeEventListener('keydown', bump); };
  }, [fs]);

  // ── one dispatcher for toolbar, keys and the roop:preview event ────────────
  const act = (a) => {
    const p = usePvPrefs.getState();
    switch (a) {
      case 'fit': zv.setMode('fit'); break;
      case 'fill': zv.setMode('fill'); break;
      case 'zoom100': zv.setPercent(100); break;
      case 'zoom200': zv.setPercent(200); break;
      case 'zoom400': zv.setPercent(400); break;
      case 'zoomin': zv.zoomBy(1.25); break;
      case 'zoomout': zv.zoomBy(1 / 1.25); break;
      case 'fullscreen': if (canFullscreen) toggleFullscreen(); break;
      case 'snapshot': grab(false); break;
      case 'loupe': p.toggle('loupe'); break;
      case 'guides':
        if (p.guidesOn && anyGuide(p)) p.set({ guidesOn: false });
        else p.set({ guidesOn: true, ...(anyGuide(p) ? {} : { thirds: true }) });
        break;
      default:
        if (a?.startsWith('mode:') && ['swap', 'original', 'compare', 'quad', 'reference', 'grid'].includes(a.slice(5))) useStudio.getState().setPreviewMode(a.slice(5));
    }
  };
  const actRef = useRef(act);
  useEffect(() => { actRef.current = act; });
  useEffect(() => {
    const on = (e) => actRef.current(e.detail?.action);
    window.addEventListener('roop:preview', on);
    return () => window.removeEventListener('roop:preview', on);
  }, []);
  useViewportKeys(rootRef, space, (a) => actRef.current(a), (down) => { if (down) prefetchOriginal(); setPeek(down); });

  const gestures = useGestures(zv, canvasRef, space);
  const onCanvasMove = (e) => { pointer.current.x = e.clientX; pointer.current.y = e.clientY; gestures.onPointerMove(e); };

  // Drop media
  const onDrop = (e) => {
    e.preventDefault();
    setOver(false);
    const files = Array.from(e.dataTransfer.files || []);
    if (files.length) useStudio.getState().addTargets(files);
  };

  const audit = preview.audit || {};
  // The engine's rule (procmgr_runtime._audit_report): a total is a bucket whose key STARTS with "swapped";
  // the indented "  of those …" lines are sub-counts of one ("masked, still swapped", "SWAPPED, gap-filled").
  // Matching the word anywhere counted those twice: 2 faces read "3 swapped".
  const swapped = Object.entries(audit).filter(([k]) => /^swapped/i.test(k)).reduce((a, [, v]) => a + v, 0);
  const refused = Object.entries(audit).filter(([k]) => /^(refused|skipped)/i.test(k)).reduce((a, [, v]) => a + v, 0);
  // The grid's panes show their own progress; the main swap reloading behind them is not news there.
  const stale = !!preview.image && preview.loading && !scrubbing && !grid;
  const gridBusy = grid ? gridValues.filter((v) => gridPanes[v]?.loading).length : 0;
  const gridDone = grid ? gridValues.filter((v) => gridPanes[v]?.src && !gridPanes[v]?.loading).length : 0;
  const style = compare ? prefs.compare : null;
  const wipeStyle = style === 'wipe' ? { '--pv-wipe': `${wipe}%` } : undefined;
  // What is on screen, for the loupe and the snapshot (preview/sample.js).
  const wipeAttrs = style === 'wipe' ? { 'data-pv-wipe': '', 'data-pv-orient': prefs.orient }
    : style === 'blend' ? { 'data-pv-mix': 'blend', 'data-pv-alpha': prefs.blendPct }
      : style === 'diff' ? { 'data-pv-mix': 'diff' } : {};

  return (
    <div ref={rootRef} className={`viewport pv-root ${preview.loading ? 'beam' : ''} ${over ? 'ring-2 ring-[var(--accent-2)]' : ''} ${fs ? 'pv-fs' : ''} ${idle ? 'pv-idle' : ''}`}
      data-bg={prefs.bg}
      onDragOver={(e) => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)} onDrop={onDrop}
      data-testid="viewport">
      <Toolbar view={zv} previewMode={previewMode} onMode={s.setPreviewMode} fullscreen={fs} canFullscreen={canFullscreen}
        flicker={flicker} onFlicker={() => { prefetchOriginal(); setFlicker((f) => !f); }}
        onSnapshot={() => grab(false)} onCopy={() => grab(true)} canCopy={canCopyImage()} onFullscreen={toggleFullscreen} />
      {previewMode === 'grid' && <GridBar status={{ busy: gridBusy, done: gridDone, total: gridValues.length, processing, scrubbing }} sweep={sweep} />}

      {rulers && !quad && !refView && !grid && <Rulers view={zv} />}
      <div ref={canvasRef} className={`pv-canvas ${pannable ? 'pv-pannable' : ''}`} data-testid="viewport-canvas"
        onPointerDownCapture={gestures.onPointerDownCapture} onPointerDown={gestures.onPointerDown} onPointerMove={onCanvasMove}
        onPointerUp={gestures.onPointerUp} onPointerCancel={gestures.onPointerCancel} onClickCapture={gestures.onClickCapture} onDoubleClick={gestures.onDoubleClick}>
        <span className="viewport-corner tl" /><span className="viewport-corner tr" />
        <span className="viewport-corner bl" /><span className="viewport-corner br" />

        <Stage view={view} nat={nat} main className={`${quad || refView || grid ? 'pv-hide' : ''} ${stale ? 'pv-stale' : ''}`} style={wipeStyle} {...wipeAttrs}>
          {style === 'diff' ? (
            <>
              <DiffLayers a={rawUrl} b={preview.image} />
              {/* The stage's own bitmaps: measured by onNat, sampled by the loupe. */}
              <img src={rawUrl} alt="" aria-hidden="true" className={`${FILL} opacity-0`} draggable={false} data-pv-src="orig" />
              <img src={preview.image} alt="Difference between the original and the swap" className={`${FILL} opacity-0`} draggable={false} data-pv-src="swap" onLoad={onNat} />
            </>
          ) : compare ? (
            <>
              <FrameImg src={rawUrl} alt="Original frame" className={FILL} draggable={false} data-pv-src="orig" />
              <img src={preview.image} alt="Swapped frame" className={`${FILL} ${style === 'wipe' ? 'pv-clip-b' : ''}`} draggable={false} data-pv-src="swap" onLoad={onNat}
                style={style === 'blend' ? { opacity: prefs.blendPct / 100 } : undefined} />
              {style === 'wipe' && <WipeHandle label="Compare wipe" orient={prefs.orient} value={wipe} onCommit={setWipe} />}
            </>
          ) : (
            <>
              {showRaw
                ? <FrameImg src={mainSrc} alt="Target frame" className={FILL} draggable={false} data-pv-src="orig" onLoad={onNat} onStatus={(st) => setRawFailed(st === 'failed')} />
                : <img src={mainSrc} alt="Preview" className={FILL} draggable={false} data-pv-src="swap" onLoad={onNat} />}
              {showOrig && <img src={rawUrl} alt="Original frame (held)" className={FILL} draggable={false} data-pv-src="orig" />}
            </>
          )}

          {/* Stage 6 Diagnostic View: the pasted mattes, under the reticles and the brush editor. */}
          {diagOn && s.diagView === 'mask' && <MaskOverlay diagnostics={preview.diagnostics} />}
          {/* Face reticles (frame-pixel coordinates, scaled with the picture). */}
          {nat.w > 0 && faces.length > 0 && (
            <svg className="absolute inset-0 h-full w-full" viewBox={`0 0 ${nat.w} ${nat.h}`} preserveAspectRatio="none">
              {faces.map((b, i) => {
                const [x1, y1, x2, y2] = b;
                const p = personAt(i);
                const color = p ? hueOf(p.rank) : '#ffffff';
                const sel = p && isSelectedPerson(s, p);
                const w = x2 - x1; const h = y2 - y1; const c = Math.min(w, h) * 0.22;
                const corners = `M${x1},${y1 + c} V${y1} H${x1 + c} M${x2 - c},${y1} H${x2} V${y1 + c} M${x2},${y2 - c} V${y2} H${x2 - c} M${x1 + c},${y2} H${x1} V${y2 - c}`;
                return (
                  <g key={i} data-face className={`face-box ${sel ? 'selected' : ''}`} style={{ color, cursor: 'pointer' }}
                    onClick={(e) => { e.stopPropagation(); onPickFace(i); }}
                    onPointerEnter={() => setHoverFace(i)} onPointerLeave={() => setHoverFace(null)}>
                    <rect className="frame" x={x1} y={y1} width={w} height={h} stroke={color} fill={hoverFace === i ? `${color}14` : 'transparent'} style={{ pointerEvents: 'all' }} />
                    <path className="corner" d={corners} stroke={color} />
                  </g>
                );
              })}
            </svg>
          )}
          {prefs.labels && nat.w > 0 && faces.map((b, i) => {
            const p = personAt(i);
            const color = p ? hueOf(p.rank) : '#ffffff';
            const src = p ? mappedSource(s, p.id) : null;
            const becomes = p ? (src == null ? (s.settings?.face_detection_mode === 'Selected face' && isSelectedPerson(s, p) ? sourceNameAt(s, s.selectedSource) : null) : src < 0 ? 'untouched' : sourceNameAt(s, src)) : null;
            // The tag sits above the box; a face at the top of the frame put it under the HUD (frame /
            // timecode / ms), the two labels printed over each other. Such a face gets its tag below.
            const below = b[1] / nat.h < 0.12 && b[3] / nat.h < 0.88;
            return (
              <button key={`t${i}`} type="button" data-face className={`face-tag ${below ? 'face-tag-below' : ''}`} style={{ color, left: `${(b[0] / nat.w) * 100}%`, top: `${((below ? b[3] : b[1]) / nat.h) * 100}%` }}
                onClick={(e) => { e.stopPropagation(); onPickFace(i); }} title={p ? `${p.name}: click to select` : 'Click to make this face a target person'}>
                {p?.thumb ? <img src={p.thumb} alt="" className="h-4 w-4 rounded-full object-cover" /> : <ScanFace size={13} />}
                <span className="text-white">{p ? p.name : `Face ${i + 1}`}</span>
                {p && <span className="font-mono text-[10.5px] text-[var(--fg-dim)]">→ {becomes || 'map…'}</span>}
                {!p && <span className="font-mono text-[10.5px] text-[var(--accent-2)]">+ pick</span>}
              </button>
            );
          })}
          {diagOn && s.diagView === 'hud' && <TrackerHud diagnostics={preview.diagnostics} nat={nat} />}
          <Guides nat={nat} prefs={prefs} />
          {nat.w > 0 && (s.tool === 'mask' || mask.dataUrl) && <MaskCanvas key={maskKeyOf(s)} nat={nat} editing={s.tool === 'mask'} />}
          {nat.w > 0 && <RotoLayer nat={nat} editing={s.tool === 'roto'} frame={frame} />}
        </Stage>

        {quad && preview.image && (
          <QuadView view={view} nat={nat} rawUrl={rawUrl} swapSrc={preview.image} mask={mask} hasRoto={clipFxOf(s).roto.length > 0} frame={frame} activePane={activePane} />
        )}
        {sweepOn && <SweepView view={sweepView} sweep={sweep} paused={processing} activePane={activePane} />}
        {grid && !sweepOn && nat.w > 0 && (
          <GridView view={view} nat={nat} kind={gridKind} values={gridValues} panes={gridPanes} rawUrl={rawUrl} activePane={activePane} paused={processing} />
        )}
        {refView && preview.image && (
          <ReferenceView view={view} nat={nat} reference={s.reference} frame={frame} fps={target.fps} swapSrc={preview.image}
            wipe={wipe} orient={prefs.orient} onWipe={setWipe} />
        )}

        {(sweepOn ? sweep.loading : grid ? gridBusy > 0 : preview.loading) && <div className="scanline" aria-hidden="true" />}
        {stale && <div className="pv-skel" aria-hidden="true" />}

        {showRaw && rawFailed && (
          <div className="pv-state" role="alert" data-testid="pv-frame-error">
            <TriangleAlert size={18} className="text-[var(--warn)]" />
            <b>This frame is not available</b>
            <span>The engine may be busy or offline. It retries on its own.</span>
            <button type="button" className="chip on" onClick={() => setRawNonce((n) => n + 1)}><RefreshCw size={12} /> Retry now</button>
          </div>
        )}

        {/* HUD */}
        {/* In Grid the panes carry their own captions and timings; the frame HUD and the status line
            would sit on pane 1's caption and its Use button, so the grid bar reports instead. */}
        {prefs.hud && !grid && (
          <div className="hud pv-hud" data-testid="viewport-hud">
            <span className="text-[var(--accent-2)]">F</span><span className="tnum">{frame}</span>
            <span className="text-[var(--fg-faint)]">/ {target.frames || 1}</span>
            <span className="pv-hud-more text-[var(--fg-faint)]">·</span>
            <span className="tnum pv-hud-more" title="Counted at the clip's average frame rate. In a clip with a variable frame rate the real time can differ.">{timecode(frame, target.fps)}</span>
            {nat.w > 0 && <><span className="pv-hud-more text-[var(--fg-faint)]">·</span><span className="pv-hud-more">{nat.w}×{nat.h}</span></>}
            <span className="text-[var(--fg-faint)]">·</span><ZoomText view={view} />
            {latency != null && <><span className="pv-hud-more text-[var(--fg-faint)]">·</span><span className="pv-hud-more tnum" title="Time the last swap preview took">{latency} ms</span></>}
          </div>
        )}
        {!grid && !sweepOn && <InspectorBar />}
        {diagOn && <DiagLegend view={s.diagView} diagnostics={preview.diagnostics} loading={preview.loading}
          from={preview.from && { ...preview.from, frame: preview.frame, time: timecode(preview.frame, target.fps), size: `${nat.w}×${nat.h}` }} />}
        {(style === 'wipe' || refView) && (
          <span className="hud pv-ab" data-testid="pv-ab">{previewMode === 'reference' ? 'ref' : 'original'} {prefs.orient === 'h' ? '↕' : '↔'} {previewMode === 'reference' ? 'live' : 'swap'}</span>
        )}
        {style === 'diff' && <span className="hud pv-ab" data-testid="pv-ab">difference × {DIFF_GAIN}</span>}
        {style === 'blend' && (
          <label className="pv-blend" data-testid="pv-blend" onPointerDown={(e) => e.stopPropagation()} onDoubleClick={(e) => e.stopPropagation()}>
            <span>original</span>
            <input type="range" min={0} max={100} step={1} value={prefs.blendPct} aria-label="Swap opacity over the original"
              onChange={(e) => prefs.set({ blendPct: Number(e.target.value) })} />
            <span className="tnum">swap {prefs.blendPct}%</span>
          </label>
        )}
        {showOrig && <span className="hud pv-ab" data-testid="pv-ab">{flicker ? 'original · flicker A/B' : 'original · held'}</span>}
        {!grid && <div className="hud pv-status" data-testid="viewport-status">
          {processing ? <span className="text-[var(--warn)]">render running — preview paused</span>
            : preview.error ? (
              <>
                <span className="text-[var(--danger)]">{preview.error}</span>
                <button type="button" className="chip !h-6" onClick={() => useStudio.getState().requestPreview()} data-testid="pv-retry"><RefreshCw size={11} /> Retry</button>
              </>
            )
            : preview.diagnostic === 'not_authorized' && !preview.loading ? (
              <>
                <span className="text-[var(--warn)]">{preview.message}</span>
                <button type="button" className="chip !h-6" onClick={() => useStudio.getState().requestPreview()} data-testid="pv-retry">Ask again</button>
              </>
            )
            : preview.message && preview.diagnostic ? <span className="text-[var(--warn)]">{preview.message}</span>
            : scrubbing ? <span className="text-[var(--fg-dim)]">scrubbing · raw frames</span>
            : preview.loading ? <span className="text-[var(--accent-2)]">rendering preview…</span>
            : !s.sources.length ? <span className="text-[var(--warn)]">add a source face to see the swap</span>
            : faces.length ? <span><Users size={12} className="mr-1 inline" />{faces.length} face{faces.length > 1 ? 's' : ''}{swapped ? <> · <span className="text-[var(--ok)]">{swapped} swapped</span></> : ''}{refused ? <> · <span className="text-[var(--warn)]">{refused} refused</span></> : ''}</span>
            : preview.image ? <span className="text-[var(--fg-dim)]">no face on this frame</span> : null}
        </div>}

        {prefs.minimap && pannable && nat.w > 0 && !sweepOn && <Minimap view={view} src={mainSrc} nat={nat} />}
        {prefs.loupe && <Loupe hostRef={canvasRef} nat={nat} />}
        {prefs.scopes && !grid && !sweepOn && <Scopes swapSrc={preview.image && preview.frame === frame ? preview.image : null} origSrc={rawUrl} />}
      </div>
    </div>
  );
}
