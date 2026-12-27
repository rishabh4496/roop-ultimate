// The picture: what it shows, what a press on it does, and the comparison grids.
import { Suspense, useEffect, useMemo, useState } from 'react';
import { Box, Brush, Camera, Film, Lasso, MousePointer2, PanelLeft, PanelRight, Pin, RotateCw } from 'lucide-react';
import type { FaceBox, RotoZone, ViewMode, ViewTool } from '@state/contracts';
import { notify } from '@state/notices';
import { transientStore } from '@state/transientStore';
import { addPin, makePin, type DiagnosticFrameMeta } from '../engine';
import { asCorners, frameUrl, isSelectedPerson, mappedSource, peopleOf, personOfPreviewId } from '../engine/models/people';
import { GRID_KINDS, kindOf, labelOf, optionsFor, useGridPanes, useGridPrefs, type GridKindId } from '../engine/models/grid';
import { fmtValue, isCategorical, optionsOf, paramOf, recipeOf, SWEEP_PARAMS, useSweep, useSweepPrefs, type SweepValue } from '../engine/models/sweep';
import { baseName } from '../engine/models/format';
import { clipKeyOf, inOutOf, needsPerson, sourceNameAt } from '../engine/payload';
import { useRun } from '../engine/run';
import { currentTarget, useStudio } from '../engine/studio';
import { Button, ErrorState, IconButton, NumberInput, Select, Skeleton, useMediaQuery } from '../ui';
import { applyPatch, pickMedia, saveFrame, seek, studio } from './actions';
import { NARROW, setDeck, useDeck } from './deck';
import { KineticStage3D, Mesh3DInspector, RotoCanvas, StudioViewportHost, SweepGridHost, UpscaleGridHost } from './hosts';
import { MaskLayer, OnPicture } from './MaskLayer';
import { countOf, guideStep, type GuideStep } from './rules';
import { usePeople } from './usePeople';

const MODES: { id: ViewMode; label: string; tip: string }[] = [
  { id: 'swap', label: 'Swap', tip: 'The frame with the new face' },
  { id: 'original', label: 'Original', tip: 'The frame as it is in the clip' },
  { id: 'compare', label: 'Compare', tip: 'Both, with a line to drag between them' },
  { id: 'quad', label: 'Quad', tip: 'Original, swap, reference and mask side by side' },
  { id: 'reference', label: 'Reference', tip: 'A picture to grade against' },
  { id: 'grid', label: 'Grid', tip: 'The same frame with several models or values' },
];
const TOOLS: { id: ViewTool; label: string; icon: typeof Brush }[] = [
  { id: 'pick', label: 'Select faces', icon: MousePointer2 },
  { id: 'mask', label: 'Mask', icon: Brush },
  { id: 'roto', label: 'Roto', icon: Lasso },
  { id: 'pin', label: 'Pin', icon: Pin },
];

/** Everything a preview depends on, as one string. The engine is asked again when it changes. */
const setupKey = (s: ReturnType<typeof studio>): string => JSON.stringify([
  s.previewRevision, s.selectedTarget, s.targetMediaId, s.faceMapping, s.selTargetFace, s.selectedTargetPersonId, s.selectedSource,
  s.sourcesInfo.map((i) => i.id), s.targetPersonIds, s.settings, s.masks[s.targetMediaId ?? '']?.version, s.clipFx[s.targetMediaId ?? ''], s.identityBlend, s.diagView,
]);

/** Asks for the frame's preview shortly after the last change, and never beside a render or a drag. */
function usePreviewRequests(on: boolean): void {
  const key = useStudio(setupKey);
  const frame = useStudio((s) => s.frame);
  const plain = useStudio((s) => s.previewMode === 'original');
  useEffect(() => {
    if (!on) return undefined;
    const timer = setTimeout(() => { void studio().requestPreview(); }, 220);
    return () => { clearTimeout(timer); studio().cancelPreview(); };
  }, [on, key, frame, plain]);
}

export function Stage() {
  const target = useStudio(currentTarget);
  const booted = useStudio((s) => s.booted);
  const mode = useStudio((s) => s.previewMode);
  const processing = useRun((s) => s.progress.processing);
  const { playing, scrubbing, mesh } = useDeck();
  const sweep = useGridPrefs((g) => g.kind === 'sweep');
  const declined = useStudio((s) => s.preview.diagnostic === 'not_authorized');
  const narrow = useMediaQuery(NARROW);
  usePreviewRequests(booted && !!target && !processing && !playing && !scrubbing && !declined && !(mode === 'grid' && sweep));
  const overlay = useStudio((s) => s.diagView);
  const { setDiagView, setPreviewMode } = studio();
  return (
    <section className="st-stage" aria-label="Picture">
      <div className="st-bar">
        {narrow && <IconButton icon={PanelLeft} label="Faces and clips" onClick={() => setDeck({ sheet: 'bin' })} />}
        <div className="st-group" role="group" aria-label="View">
          {MODES.map((m) => <Button key={m.id} size="sm" variant="quiet" tip={m.tip} pressed={mode === m.id} onClick={() => { void setPreviewMode(m.id); setDeck({ playing: false }); }}>{m.label}</Button>)}
        </div>
        <div className="st-group st-push">
          <Select label="Overlay" hideLabel value={overlay} onChange={setDiagView} data-tip="What the engine used on this frame"
            options={[{ value: 'none', label: 'No overlay' }, { value: 'mask', label: 'Mask layers' }, { value: 'hud', label: 'Match readout' }]} />
          <Button size="sm" variant="quiet" icon={Box} pressed={mesh} onClick={() => setDeck({ mesh: !mesh })}>3D inspector</Button>
          {narrow && <IconButton icon={PanelRight} label="Settings for this clip" onClick={() => setDeck({ sheet: 'inspector' })} />}
        </div>
      </div>
      <div className="st-work">
        <Tools />
        <div className="st-picture" data-mesh={mesh || undefined}>
          {mode === 'grid' ? (sweep ? <SweepView /> : <GridView />) : <Picture />}
          {mesh && <div className="st-mesh"><Suspense fallback={<Skeleton lines={3} label="Loading the 3D inspector" />}><Mesh3DInspector onClose={() => setDeck({ mesh: false })} /></Suspense></div>}
        </div>
      </div>
      <PictureNote />
    </section>
  );
}

function Tools() {
  const tool = useStudio((s) => s.tool);
  return (
    <div className="st-tools" role="group" aria-label="Tools">
      {TOOLS.map((t) => (
        <IconButton key={t.id} icon={t.icon} label={t.label} pressed={tool === t.id} onClick={() => {
          const s = studio();
          s.setTool(t.id);
          if (t.id !== 'pick' && (s.previewMode === 'grid' || s.previewMode === 'quad')) void s.setPreviewMode('swap');
          if (t.id !== 'pick') setDeck({ tab: 'clip', playing: false });
        }} />
      ))}
    </div>
  );
}

// ── the picture ─────────────────────────────────────────────────────────────
const stopPlaying = () => { setDeck({ playing: false }); seek(transientStore.getState().playheadFrame); };

function pinFace(index: number): void {
  const s = studio();
  const bbox = s.preview.faces[index];
  if (!bbox) return;
  const personId = s.preview.personIds[index];
  const person = personOfPreviewId(peopleOf(s), s, personId);
  const mapped = person && mappedSource(s, person.id);
  const sourceIndex = mapped !== null && mapped >= 0 ? mapped : s.selectedSource;
  const pin = makePin({ frame: s.frame, bbox: asCorners(bbox), personId, sourceIndex, faceIndex: index });
  if (!pin) { notify('This face cannot be pinned', 'warn'); return; }
  s.updateClipFx((fx) => ({ pins: addPin(fx.pins, pin) }));
  notify(`Pinned to ${sourceNameAt(s, sourceIndex) ?? 'the selected face'} from frame ${s.frame}`);
}

function useFaces(): FaceBox[] {
  const people = usePeople();
  const faces = useStudio((s) => s.preview.faces);
  const ids = useStudio((s) => s.preview.personIds);
  const info = useStudio((s) => s.sourcesInfo);
  const mapping = useStudio((s) => s.faceMapping);
  const groups = useStudio((s) => s.targetGroups);
  const personIds = useStudio((s) => s.targetPersonIds);
  const selTargetFace = useStudio((s) => s.selTargetFace);
  const selected = useStudio((s) => s.selectedTargetPersonId);
  const view = { faceMapping: mapping, sourcesInfo: info, targetGroups: groups, targetPersonIds: personIds, selTargetFace, selectedTargetPersonId: selected };
  return faces.map((box, index) => {
    const person = personOfPreviewId(people, view, ids[index]);
    const to = person && mappedSource(view, person.id);
    return {
      index, bbox: asCorners(box),
      label: person?.name ?? `Face ${index + 1}`,
      becomes: to !== null && to >= 0 ? baseName(info[to]?.name) || `face ${to + 1}` : undefined,
      state: !person ? 'new' : isSelectedPerson(view, person) ? 'selected' : 'known',
    };
  });
}

const pickFace = (index: number) => {
  const s = studio();
  if (s.tool === 'pin') { pinFace(index); return; }
  const person = personOfPreviewId(peopleOf(s), s, s.preview.personIds[index]);
  if (person) s.selectPerson(person.id, person.faceIndex); else void s.captureFace({ faceIndex: index });
};

function Picture() {
  const target = useStudio(currentTarget);
  const index = useStudio((s) => s.selectedTarget);
  const frame = useStudio((s) => s.frame);
  const mode = useStudio((s) => s.previewMode);
  const tool = useStudio((s) => s.tool);
  const preview = useStudio((s) => s.preview);
  const reference = useStudio((s) => s.reference);
  const overlay = useStudio((s) => s.diagView);
  const sources = useStudio((s) => s.sources.length);
  const { playing, watch } = useDeck();
  const processing = useRun((s) => s.progress.processing);
  const faces = useFaces();
  const { a, b } = inOutOf(target);
  const range = useMemo<[number, number]>(() => [a, b], [a, b]);
  const w = target?.width || preview.size?.w || 1280;
  const h = target?.height || preview.size?.h || 720;
  const swap = preview.swapped ? preview.image : null;
  const still = !playing && !(processing && watch);
  const diagnostics = still && preview.swapped ? preview.diagnostics : null;
  return (
    <>
      <Suspense fallback={<div className="st-wait"><Skeleton lines={3} label="Loading the picture" /></div>}>
        <StudioViewportHost original={target ? frameUrl(index, frame, Math.min(w, 1920)) : null} swap={swap} reference={reference?.url ?? null} diagnostic={preview.diagnostics?.mask_overlay ?? null}
          mode={mode} tool={tool} faces={still && (tool === 'pick' || tool === 'pin') ? faces : []} frameWidth={w} frameHeight={h}
          busy={preview.loading} error={preview.error} playing={playing} targetIndex={index} range={range} fps={target?.fps || 30} live={processing && watch}
          onPickFace={pickFace} onPlayEnd={stopPlaying}>
          {still && target && tool === 'mask' && <MaskLayer w={w} h={h} />}
          {still && overlay === 'mask' && diagnostics?.mask_overlay && <OnPicture w={w} h={h}><img src={diagnostics.mask_overlay} alt="Mask layers the engine used" className="st-fill" /></OnPicture>}
          {still && target && tool === 'roto' && <RotoLayer />}
        </StudioViewportHost>
      </Suspense>
      {overlay === 'hud' && diagnostics && <Readout meta={diagnostics} />}
      {(!target || !sources) && !processing && <Guide />}
      {mode === 'reference' && target && !reference && <Hint title="No reference yet" action={<Button onClick={() => setDeck({ tab: 'clip' })}>Choose a reference</Button>}>Pick an earlier render to look at beside this clip.</Hint>}
    </>
  );
}

const EMPTY_ROTO: RotoZone[] = [];
const selectRoto = (id: string | null) => { if (useDeck.getState().zone !== id) setDeck({ zone: id }); };
const commitRoto = (roto: RotoZone[]) => studio().updateClipFx(() => ({ roto }));

function RotoLayer() {
  const zones = useStudio((s) => s.clipFx?.[clipKeyOf(s)]?.roto ?? EMPTY_ROTO);
  const zone = useDeck((s) => s.zone);
  const drawing = useDeck((s) => s.drawing);
  const newZone = useDeck((s) => s.newZone);
  const stableNewZone = useMemo(() => ({ ...newZone, frames: null }), [newZone]);
  return (
    <RotoCanvas zones={zones} selectedId={zone} drawing={drawing} newZone={stableNewZone}
      onSelect={selectRoto} onCommit={commitRoto} />
  );
}

function Hint({ title, children, action }: { title: string; children: string; action?: React.ReactNode }) {
  return <div className="st-over"><div className="st-hint"><h2>{title}</h2><p>{children}</p>{action}</div></div>;
}

const LOCK: Record<string, string> = { ACQUIRED: 'Matched', HELD: 'Kept from earlier', GRACE: 'Kept, face covered', OUT: 'Too different', UNGATED: 'Not compared', NOT_SWAPPED: 'Left as is' };
function Readout({ meta }: { meta: DiagnosticFrameMeta }) {
  return (
    <div className="st-readout">
      {meta.faces.length === 0 && <p>No face was swapped on this frame</p>}
      {meta.faces.map((f) => (
        <dl key={f.face}>
          <dt>{`Face ${f.face + 1}`}</dt><dd>{LOCK[f.lock] ?? f.lock}</dd>
          <dt>Difference</dt><dd className="figures">{f.distance === null ? 'not measured' : `${f.distance.toFixed(2)} of ${meta.thresholds.acquire.toFixed(2)}`}</dd>
          <dt>Turned</dt><dd className="figures">{f.pose ? f.pose.map((v) => `${v.toFixed(0)}°`).join('  ') : 'not measured'}</dd>
        </dl>
      ))}
      <dl><dt>Runs on</dt><dd>{meta.execution.provider}</dd></dl>
    </div>
  );
}

// ── first steps ─────────────────────────────────────────────────────────────
const STEPS: { id: GuideStep; title: string; text: string }[] = [
  { id: 'face', title: 'Add a face photo', text: 'One clear, front-facing photo is enough to start' },
  { id: 'clip', title: 'Add the clip', text: 'A video or a picture. It stays on this computer' },
  { id: 'person', title: 'Pick who to replace', text: 'Press their face in the picture' },
  { id: 'preview', title: 'Check a frame', text: 'Move along the clip and look before you render' },
  { id: 'render', title: 'Render', text: 'The result lands in Outputs' },
];

function useGuideStep(): GuideStep {
  const sources = useStudio((s) => s.sources.length);
  const targets = useStudio((s) => s.targets.length);
  const needs = useStudio(needsPerson);
  const swapped = useStudio((s) => !!s.preview.swapped && !!s.preview.image);
  return guideStep({ sources, targets, needsPerson: needs, swapped });
}

function Guide() {
  const step = useGuideStep();
  const [near, setNear] = useState(false);
  const at = STEPS.findIndex((s) => s.id === step);
  return (
    <div className="st-over st-guide" onPointerEnter={() => setNear(true)}>
      {/* The 3D chunk is fetched when a pointer first comes near, so the first page stays light. */}
      {near && <div className="st-kinetic" aria-hidden="true"><Suspense><KineticStage3D phase={at > 0 ? 'ready' : 'idle'} /></Suspense></div>}
      <div className="st-steps">
        <h2>Put a face in a clip</h2>
        <ol>
          {STEPS.map((s, i) => (
            <li key={s.id} data-now={i === at || undefined} data-done={i < at || undefined} aria-current={i === at ? 'step' : undefined}>
              <span>{s.title}</span><span>{i < at ? 'Done' : s.text}</span>
            </li>
          ))}
        </ol>
        {step === 'clip'
          ? <Button variant="key" size="lg" icon={Film} onClick={() => { void pickMedia('target'); }}>Choose a clip</Button>
          : <Button variant="key" size="lg" onClick={() => { void pickMedia('source'); }}>Choose a face photo</Button>}
      </div>
    </div>
  );
}

/** One line under the picture: what is on it, or what to do next. */
function PictureNote() {
  const preview = useStudio((s) => s.preview);
  const frame = useStudio((s) => s.frame);
  const target = useStudio(currentTarget);
  const mode = useStudio((s) => s.previewMode);
  const tool = useStudio((s) => s.tool);
  const processing = useRun((s) => s.progress.processing);
  const step = useGuideStep();
  if (!target) return null;
  const swapped = countOf(preview.audit, /^swapped/i);
  const refused = countOf(preview.audit, /^(refused|skipped)/i);
  const refusedBy = preview.diagnostic === 'not_authorized';
  const words = processing ? 'Rendering. The preview comes back when it ends'
    : preview.error ? `The preview failed: ${preview.error}`
      : preview.loading ? 'Making the preview'
        : refusedBy ? 'The swap preview was not allowed, so the picture is the original'
          : step === 'person' ? 'Press the face you want to replace'
            : tool === 'mask' ? 'Paint where the original must stay'
              : tool === 'pin' ? 'Press a face to pin it to the selected face photo on this frame'
                : preview.message ? preview.message
                  : !preview.swapped || mode === 'original' ? `Frame ${frame}, as it is in the clip`
                    : swapped ? `Frame ${frame}: ${swapped} ${swapped === 1 ? 'face' : 'faces'} swapped${refused ? `, ${refused} left as is` : ''}`
                      : preview.audit ? `Frame ${frame}: no face was swapped here` : `Frame ${frame}, swapped`;
  return (
    <div className="st-note-bar">
      <p role="status" data-error={!!preview.error || undefined}>{words}</p>
      {(preview.error || refusedBy) && !processing && <Button size="sm" icon={RotateCw} onClick={() => { void studio().requestPreview(); }}>{refusedBy ? 'Show the swap' : 'Try again'}</Button>}
      <IconButton size="sm" icon={Camera} label="Save this frame" disabled={!preview.image} why="No preview on screen" onClick={saveFrame} />
    </div>
  );
}

// ── grids ───────────────────────────────────────────────────────────────────
function GridKinds() {
  const kind = useGridPrefs((g) => g.kind);
  const pickKind = (id: GridKindId) => useGridPrefs.getState().setKind(id);
  return (
    <div className="st-group" role="group" aria-label="What the grid compares">
      {GRID_KINDS.map((k) => <Button key={k.id} size="sm" variant="quiet" pressed={kind === k.id} onClick={() => pickKind(k.id)}>{k.id === 'sweep' ? 'Sweep' : k.label}</Button>)}
    </div>
  );
}

function GridView() {
  const meta = useStudio((s) => s.meta);
  const frame = useStudio((s) => s.frame);
  const deps = useStudio(setupKey);
  const base = useStudio((s) => (s.preview.swapped && s.preview.frame === s.frame ? s.preview.image : null));
  const settings = useStudio((s) => s.settings);
  const processing = useRun((s) => s.progress.processing);
  const ready = useStudio((s) => s.targets.length > 0);
  const kindId = useGridPrefs((g) => g.kind);
  const values = useGridPrefs((g) => g.sel[g.kind]);
  const kind = kindOf(kindId);
  const panes = useGridPanes({ enabled: ready && !processing, kind, values, frame, deps, base });
  const current = kind.id === 'upscale' ? (settings?.upscale_after_swap ? String(settings.upscale_model_after ?? '') : null) : kind.key ? String(settings?.[kind.key] ?? '') : null;
  const pickValue = (value: string) => {
    const key = kind.key ?? '';
    void applyPatch(labelOf(kind, value), kind.id === 'upscale' ? { upscale_after_swap: true, upscale_model_after: value } : { [key]: value });
  };
  return (
    <div className="st-grid">
      <div className="st-bar">
        <GridKinds />
        {kind.id !== 'stages' && (
          <div className="st-group st-push" role="group" aria-label={`${kind.label} choices`}>
            {optionsFor(kind, meta).map((v) => <Button key={v} size="sm" pressed={values.includes(v)} onClick={() => { const why = useGridPrefs.getState().toggle(v); if (why) notify(why, 'info'); }}>{labelOf(kind, v)}</Button>)}
          </div>
        )}
      </div>
      <Suspense fallback={<Skeleton lines={3} label="Loading the grid" />}>
        <UpscaleGridHost pickedId={current} onPick={kind.id === 'stages' ? undefined : pickValue}
          panes={values.map((id) => {
            const p = panes[id];
            return { id, label: labelOf(kind, id), url: p?.src ?? null, busy: !!p?.loading, error: p?.error ?? null, note: !ready ? 'Add a clip first' : p?.waiting ? 'Waiting for the swap preview' : p?.ms ? `${(p.ms / 1000).toFixed(1)} s` : undefined };
          })} />
      </Suspense>
    </div>
  );
}

function SweepAxis({ axis, name }: { axis: 'x' | 'y'; name: string }) {
  const { id, values } = useSweepPrefs((p) => p[axis]);
  const other = useSweepPrefs((p) => p[axis === 'x' ? 'y' : 'x'].id);
  const meta = useStudio((s) => s.meta);
  const settings = useStudio((s) => s.settings);
  const param = paramOf(id);
  const setParam = useSweepPrefs((p) => p.setParam);
  const setValue = useSweepPrefs((p) => p.setValue);
  if (!param) return null;
  const why = param.needs?.(settings);
  return (
    <div className="st-axis">
      <Select label={name} layout="stack" value={id} hint={why ? `${param.label} ${why}` : undefined} onChange={(v) => setParam(axis, v)}
        options={SWEEP_PARAMS.map((p) => ({ value: p.id, label: p.label, disabled: p.id === other }))} />
      {values.map((v, i) => (isCategorical(param)
        ? <Select key={i} label={`${name}, value ${i + 1}`} hideLabel value={String(v)} options={optionsOf(param, meta).map((o) => ({ value: String(o), label: String(o) }))} onChange={(next) => setValue(axis, i, next)} />
        : <NumberInput key={i} label={`${name}, value ${i + 1}`} hideLabel value={Number(v)} min={param.min} max={param.max} step={param.step} onCommit={(next) => setValue(axis, i, next)} />))}
    </div>
  );
}

function SweepView() {
  const frame = useStudio((s) => s.frame);
  const deps = useStudio(setupKey);
  const processing = useRun((s) => s.progress.processing);
  const ready = useStudio((s) => s.targets.length > 0 && s.sources.length > 0);
  const { result, loading, error, rerun } = useSweep({ enabled: ready && !processing, frame, deps });
  const x = useSweepPrefs((p) => p.x);
  const y = useSweepPrefs((p) => p.y);
  const [col, row] = [paramOf(x.id)?.label ?? x.id, paramOf(y.id)?.label ?? y.id];
  const cell = (r: number, c: number) => {
    const tile = result?.tiles.find((t) => t.x_index === c && t.y_index === r);
    return { id: `${r}-${c}`, label: `${row} ${fmtValue(y.values[r])}, ${col} ${fmtValue(x.values[c])}`, url: tile?.image ?? null, busy: loading, error: null };
  };
  const apply = (r: number, c: number) => {
    const tile: { x_value: SweepValue; y_value: SweepValue } = { x_value: x.values[c], y_value: y.values[r] };
    void applyPatch(cell(r, c).label, recipeOf(tile, x, y));
  };
  return (
    <div className="st-grid">
      <div className="st-bar">
        <GridKinds />
        <div className="st-group st-push">
          <Button size="sm" onClick={() => useSweepPrefs.getState().swapAxes()}>Swap rows and columns</Button>
          <Button size="sm" icon={RotateCw} busy={loading} disabled={!ready} why="Add a face and a clip first" onClick={rerun}>Run again</Button>
        </div>
      </div>
      <div className="st-axes"><SweepAxis axis="x" name="Columns" /><SweepAxis axis="y" name="Rows" /></div>
      {error ? <ErrorState title="The sweep failed" error={error} onRetry={rerun} /> : null}
      <Suspense fallback={<Skeleton lines={3} label="Loading the grid" />}>
        <SweepGridHost cells={[0, 1, 2].flatMap((r) => [0, 1, 2].map((c) => cell(r, c)))} rowLabel={row} colLabel={col} rowValues={y.values.map(fmtValue)} colValues={x.values.map(fmtValue)} onPick={apply} />
      </Suspense>
    </div>
  );
}
