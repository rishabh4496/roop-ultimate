// What belongs to this clip alone: painted and drawn areas, pinned faces, blends, scenes and curves.
import { useEffect, useState } from 'react';
import { Diamond, Flag, Plus, X } from 'lucide-react';
import { notify } from '@state/notices';
import { useOutputs } from '@state/queries';
import {
  addCurveKey, addOverride, BLEND_MODE_LABELS, BLEND_MODES, clampCurveValue, CURVE_INTERP_LABELS, CURVE_INTERPS, curveIneffective, describeOverride, DIRECT_PARAMS, evaluateCurve, isEngineError,
  MAX_BLEND_SOURCES, messageOf, OVERRIDE_FIELDS, overrideAt, postJSON, removeCurveKey, removeOverride, removePin, ROTO_LIMITS, setCurveInterp, setCurveValue, setZoneFeather, setZoneMode, setZoneRange,
  swapperOptions, updateOverride, type CurveKey, type CurveParam, type IdentityBlend, type IdentityKeyframe, type OverrideField, type SceneOverride,
} from '../engine';
import { confirmAuthorization } from '../engine/consent';
import { removeMarker, scenesOf } from '../engine/markers';
import { baseName } from '../engine/models/format';
import { paramState, SCENE_PARAMS, scenePatch, type SceneMode } from '../engine/models/sceneMarkers';
import { clipFxOf, inOutOf, maskOf, renderPlan, sourceIdAt, sourceNameAt } from '../engine/payload';
import { currentTarget, useStudio } from '../engine/studio';
import { Button, CheckBox, IconButton, NumberInput, Segmented, Select, Skeleton, Slider, Switch, TextInput } from '../ui';
import { markHere, seek, studio } from './actions';
import { setDeck, useDeck } from './deck';
import { CURVE_LABELS, curvePath, CURVES, DEFAULT_BEZIER, frameIndexOf, keyHere, removeKeyframe, uiFrameOf, updateKeyframe } from './identityTrack';
import { One } from './One';
import { decimalsOf, referencesFor } from './rules';
import { toOptions } from './settingControls';

const useFx = () => { const id = useStudio((s) => s.targetMediaId); const all = useStudio((s) => s.clipFx); return clipFxOf({ clipFx: all, targetMediaId: id }); };
const useClip = () => { const target = useStudio(currentTarget); return { target, ...inOutOf(target) }; };
const some = (n: number) => (n ? <span className="count">{n}</span> : undefined);
const FrameLink = ({ frame, children }: { frame: number; children?: string }) => <Button size="sm" variant="quiet" className="figures" tip="Go to this frame" onClick={() => seek(frame)}>{children ?? `f ${frame}`}</Button>;

function Mask() {
  const mask = useStudio(maskOf);
  const { size, erase } = useStudio((s) => s.brush);
  const on = useStudio((s) => s.tool === 'mask');
  const s = studio();
  return (
    <One id="mask" title="Mask" aside={mask.dataUrl ? <span className="count">On</span> : undefined}>
      <p className="st-note">Painted areas keep the original picture. Use it for a hand, a microphone or hair the swap should not touch.</p>
      <Button pressed={on} onClick={() => s.setTool(on ? 'pick' : 'mask')}>{on ? 'Done painting' : 'Paint on the picture'}</Button>
      <Segmented label="Brush" value={erase ? 'erase' : 'paint'} onChange={(v) => s.setBrush({ erase: v === 'erase' })} options={[{ value: 'paint', label: 'Paint' }, { value: 'erase', label: 'Erase' }]} />
      <Slider label="Size" min={4} max={240} step={2} value={size} format={(v) => `${v} px`} onCommit={(v) => s.setBrush({ size: v })} />
      <Button variant="quiet" disabled={!mask.dataUrl} why="Nothing is painted" onClick={() => s.applyMask(null)}>Clear the mask</Button>
    </One>
  );
}

function Zones() {
  const { roto } = useFx();
  const { a, b } = useClip();
  const frame = useStudio((s) => s.frame);
  const on = useStudio((s) => s.tool === 'roto');
  const { zone, newZone, drawing } = useDeck();
  const s = studio();
  const write = (id: string, change: (z: (typeof roto)[number]) => (typeof roto)[number]) => s.updateClipFx((fx) => ({ roto: fx.roto.map((z) => (z.id === id ? change(z) : z)) }));
  const picked = roto.find((z) => z.id === zone);
  const range = !picked?.frames ? 'all' : picked.frames[0] === picked.frames[1] ? 'one' : 'part';
  return (
    <One id="zones" title="Zones" aside={some(roto.length)}>
      <p className="st-note">Draw round an area. Keep out leaves the original inside it, Swap inside makes sure the new face shows there.</p>
      <Button pressed={on} onClick={() => { s.setTool(on ? 'pick' : 'roto'); setDeck({ drawing: true }); }}>{on ? 'Done drawing' : 'Draw on the picture'}</Button>
      {on && <Switch label="Add points" hint="Off to move points and curves instead" checked={drawing} onChange={(v) => setDeck({ drawing: v })} />}
      {roto.length === 0 && <Segmented label="New zones" value={newZone.mode} onChange={(mode) => setDeck({ newZone: { ...newZone, mode } })} options={[{ value: 'exclude', label: 'Keep out' }, { value: 'include', label: 'Swap inside' }]} />}
      <div className="st-items">
        {roto.map((z, i) => (
          <div key={z.id} className="st-item" data-selected={z.id === zone || undefined}>
            <button type="button" className="st-item-open" aria-label={`Zone ${i + 1}`} aria-pressed={z.id === zone} onClick={() => setDeck({ zone: z.id === zone ? null : z.id })}>
              <span className="st-words"><span>{`Zone ${i + 1}, ${z.mode === 'exclude' ? 'keep out' : 'swap inside'}`}</span><span className="figures">{z.closed ? `${z.points.length} points` : 'Not closed yet'}</span></span>
            </button>
            <IconButton size="sm" icon={X} label={`Delete zone ${i + 1}`} onClick={() => s.updateClipFx((fx) => ({ roto: fx.roto.filter((x) => x.id !== z.id) }))} />
          </div>
        ))}
      </div>
      {picked && (
        <>
          <Segmented label="Inside" value={picked.mode} onChange={(m) => write(picked.id, (z) => setZoneMode(z, m))} options={[{ value: 'exclude', label: 'Keep out' }, { value: 'include', label: 'Swap inside' }]} />
          <Segmented label="Where" value={range} onChange={(r) => write(picked.id, (z) => setZoneRange(z, r === 'all' ? null : r === 'one' ? [frame, frame] : [a, b]))}
            options={[{ value: 'all', label: 'Whole clip' }, { value: 'part', label: 'In to Out' }, { value: 'one', label: 'This frame' }]} />
          <Slider label="Soft edge" min={0} max={ROTO_LIMITS.feather} step={1} value={picked.feather} format={(v) => `${v} px`} onCommit={(v) => write(picked.id, (z) => setZoneFeather(z, v))} />
        </>
      )}
    </One>
  );
}

function Pins() {
  const { pins } = useFx();
  const on = useStudio((s) => s.tool === 'pin');
  const s = studio();
  return (
    <One id="pins" title="Pinned faces" aside={some(pins.length)}>
      <p className="st-note">Pin a face when two people cross or someone turns away. From that frame on it keeps the face photo it has now.</p>
      <Button pressed={on} onClick={() => s.setTool(on ? 'pick' : 'pin')}>{on ? 'Done pinning' : 'Press a face to pin it'}</Button>
      {pins.map((p) => (
        <div key={p.id} className="st-row">
          <FrameLink frame={p.frame} />
          <span className="st-grow">{sourceNameAt(s, p.source_index) ?? `Face ${p.source_index + 1}`}</span>
          <IconButton size="sm" icon={X} label={`Remove the pin at frame ${p.frame}`} onClick={() => s.updateClipFx((fx) => ({ pins: removePin(fx.pins, p.id) }))} />
        </div>
      ))}
    </One>
  );
}

// ── blend ───────────────────────────────────────────────────────────────────
interface TrackReading { error?: string; skipped?: number; smoothness?: { max_step?: number; cuts?: number }; keyframes?: Array<{ frame_index: number; angle_to_next_deg?: number }> }

/** The engine's own reading of the keyed track. Asked for a moment after the last change. */
function useTrackReading(blend: IdentityBlend): TrackReading | null {
  const [reading, setReading] = useState<{ key: string; value: TrackReading } | null>(null);
  const ready = blend.keyframes.length > 0 && blend.components.length >= 2;
  const key = ready ? JSON.stringify({ ...blend, enabled: true }) : '';
  useEffect(() => {
    if (!key) return undefined;
    const ctrl = new AbortController();
    const timer = setTimeout(() => {
      postJSON<TrackReading>('/api/identity/keyframes/evaluate', { recipe: JSON.parse(key), samples: 64 }, { timeout: 15000, signal: ctrl.signal })
        .then((value) => setReading({ key, value }), (e: unknown) => { if (isEngineError(e)) setReading({ key, value: { error: messageOf(e) } }); });
    }, 300);
    return () => { clearTimeout(timer); ctrl.abort(); };
  }, [key]);
  return reading?.key === key ? reading.value : null;
}

const EASES: { label: string; bezier: number[] }[] = [
  { label: 'Slow start and end', bezier: [0.42, 0, 0.58, 1] }, { label: 'Slow start', bezier: [0.42, 0, 1, 1] },
  { label: 'Slow end', bezier: [0, 0, 0.58, 1] }, { label: 'Fast start', bezier: [0.1, 0.9, 0.3, 1] },
];
const HANDLES = ['First handle, time', 'First handle, amount', 'Second handle, time', 'Second handle, amount'];

function KeyEditor({ item, last, blend, nameOf, onChange }: { item: IdentityKeyframe; last: boolean; blend: IdentityBlend; nameOf: (id: string) => string; onChange: (patch: Partial<IdentityKeyframe>) => void }) {
  const bezier = item.bezier?.length === 4 ? item.bezier : [...DEFAULT_BEZIER];
  const total = blend.components.reduce((n, c) => n + Math.max(0, item.weights[c.source_id] ?? 0), 0);
  return (
    <div className="st-card">
      {blend.components.map((c) => (
        <Slider key={c.source_id} label={nameOf(c.source_id)} min={0} max={100} step={1} value={Math.round(item.weights[c.source_id] ?? 0)} format={(v) => (total > 0 ? `${Math.round((v / total) * 100)}%` : `${v}`)} onCommit={(v) => onChange({ weights: { [c.source_id]: v } })} />
      ))}
      {total <= 0 && <p className="st-note" data-tone="caution">Every share is 0, so this key is ignored.</p>}
      <Segmented label="To the next key" value={item.curve} disabled={last} why="This is the last key" onChange={(curve) => onChange({ curve })} options={CURVES.map((c) => ({ value: c, label: CURVE_LABELS[c] }))} />
      {item.curve === 'cubic_bezier' && !last && (
        <div className="st-ease">
          <svg viewBox="0 0 96 96" role="img" aria-label="Easing curve"><path d={curvePath('cubic_bezier', bezier, 96, 96, 8)} /></svg>
          <div className="st-chips">{EASES.map((e) => <Button key={e.label} size="sm" pressed={e.bezier.every((v, i) => v === bezier[i])} onClick={() => onChange({ bezier: e.bezier })}>{e.label}</Button>)}</div>
          {HANDLES.map((label, i) => <NumberInput key={label} label={label} value={bezier[i]} min={0} max={1} step={0.01} onCommit={(v) => onChange({ bezier: bezier.map((x, j) => (j === i ? v : x)) })} />)}
        </div>
      )}
    </div>
  );
}

function Blend() {
  const blend = useStudio((s) => s.identityBlend);
  const sources = useStudio((s) => s.sources);
  const info = useStudio((s) => s.sourcesInfo);
  const note = useStudio((s) => s.blendDiag);
  const frame = useStudio((s) => s.frame);
  const { total } = useClip();
  const [open, setOpen] = useState<number | null>(null);
  const [name, setName] = useState('Blended face');
  const [busy, setBusy] = useState(false);
  const reading = useTrackReading(blend);
  const view = { sources, sourcesInfo: info };
  const ids = sources.map((_, i) => sourceIdAt(view, i));
  const nameOf = (id: string) => baseName(sourceNameAt(view, ids.indexOf(id))) || 'A face no longer here';
  const set = (patch: Partial<IdentityBlend>) => studio().setIdentityBlend({ ...blend, ...patch });
  const pick = (id: string, on: boolean) => {
    if (on && blend.components.length >= MAX_BLEND_SOURCES) { notify(`A blend takes ${MAX_BLEND_SOURCES} faces at most`, 'warn'); return; }
    set({ components: on ? [...blend.components, { source_id: id, weight: 1 }] : blend.components.filter((c) => c.source_id !== id) });
  };
  const addKey = () => { const list = keyHere(blend.keyframes, blend.components, frame, Math.max(1, total)); if (list) set({ keyframes: list }); else notify('This track holds no more keys', 'warn'); };
  const keyed = blend.keyframes.length > 0 && blend.components.length >= 2;
  const save = () => {
    void confirmAuthorization('exporting this blended identity as a faceset', [blend.components.map((c) => nameOf(c.source_id)).join(', ')]).then((allowed) => {
      if (!allowed) return;
      setBusy(true);
      return postJSON<{ saved: string }>('/api/identity/export_fsz', { recipe: { ...blend, enabled: true }, frame_index: keyed ? frameIndexOf(frame) : null, name: name.trim(), consent_attested: true }, { timeout: 0 }).then((res) => {
      notify(`${res.saved} is in the library${keyed ? `, as it is at frame ${frame}` : ''}`);
      });
    }).catch((e: unknown) => notify(messageOf(e), 'error')).finally(() => setBusy(false));
  };
  const diag = note?.error ?? (typeof note?.warning === 'string' ? note.warning : '');
  const step = reading?.smoothness?.max_step;
  return (
    <One id="blend" title="Blend faces" aside={blend.enabled ? <span className="count">On</span> : undefined}>
      <Switch label="Mix several faces into one" checked={blend.enabled} disabled={sources.length < 2 && !blend.enabled} why="Add two faces or more first" onChange={(enabled) => set({ enabled })} />
      {blend.enabled && (
        <>
          <div>{ids.map((id) => <CheckBox key={id} label={nameOf(id)} checked={blend.components.some((c) => c.source_id === id)} onChange={(on) => pick(id, on)} />)}</div>
          {blend.components.map((c) => <Slider key={c.source_id} label={nameOf(c.source_id)} min={0} max={1} step={0.01} value={c.weight} format={(v) => v.toFixed(2)} onCommit={(weight) => set({ components: blend.components.map((x) => (x.source_id === c.source_id ? { ...x, weight } : x)) })} />)}
          <Select label="Mixed by" value={blend.mode} options={BLEND_MODES.map((m) => ({ value: m, label: BLEND_MODE_LABELS[m] }))} onChange={(mode) => set({ mode })} />
          <Slider label="Jawline" min={-1} max={1} step={0.01} value={blend.dials.jawline ?? 0} defaultValue={0} format={(v) => v.toFixed(2)} onCommit={(jawline) => set({ dials: { ...blend.dials, jawline } })} />
          <Slider label="Stay like the first face" min={0} max={1} step={0.01} value={blend.min_cosine} format={(v) => v.toFixed(2)} onCommit={(min_cosine) => set({ min_cosine })} />
          {diag && <p className="st-note" data-tone="caution">{diag}</p>}
          <div className="st-row"><h4 className="st-grow">Change over time</h4><Button size="sm" icon={Diamond} disabled={blend.components.length < 2} why="Mix two faces or more first" onClick={addKey}>{`Key at frame ${frame}`}</Button></div>
          {blend.keyframes.map((k, i) => {
            const angle = reading?.keyframes?.find((x) => x.frame_index === k.frame_index)?.angle_to_next_deg;
            const at = uiFrameOf(k);
            return (
              <div key={k.frame_index}>
                <div className="st-row">
                  <FrameLink frame={at} />
                  <Button size="sm" variant="quiet" className="st-grow st-left" aria-expanded={open === k.frame_index} onClick={() => setOpen(open === k.frame_index ? null : k.frame_index)}>
                    {`${Object.entries(k.weights).map(([id, w]) => `${nameOf(id)} ${Math.round(w)}`).join(', ')}${angle ? `, ${angle.toFixed(1)}° to the next` : ''}`}
                  </Button>
                  <IconButton size="sm" icon={X} label={`Remove the key at frame ${at}`} onClick={() => set({ keyframes: removeKeyframe(blend.keyframes, k.frame_index) })} />
                </div>
                {open === k.frame_index && <KeyEditor item={k} last={i === blend.keyframes.length - 1} blend={blend} nameOf={nameOf} onChange={(patch) => set({ keyframes: updateKeyframe(blend.keyframes, k.frame_index, patch) })} />}
              </div>
            );
          })}
          {reading && <p className="st-note" data-tone={reading.error ? 'caution' : undefined}>{reading.error ?? [
            step !== undefined ? `Largest change ${((step * 180) / Math.PI).toFixed(2)}° per frame` : '',
            reading.skipped ? `${reading.skipped} keys are skipped, their face is not loaded` : '',
          ].filter(Boolean).join('. ')}</p>}
          <div className="st-row">
            <TextInput label="Name of the faceset" hideLabel className="st-grow" value={name} onChange={setName} />
            <Button busy={busy} disabled={!blend.components.length || !name.trim()} why="Pick faces and give it a name" onClick={() => { void save(); }}>Save to library</Button>
          </div>
        </>
      )}
    </One>
  );
}

// ── scenes ──────────────────────────────────────────────────────────────────
function SceneField({ field, override, set }: { field: OverrideField; override: SceneOverride; set: (value: number | string | undefined) => void }) {
  const settings = useStudio((s) => s.settings);
  const meta = useStudio((s) => s.meta);
  const value = override.params[field.id];
  if (value === undefined) return <Button size="sm" variant="quiet" icon={Plus} tip={field.hint} onClick={() => set(field.kind === 'model' ? String(settings?.swap_model ?? '') : field.base ?? field.min ?? '')}>{field.label}</Button>;
  return (
    <div className="st-row">
      <div className="st-grow">
        {field.kind === 'range'
          ? <Slider label={field.label} min={field.min ?? 0} max={field.max ?? 1} step={field.step} value={Number(value)} format={(v) => v.toFixed(decimalsOf(field.step))} onCommit={set} />
          : <Select label={field.label} value={String(value)} onChange={set} options={field.kind === 'model'
            ? swapperOptions(meta?.swap_models, String(value)).flatMap((g) => g.options.map((o) => ({ ...o, group: g.group })))
            : (field.options ?? []).map((o) => ({ value: o, label: o }))} />}
      </div>
      <IconButton size="sm" icon={X} label={`${field.label}: use the clip's setting again`} onClick={() => set(undefined)} />
    </div>
  );
}

/** The scene under the playhead: where it starts, and what it does differently. */
function ThisScene() {
  const fx = useFx();
  const { total } = useClip();
  const cuts = useStudio((s) => s.sceneCuts);
  const frame = useStudio((s) => s.frame);
  const settings = useStudio((s) => s.settings);
  const meta = useStudio((s) => s.meta);
  const scenes = scenesOf(cuts, total, fx.markers);
  const at = scenes.findIndex((s) => s.start <= frame && frame <= s.end);
  const scene = scenes[at];
  if (!scene) return null;
  const merged = scene.user ? removeMarker(fx, cuts, scene.start, total) : null;
  return (
    <div className="st-card">
      <div className="st-row">
        <h4 className="st-grow">{`Scene ${at + 1} of ${scenes.length}`}</h4>
        <FrameLink frame={scene.start}>{`${scene.start} to ${scene.end}`}</FrameLink>
      </div>
      <div className="st-chips">
        <Button size="sm" icon={Flag} disabled={scene.start === frame} why="The scene starts here already" onClick={markHere}>Split here</Button>
        <Button size="sm" disabled={!merged} why={at === 0 ? 'This is the first scene' : 'This cut is in the clip itself'} onClick={() => { if (merged) studio().updateClipFx(() => merged); }}>Merge with the scene before</Button>
      </div>
      {SCENE_PARAMS.map((p) => {
        const { mode, value } = paramState(fx, scene, p);
        const [field, curve] = [p.field, p.curve];
        const now = value ?? settings?.[field?.key ?? curve?.key ?? ''] ?? field?.base ?? curve?.base ?? 0;
        const base = typeof now === 'number' ? now : String(now);
        const write = (next: SceneMode, v: number | string) => studio().updateClipFx((held) => scenePatch(held, scene, p, next, v, total));
        const list = field?.kind === 'model'
          ? swapperOptions(meta?.swap_models, String(base)).flatMap((g) => g.options.map((o) => ({ ...o, group: g.group })))
          : toOptions(field?.options);
        const digits = curve?.digits ?? decimalsOf(field?.step);
        return (
          <div key={p.id}>
            <Segmented label={p.label} value={mode} onChange={(m) => write(m, base)}
              options={[{ value: 'clip', label: 'As the clip' }, { value: 'lock', label: 'Fixed', disabled: !field }, { value: 'interp', label: 'Glide', disabled: !curve }]} />
            {mode !== 'clip' && (field && field.kind !== 'range'
              ? <Select label={`${p.label} in this scene`} hideLabel value={String(base)} options={list} onChange={(v) => write(mode, v)} />
              : <Slider label={`${p.label} in this scene`} hideLabel min={field?.min ?? curve?.min ?? 0} max={field?.max ?? curve?.max ?? 1} step={field?.step ?? (curve ? curve.quantum / 5 : 0.01)} value={Number(base)} format={(v) => v.toFixed(digits)} onCommit={(v) => write(mode, v)} />)}
          </div>
        );
      })}
    </div>
  );
}

function Scenes() {
  const { overrides } = useFx();
  const { a, b, total, target } = useClip();
  const frame = useStudio((s) => s.frame);
  const here = overrideAt(overrides, frame);
  const write = (change: (list: SceneOverride[]) => SceneOverride[]) => studio().updateClipFx((fx) => ({ overrides: change(fx.overrides) }));
  const setParam = (o: SceneOverride, id: string, value: number | string | undefined) => write((l) => {
    const rest = Object.fromEntries(Object.entries(o.params).filter(([key]) => key !== id));
    return updateOverride(l, o.id, { params: value === undefined ? rest : { ...rest, [id]: value } }, total);
  });
  return (
    <One id="scenes" title="Scene settings" aside={some(overrides.length)}>
      {total > 1 && <ThisScene />}
      <p className="st-note">For any other stretch, set In and Out on the timeline and add it here.</p>
      <Button icon={Plus} disabled={total < 2} why={target ? 'Needs a video' : 'Add a clip first'} onClick={() => write((l) => addOverride(l, { start: a, end: b }, total).list)}>{`Frames ${a} to ${b}`}</Button>
      {overrides.map((o) => (
        <div key={o.id} className="st-card" data-selected={here?.id === o.id || undefined}>
          <div className="st-row">
            <TextInput label="Scene name" hideLabel className="st-grow" value={o.label} onCommit={(label) => write((l) => updateOverride(l, o.id, { label }, total))} />
            <FrameLink frame={o.start}>{`${o.start} to ${o.end}`}</FrameLink>
            <IconButton size="sm" icon={X} label={`Delete ${o.label}`} onClick={() => write((l) => removeOverride(l, o.id))} />
          </div>
          <Switch label="Leave this stretch as it is" checked={o.bypass} onChange={(bypass) => write((l) => updateOverride(l, o.id, { bypass }, total))} />
          {!o.bypass && OVERRIDE_FIELDS.map((f) => <SceneField key={f.id} field={f} override={o} set={(v) => setParam(o, f.id, v)} />)}
          <p className="st-note">{describeOverride(o)}</p>
        </div>
      ))}
    </One>
  );
}

// ── curves ──────────────────────────────────────────────────────────────────
function CurvePlot({ list, param, total, frame }: { list: CurveKey[]; param: CurveParam; total: number; frame: number }) {
  const [W, H] = [300, 72];
  const x = (f: number) => ((f - 1) / Math.max(1, total - 1)) * W;
  const y = (v: number) => H - 4 - ((v - param.min) / (param.max - param.min || 1)) * (H - 8);
  const line = Array.from({ length: 81 }, (_, i) => { const f = 1 + (i / 80) * (total - 1); return `${x(f)},${y(clampCurveValue(param, evaluateCurve(list, f)))}`; }).join(' ');
  return (
    <svg className="st-curve" viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" role="img" aria-label={`${param.label} over the clip, ${list.length} keys`}>
      <polyline points={line} />
      {list.map((k) => <rect key={k.frame} x={x(k.frame) - 2} y={y(k.value) - 2} width="4" height="4" />)}
      <line x1={x(frame)} x2={x(frame)} y1="0" y2={H} />
    </svg>
  );
}

function Curves() {
  const { curves } = useFx();
  const { total } = useClip();
  const settings = useStudio((s) => s.settings);
  const frame = useStudio((s) => s.frame);
  const [id, setId] = useState(DIRECT_PARAMS[0].id);
  const param = DIRECT_PARAMS.find((p) => p.id === id) ?? DIRECT_PARAMS[0];
  const list = curves[id] ?? [];
  const write = (next: CurveKey[]) => studio().updateClipFx((fx) => ({ curves: { ...fx.curves, [id]: next } }));
  const count = Object.values(curves).reduce((n, l) => n + l.length, 0);
  const idle = curveIneffective(param, settings ?? {});
  const add = () => {
    const made = addCurveKey(list, param, frame, Number(settings?.[param.key ?? ''] ?? param.base), total);
    if (made.full) notify('This curve holds no more keys', 'warn'); else write(made.list);
  };
  return (
    <One id="curves" title="Curves" aside={some(count)}>
      <p className="st-note">Let a setting change along the clip.</p>
      <Select label="Setting" value={id} onChange={setId} options={DIRECT_PARAMS.map((p) => ({ value: p.id, label: curves[p.id]?.length ? `${p.label}, ${curves[p.id].length} keys` : p.label }))} />
      {idle && <p className="st-note" data-tone="caution">{idle}</p>}
      {list.length > 0 && <CurvePlot list={list} param={param} total={total} frame={frame} />}
      <Button icon={Diamond} disabled={total < 2} why="Needs a video" onClick={add}>{`Key at frame ${frame}`}</Button>
      {list.map((k) => (
        <div key={k.frame} className="st-card">
          <div className="st-row">
            <FrameLink frame={k.frame} />
            <Select label={`Curve after frame ${k.frame}`} hideLabel className="st-grow" value={k.interp ?? CURVE_INTERPS[0]} options={CURVE_INTERPS.map((i) => ({ value: i, label: CURVE_INTERP_LABELS[i] }))} onChange={(v) => write(setCurveInterp(list, k.frame, v))} />
            <IconButton size="sm" icon={X} label={`Remove the key at frame ${k.frame}`} onClick={() => write(removeCurveKey(list, k.frame))} />
          </div>
          <Slider label={param.label} min={param.min} max={param.max} step={param.quantum / 5} value={k.value} format={(v) => `${v.toFixed(param.digits)}${param.unit}`} onCommit={(v) => write(setCurveValue(list, param, k.frame, v))} />
        </div>
      ))}
    </One>
  );
}

// ── reference ───────────────────────────────────────────────────────────────
function Reference() {
  const target = useStudio(currentTarget);
  const reference = useStudio((s) => s.reference);
  const { data, isPending, error } = useOutputs();
  const { own, other } = referencesFor(data?.files ?? [], target);
  const option = (f: { path: string; name: string }, group: string) => ({ value: f.path, label: f.name, group });
  const files = [...own, ...other];
  const current = files.find((f) => f.name === reference?.name);
  return (
    <One id="reference" title="Reference" aside={reference ? <span className="count">On</span> : undefined}>
      <p className="st-note">An earlier render to look at beside the preview, at the same moment.</p>
      {isPending ? <Skeleton lines={1} label="Reading the outputs" /> : error ? <p className="st-note" data-tone="caution">The list of outputs did not load.</p> : (
        <Select label="Render" layout="stack" value={current?.path ?? ''} disabled={!files.length} why="No renders of this kind yet"
          options={[{ value: '', label: 'None' }, ...own.map((f) => option(f, 'Of this clip')), ...other.map((f) => option(f, own.length ? 'Others' : 'Renders'))]}
          onChange={(path) => {
            const f = files.find((x) => x.path === path);
            studio().setReference(f ? { url: f.url, name: f.name, kind: f.kind } : null);
            if (f) void studio().setPreviewMode('reference');
          }} />
      )}
    </One>
  );
}

export function ClipTab() {
  const target = useStudio(currentTarget);
  const pieces = useStudio((s) => { const plan = renderPlan(s); return plan.has ? plan.pieces.length : 0; });
  if (!target) return <p className="st-note st-lead">Tools for one clip: painting, zones, pins, scenes and curves. Add a clip to use them.</p>;
  return (
    <>
      {pieces > 1 && <p className="st-note st-lead">{`This clip renders as ${pieces} pieces, one for each change of settings. They are joined at the end.`}</p>}
      <Mask /><Zones /><Pins /><Blend /><Scenes /><Curves /><Reference />
    </>
  );
}
