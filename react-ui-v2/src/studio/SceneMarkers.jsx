// Stage 6: Scene Parameter Keyframe Markers. The timeline's scene-cut markers (chapter markers: one per shot,
// from /api/target/timeline_tracks) become buttons. A marker opens its scene, [cut, next cut), where four
// parameters can each be
//
//   Clip       the clip's own setting (nothing stored)
//   Lock       held for the whole scene: a scene override exactly over the scene (timeline/overrides.js), which a
//              render cuts into its own queued piece (engine/payload.js renderPlan)
//   Interp     a curve keyframe at the scene's first frame (curves/curveModel.js); the value eases to the next
//              keyed scene, and a render bakes the ramp into stepped pieces (curvePieces.js)
//
// Nothing new reaches the engine: both mechanisms already render (and preview, through settingsAtFrame). Lock and
// Interp are exclusive per parameter and scene, so a scene never says two things about one setting.
import React, { useMemo, useState } from 'react';
import { X, Lock, Spline, Diamond, Bookmark, Trash2, MoveRight } from 'lucide-react';
import { useStudio } from '../engine/studio';
import { OVERRIDE_FIELDS, addOverride, updateOverride, removeOverride } from '@engine/components/faceswap/timeline/overrides.js';
import { DIRECT_PARAMS, addKey, removeKey, setValue, clampValue } from '@engine/components/faceswap/curves/curveModel.js';
import { addMarker, removeMarker, scenesOf } from '../engine/markers';
import { clipFxOf } from '../engine/payload';
import { notify } from '../ui/controls';

export { scenesOf };

/** The four scene parameters: the override field (Lock) and the curve (Interp, absent for an enum). */
export const SCENE_PARAMS = [
  { id: 'mask_erosion', label: 'Mask erosion' },
  { id: 'color_mode', label: 'Colour mode' },
  { id: 'expression_factor', label: 'Expression factor' },
  { id: 'similarity', label: 'Similarity threshold' },
].map((p) => ({ ...p, field: OVERRIDE_FIELDS.find((f) => f.id === p.id), curve: DIRECT_PARAMS.find((c) => c.id === p.id) || null }));

const isSceneOverride = (o, sc) => o.start === sc.start && o.end === sc.end && !o.bypass;

/** { mode: 'clip' | 'lock' | 'interp', value } of one parameter in one scene. */
export function paramState(fx, sc, p) {
  const o = (fx.overrides || []).find((x) => isSceneOverride(x, sc) && x.params?.[p.id] !== undefined);
  if (o) return { mode: 'lock', value: o.params[p.id] };
  const k = p.curve ? (fx.curves?.[p.id] || []).find((x) => x.frame === sc.start) : null;
  if (k) return { mode: 'interp', value: k.value };
  return { mode: 'clip', value: undefined };
}

/** The clipFx patch that puts parameter `p` of scene `sc` into `mode` at `value`. Pure. */
export function scenePatch(fx, sc, p, mode, value, total) {
  let overrides = fx.overrides || [];
  let curves = fx.curves || {};
  // Leave Lock: drop the param from the scene's override, and the override itself once it changes nothing.
  const o = overrides.find((x) => isSceneOverride(x, sc));
  if (o && o.params?.[p.id] !== undefined && mode !== 'lock') {
    const params = { ...o.params };
    delete params[p.id];
    overrides = Object.keys(params).length ? updateOverride(overrides, o.id, { params }, total) : removeOverride(overrides, o.id);
  }
  // Leave Interp: drop the scene's key.
  if (p.curve && mode !== 'interp' && (curves[p.id] || []).some((k) => k.frame === sc.start)) {
    curves = { ...curves, [p.id]: removeKey(curves[p.id], sc.start) };
  }
  if (mode === 'lock') {
    let host = overrides.find((x) => isSceneOverride(x, sc));
    if (!host) {
      const r = addOverride(overrides, { start: sc.start, end: sc.end, label: `Scene ${sc.index + 1}` }, total);
      overrides = r.list;
      host = r.created;
    }
    overrides = updateOverride(overrides, host.id, { params: { ...host.params, [p.id]: value } }, total);
  } else if (mode === 'interp' && p.curve) {
    const list = curves[p.id] || [];
    const v = clampValue(p.curve, value);
    curves = { ...curves, [p.id]: list.some((k) => k.frame === sc.start) ? setValue(list, p.curve, sc.start, v) : addKey(list, p.curve, sc.start, v, total).list };
  }
  return { overrides, curves };
}

const isKeyed = (fx, sc) => SCENE_PARAMS.some((p) => paramState(fx, sc, p).mode !== 'clip');

/** Add a marker at the playhead (M) and return the index of the scene it opens, or of the one already there. */
export function addMarkerAtPlayhead(cuts, total) {
  const st = useStudio.getState();
  const fx = clipFxOf(st);
  const patch = addMarker(fx, cuts, st.frame, total);
  if (patch) {
    st.updateClipFx(() => patch);
    notify(`Marker added at frame ${st.frame}`);
  }
  return scenesOf(cuts, total, patch?.markers ?? fx.markers).findIndex((s) => s.start <= st.frame && st.frame <= s.end);
}

/** Badges on the timecode ruler: click jumps to the marker and opens its parameters. */
export function RulerMarkers({ scenes, fx, xOf, onOpen }) {
  return scenes.filter((sc) => sc.user || isKeyed(fx, sc)).map((sc) => (
    <button key={`r${sc.start}`} type="button" className={`tl-ruler-badge ${sc.user ? 'user' : ''} ${isKeyed(fx, sc) ? 'keyed' : ''}`}
      style={{ left: xOf(sc.start) }} data-testid={`ruler-badge-${sc.start}`}
      aria-label={`Jump to ${sc.user ? 'marker' : 'keyed scene'} at frame ${sc.start}`}
      title={`${sc.user ? 'Marker' : 'Scene'} · f${sc.start}${isKeyed(fx, sc) ? ' · keyed' : ''}`}
      onClick={(e) => { e.stopPropagation(); useStudio.getState().setFrame(sc.start); onOpen(sc.index); }}>
      <Bookmark size={9} aria-hidden="true" />
    </button>
  ));
}

/** Markers on the strip: one per scene start, lit when that scene keys or locks something. */
export function SceneMarkerStrip({ scenes, fx, xOf, open, onOpen }) {
  return scenes.map((sc) => {
    const keyed = isKeyed(fx, sc);
    return (
      <button key={`m${sc.start}`} type="button" className={`tl-scene-mark ${sc.user ? 'user' : ''} ${keyed ? 'keyed' : ''} ${open === sc.index ? 'open' : ''}`}
        style={{ left: xOf(sc.start) }} aria-label={`Scene ${sc.index + 1}, frames ${sc.start} to ${sc.end}: parameter keys`}
        title={`Scene ${sc.index + 1} · f${sc.start}-${sc.end}${keyed ? ' · keyed' : ''}`}
        onClick={(e) => { e.stopPropagation(); onOpen(open === sc.index ? null : sc.index); }}
        data-testid={`scene-mark-${sc.index}`}>
        <Diamond size={9} aria-hidden="true" />
      </button>
    );
  });
}

function ParamRow({ fx, sc, p, total, settings }) {
  const st = paramState(fx, sc, p);
  const f = p.field;
  const clipValue = settings?.[f.key] ?? f.base;
  const [draft, setDraft] = useState(null);
  const value = draft ?? (st.mode === 'clip' ? clipValue : st.value);
  const write = (mode, v) => useStudio.getState().updateClipFx((cur) => scenePatch(cur, sc, p, mode, v, total));
  const modes = [['clip', 'Clip'], ['lock', 'Lock'], ...(p.curve ? [['interp', 'Interp']] : [])];
  return (
    <div className="tl-scene-row" data-testid={`scene-param-${p.id}`}>
      <span className="tl-scene-label" title={f.hint}>{p.label}</span>
      <div className="pv-seg" role="radiogroup" aria-label={`${p.label} in scene ${sc.index + 1}`}>
        {modes.map(([m, text]) => (
          <button key={m} type="button" role="radio" aria-checked={st.mode === m} className={`chip !h-6 ${st.mode === m ? 'on' : ''}`}
            onClick={() => { setDraft(null); write(m, m === 'clip' ? undefined : value); }}>
            {m === 'lock' ? <Lock size={10} aria-hidden="true" /> : m === 'interp' ? <Spline size={10} aria-hidden="true" /> : null}{text}
          </button>
        ))}
      </div>
      {f.kind === 'choice' ? (
        <select className="input !h-7 text-[12px]" value={String(value)} disabled={st.mode === 'clip'} aria-label={p.label}
          onChange={(e) => write(st.mode === 'clip' ? 'lock' : st.mode, e.target.value)}>
          {f.options.map((o) => <option key={o} value={o}>{o}</option>)}
        </select>
      ) : (
        <span className="flex items-center gap-1.5">
          <input type="range" min={f.min} max={f.max} step={f.step} value={Number(value)} disabled={st.mode === 'clip'} aria-label={p.label}
            onChange={(e) => setDraft(Number(e.target.value))}
            onPointerUp={() => { if (draft != null) { write(st.mode, draft); setDraft(null); } }}
            onKeyUp={() => { if (draft != null) { write(st.mode, draft); setDraft(null); } }} />
          <b className="tnum w-10 text-right font-mono text-[11px]">{Number(value).toFixed(f.step < 1 ? 2 : 0)}</b>
        </span>
      )}
    </div>
  );
}

export function SceneKeyPanel({ scene, fx, total, cuts, onClose }) {
  const settings = useStudio((s) => s.settings);
  const sc = scene;
  const nKeys = useMemo(() => SCENE_PARAMS.filter((p) => paramState(fx, sc, p).mode !== 'clip').length, [fx, sc]);
  if (!sc) return null;
  return (
    <div className="tl-scene-panel" role="dialog" aria-label={`Scene ${sc.index + 1} parameters`} data-testid="scene-key-panel">
      <div className="mb-1.5 flex items-center gap-2">
        <b className="text-[12px] text-white">{sc.user ? 'Marker' : 'Scene'} {sc.index + 1}</b>
        <button type="button" className="chip !h-6" onClick={() => useStudio.getState().setFrame(sc.start)}>f{sc.start}–{sc.end}</button>
        <span className="text-[11px] text-[var(--fg-faint)]">{nKeys ? `${nKeys} keyed` : 'uses the clip settings'} · Lock holds the scene, Interp eases to the next keyed scene</span>
        {sc.user && (
          <span className="ml-auto flex items-center gap-1">
            <button type="button" className="btn btn-ghost btn-sm" data-testid="marker-move" title="Move this marker to the playhead"
              onClick={() => {
                const st = useStudio.getState();
                const off = removeMarker(fx, cuts, sc.start, total);
                const on = off && addMarker({ ...fx, ...off }, cuts, st.frame, total);
                if (!on) { notify('Put the playhead on a frame that does not already start a scene', 'warn'); return; }
                // The values travel with the marker: re-apply this scene's on the moved stretch.
                let next = { ...fx, ...off, ...on };
                const moved = scenesOf(cuts, total, next.markers).find((x) => x.start === st.frame);
                SCENE_PARAMS.forEach((p) => {
                  const was = paramState(fx, sc, p);
                  if (was.mode !== 'clip') next = { ...next, ...scenePatch(next, moved, p, was.mode, was.value, total) };
                });
                st.updateClipFx(() => ({ markers: next.markers, overrides: next.overrides, curves: next.curves }));
                onClose();
              }}>
              <MoveRight size={12} /> Move to playhead
            </button>
            <button type="button" className="btn btn-ghost btn-sm" data-testid="marker-delete"
              onClick={() => { useStudio.getState().updateClipFx((cur) => removeMarker(cur, cuts, sc.start, total) || {}); onClose(); }}>
              <Trash2 size={12} /> Delete marker
            </button>
          </span>
        )}
        <button type="button" className={`btn btn-ghost btn-sm btn-icon ${sc.user ? '' : 'ml-auto'}`} aria-label="Close scene keys" onClick={onClose}><X size={13} /></button>
      </div>
      {SCENE_PARAMS.map((p) => <ParamRow key={`${sc.start}-${p.id}`} fx={fx} sc={sc} p={p} total={total} settings={settings} />)}
    </div>
  );
}
