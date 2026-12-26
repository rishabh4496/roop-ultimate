// Scene parameter markers. The timeline's scene-cut markers (one per shot, from /api/target/timeline_tracks) open their
// scene, [cut, next cut), where four parameters can each be
//
//   Clip       the clip's own setting (nothing stored)
//   Lock       held for the whole scene: a scene override exactly over the scene (timeline/overrides.js), which a
//              render cuts into its own queued piece (payload.ts renderPlan)
//   Interp     a curve keyframe at the scene's first frame (curves/curveModel.js); the value eases to the next
//              keyed scene, and a render bakes the ramp into stepped pieces (curvePieces.js)
//
// Nothing new reaches the engine: both mechanisms already render (and preview, through settingsAtFrame). Lock and
// Interp are exclusive per parameter and scene, so a scene never says two things about one setting.
import { notify } from '@state/notices';
import {
  addCurveKey, addOverride, clampCurveValue, DIRECT_PARAMS, OVERRIDE_FIELDS, removeCurveKey, removeOverride, setCurveValue, updateOverride,
  type CurveParam, type OverrideField,
} from '../legacy';
import { addMarker, scenesOf } from '../markers';
import { clipFxOf } from '../payload';
import { useStudio } from '../studio';
import type { ClipFx, KeyframeMarker, SceneOverride } from '../types';

export { scenesOf };

export interface SceneParam { id: string; label: string; field: OverrideField | undefined; curve: CurveParam | null }
export type SceneMode = 'clip' | 'lock' | 'interp';
type SceneSpan = Pick<KeyframeMarker, 'start' | 'end' | 'index'>;
type SceneFx = Pick<Partial<ClipFx>, 'overrides' | 'curves'>;

/** The four scene parameters: the override field (Lock) and the curve (Interp, absent for an enum). */
export const SCENE_PARAMS: readonly SceneParam[] = [
  { id: 'mask_erosion', label: 'Mask erosion' },
  { id: 'color_mode', label: 'Colour mode' },
  { id: 'expression_factor', label: 'Expression factor' },
  { id: 'similarity', label: 'Similarity threshold' },
].map((p) => ({ ...p, field: OVERRIDE_FIELDS.find((f) => f.id === p.id), curve: DIRECT_PARAMS.find((c) => c.id === p.id) || null }));

const isSceneOverride = (o: SceneOverride, sc: SceneSpan) => o.start === sc.start && o.end === sc.end && !o.bypass;

/** The mode and value of one parameter in one scene. */
export function paramState(fx: SceneFx, sc: SceneSpan, p: SceneParam): { mode: SceneMode; value: number | string | undefined } {
  const o = (fx.overrides || []).find((x) => isSceneOverride(x, sc) && x.params?.[p.id] !== undefined);
  if (o) return { mode: 'lock', value: o.params[p.id] };
  const k = p.curve ? (fx.curves?.[p.id] || []).find((x) => x.frame === sc.start) : null;
  if (k) return { mode: 'interp', value: k.value };
  return { mode: 'clip', value: undefined };
}

/** The clipFx patch that puts parameter `p` of scene `sc` into `mode` at `value`. Pure. */
export function scenePatch(fx: SceneFx, sc: SceneSpan, p: SceneParam, mode: SceneMode, value: number | string, total: number): Pick<ClipFx, 'overrides' | 'curves'> {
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
    curves = { ...curves, [p.id]: removeCurveKey(curves[p.id]!, sc.start) };
  }
  if (mode === 'lock') {
    let host = overrides.find((x) => isSceneOverride(x, sc));
    if (!host) {
      const r = addOverride(overrides, { start: sc.start, end: sc.end, label: `Scene ${sc.index + 1}` }, total);
      overrides = r.list;
      host = r.created!;
    }
    overrides = updateOverride(overrides, host.id, { params: { ...host.params, [p.id]: value } }, total);
  } else if (mode === 'interp' && p.curve) {
    const list = curves[p.id] || [];
    const v = clampCurveValue(p.curve, value);
    curves = { ...curves, [p.id]: list.some((k) => k.frame === sc.start) ? setCurveValue(list, p.curve, sc.start, v) : addCurveKey(list, p.curve, sc.start, v, total).list };
  }
  return { overrides, curves };
}

/** Whether any parameter of the scene differs from the clip's own setting. */
export const isKeyed = (fx: SceneFx, sc: SceneSpan): boolean => SCENE_PARAMS.some((p) => paramState(fx, sc, p).mode !== 'clip');

/** Add a marker at the playhead (M) and return the index of the scene it opens, or of the one already there. */
export function addMarkerAtPlayhead(cuts: readonly number[], total: number): number {
  const st = useStudio.getState();
  const fx = clipFxOf(st);
  const patch = addMarker(fx, cuts, st.frame, total);
  if (patch) {
    st.updateClipFx(() => patch);
    notify(`Marker added at frame ${st.frame}`);
  }
  return scenesOf(cuts, total, patch?.markers ?? fx.markers).findIndex((s) => s.start <= st.frame && st.frame <= s.end);
}
