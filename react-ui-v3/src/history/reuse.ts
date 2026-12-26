// Taking a past run back: its settings into the Studio, or the same settings as a new job.
import { notify } from '@state/notices';
import { postJSON, messageOf, sendOnce, type HistoryEntry } from '../engine';
import { runClipFx, runName, runSettings, runSwapPairs } from '../engine/models/historyModel';
import { buildQueueJob, clipKeyOf, readiness } from '../engine/payload';
import { useStudio } from '../engine/studio';
import type { StudioState } from '../engine/studio';

/**
 * Timeline tools and swap pairs belong to the run's clip. A media id is new each time a clip is loaded, so it decides only while the
 * run's own clip is still loaded; after that the file name does.
 */
export function sameClip(run: Pick<HistoryEntry, 'settings' | 'target'>, st: Pick<StudioState, 'targets' | 'targetMediaId' | 'selectedTarget'>): boolean {
  const id = run.settings?.target_media_id;
  if (id && st.targets.some((t) => (t.media_id || t.id) === id)) return id === st.targetMediaId;
  return !!run.target && st.targets[st.selectedTarget]?.name === run.target;
}

export const canReuse = (run: HistoryEntry) => Object.keys(runSettings(run.settings)).length > 0;

export async function applyRun(run: HistoryEntry): Promise<void> {
  const st = useStudio.getState();
  try { await st.setSettings(runSettings(run.settings), { confirm: true }); } catch (e) { notify(messageOf(e), 'error'); return; }
  const { fx, audio, blend } = runClipFx(run.settings);
  if (blend) st.setIdentityBlend(blend);
  const bound = Object.keys(fx).length + Object.keys(audio).length;
  if (!sameClip(run, st)) {
    const more = bound || Object.keys((run.settings?.target_person_source_mapping as object | null) ?? {}).length;
    notify(more ? `Settings applied. Open “${run.target || 'its clip'}” and apply again to get its timeline and people too.` : 'The Studio has that run’s settings', more ? 'warn' : 'success');
    return;
  }
  if (bound) st.updateClipFx((cur) => ({ ...fx, audio: { ...cur.audio, ...audio } }));
  const pairs = runSwapPairs(run.settings, st);
  if (Object.keys(pairs).length) st.mapPeople(pairs);
  notify('The Studio has that run’s settings, timeline and people');
}

/** Adds the clip in the Studio to the queue with the run's settings. The Studio itself stays as it is; nothing starts. */
export async function queueRun(run: HistoryEntry): Promise<void> {
  const st = useStudio.getState();
  const { fx, audio, blend } = runClipFx(run.settings);
  const as = { ...st, settings: { ...st.settings, ...runSettings(run.settings) }, ...(blend ? { identityBlend: blend } : {}) };
  if (sameClip(run, st)) {
    const key = clipKeyOf(st);
    const now = { roto: [], pins: [], overrides: [], curves: {}, markers: [], ...st.clipFx[key] };
    as.clipFx = { ...st.clipFx, [key]: { ...now, ...fx, audio: { ...now.audio, ...audio } } };
    as.faceMapping = { ...st.faceMapping, ...runSwapPairs(run.settings, st) };
  }
  const why = readiness(as);
  if (why) { notify(`Not queued: ${why}`, 'error'); return; }
  try {
    const job = buildQueueJob(as, { label: `Re-render of ${runName(run)}` });
    await sendOnce('/api/queue/add', job, (body) => postJSON('/api/queue/add', body));
    notify(`Queued “${job.target_name}” with that run’s settings`);
  } catch (e) { notify(messageOf(e), 'error'); }
}
