// What the Studio's buttons, keys, drops and palette commands do.
import { confirmFirst } from '@state/ask';
import { notify } from '@state/notices';
import { useStudioPrefs } from '@state/studioPrefs';
import { setTransient } from '@state/transientStore';
import { bridge, type RegistrationKind } from '@desktop/bridge';
import { fileUrl, messageOf, postFile, reportFailure } from '../engine';
import { buildQueueJob, clipFxOf, inOutOf, planBlocked, planJobs, readiness, renderPlan, splitSegmentJobs } from '../engine/payload';
import { addMarker, neighbourMarker, removeMarker } from '../engine/markers';
import { addMarkerAtPlayhead } from '../engine/models/sceneMarkers';
import { changedKeys, diffPatch } from '../engine/presets';
import { useRun } from '../engine/run';
import { currentTarget, useStudio } from '../engine/studio';
import { baseName } from '../engine/models/format';
import { routeDesktopDrop, type DropHandlers } from '../shell/DropOverlay';
import type { Queue, SettingsPatch } from '../engine';
import { setDeck, useDeck } from './deck';
import { listed } from './rules';

export const studio = () => useStudio.getState();

export const addByPath = async (paths: string[]) => {
  await studio().addTargetPaths(paths);
  paths.forEach(useStudioPrefs.getState().addRecentTarget);
};

export const DROPS: DropHandlers = {
  onSourceFiles: (files) => studio().addSources(files),
  onTargetFiles: (files) => studio().addTargets(files),
  // The engine took the photos in when it checked their paths.
  onSourcePaths: async () => { await studio().refresh(); },
  onTargetPaths: addByPath,
};

const inputs: Partial<Record<RegistrationKind, HTMLInputElement>> = {};
/** The bin's hidden file inputs register here, so the guide and the palette can open them. */
export const holdInput = (kind: RegistrationKind) => (el: HTMLInputElement | null) => { if (el) inputs[kind] = el; else delete inputs[kind]; };

export async function pickMedia(kind: RegistrationKind): Promise<void> {
  if (!bridge.isDesktop) { inputs[kind]?.click(); return; }
  try {
    const paths = await bridge.pickFiles({ multiple: true, kinds: kind === 'source' ? ['image', 'faceset'] : ['image', 'video'] });
    if (paths.length) await routeDesktopDrop(paths, kind, DROPS);
  } catch (e) { reportFailure('Choosing files', e, { toast: true }); }
}

export const clipFrames = () => inOutOf(currentTarget(studio()));

export function seek(frame: number): void {
  const { total } = clipFrames();
  const f = Math.min(Math.max(1, Math.round(frame)), Math.max(1, total));
  setTransient({ playheadFrame: f });
  studio().setFrame(f);
}

export function togglePlay(): void {
  const { total } = clipFrames();
  if (total < 2) return;
  setDeck({ playing: !useDeck.getState().playing });
}

export function setEnd(which: 'start' | 'end', frame = studio().frame): void {
  const { a, b } = clipFrames();
  if (which === 'start' ? frame > b : frame < a) { notify(which === 'start' ? 'In must come before Out' : 'Out must come after In', 'warn'); return; }
  void studio().setRange(which, frame);
}

export const markHere = (): void => { addMarkerAtPlayhead(studio().sceneCuts, clipFrames().total); };

export function moveMarker(from: number, to: number): void {
  const s = studio();
  const { total } = clipFrames();
  const without = removeMarker(clipFxOf(studio()), s.sceneCuts, from, total);
  const moved = without && addMarker({ ...clipFxOf(studio()), ...without }, s.sceneCuts, to, total);
  if (moved) s.updateClipFx(() => ({ ...without, ...moved })); else notify('A marker cannot go there', 'warn');
}

export function jumpMarker(direction: 1 | -1): void {
  const s = studio();
  seek(neighbourMarker(s.sceneCuts, clipFxOf(studio()).markers, s.frame, clipFrames().total, direction));
}

/** A set of changes is shown before it is applied, so nothing moves unseen. */
export async function applyPatch(name: string, patch: SettingsPatch): Promise<boolean> {
  const s = studio();
  if (!changedKeys(s.settings, patch).length) { notify(`${name} is already in use`, 'info'); return false; }
  const rows = diffPatch(s.settings, patch);
  const facts = [...rows.slice(0, 12).map((r) => `${r.label}: ${r.fromText} to ${r.toText}`), ...(rows.length > 12 ? [`and ${rows.length - 12} more`] : [])];
  if (!await confirmFirst({ title: `Apply ${name}?`, facts, verb: 'Apply', safe: true })) return false;
  await s.setSettings(patch);
  notify(`${name} applied: ${listed(rows)}. Undo with Ctrl+Z`);
  return true;
}

/** Null, or why a render cannot start now. */
export const blockedBy = (): string | null => readiness(studio());

export async function startRender(): Promise<void> {
  const why = blockedBy();
  if (why) { notify(why, 'warn'); return; }
  const s = studio();
  if (s.settings?.clear_output && !await confirmFirst({
    title: 'Delete earlier renders?', verb: 'Delete and render',
    facts: ['Empty the output folder first is on, so starting this render deletes the files in it', 'Turn it off under Render, Output to keep them'],
  })) return;
  setDeck({ playing: false, watch: true });
  await useRun.getState().start();
}

/** Scene changes and curves go out as one job per piece, exactly as Start render sends them. */
export async function addToBatch(queue: Queue): Promise<void> {
  if ((await studio().settle()).length) return;
  const s = studio();
  const plan = renderPlan(s);
  const why = blockedBy() ?? (plan.has ? planBlocked(s, plan) : null);
  if (why) { notify(why, 'warn'); return; }
  const done = plan.has ? await queue.addMany(planJobs(s, plan)) : await queue.add(buildQueueJob(s));
  if (done) notify(`${currentTarget(s)?.name ?? 'The clip'} added to the batch`);
}

export async function splitIntoBatch(addMany: Queue['addMany'], count: number): Promise<void> {
  const why = blockedBy();
  if (why) { notify(why, 'warn'); return; }
  if ((await studio().settle()).length) return;
  const jobs = splitSegmentJobs(studio(), count);
  if (await addMany(jobs)) notify(`${jobs.length} parts added to the batch. They are joined when the last one is done`);
}

/** Uploads a sound file and makes it this clip's audio. */
export async function replaceAudio(file: File): Promise<void> {
  try {
    const { path } = await postFile<{ path: string }>('/api/lipsync/audio/add', file, undefined, { timeout: 0 });
    studio().updateClipFx((fx) => ({ audio: { ...fx.audio, override_audio_path: path } }));
    notify(`${file.name} replaces the clip's sound`);
  } catch (e) { notify(messageOf(e), 'error'); }
}

export function saveFrame(): void {
  const { preview, frame } = studio();
  const target = currentTarget(studio());
  if (!preview.image) return;
  const a = document.createElement('a');
  a.href = preview.image.startsWith('data:') ? preview.image : fileUrl(preview.image);
  a.download = `${baseName(target?.name).replace(/\.[^.]+$/, '') || 'frame'}_${frame}.png`;
  a.click();
}
