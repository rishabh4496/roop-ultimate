import { isEngineError, postJSON } from './api';
import { peopleOf } from './models/people';
import { confirmFirst } from '@state/ask';
import type { FaceMapping, StudioInput, SwapPayload } from './types';

/** A queue job, a job draft, or a bare swap / preview body. */
export type ConsentJob = SwapPayload | { payload?: SwapPayload; target_name?: string; target_media_id?: string | null; source_name?: string };
type Pair = [person: string, source: unknown];

/** The clip, the people in it and the [person, source] pairs a job works on. */
function resolveScope(job: ConsentJob | null | undefined, studio: StudioInput | null | undefined) {
  const payload: SwapPayload = ((job as { payload?: SwapPayload } | null | undefined)?.payload || job || {}) as SwapPayload;
  const targetId = payload.target_media_id || job?.target_media_id || studio?.targetMediaId || 'unknown';
  const selection = payload.processing_selection || {};
  const selectedPersonId = payload.selected_target_person_id || selection.target_person_id || studio?.selectedTargetPersonId;
  const allPersonIds = Array.isArray(payload.target_person_ids) ? payload.target_person_ids
    : (studio?.targetPersonIds || []);
  const personIds = selectedPersonId ? [selectedPersonId] : allPersonIds;
  const requestMapping = payload.target_person_source_mapping;
  const mapping: FaceMapping = requestMapping && Object.keys(requestMapping).length ? requestMapping : (studio?.faceMapping || {});
  const entries: Pair[] = Object.entries(mapping);
  const selectedSourceId = payload.selected_source_id || selection.source_identity_id;
  if (!entries.length && selectedPersonId && selectedSourceId) entries.push([selectedPersonId, selectedSourceId]);
  return { payload, targetId, personIds, entries, mode: payload.face_detection_mode || studio?.settings?.face_detection_mode || '' };
}

/** A readable summary of the target, people and source mapping a user is authorizing. */
export function consentScope(job: ConsentJob | null | undefined, studio: StudioInput | null | undefined): string {
  const { payload, targetId, personIds, entries } = resolveScope(job, studio);
  const target = studio?.targets?.[studio.selectedTarget ?? 0];
  const targetName = job?.target_name || target?.name || 'selected target';
  // Named as on screen; someone who is not in the open clip (a queued job) keeps their id.
  const people = peopleOf(studio || {});
  const nameOf = (id: unknown) => people.find((p) => !p.legacy && String(p.id) === String(id))?.name || id;
  const pairs = entries.map(([personId, sourceId]) => {
    const sourceName = studio?.sourcesInfo?.find((item) => item.id === sourceId)?.name || sourceId;
    return `${nameOf(personId)} → ${sourceName}`;
  });
  const selectedSource = payload.selected_source_name || job?.source_name ||
    studio?.sourcesInfo?.[studio?.selectedSource || 0]?.name || 'selected source';
  return `${targetName} (${targetId})\n` +
    `Target people: ${personIds.length ? [...new Set(personIds)].map(nameOf).join(', ') : 'selection from target'}\n` +
    `Source mapping: ${pairs.length ? pairs.join('; ') : selectedSource}`;
}

/** Resolves true only when the user pressed Authorize. */
export async function confirmAuthorization(operation: string, scopes: string[], stale?: () => boolean): Promise<boolean> {
  if (!Array.isArray(scopes) || !scopes.length) return false;
  return confirmFirst({
    title: `Authorize ${operation}?`,
    facts: [
      ...scopes.map((scope, index) => (scopes.length > 1 ? `${index + 1}. ${scope}` : scope)),
      'I confirm I have the right to use these materials and informed consent from the people whose likenesses are involved. '
        + 'I will label output as synthetic where required.',
      'This is a local self-attestation; the app cannot verify real-world permission.',
    ],
    verb: 'Authorize', safe: true, stale,
  });
}

const REMEMBERED = 'roop.v3.authorized';
let remembered: string[] = [];    // used when the browser gives no storage

function readRemembered(): string[] {
  try {
    const saved = JSON.parse(window.localStorage.getItem(REMEMBERED) || '[]');
    return Array.isArray(saved) ? saved : [];
  } catch { return remembered; }
}

function writeRemembered(keys: string[]): void {
  remembered = keys.slice(-500);
  try { window.localStorage.setItem(REMEMBERED, JSON.stringify(remembered)); } catch { /* kept for this page only */ }
}

/** One key per clip + person + source. Null when a part has no lasting id: that is asked every time. */
function consentKeys(job: ConsentJob, studio: StudioInput | null | undefined): string[] | null {
  const { targetId, entries, mode } = resolveScope(job, studio);
  // With people picked, the mapping names everybody who is swapped. Any other mode can use every source on people it finds itself.
  const picked = mode === 'Selected face' || mode === 'Selected people';
  const everySource = (studio?.sourcesInfo || []).map((item) => item.id || 'memory-slot-');
  const pairs: Pair[] = picked ? entries : [...entries, ['*', everySource]];
  if (targetId === 'unknown' || !pairs.length
    || pairs.some(([, source]) => !(source as string | string[] | null)?.length || [source as string | string[]].flat().some((id) => id.startsWith('memory-slot-')))) return null;
  return pairs.map(([person, source]) => JSON.stringify([targetId, mode, person, source]));
}

/** The question for these jobs, asked once: a yes is remembered for exactly the same clip, person and source. */
export async function confirmJobs(operation: string, jobs: ConsentJob[], studio: StudioInput | null | undefined, stale?: () => boolean): Promise<boolean> {
  const keys = jobs.map((job) => consentKeys(job, studio));
  const known = new Set(readRemembered());
  if (jobs.length && keys.every((list) => list?.every((key) => known.has(key)))) return true;
  if (!await confirmAuthorization(operation, jobs.map((job) => consentScope(job, studio)), stale)) return false;
  writeRemembered([...new Set([...readRemembered(), ...keys.flatMap((list) => list || [])])]);
  return true;
}

/** Permission was withdrawn: ask again for everything. */
export function forgetAuthorizations(): void { writeRemembered([]); }

function stableObject(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(stableObject);
  if (!value || typeof value !== 'object') return value ?? null;
  const object = value as Record<string, unknown>;
  return Object.fromEntries(Object.keys(object).sort().map((key) => [key, stableObject(object[key])]));
}

/** Identity scope only: frame and render settings can change without asking again. */
export function previewConsentScopeKey(payload: SwapPayload = {}): string {
  const selection = payload.processing_selection || {};
  return JSON.stringify(stableObject({
    target_media_id: payload.target_media_id ?? selection.target_media_id ?? null,
    target_index: payload.target_media_id == null ? (payload.target_index ?? payload.index ?? null) : null,
    target_person_ids: payload.target_person_ids ?? selection.target_person_ids ?? [],
    target_groups: payload.target_groups ?? selection.target_groups ?? [],
    selected_target_person_id: payload.selected_target_person_id ?? selection.target_person_id ?? null,
    selected_reference_face_id: payload.selected_reference_face_id ?? selection.target_reference_face_id ?? null,
    target_person_source_mapping: payload.target_person_source_mapping ?? selection.target_person_source_mapping ?? {},
    selected_source_id: payload.selected_source_id ?? selection.source_identity_id ?? null,
    source_mapping_ids: payload.source_mapping_ids ?? selection.source_identity_ids ?? [],
  }));
}

let activePreviewConsent: { key: string; id: string } | null = null;
let pendingPreviewConsent: { key: string; promise: Promise<string | null>; ticket: number } | null = null;
let generation = 0;
const revocations = new Set<string>();
let flushingRevocations: Promise<void> | null = null;

async function flushRevocations(): Promise<void> {
  if (flushingRevocations) return flushingRevocations;
  const task = (async () => {
    for (const id of revocations) {
      // 404: it is gone already (the engine restarted, or its project's permission was revoked).
      await postJSON('/api/preview/consent/revoke', { preview_consent_id: id }).catch((e: unknown) => { if (!isEngineError(e) || e.status !== 404) throw e; });
      revocations.delete(id);
    }
  })();
  flushingRevocations = task;
  try { await task; } finally { if (flushingRevocations === task) flushingRevocations = null; }
}

/** Revoke the in-memory preview authorization (and invalidate any request still being issued). */
export async function revokePreviewAuthorization(): Promise<void> {
  generation += 1;
  pendingPreviewConsent = null;
  if (activePreviewConsent?.id) revocations.add(activePreviewConsent.id);
  activePreviewConsent = null;
  await flushRevocations();
}

/** After a swapped preview failed: a permission the engine no longer takes is let go, so the next preview asks again. */
export function dropRefusedAuthorization(e: unknown): void {
  if (isEngineError(e) && e.status === 403 && e.body?.consent_required) activePreviewConsent = null;
}

/** Ask once for this target/person/source scope and reuse its in-memory backend token. */
export async function authorizePreview(payload: SwapPayload, studio: StudioInput | null | undefined): Promise<string | null> {
  const key = previewConsentScopeKey(payload);
  if (activePreviewConsent?.key === key) {
    const existing = activePreviewConsent;
    await flushRevocations();
    return activePreviewConsent === existing ? existing.id : null;
  }
  if (pendingPreviewConsent?.key === key) return pendingPreviewConsent.promise;

  generation += 1;
  const ticket = generation;
  pendingPreviewConsent = null;
  if (activePreviewConsent?.id) revocations.add(activePreviewConsent.id);
  activePreviewConsent = null;

  const promise = (async () => {
    // If revocation fails, don't replace the old scope with a new permission token.
    await flushRevocations();
    if (ticket !== generation) return null;
    const superseded = () => ticket !== generation;
    if (!await confirmJobs('creating a swapped preview', [{ payload }], studio, superseded) || superseded()) return null;

    const result = await postJSON<{ preview_consent_id?: unknown }>('/api/preview/authorize', { ...payload, consent_attested: true }, { timeout: 0 });
    const id = result?.preview_consent_id;
    if (typeof id !== 'string' || !id) throw new Error('The engine did not return a preview authorization token');
    if (ticket !== generation) {
      revocations.add(id);
      await flushRevocations();
      return null;
    }
    activePreviewConsent = { key, id };
    return id;
  })();
  pendingPreviewConsent = { key, promise, ticket };
  try { return await promise; }
  finally { if (pendingPreviewConsent?.promise === promise) pendingPreviewConsent = null; }
}

