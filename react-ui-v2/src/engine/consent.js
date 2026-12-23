import { postJSON } from '@engine/api';
import { peopleOf } from '../studio/people';
import { confirmFirst } from './ask';

/** A readable summary of the target, people and source mapping a user is authorizing. */
export function consentScope(job, studio) {
  const payload = job?.payload || job || {};
  const target = studio?.targets?.[studio.selectedTarget ?? 0] || {};
  const targetName = job?.target_name || target.name || 'selected target';
  const targetId = payload.target_media_id || job?.target_media_id || studio?.targetMediaId || 'unknown';
  const selection = payload.processing_selection || {};
  const selectedPersonId = payload.selected_target_person_id || selection.target_person_id || studio?.selectedTargetPersonId;
  const allPersonIds = Array.isArray(payload.target_person_ids) ? payload.target_person_ids
    : (studio?.targetPersonIds || []);
  const personIds = selectedPersonId ? [selectedPersonId] : allPersonIds;
  // Named as on screen; someone who is not in the open clip (a queued job) keeps their id.
  const people = peopleOf(studio || {});
  const nameOf = (id) => people.find((p) => !p.legacy && String(p.id) === String(id))?.name || id;
  const requestMapping = payload.target_person_source_mapping;
  const mapping = requestMapping && Object.keys(requestMapping).length ? requestMapping : (studio?.faceMapping || {});
  const entries = Object.entries(mapping);
  const selectedSourceId = payload.selected_source_id || selection.source_identity_id;
  if (!entries.length && selectedPersonId && selectedSourceId) entries.push([selectedPersonId, selectedSourceId]);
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
export async function confirmAuthorization(operation, scopes, stale) {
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

function stableObject(value) {
  if (Array.isArray(value)) return value.map(stableObject);
  if (!value || typeof value !== 'object') return value ?? null;
  return Object.fromEntries(Object.keys(value).sort().map((key) => [key, stableObject(value[key])]));
}

/** Identity scope only: frame and render settings can change without asking again. */
export function previewConsentScopeKey(payload = {}) {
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

let activePreviewConsent = null;
let pendingPreviewConsent = null;
let generation = 0;
const revocations = new Set();
let flushingRevocations = null;

async function flushRevocations() {
  if (flushingRevocations) return flushingRevocations;
  const task = (async () => {
    for (const id of revocations) {
      await postJSON('/api/preview/consent/revoke', { preview_consent_id: id });
      revocations.delete(id);
    }
  })();
  flushingRevocations = task;
  try { await task; } finally { if (flushingRevocations === task) flushingRevocations = null; }
}

/** Revoke the in-memory preview authorization (and invalidate any request still being issued). */
export async function revokePreviewAuthorization() {
  generation += 1;
  pendingPreviewConsent = null;
  if (activePreviewConsent?.id) revocations.add(activePreviewConsent.id);
  activePreviewConsent = null;
  await flushRevocations();
}

/** Ask once for this target/person/source scope and reuse its in-memory backend token. */
export async function authorizePreview(payload, studio) {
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
    if (!await confirmAuthorization('creating a swapped preview', [consentScope({ payload }, studio)], superseded) || superseded()) return null;

    const result = await postJSON('/api/preview/authorize', { ...payload, consent_attested: true }, { timeout: 0 });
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

