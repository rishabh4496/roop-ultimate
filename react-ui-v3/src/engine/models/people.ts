import type { PersonId, StudioInput, TargetMedia } from '../types';

// Target people, as the studio shows them: one colour each, a display name, and who they become.
export const PERSON_HUES = ['#f84fcc', '#00dbe4', '#fbbf24', '#4ade80', '#a78bfa', '#fb923c', '#38bdf8', '#f472b6'];

export interface Person {
  id: PersonId;
  rank: number;
  faceIndex: number;
  /** An older target context: `id` is a rank and selection goes by face index. */
  legacy: boolean;
  name: string;
  named: boolean;
  faceIndices: number[];
  thumb: string | null;
}

/**
 * Unique people of the current target, in capture order: [{ id, rank, faceIndex, name, thumb, legacy }].
 * The engine names people by stable id (target_person_ids). An older target context has only
 * target_groups (a person RANK per captured face); then the rank is the id, exactly as React UI
 * 1.0's faceMapping helpers key it, and selection goes by face index.
 */
export function peopleOf(s: StudioInput): Person[] {
  const out: Person[] = [];
  const seen = new Set<PersonId>();
  const ids = s.targetPersonIds || [];
  const legacy = !ids.some(Boolean);
  const keys: Array<PersonId | null> = legacy ? (s.targetGroups || []) : ids;
  keys.forEach((id, faceIndex) => {
    if (id === null || id === undefined || id === '') return;
    if (seen.has(id)) { out.find((p) => p.id === id)?.faceIndices.push(faceIndex); return; }
    seen.add(id);
    const rank = out.length;
    out.push({
      id, rank, faceIndex, legacy,
      // The engine's target_names is indexed by person RANK (_target_names_ranked), not by captured
      // face: with two angles of one person, a face index names the wrong person.
      name: s.targetNames?.[rank] || s.targetFacesInfo?.[faceIndex]?.name || `Person ${rank + 1}`,
      named: !!s.targetNames?.[rank],
      faceIndices: [faceIndex],     // every captured angle of this person
      thumb: s.targetFaces?.[faceIndex] || null,
    });
  });
  return out;
}

/**
 * The person a preview face belongs to, or null. /api/preview's `person_ids` are 0-based person RANKS
 * (api._preview_person_ids: the rank of the captured person the face matches, numbered like
 * target_groups; a rank past the captured people means it matched nobody) - not the stable ids the
 * people carry. Looking a rank up by id never matched, so every face read "+ pick" and a click
 * re-captured a person that already existed. A string is taken as a stable id.
 */
export function personOfPreviewId(people: Person[], s: StudioInput, pid: PersonId | null | undefined): Person | null {
  if (pid === null || pid === undefined || pid === '') return null;
  if (typeof pid === 'string') return people.find((p) => String(p.id) === pid) || null;
  const groups = s.targetGroups || [];
  const ids = s.targetPersonIds || [];
  const k = groups.findIndex((g) => g === pid);
  if (k >= 0 && ids[k]) return people.find((p) => p.id === ids[k]) || null;
  return people.find((p) => p.rank === pid) || null;
}

/** Whether person `p` is the selected one (by id, or by face index in a legacy context). */
export const isSelectedPerson = (s: StudioInput, p: Person): boolean => (p.legacy
  ? (s.targetGroups || [])[s.selTargetFace ?? 0] === p.id
  : p.id === s.selectedTargetPersonId);

export const hueOf = (rank: number): string => PERSON_HUES[((rank % PERSON_HUES.length) + PERSON_HUES.length) % PERSON_HUES.length];

/** Which source person `id` becomes: an index, -1 (left untouched) or null (not mapped yet). */
export function mappedSource(s: StudioInput, id: PersonId, sourcesInfo = s.sourcesInfo): number | null {
  const m = s.faceMapping || {};
  if (!Object.prototype.hasOwnProperty.call(m, id)) return null;
  const held = m[id];
  const v = Array.isArray(held) ? held[0] : held;
  if (v === null || v === undefined || v === '') return null;
  const n = Number(v);
  if (Number.isInteger(n)) return n;
  // The engine keeps a person's faceset by its stable id (target_person_source_mapping, the .fsz path),
  // and every target select / refresh hands that back. Read as a number it was "not mapped", so after a
  // target switch the People panel showed "By order" and the viewport "map…" for a mapped person.
  const k = (sourcesInfo || []).findIndex((info, i) => String(info?.id || `memory-slot-${i}`) === String(v));
  return k >= 0 ? k : null;
}

export function timecode(frame: number | null | undefined, fps: number | null | undefined): string {
  const f = Math.max(0, (frame || 1) - 1);
  const r = fps && fps > 0 ? fps : 30;
  const total = f / r;
  const m = Math.floor(total / 60);
  const sec = Math.floor(total % 60);
  const ff = Math.floor(f % Math.round(r));
  return `${String(m).padStart(2, '0')}:${String(sec).padStart(2, '0')}.${String(ff).padStart(2, '0')}`;
}

// The engine's boxes are [x1, y1, x2, y2] (insightface). A box whose far corner is not past its
// near one cannot be that, so it is read as [x, y, w, h] - only the mock backend sends that form.
export const asCorners = (b: ArrayLike<number> | null | undefined): [number, number, number, number] => {
  const [a, c, d, e] = Array.from(b || [], Number);
  return d > a && e > c ? [a, c, d, e] : [a, c, a + Math.abs(d), c + Math.abs(e)];
};

const TARGET_PREVIEW_PATH = '/api/target/preview';
export const frameUrl = (index: number, frame: number, width = 0): string => `${TARGET_PREVIEW_PATH}?index=${index}&frame=${frame}${width ? `&width=${width}` : ''}`;

/**
 * Cast faces that repeat an earlier one: { [index]: 'image' | 'name' }. `image` = the same thumbnail
 * (byte-identical), `name` = the same display name with a different thumbnail (likely the same file
 * added twice after a re-crop). The first of each kind is never flagged.
 */
export function duplicateSources(
  sources: string[] | null | undefined, info: Array<{ name?: string }> | null | undefined,
): Record<number, 'image' | 'name'> {
  const seenImage = new Map<string, number>();
  const seenName = new Map<string, number>();
  const out: Record<number, 'image' | 'name'> = {};
  (sources || []).forEach((src, i) => {
    const name = String(info?.[i]?.name || '').trim().toLowerCase();
    if (src && seenImage.has(src)) out[i] = 'image';
    else {
      if (src) seenImage.set(src, i);
      if (name && seenName.has(name)) out[i] = 'name';
    }
    if (name && !seenName.has(name)) seenName.set(name, i);
  });
  return out;
}

/** Targets that repeat an earlier one (same name, frame count and fps): indices. */
export function duplicateTargets(targets: TargetMedia[] | null | undefined): number[] {
  const seen = new Set<string>();
  const out: number[] = [];
  (targets || []).forEach((t, i) => {
    const key = `${String(t?.name || '').toLowerCase()}|${t?.frames || 0}|${t?.fps || 0}`;
    if (seen.has(key)) out.push(i); else seen.add(key);
  });
  return out;
}

/** Inclusive range of indices between `a` and `b` (either order). */
export const rangeBetween = (a: number, b: number): number[] => {
  const lo = Math.min(a, b);
  const hi = Math.max(a, b);
  return Array.from({ length: hi - lo + 1 }, (_, k) => lo + k);
};

/** The question put before a scan replaces the people already captured. */
export const RESCAN = { title: 'Scan the clip and capture everyone from scratch?', facts: ['This replaces the people you already have.'], verb: 'Scan' };
