// Per-person numbers for the People panel, from what the engine already measured for the timeline
// (GET /api/target/timeline_tracks): how often each person is on screen inside the render range, and how
// far inside the match distance their sampled detections sit (identity_confidence: 1 = identical,
// 0 = at the threshold; amber = close to the threshold or barely ahead of the next person).
// Both are SAMPLED estimates (the Face Bank looks every `sample_stride` frames), and are labelled so.
import { useEffect, useMemo, useState } from 'react';
import { getJSON } from '../api';
import type { TimelineTracks } from '../types';
import type { Person } from './people';
import { useStudio, currentTarget, isVideoTarget } from '../studio';
import { inOutOf } from '../payload';

const TIMELINE_TRACKS_PATH = '/api/target/timeline_tracks';

/** Fraction of [lo, hi] covered by the union of 1-based inclusive `intervals`; null when there are none. */
export function coverage(intervals: unknown, lo: number, hi: number): number | null {
  if (!Array.isArray(intervals) || hi < lo) return null;
  const clipped = intervals
    .map(([a, b]: unknown[]): [number, number] => [Math.max(lo, Number(a)), Math.min(hi, Number(b))])
    .filter(([a, b]) => Number.isFinite(a) && Number.isFinite(b) && b >= a)
    .sort((x, y) => x[0] - y[0]);
  let covered = 0;
  let end = lo - 1;
  clipped.forEach(([a, b]) => {
    const from = Math.max(a, end + 1);
    if (b >= from) { covered += b - from + 1; end = b; }
  });
  return covered / (hi - lo + 1);
}

export interface ConfidenceSummary { mean: number; weak: number; samples: number }
export interface PersonStat { presence: number | null; confidence: number | null; weak: number; samples: number }
type Point = TimelineTracks['identity_confidence'][number]['points'][number];

/** { mean, weak, samples } of the confidence points ([frame, confidence, amber]) inside [lo, hi]; null when none. */
export function confidenceIn(points: Point[] | null | undefined, lo: number, hi: number): ConfidenceSummary | null {
  const inside = (Array.isArray(points) ? points : []).filter((p) => p[0] >= lo && p[0] <= hi && Number.isFinite(Number(p[1])));
  if (!inside.length) return null;
  return { mean: inside.reduce((a, p) => a + Number(p[1]), 0) / inside.length, weak: inside.filter((p) => p[2]).length, samples: inside.length };
}

/**
 * Stats by person id: { [id]: { presence, confidence, weak, samples } } (any field null when the engine has no data).
 * A legacy context (people keyed by rank) is matched to the timeline's lanes by order.
 */
export function personStats(tracks: TimelineTracks | null | undefined, people: Person[], { a, b }: { a: number; b: number }): Record<string, PersonStat> {
  const out: Record<string, PersonStat> = {};
  if (!tracks) return out;
  const lane = <L extends { person_id?: unknown }>(list: L[] | null | undefined, p: Person): L | undefined => (list || []).find((x) => x.person_id != null && String(x.person_id) === String(p.id)) || (p.legacy ? (list || [])[p.rank] : undefined);
  people.forEach((p) => {
    const presence = lane(tracks.presence, p);
    const conf = lane(tracks.identity_confidence, p);
    const c = conf ? confidenceIn(conf.points, a, b) : null;
    if (!presence && !c) return;
    out[p.id] = { presence: presence ? coverage(presence.intervals, a, b) : null, confidence: c ? c.mean : null, weak: c ? c.weak : 0, samples: c ? c.samples : 0 };
  });
  return out;
}

/** Fetches the timeline tracks when the people, clip or match distance change (debounced) and derives the stats. */
export function usePersonStats(people: Person[]): Record<string, PersonStat> {
  const target = useStudio(currentTarget);
  const mediaId = useStudio((s) => s.targetMediaId);
  const threshold = useStudio((s) => s.settings?.max_face_distance);
  const video = isVideoTarget(target);
  const ids = people.map((p) => p.id).join('|');
  const [tracks, setTracks] = useState<TimelineTracks | null>(null);
  useEffect(() => {
    if (!video || !mediaId || !ids) { setTracks(null); return undefined; }
    let alive = true;
    const t = setTimeout(() => {
      const q = Number(threshold) > 0 ? `&threshold=${Number(threshold)}` : '';
      getJSON<TimelineTracks>(`${TIMELINE_TRACKS_PATH}?media_id=${encodeURIComponent(mediaId)}${q}`, { timeout: 8000 })
        .then((r) => { if (alive) setTracks(r); }).catch(() => { if (alive) setTracks(null); });
    }, 600);
    return () => { alive = false; clearTimeout(t); };
  }, [video, mediaId, ids, threshold]);
  const { a, b } = inOutOf(target);
  return useMemo(() => personStats(tracks, people, { a, b }), [tracks, people, a, b]);
}
