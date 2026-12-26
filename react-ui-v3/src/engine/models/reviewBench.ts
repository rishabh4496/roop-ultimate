// Pure rules of the review workbench (GET /api/reviews?id=, app/review_store.py). No React, no I/O.
import type { Review, ReviewEvent, ReviewMetrics, ReviewPlan } from '../server';

export const REASON_TEXT: Partial<Record<string, string>> = {
  observation_uncertainty: 'The face was not clearly seen',
  missed_eligible_frame: 'Probably missed',
  protected_occlusion: 'Something covered the face',
  track_reset: 'Tracking started over here',
  target_ambiguity: 'Not sure this is the person you chose',
  candidate_reference_diff: 'Swapped',
  export_failure: 'The finished file failed its check',
};
export const ANSWER_TEXT: Partial<Record<string, { review?: string; qc?: string }>> = {
  approved_selection: { review: 'Should be swapped', qc: 'Swap is right' },
  abstain: { review: 'Right to leave alone' },
  original: { qc: 'Should not be swapped' },
};
const STATUS_TEXT: Partial<Record<string, string>> = {
  APPLIED_UNVERIFIED: 'swapped', NO_TARGET: 'not chosen, left alone', OCCLUSION: 'covered or not seen, left alone', AMBIGUOUS_ID: 'unsure who it is, left alone',
  INVALID_OUTPUT: 'swap discarded, left alone', STALE_GENERATION: 'tracking started over, left alone', UNQUALIFIED_ALIGNMENT: 'position not certain, left alone',
};
export const statusText = (status: string): string => STATUS_TEXT[status] || `left alone (${String(status || 'unknown').toLowerCase().replace(/_/g, ' ')})`;
export const statusTone = (status: string): 'ok' | 'dim' | 'warn' => (status === 'APPLIED_UNVERIFIED' ? 'ok' : status === 'NO_TARGET' ? 'dim' : 'warn');

type Item = Pick<ReviewEvent, 'kind' | 'reason' | 'track' | 'frame' | 'last_frame'>;
const reasonOf = (e: Item) => (e.kind === 'qc' && e.reason === 'candidate_reference_diff' ? 'Swapped' : e.reason === 'candidate_reference_diff' ? 'The swap was discarded' : REASON_TEXT[e.reason] || e.reason);
const who = (e: Item) => (e.track === 'untracked' ? '' : `, face track ${e.track}`);
export const titleOf = (e: Item): string => `${reasonOf(e)}${who(e)}`;
export const spanOf = (e: Pick<ReviewEvent, 'frame' | 'last_frame'>): string => (e.frame === e.last_frame ? `frame ${e.frame}` : `frames ${e.frame}–${e.last_frame}`);

/** 'left' = what may have been wrongly left alone, 'swapped' = what was changed; both in clip order. */
export function itemsFor(review: Pick<Review, 'events'> | null | undefined, tab: 'left' | 'swapped'): ReviewEvent[] {
  const left = (e: ReviewEvent) => e.kind === 'review' || e.reason === 'export_failure';
  return (review?.events || []).filter((e) => (tab === 'left') === left(e)).sort((a, b) => a.frame - b.frame || a.seq - b.seq);
}

/** The next item without an answer after `seq`, going round once; null when all have one. */
export function nextOpen(items: readonly ReviewEvent[], seq: number | null | undefined): ReviewEvent | null {
  const at = items.findIndex((e) => e.seq === seq);
  const round = [...items.slice(at + 1), ...items.slice(0, at + 1)];
  return round.find((e) => !e.answer && e.answers.length) || null;
}

/** The frames a loop plays: the item with a little around it, never more than `most` so they fit in memory. */
export function loopOf(review: Pick<Review, 'first_frame' | 'frames'>, e: Pick<ReviewEvent, 'frame' | 'last_frame'>, around = 6, most = 120): [number, number] {
  const last = review.first_frame + review.frames - 1;
  const from = Math.max(review.first_frame, e.frame - around);
  return [from, Math.min(last, e.last_frame + around, from + most - 1)];
}

export function repairOf(e: Pick<ReviewEvent, 'answer'> | null | undefined): { mode: 'swap' | 'original'; verb: string } | null {
  if (e?.answer === 'approved_selection') return { mode: 'swap', verb: 'Render this range again' };
  if (e?.answer === 'original') return { mode: 'original', verb: 'Put the original frames back' };
  return null;
}

/** What the person is told before a repair starts. */
export function planFacts(plan: ReviewPlan, review: Pick<Review, 'output'>): string[] {
  const span = ([a, b]: [number, number]) => `${a}–${b}`;
  return plan.mode === 'swap' ? [
    `Frames ${span(plan.owned)} are replaced: the file can only be joined at its own keyframes.`,
    plan.render[0] === plan.owned[0] && plan.render[1] === plan.owned[1] ? null : `Frames ${span(plan.render)} are rendered, so tracking has a run-up. The extra ones are thrown away.`,
    'It uses the people, sources and settings that are in the Studio now.',
    plan.changed_settings.length ? `These differ from the first render: ${plan.changed_settings.slice(0, 8).join(', ')}${plan.changed_settings.length > 8 ? ` and ${plan.changed_settings.length - 8} more` : ''}.` : null,
    `Every other frame stays exactly as it is. The result is a new file; ${review.output.name} is kept.`,
  ].filter((line): line is string => !!line) : [
    'Every face in these frames goes back to the original, not only this one.',
    `Frames ${span(plan.owned)} are encoded once more, because the file can only be joined at its own keyframes.`,
    `Every other frame stays exactly as it is. The result is a new file; ${review.output.name} is kept.`,
  ];
}

const pct = (v: number | null | undefined) => (v == null ? 'not known' : `${(v * 100).toFixed(v > 0 && v < 0.1 ? 1 : 0)}%`);
export function summaryOf(m: ReviewMetrics): string {
  return [
    `${m.answered} of ${m.items} looked at.`,
    `Confirmed right: ${pct(m.coverage)} of ${m.eligible.toLocaleString()} faces that should be swapped.`,
    `Left alone although they may belong: ${pct(m.abstention_eligible)}. Swapped by mistake, as you marked: ${m.false_additions.toLocaleString()}.`,
    m.unknown_frames ? `${m.unknown_frames.toLocaleString()} frames are not on record.` : null,
  ].filter(Boolean).join(' ');
}
