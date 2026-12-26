// Ranking for the command palette, ported from 2.0. Every word of the query must match the label (a piece of it, best at the
// start of a word, else its letters in order: "strt rnd" finds "Start render") or, more weakly, the group and keywords.
export type Range = [from: number, to: number];
export interface Match { score: number; ranges: Range[] }
export interface Rankable { label: string; group?: string; keywords?: string[] }

const EDGE = /[\s\-_/(·:.,]/;
const startsWord = (text: string, i: number) => i === 0 || EDGE.test(text[i - 1]);

function merge(ranges: Range[]): Range[] {
  const out: Range[] = [];
  for (const [a, b] of [...ranges].sort((x, y) => x[0] - y[0])) {
    const last = out.at(-1);
    if (last && a <= last[1]) last[1] = Math.max(last[1], b); else out.push([a, b]);
  }
  return out;
}

function matchWord(text: string, word: string): Match | null {
  const first = text.indexOf(word);
  if (first >= 0) {
    let best = first;
    for (let i = first; i >= 0; i = text.indexOf(word, i + 1)) if (startsWord(text, i)) { best = i; break; }
    return { score: 100 + (startsWord(text, best) ? 40 : 0) + (best === 0 ? 30 : 0) - Math.min(best, 60) * 0.5, ranges: [[best, best + word.length]] };
  }
  // Letters in order, greedy from the left. Unbroken runs score higher, wide gaps lower.
  const ranges: Range[] = [];
  let at = 0;
  let gaps = 0;
  for (const ch of word) {
    const i = text.indexOf(ch, at);
    if (i < 0) return null;
    const last = ranges.at(-1);
    if (last && i === last[1]) last[1] = i + 1; else { ranges.push([i, i + 1]); gaps += i - at; }
    at = i + 1;
  }
  return { score: Math.max(5, 40 - gaps - ranges.length * 3), ranges };
}

/** Null when a word matches nothing. The ranges are over the label. An empty query matches everything with score 0. */
export function rank(query: string, item: Rankable): Match | null {
  const label = item.label.toLowerCase();
  const extra = `${item.group ?? ''} ${(item.keywords ?? []).join(' ')}`.toLowerCase();
  let score = 0;
  const ranges: Range[] = [];
  for (const word of query.toLowerCase().split(/\s+/).filter(Boolean)) {
    const hit = matchWord(label, word);
    if (hit) { score += hit.score; ranges.push(...hit.ranges); continue; }
    const weak = matchWord(extra, word);
    if (!weak) return null;
    score += Math.min(weak.score, 30) / 3;
  }
  return { score, ranges: merge(ranges) };
}

/** The label cut along the ranges, for the highlight. */
export function segments(text: string, ranges: Range[]): { text: string; hit: boolean }[] {
  const out: { text: string; hit: boolean }[] = [];
  let at = 0;
  for (const [a, b] of ranges) {
    if (a > at) out.push({ text: text.slice(at, a), hit: false });
    out.push({ text: text.slice(a, b), hit: true });
    at = b;
  }
  if (at < text.length) out.push({ text: text.slice(at), hit: false });
  return out;
}
