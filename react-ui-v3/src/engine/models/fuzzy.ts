// Fuzzy ranking for the command palette. Pure: no React, no DOM.
//
// A query is split into words; every word must match the label (a substring, preferably at the
// start of a word, else a subsequence: "strt rnd" finds "Start render") or, more weakly, the
// item's group/keywords. The score ranks, the ranges highlight the label.

const BOUNDARY = /[\s\-_/(·:.,]/;
export type Range = [from: number, to: number];
export interface Match { score: number; ranges: Range[] }
export interface Rankable { label?: string; group?: string; keywords?: readonly string[] }
const atBoundary = (t: string, i: number) => i === 0 || BOUNDARY.test(t[i - 1]!);

/** [[from, to), ...] sorted and merged. */
function merge(ranges: readonly Range[]): Range[] {
  const out: Range[] = [];
  [...ranges].sort((a, b) => a[0] - b[0]).forEach(([a, b]) => {
    const last = out[out.length - 1];
    if (last && a <= last[1]) last[1] = Math.max(last[1], b); else out.push([a, b]);
  });
  return out;
}

/** One word against one text (both lower-cased): { score, ranges } or null. */
export function matchWord(text: string, word: string): Match | null {
  if (!word) return { score: 0, ranges: [] };
  const first = text.indexOf(word);
  if (first >= 0) {
    let best = first;
    for (let i = first; i >= 0; i = text.indexOf(word, i + 1)) {
      if (atBoundary(text, i)) { best = i; break; }
    }
    const score = 100 + (atBoundary(text, best) ? 40 : 0) + (best === 0 ? 30 : 0) - Math.min(best, 60) * 0.5;
    return { score, ranges: [[best, best + word.length]] };
  }
  // Subsequence, greedy from the left; consecutive runs score higher, wide gaps lower.
  const ranges: Range[] = [];
  let at = 0;
  let gaps = 0;
  let prev = -2;
  for (const ch of word) {
    const i = text.indexOf(ch, at);
    if (i < 0) return null;
    if (i === prev + 1) ranges[ranges.length - 1]![1] = i + 1; else { ranges.push([i, i + 1]); gaps += i - at; }
    prev = i;
    at = i + 1;
  }
  return { score: Math.max(5, 40 - gaps - ranges.length * 3), ranges };
}

/**
 * Rank `item` ({ label, group, keywords }) against `query`.
 * Returns null when a word matches nothing, else { score, ranges } with ranges over `label`.
 * An empty query matches everything with score 0.
 */
export function rank(query: string | null | undefined, item: Rankable): Match | null {
  const words = String(query || '').toLowerCase().split(/\s+/).filter(Boolean);
  if (!words.length) return { score: 0, ranges: [] };
  const label = String(item.label || '').toLowerCase();
  const extra = `${item.group || ''} ${(item.keywords || []).join(' ')}`.toLowerCase();
  let score = 0;
  const ranges: Range[] = [];
  for (const w of words) {
    const m = matchWord(label, w);
    if (m) { score += m.score; ranges.push(...m.ranges); continue; }
    const e = matchWord(extra, w);
    if (!e) return null;
    score += Math.min(e.score, 30) / 3;
  }
  return { score, ranges: merge(ranges) };
}

/** Split `text` into [{ text, hit }] along `ranges`. */
export function segments(text: string, ranges: readonly Range[] | null | undefined): Array<{ text: string; hit: boolean }> {
  if (!ranges?.length) return [{ text, hit: false }];
  const out: Array<{ text: string; hit: boolean }> = [];
  let at = 0;
  ranges.forEach(([a, b]) => {
    if (a > at) out.push({ text: text.slice(at, a), hit: false });
    out.push({ text: text.slice(a, b), hit: true });
    at = b;
  });
  if (at < text.length) out.push({ text: text.slice(at), hit: false });
  return out;
}
