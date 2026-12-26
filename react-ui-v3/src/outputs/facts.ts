// What a finished file is: its kind, its place in the list, its receipt, and the clip it was made from.
import { outputSource, type OutputFile } from '../engine';
import { getDuration } from '../engine/models/durations';
import { isVideoFile } from '../engine/models/format';
import type { RunOutput } from '../engine/run';
import type { TallyState } from '../ui';

export const kindOf = (f: OutputFile): OutputFile['kind'] => (f.kind === 'video' || isVideoFile(f) ? 'video' : f.kind === 'image' || /\.(png|jpe?g|webp|bmp|gif|tiff?)$/i.test(f.name) ? 'image' : 'file');

export type Order = 'new' | 'old' | 'name' | 'size' | 'length';
export const ORDERS: { value: Order; label: string; by: (a: OutputFile, b: OutputFile) => number }[] = [
  { value: 'new', label: 'Newest', by: (a, b) => b.mtime - a.mtime },
  { value: 'old', label: 'Oldest', by: (a, b) => a.mtime - b.mtime },
  { value: 'name', label: 'Name', by: (a, b) => a.name.localeCompare(b.name, undefined, { numeric: true, sensitivity: 'base' }) },
  { value: 'size', label: 'Largest', by: (a, b) => b.size - a.size },
  { value: 'length', label: 'Longest', by: (a, b) => (getDuration(b) ?? -1) - (getDuration(a) ?? -1) },
];

const RECEIPTS: Partial<Record<string, [TallyState, string]>> = {
  VERIFIED_TRUSTED_KEY_AND_CONTENT: ['ready', 'Unchanged since it was made here'],
  VERIFIED_UNTRUSTED_KEY_CONTENT: ['caution', 'Unchanged, but signed by a key this PC does not trust'],
  LEGACY_METADATA_ONLY: ['caution', 'Labelled, but not signed'],
  MISSING: ['caution', 'Unverified: it has no receipt'],
  CONTENT_MISMATCH: ['program', 'Changed after it was made'],
  INVALID_SIGNATURE: ['program', 'Its receipt is damaged or not genuine'],
  INCOMPLETE_TRANSACTION: ['program', 'Unverified: signing did not finish'],
  UNSUPPORTED_CONTAINER: ['caution', 'Unverified: this file type cannot be checked'],
  UNVERIFIED_KEY: ['caution', 'Unverified: its signing key is not recognised'],
  VERIFIER_UNAVAILABLE: ['caution', 'Unverified: this PC cannot run the check'],
};
/** The receipt in words. null when the engine gave none with the list. */
export const receiptOf = (status: string | null | undefined): [TallyState, string] | null => (status ? RECEIPTS[status] ?? ['program', 'Changed, or its receipt is not valid'] : null);

/** The engine keeps the source of the latest render only. The list's mtime is in seconds, the render's version in nanoseconds. */
export function originalOf(f: OutputFile, latest: RunOutput | null) {
  if (!latest || typeof latest === 'string' || latest.absolute_path !== f.absolute_path || latest.name !== f.name) return null;
  const stamp = /^([0-9a-f]+)-([0-9a-f]+)$/i.exec(String(latest.version));
  if (!stamp || parseInt(stamp[1], 16) !== f.size || Math.abs(parseInt(stamp[2], 16) / 1e9 - f.mtime) >= 1e-6) return null;
  const source = outputSource(latest);
  return source && source.kind === kindOf(f) ? source : null;
}
