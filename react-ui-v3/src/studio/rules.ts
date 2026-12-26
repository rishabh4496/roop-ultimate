// The Studio's own small rules. Pure, and tested by .render-check/unit-studio-rules.ts.
import type { DiffRow } from '../engine/presets';
import type { OutputFile, TargetMedia } from '../engine';

export const decimalsOf = (step: number | undefined): number => String(step ?? '').split('.')[1]?.length ?? 0;
export const numberOr = (value: unknown, fallback: number): number => (value === null || value === '' || !Number.isFinite(Number(value)) ? fallback : Number(value));

/** "a.mp4; "C:\\b.mp4"" or one path per line: the paths, unquoted. */
export const pathsIn = (text: string): string[] => text.split(/\r?\n|;/).map((p) => p.trim().replace(/^"|"$/g, '')).filter(Boolean);

/** The engine sends audio peaks as bytes in base64; the timeline draws 0..1. */
export function peaksOf(base64: string | undefined): Float32Array {
  const bytes = atob(base64 ?? '');
  return Float32Array.from(bytes, (c) => c.charCodeAt(0) / 255);
}

/** Outputs a clip can be compared with: its own renders first, newest first. */
export function referencesFor(files: readonly OutputFile[], target: TargetMedia | null): { own: OutputFile[]; other: OutputFile[] } {
  const kind = (target?.frames ?? 0) > 1 ? 'video' : 'image';
  const stem = (target?.name ?? '').replace(/\.[^.]+$/, '').toLowerCase();
  const usable = files.filter((f) => f.kind === kind).sort((a, b) => b.mtime - a.mtime);
  const own = (f: OutputFile) => !!stem && f.name.toLowerCase().startsWith(`${stem}_`);
  return { own: usable.filter(own), other: usable.filter((f) => !own(f)) };
}

/** What moving In or Out does: the ends never cross. */
export const trimmed = ([a, b]: readonly [number, number], which: 'start' | 'end', frame: number): [number, number] =>
  (which === 'start' ? [Math.min(frame, b), b] : [a, Math.max(frame, a)]);

/** The first-run path: which step a new user is on. */
export type GuideStep = 'face' | 'clip' | 'person' | 'preview' | 'render';
export function guideStep(s: { sources: number; targets: number; needsPerson: boolean; swapped: boolean }): GuideStep {
  if (!s.sources) return 'face';
  if (!s.targets) return 'clip';
  if (s.needsPerson) return 'person';
  return s.swapped ? 'render' : 'preview';
}

export const listed = (rows: readonly DiffRow[], most = 3): string => rows.slice(0, most).map((r) => r.label).join(', ') + (rows.length > most ? ` and ${rows.length - most} more` : '');

/** Swapped faces in the preview's own counters: a preview that answers is not yet proof of a swap. */
export const countOf = (audit: Record<string, number> | null, pattern: RegExp): number => Object.entries(audit ?? {}).reduce((n, [k, v]) => (pattern.test(k) ? n + v : n), 0);

/** Peaks of a replacement sound drawn on the clip's own time axis: later by `offset`, cut or silent past its end. */
export function peaksOnClip(peaks: Float32Array, soundSeconds: number, clipSeconds: number, offsetSeconds = 0): Float32Array {
  if (!peaks.length || soundSeconds <= 0 || clipSeconds <= 0) return new Float32Array(0);
  return Float32Array.from(peaks, (_, i) => {
    const at = ((i + 0.5) / peaks.length) * clipSeconds - offsetSeconds;
    return at < 0 || at >= soundSeconds ? 0 : peaks[Math.floor((at / soundSeconds) * peaks.length)];
  });
}
