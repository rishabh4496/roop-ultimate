// Pure review rules for the Outputs review desk (P5E E3). No React, no I/O.
// Source: GET /api/history. Each run carries `report.stages.STAGE_4_FINALIZE` (api.py _record_run_history,
// roop/stage_telemetry.py) with the finalize verdict, and `report.stages.STAGE_2_ACTIVE_PREPASS` with
// verified_target_frames. These are about whole files, so an item's frame is null; the frame ranges of the last render come from
// GET /api/quality/exceptions (`videosToReview`). A run with no finalize report is counted as unverified, never as clean.
import type { EngineInventory, FaceException, HistoryEntry, QualityVideo } from '../server';
import type { EngineMeta, Settings } from '../types';
import { redactAll } from './redact';

export type Severity = 'high' | 'medium' | 'low';
export type ReviewReason = 'FINALIZE_FAILED' | 'FRAME_COUNT_MISMATCH' | 'NO_VERIFIED_FACES' | 'ORPHAN_SEGMENTS' | 'FINALIZE_PROBLEM' | 'COLOR_NOT_PRESERVED';
export interface ReviewItem { key: string; time: number | null; output: string | null; reason: ReviewReason; severity: Severity; title: string; detail: string; frame: null }
export interface ReviewItems { items: ReviewItem[]; runs: number; verifiedRuns: number; unverifiedRuns: number }
export interface VideoToReview extends QualityVideo { index: number }

export const REASONS: Record<ReviewReason, { severity: Severity; title: string }> = {
  FINALIZE_FAILED: { severity: 'high', title: 'Finalize reported a failure' },
  FRAME_COUNT_MISMATCH: { severity: 'high', title: 'Written frames differ from expected' },
  NO_VERIFIED_FACES: { severity: 'medium', title: 'No frame matched a source face' },
  ORPHAN_SEGMENTS: { severity: 'medium', title: 'Orphan temp segments left behind' },
  FINALIZE_PROBLEM: { severity: 'medium', title: 'Finalize reported a problem' },
  COLOR_NOT_PRESERVED: { severity: 'low', title: 'Colour tags not preserved' },
};

const RANK = { high: 3, medium: 2, low: 1 };
const num = (v: unknown): number | null => (Number.isFinite(v) ? v as number : null);
const strings = (v: unknown): string[] => (Array.isArray(v) ? v.filter((s) => typeof s === 'string' && s) : []);
// shortcut: output names are basenames from the engine, Windows and POSIX separators both handled, upgrade if paths ever arrive absolute and unsplit
const baseName = (p: unknown): string | null => (typeof p === 'string' && p ? p.split(/[\\/]/).pop()! : null);

// Returns { items, runs, verifiedRuns, unverifiedRuns }. Items are newest first, then most severe first.
// Dedupe key: run time + output + reason, so a repeated history row yields one item.
export function deriveReviewItems(entries: readonly HistoryEntry[] | null | undefined): ReviewItems {
  const runs: HistoryEntry[] = Array.isArray(entries) ? entries.filter((e) => e && typeof e === 'object') : [];
  const seen = new Set<string>();
  const items: ReviewItem[] = [];
  let verifiedRuns = 0;
  for (const run of runs) {
    const s4 = run.report?.stages?.STAGE_4_FINALIZE;
    if (!s4 || typeof s4 !== 'object') continue;
    verifiedRuns += 1;
    const time = num(run.time);
    const output = baseName(s4.output) || strings(run.outputs)[0] || null;
    const problems = strings(s4.problems);
    const found: Array<[ReviewReason, string]> = [];
    if (s4.ok === false || s4.state === 'FAILED') found.push(['FINALIZE_FAILED', problems.join('; ') || 'finalize did not report ok']);
    else if (problems.length) found.push(['FINALIZE_PROBLEM', problems.join('; ')]);
    const frames = num(s4.frames);
    const expected = num(s4.expected_frames);
    if (frames != null && expected != null && frames !== expected) found.push(['FRAME_COUNT_MISMATCH', `${frames} of ${expected} frames`]);
    const orphans = Array.isArray(s4.orphans) ? s4.orphans.length : 0;
    if (orphans) found.push(['ORPHAN_SEGMENTS', `${orphans} orphan file${orphans === 1 ? '' : 's'}`]);
    if (s4.color_preserved === false) found.push(['COLOR_NOT_PRESERVED', 'colour tags differ from the source']);
    if (num(run.report?.stages?.STAGE_2_ACTIVE_PREPASS?.verified_target_frames) === 0) found.push(['NO_VERIFIED_FACES', 'Stage 2 matched no target frame to a source face']);
    for (const [reason, detail] of found) {
      const key = `${time}|${output}|${reason}`;
      if (seen.has(key)) continue;
      seen.add(key);
      items.push({ key, time, output, reason, severity: REASONS[reason].severity, title: REASONS[reason].title, detail, frame: null });
    }
  }
  items.sort((a, b) => (b.time ?? 0) - (a.time ?? 0) || RANK[b.severity] - RANK[a.severity] || a.reason.localeCompare(b.reason));
  return { items, runs: runs.length, verifiedRuns, unverifiedRuns: runs.length - verifiedRuns };
}

// Only the last render since the engine started is on record (roop/face_ledger.py): a face it may have wrongly left alone, by range.
export function videosToReview(payload: { videos?: unknown } | null | undefined): VideoToReview[] {
  return (Array.isArray(payload?.videos) ? payload.videos as Array<Partial<QualityVideo>> : []).filter((v) => v && typeof v === 'object').map((v, i) => ({
    index: i, video: String(v.video || ''), frames: num(v.frames) ?? 0, outcome: v.outcome || {},
    exceptions: (Array.isArray(v.exceptions) ? v.exceptions as Array<Partial<FaceException>> : []).map((e) => ({
      status: String(e.status || ''), reason: String(e.reason || ''), track: e.track ?? null, frames: num(e.frames) ?? 0,
      ranges: (Array.isArray(e.ranges) ? e.ranges : []).filter((r) => Array.isArray(r) && Number.isInteger(r[0]) && Number.isInteger(r[1])),
    })),
  }));
}

/** The one loaded clip a report is about, or -1: two clips with one name cannot be told apart. */
export function targetFor(video: string, targets: ReadonlyArray<{ name?: string } | null | undefined> = []): number {
  const hits = targets.map((t, i) => (t?.name === video ? i : -1)).filter((i) => i >= 0);
  return hits.length === 1 ? hits[0]! : -1;
}

/** What a person can send to someone else: verdicts, counts, settings and model hashes; no folder, no file name, no picture. */
export function reviewReceipt({ review, videos = [], settings = {}, engines = null, meta = {}, created }: {
  review: ReviewItems; videos?: readonly VideoToReview[]; settings?: Settings; engines?: EngineInventory | null; meta?: EngineMeta; created: string;
}) {
  const pick = (keys: string[]) => Object.fromEntries(keys.filter((k) => settings[k] !== undefined).map((k) => [k, settings[k]]));
  const chosen = pick(['swap_model', 'selected_enhancer', 'mask_engine', 'mask_engine_2', 'detector_engine', 'recognizer']);
  const rows = [...(engines?.swap_engines || []), ...Object.values(engines?.families || {}).flat()];
  const files = new Map(rows.filter((r) => Object.values(chosen).includes(r.name)).flatMap((r) => r.files || []).map((f) => [f.file, f]));
  return redactAll({
    schema: 'roop.review_receipt.v1',
    created,
    engine_commit: meta.installed_commit?.sha || null,
    provider: meta.active_provider || null,
    current_settings: chosen,       // the settings now, not necessarily the ones each run used
    current_models: [...files.values()].map((f) => ({ model: String(f.file).replace(/\.[a-z0-9]+$/i, ''), sha256: f.sha256 || null, rights: f.rights, state: f.state })),
    runs_on_record: review.runs,
    runs_with_file_report: review.verifiedRuns,
    file_findings: review.items.map((i) => ({ time: i.time, reason: i.reason, severity: i.severity, detail: i.detail })),
    last_render: videos.map((v) => ({ clip: v.index + 1, frames: v.frames, outcome: v.outcome, exceptions: v.exceptions })),
    identity_verified: false,
    note: 'Swapped means pixels were changed. Nothing here measures whether the face looks like the source.',
  });
}
