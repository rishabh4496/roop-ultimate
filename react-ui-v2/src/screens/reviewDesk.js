// Pure review rules for the Outputs review desk (P5E E3). No React, no I/O.
// Source: GET /api/history. Each run carries `report.stages.STAGE_4_FINALIZE` (api.py _record_run_history,
// roop/stage_telemetry.py) with the finalize verdict, and `report.stages.STAGE_2_ACTIVE_PREPASS` with
// verified_target_frames. No endpoint exposes per-frame QC, so every item's frame is null ("frame unknown").
// A run with no finalize report is counted as unverified, never as clean.

export const REASONS = {
  FINALIZE_FAILED: { severity: 'high', title: 'Finalize reported a failure' },
  FRAME_COUNT_MISMATCH: { severity: 'high', title: 'Written frames differ from expected' },
  NO_VERIFIED_FACES: { severity: 'medium', title: 'No frame matched a source face' },
  ORPHAN_SEGMENTS: { severity: 'medium', title: 'Orphan temp segments left behind' },
  FINALIZE_PROBLEM: { severity: 'medium', title: 'Finalize reported a problem' },
  COLOR_NOT_PRESERVED: { severity: 'low', title: 'Colour tags not preserved' },
};

const RANK = { high: 3, medium: 2, low: 1 };
const num = (v) => (Number.isFinite(v) ? v : null);
const strings = (v) => (Array.isArray(v) ? v.filter((s) => typeof s === 'string' && s) : []);
// shortcut: output names are basenames from the engine, Windows and POSIX separators both handled, upgrade if paths ever arrive absolute and unsplit
const baseName = (p) => (typeof p === 'string' && p ? p.split(/[\\/]/).pop() : null);

// Returns { items, runs, verifiedRuns, unverifiedRuns }. Items are newest first, then most severe first.
// Dedupe key: run time + output + reason, so a repeated history row yields one item.
export function deriveReviewItems(entries) {
  const runs = Array.isArray(entries) ? entries.filter((e) => e && typeof e === 'object') : [];
  const seen = new Set();
  const items = [];
  let verifiedRuns = 0;
  for (const run of runs) {
    const s4 = run.report?.stages?.STAGE_4_FINALIZE;
    if (!s4 || typeof s4 !== 'object') continue;
    verifiedRuns += 1;
    const time = num(run.time);
    const output = baseName(s4.output) || strings(run.outputs)[0] || null;
    const problems = strings(s4.problems);
    const found = [];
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
