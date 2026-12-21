## Current stage activity — 2026-12-21 09:38 UTC

P7C was bound PASS_WITH_LIMITS; validator confirmed 34/42, valid=true, 0 errors, 146 warnings, next P7D. P7D remains open after a failed broad suite. No child agents are active. See [PAUSED_CHECKPOINT_20261221_P7D.md](PAUSED_CHECKPOINT_20261221_P7D.md) and [P7D_FAILURE_TRIAGE.md](P7D_FAILURE_TRIAGE.md). Older entries are historical.

# Stage activity inventory

Generated 2026-12-21 from the 31 bound stage receipts and the manifest (worktree `G:\pinokio\api\roop-ultimate\.worktrees\feat-roop-ultimate-2027`).
Counts are paths listed in each receipt, not unique files or lines; they can overlap. "Carried" = items in
`carried_forward_unverified` (older strict receipts record limits in other fields, so 0 there does not mean none).

| Stage | Status | Receipt mode | Paths | Code/config | Test files | Carried |
|---|---|---|---:|---:|---:|---:|
| P0A | PASS_WITH_LIMITS | strict | 46 | 0 | 0 | 0 |
| P0B | PASS_WITH_LIMITS | strict | 41 | 1 | 1 | 0 |
| P0C | PASS_WITH_LIMITS | strict | 57 | 2 | 10 | 0 |
| P0D | PASS_WITH_LIMITS | strict | 63 | 1 | 0 | 0 |
| P1A | PASS_WITH_LIMITS | strict | 42 | 5 | 5 | 0 |
| P1B | PASS_WITH_LIMITS | strict | 143 | 67 | 40 | 0 |
| P1C | PASS_WITH_LIMITS | strict | 33 | 7 | 6 | 0 |
| P1D | PASS_WITH_LIMITS | strict | 22 | 7 | 4 | 0 |
| P1E | PASS_WITH_LIMITS | strict | 15 | 1 | 3 | 0 |
| P1F | PASS_WITH_LIMITS | strict | 15 | 3 | 2 | 0 |
| P1G | PASS_WITH_LIMITS | strict | 22 | 6 | 5 | 0 |
| P2A | PASS_WITH_LIMITS | strict | 30 | 12 | 9 | 0 |
| P2B | PASS_WITH_LIMITS | strict | 19 | 7 | 3 | 0 |
| P2C | PASS_WITH_LIMITS | lenient | 4 | 3 | 1 | 4 |
| P2D | PASS_WITH_LIMITS | lenient | 180 | 63 | 47 | 4 |
| P3A | PASS_WITH_LIMITS | lenient | 4 | 3 | 0 | 3 |
| P3B | PASS_WITH_LIMITS | lenient | 5 | 3 | 1 | 3 |
| P3C | PASS_CORE_WITH_OPTIONAL_BLOCKERS | lenient | 1 | 0 | 0 | 3 |
| P4A | PASS_WITH_LIMITS | lenient | 12 | 10 | 1 | 3 |
| P4B | PASS_WITH_LIMITS | lenient | 4 | 2 | 1 | 2 |
| P4C | PASS_WITH_LIMITS | lenient | 2 | 1 | 0 | 2 |
| P5A | PASS_WITH_LIMITS | lenient | 20 | 10 | 9 | 3 |
| P5B | PASS_WITH_LIMITS | lenient | 2 | 0 | 1 | 3 |
| P5C | PASS_WITH_LIMITS | lenient | 1 | 0 | 0 | 3 |
| P5D | PASS_WITH_LIMITS | lenient | 12 | 5 | 5 | 3 |
| P5E | PASS_WITH_LIMITS | lenient | 1 | 0 | 0 | 4 |
| P5F | PASS_WITH_LIMITS | lenient | 1 | 0 | 0 | 3 |
| P6A | PASS_WITH_LIMITS | lenient | 1 | 0 | 0 | 2 |
| P6B | PASS_WITH_LIMITS | lenient | 2 | 0 | 1 | 2 |
| P6C | PASS_WITH_LIMITS | lenient | 1 | 0 | 0 | 2 |
| P6D | PASS_WITH_LIMITS | lenient | 3 | 1 | 1 | 2 |

## Not bound (11 stages): P7A, P7B, P7C, P7D, P8A, P8B, P8C, P8D, P8E, P8F, P8G

P7A-P8G have prepared specs in `specs/<ID>.lenient.json` (built by `tools/make_specs.py` from `specs/limits.json`), but the stage logs predate
the last wiring edits and the full suite has 52 unattributed failures. They are NOT accepted. See `CURRENT_CHECKPOINT.md`.
Pillars fully bound: P0, P1, P2, P3, P4, P5, P6. P7 and P8 are 0 bound.
