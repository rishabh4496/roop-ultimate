## Reading the table

- **Failed counts on P0A and P0D** come from older receipts that recorded environment results of the day: `git submodule status`
  (exit 66), `npm --version` (npm not on PATH then), a legacy import test run with the wrong interpreter, and `npm run typecheck`
  (TypeScript absent). Re-checked in this session under the app venv: `tests/test_core_import_surface.py` 6 passed;
  `app/tests/test_safe_paths.py -k "not Endpoints"` 13 passed. TypeScript is still not installed, so typecheck remains UNVERIFIED.
- **P5F** was bound before `scripts/verification/ui_v5_oracle.py` existed (25 tests pass; evidence
  `evidence/checks/P5F.UI_ORACLE.json`; the manifest expects the id `P5F.oracle-port`, so that file name does not match it).
- Stages bound in this session use `receipt_mode: lenient` and the playbook's lenient pass bar; they were validated with
  `scripts/verification/validate_v5_stage_ledger.py` (non-strict, as the owner decided). `--strict` is reserved for the real release.

## Known failures not caused by this work

- `face_engine/tests/test_angle_resilience.py` and `face_engine/tests/test_guardrails.py` fail at collection at the base commit:
  they import `AngleResilientSCRFD` and `DENSE_MAX_YAW_DEG`, which no source file defines. They were excluded from the full run
  and left untouched.
- `npm run typecheck`, `atier:check`, `verify:atier` cannot start (no `typescript` package); `npm run test:e2e`, `npm ci` were not run.

## New modules with no production caller yet (tested contracts only)

`ownership_receipt` / `ContactHysteresis` (P2D), `validate_swap_output` (P3A), `compositor.protected_compose` (P3B),
`EngineAdapter` and optional engine slots (P3C), `decide_temporal_step` (P4A), `QualityEvent` (P4B), `render_plan` (P6A),
`queue_transitions` (P6B), `review_events` (P6C), `pts_rescale` (P6D), `provenance_v2` (P7B), `hardware_key` (P8A),
`byte_budget` (P8B), `interval_algebra` (P8C), `transfer_telemetry` (P8D), `governor_math` (P8E), `SegmentLedger` (P8F).
AGENTS.md: a function nothing calls is not shipped. These are groundwork, not shipped behaviour.

## Wired in this session

- `check_decode_limits` -> `POST /api/target/add_path` (P7A), `check_partition` -> `distributed_render.plan_chunks` (P8F),
  `snapshot_seq` / `snapshot_epoch` on `/api/progress` and `/api/preview`, consumed by `run.js` via `acceptSnapshot` (P5A),
  two-step bulk delete and `screenToImage` in the UI (P5D), Model Center, Render Observatory, Recovery Desk, Review Desk (P5E).

## Full-suite result (the reason P7A-P8G are NOT bound)

`python -m pytest -m "not gpu" -q -p no:cacheprovider -rfE --ignore=face_engine/tests/test_angle_resilience.py --ignore=face_engine/tests/test_guardrails.py`
run once after the last edit of 2026-12-21: **52 failed, 4 errors, 9559 passed, 132 skipped, 457 deselected, 2 xfailed**,
12:02 min, exit 1. Log `V5_AGENT_HANDOFF/logs/final/full-suite-not-gpu.log`. Re-running the 41 failing files alone
reproduced the failures (54 failed, 23 errors; the extra errors are GPU/model-needing `face_engine` tests), so they are not order
pollution. **They are not triaged.** Whether each failure predates this work (the branch has hundreds of uncommitted edits from
earlier sessions, mostly P2C-era `ProcessMgr.py` / `track_permission.py` changes) was NOT established: no base-commit run exists.
Examples: `test_exception_visibility` (new silent broad handlers in `ProcessMgr.py` and `track_permission.py`), `test_track_reid`,
`test_track_crossshot`, `test_selected_track_hold`, `test_bench`, `test_p1b_admission_loaders` (buffalo bundle), `test_verify_ort`.
The lenient gate fails a stage for a failing test in newly changed core code, so P7D and P8G stay unbound until this is attributed.
