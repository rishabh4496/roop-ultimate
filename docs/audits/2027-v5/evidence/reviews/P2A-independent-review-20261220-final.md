# P2A Independent Review (`P2A_FinalReviewer_20261220`)

- **Stage:** P2A
- **Decision:** `PASS_WITH_LIMITS`
- **Writer:** `antigravity-p2a-writer`
- **Worktree:** `.worktrees/feat-roop-ultimate-2027`

## Verified Tests
- `P2A-detection-tests-20261220T185301Z.log`: exit `0`, **86 passed, 1 warning, 11 subtests passed** (10.04s)
- `P2A-supplemental-20261220T184854Z.log`: exit `0`, **89 passed, 1390 subtests passed** (5.15s)

## Findings (0 HIGH/MEDIUM; `P2A-R2-05` resolved, 5 LOW carried forward)
- `P2A-R2-01` (`carried_forward`, low): `_detect_faces` constructs local `RescueBudget(per_frame=3)` without `start_frame(frame_index)`, `per_job`, or `max_concurrent`; `_rescue_rotated` uses sequential `request()`.
- `P2A-R2-02` (`carried_forward`, low): `list.pop(0)` eviction; unlocked attribute reads; silent clamp on `release_lease()`.
- `P2A-R2-03` (`carried_forward`, low): shallow `MappingProxyType`; `len()` before sequence check; `_finite` rejects numpy float32 scalars.
- `P2A-R2-04` (`carried_forward`, low): `OverflowError` on inf in `_nonneg_int`; accepts exact float ints and 4-char numeric strings; double iteration in `match_one_to_one`.
- `P2A-R2-05` (`resolved`, low): `np.asarray(lmk, dtype=np.float64).copy()` in `face_util.py:3312` and `sar=None` forwarded in `align_crop`.
- `P2A-R2-06` (`carried_forward`, low): comment wording; assertion `(0, 2) != (0, 1)` is valid.

## Explicit Limitations
- NO authorized real-media 270-degree, mixed-roll, or clip-edge baseline or sealed holdout run was executed (unit/mock/oracle evidence only).
- Real-media latency and VRAM measurements per active provider are NOT RUN.
- Rescue budget defaults are proposed values, not holdout-calibrated.
- `RescueBudget.start_frame(...)` not wired in production; `detector_config` shallow-frozen.
