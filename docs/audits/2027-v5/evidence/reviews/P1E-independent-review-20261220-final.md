# P1E independent review: final re-check

- Reviewer: `P1DEReviewer_20261220_final`
- Writer: `claude-p1e-writer`
- Supersedes the decision in `P1E-independent-review-20261220-fixed.md`. The earlier FAIL and fixed records stay unchanged.
- Decision: **PASS_WITH_LIMITS**

## Required command

`P1E.migration-tests` (worktree root): **18 passed, exit 0.**

## Must-fix status

- **P1E-R1b (BACKED_UP journal overwrite): FIXED.** The guard at `scripts/migrate_facesets_to_fsz3d.py:1090` is now `not entries.get(rel, {}).get("backup_path")`. It covers CONVERTED_2D and BACKED_UP. The regression test `test_a_plain_apply_keeps_the_backed_up_entry_left_by_a_crash` (`app/tests/test_p1e_migrate_facesets.py:570`) passes. The scratch repro keeps `backup_path` (rc 0).
- **P1E-R1 (CONVERTED_2D): FIXED** by the same guard. Test at `app/tests/test_p1e_migrate_facesets.py:550`.

No must-fix remains open.

## Carried (should-fix, owner "P1E independent review", target P1F)

- **P1E-R2.** Non-root legacy members are dropped from the 2D wrapper and not reported (`migrate_facesets_to_fsz3d.py:679-681`). Not destructive.
- **Report residual.** A plain re-run still lists a CONVERTED_2D or BACKED_UP item as `SKIPPED` in the actions list (`:1104`). The journal is correct; only the report is misleading.

## Behaviour note

After a crash, a plain re-run leaves the journal at `BACKED_UP` until a `--resume` run recognises the published destination and records `CONVERTED_2D`. The file is not lost, and the backup is recorded accurately.

## Not checked

- No mutation check of the new test against the unfixed code.
- Directory fsync for the state file is not performed.
