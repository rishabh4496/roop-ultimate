# P1D independent review: fixed re-review

- Reviewer: `P1DEReviewer_20261220_fixed`
- Writer: `claude-p1d-writer`
- Supersedes the decision in `P1D-independent-review-20261220.md`, which stays as the FAIL record.
- Decision: **PASS_WITH_LIMITS**

## Required command

`P1D.archive-tests` (worktree `app`): **102 passed, 1 warning, 3 subtests passed, exit 0.**

## Fix verification

- **P1D-R1 (must-fix): FIXED.** `migrate_legacy_fsz` (`app/roop/faceset_v2.py:1373-1375`) now refuses a missing `output_path` or one that resolves to the source, on both the FaceSet and zip branches. Existing callers pass a distinct destination. Regression test: `test_legacy_migration_refuses_to_overwrite_its_source` (`app/tests/test_p1e_migrate_facesets.py:561`).
- Residual with no impact: hard links to the source are not detected. A write replaces only the hard-linked name, so the source inode survives.

## Carried (should-fix, owner "P1D independent review", target P1F)

- **P1D-R2.** V2 digest check is skipped for members with no digest (`faceset_v2.py:1350`, `:1457`). Still present. Corruption detection only; V3 unaffected.
- **P1D-R3.** `_zip_publish` crash window between the two `os.replace` calls (`safe_archive.py:299`, `:301`). Still present. The original stays in the backup dir.

No must-fix remains, so the decision is PASS_WITH_LIMITS.
