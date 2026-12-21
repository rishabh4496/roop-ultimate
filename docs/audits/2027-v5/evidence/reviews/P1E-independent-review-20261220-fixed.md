# P1E independent review: fixed re-review

- Reviewer: `P1DEReviewer_20261220_fixed`
- Writer: `claude-p1e-writer`
- Supersedes the decision in `P1E-independent-review-20261220.md`, which stays as the FAIL record.
- Decision: **FAIL** (one new must-fix; the rest can be carried)

## Required command

`P1E.migration-tests`: **17 passed, exit 0** (was 15; two tests added).

## Fix verification

- **P1E-R1, CONVERTED_2D case: FIXED.** The SKIPPED branch no longer replaces a `CONVERTED_2D` entry (`scripts/migrate_facesets_to_fsz3d.py:1090`). Test `test_a_plain_second_apply_keeps_the_converted_journal_entry` (`app/tests/test_p1e_migrate_facesets.py:550`) passes. Resume still works.
- **P1E-R1b, BACKED_UP case: NOT FIXED. Must-fix.** A crash after publish and before the state save leaves the entry as `BACKED_UP`. A plain `--apply` then writes `SKIPPED` over it and drops `backup_path`. Reproduced in scratch: exit 0, journal `SKIPPED`, `backup_path` gone. The guard at line 1090 checks only `CONVERTED_2D`. Fix: extend the guard to any prior entry with a `backup_path`, and add a test with a `BACKED_UP` entry and a valid destination.
- **Report residual (should-fix):** `scripts/migrate_facesets_to_fsz3d.py:1104` still reports a converted item as `SKIPPED` in the actions list on a plain re-run. The journal is now correct, but the report is misleading.

## Carried (should-fix, owner "P1E independent review", target P1F)

- **P1E-R2.** Non-root legacy members are dropped from the 2D wrapper (`migrate_facesets_to_fsz3d.py:679-681`) and not reported. Not destructive; the verbatim source stays in the backup.

## Decision

FAIL, because P1E-R1b is an open must-fix. Once it lands with a test, the decision becomes PASS_WITH_LIMITS, carrying P1E-R2.
