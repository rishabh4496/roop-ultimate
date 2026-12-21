# P1E — Non-destructive local migration with audit and recovery

**Disposition:** `PASS_WITH_LIMITS` (20261220T181236Z). Acceptance is decided by the whole-prefix validator, not by this file.

Non-destructive legacy .fsz to .fsz3d (2D wrapper) migrator. The review found that a second apply could erase the journal's record of a backup; an entry with a backup path is now never replaced by a skip.

## Checks

| Check ID | Status | Canonical evidence path |
|---|---|---|
| P1E-DRY-RUN-ALLOWLIST | PASS | docs/audits/2027-v5/evidence/checks/P1E-DRY-RUN-ALLOWLIST.json |
| P1E-BACKUP-ATOMIC-PUBLISH | PASS | docs/audits/2027-v5/evidence/checks/P1E-BACKUP-ATOMIC-PUBLISH.json |
| P1E-RECOVERY-IDEMPOTENCY | PASS | docs/audits/2027-v5/evidence/checks/P1E-RECOVERY-IDEMPOTENCY.json |
| P1E-2D-UNQUALIFIED-FALLBACK | PASS_WITH_LIMITS | docs/audits/2027-v5/evidence/checks/P1E-2D-UNQUALIFIED-FALLBACK.json |
| P1E-OWNER-MIGRATION-RECEIPT | UNVERIFIED | docs/audits/2027-v5/evidence/checks/P1E-OWNER-MIGRATION-RECEIPT.json |
| P1E.INDEPENDENT-REVIEW | PASS_WITH_LIMITS | docs/audits/2027-v5/evidence/checks/P1E.INDEPENDENT-REVIEW.json |

## Commands

- `python -m pytest app/tests/test_p1e_migrate_facesets.py -q` (cwd repo root): exit 0, 18 passed, 0 skipped — `docs/audits/2027-v5/evidence/logs/P1E-migration-tests-20261220T181236Z.log`

## Limits

- P1E ran on synthetic archives in temporary folders only.
- P1E-R2 (should-fix, open): the 2D wrapper drops non-root legacy members and the report neither counts nor lists them. Report completeness only; not destructive, since the verbatim source remains in the backup.
- P1E report residual (should-fix, open): on a plain re-run the actions list still records an item whose journal entry is CONVERTED_2D or BACKED_UP as status SKIPPED (reason destination_exists_conflict). The journal is correct; only the report misstates the outcome, and the backup is retained.
- UNVERIFIED P1E-OWNER-MIGRATION-RECEIPT: No owner faceset library was migrated.
