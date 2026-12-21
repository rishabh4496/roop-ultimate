# P1D — Versioned source archive and multi-view evidence, without identity-space corruption

**Disposition:** `PASS_WITH_LIMITS` (20261220T181221Z). Acceptance is decided by the whole-prefix validator, not by this file.

Archive format v3, legacy read-only handling, namespace rejection and hostile-archive checks. The review found that `migrate_legacy_fsz` could rewrite a legacy archive in place; it now requires a different output path.

## Checks

| Check ID | Status | Canonical evidence path |
|---|---|---|
| P1D-V3-MANIFEST-INTEGRITY | PASS_WITH_LIMITS | docs/audits/2027-v5/evidence/checks/P1D-V3-MANIFEST-INTEGRITY.json |
| P1D-LEGACY-READ-ONLY | PASS | docs/audits/2027-v5/evidence/checks/P1D-LEGACY-READ-ONLY.json |
| P1D-NAMESPACE-REJECTION | PASS | docs/audits/2027-v5/evidence/checks/P1D-NAMESPACE-REJECTION.json |
| P1D-ARCHIVE-ADVERSARIAL | PASS_WITH_LIMITS | docs/audits/2027-v5/evidence/checks/P1D-ARCHIVE-ADVERSARIAL.json |
| P1D-AUTHORIZED-ACTIVE-LOAD | UNVERIFIED | docs/audits/2027-v5/evidence/checks/P1D-AUTHORIZED-ACTIVE-LOAD.json |
| P1D.INDEPENDENT-REVIEW | PASS_WITH_LIMITS | docs/audits/2027-v5/evidence/checks/P1D.INDEPENDENT-REVIEW.json |

## Commands

- `python -m pytest tests/test_faceset_v2.py tests/test_faceset_manager.py tests/test_faceset_mean_format_neutral.py tests/test_faceset_names.py tests/test_build_faceset_v2.py tests/test_source_faceset_mapping.py -q` (cwd app): exit 0, 102 passed, 0 skipped — `docs/audits/2027-v5/evidence/logs/P1D-archive-tests-20261220T181221Z.log`

## Limits

- P1D used synthetic archives only; no owner faceset was read or migrated.
- P1D-R2 (should-fix, open): V2 checksum verification is skipped for any member without an integrity digest (the 'if expected and' guard). Corruption detection only, since digests live in the writer-controlled metadata. V3 is not affected. No omitted-digest test exists.
- P1D-R3 (should-fix, open): _zip_publish moves the destination to a backup, then moves the new file in. A crash between the two leaves no file at the destination, and nothing restores it automatically. The original is kept in the backup directory, so recovery is manual. Narrow window; the path runs only when unzip replaces an existing target.
- UNVERIFIED P1D-AUTHORIZED-ACTIVE-LOAD: No owner faceset was loaded in the running app.
