# P1E independent review — ledger form (2026-12-20)

Machine-readable record: `P1E-independent-review-20261220-ledger.json`.

This restates the judgements of `P1E-independent-review-20261220-final.json` (decision PASS_WITH_LIMITS) in the findings shape the ledger validator reads. The original FAIL record and the `-fixed` and `-final` records are unchanged. No new finding is added.

Decision: **PASS_WITH_LIMITS**. Must-fix open: 0. Should-fix carried to P1F (owner "P1E independent review"): 2.

| Finding | Status | Where |
|---|---|---|
| P1E-R1 (must-fix): plain re-run overwrote CONVERTED_2D and BACKED_UP journal entries (R1b) | resolved | `scripts/migrate_facesets_to_fsz3d.py:1090`; tests `app/tests/test_p1e_migrate_facesets.py:550`, `:570` |
| P1E-R2 (should-fix): non-root legacy members dropped from the 2D wrapper, not reported | carried_forward → P1F | `scripts/migrate_facesets_to_fsz3d.py:679-681` |
| P1E report residual (should-fix): plain re-run reports CONVERTED_2D/BACKED_UP items as SKIPPED | carried_forward → P1F | `scripts/migrate_facesets_to_fsz3d.py:1104` |

Hashes re-checked against the working tree: `migrate_facesets_to_fsz3d.py` e2752ae5…9e79, `test_p1e_migrate_facesets.py` b5c3c21d…2c22.

Required command `P1E.migration-tests` (repo root): 18 passed, exit 0 (from the `-final` record).
