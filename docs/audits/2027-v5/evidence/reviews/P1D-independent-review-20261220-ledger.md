# P1D independent review — ledger form (2026-12-20)

Machine-readable record: `P1D-independent-review-20261220-ledger.json`.

This restates the judgements of `P1D-independent-review-20261220-fixed.json` (decision PASS_WITH_LIMITS) in the findings shape the ledger validator reads. The original FAIL record (`P1D-independent-review-20261220.json`) and the `-fixed` record are unchanged. No new finding is added.

Decision: **PASS_WITH_LIMITS**. Must-fix open: 0. Should-fix carried to P1F (owner "P1D independent review"): 2.

| Finding | Status | Where |
|---|---|---|
| P1D-R1 (must-fix): in-place legacy migration | resolved | `app/roop/faceset_v2.py:1373-1375`; test `app/tests/test_p1e_migrate_facesets.py:561` |
| P1D-R2 (should-fix): V2 digest skipped when absent | carried_forward → P1F | `app/roop/faceset_v2.py:1350`, `:1457` |
| P1D-R3 (should-fix): `_zip_publish` crash window | carried_forward → P1F | `app/roop/safe_archive.py:299`, `:301` |

Hashes re-checked against the working tree: `faceset_v2.py` f62e1131…8c1e0, `test_faceset_v2.py` 8019b5df…83b, `safe_archive.py` 51a600b0…7997.

Required command `P1D.archive-tests` (cwd `app`): 102 passed, exit 0 (from the `-fixed` record).
