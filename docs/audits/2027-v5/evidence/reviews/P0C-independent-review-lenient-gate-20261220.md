# P0C independent review: lenient stage-ledger gate (final, owner decision recorded)

- Reviewer: P0CLenientGateReviewer_20261220
- Writer: claude-p0c-lenient-gate-writer
- Decision: **PASS_WITH_LIMITS**

## Scope

- `scripts/verification/validate_v5_stage_ledger.py` sha256 `c716f2042e46f176f3c557c1c4b6f371d152c1772648b4a5883f0dca9dde5121`
- `tests/test_v5_stage_ledger.py` sha256 `faeb3801186d5d2627a9bc963d1bf0dcce77a507bd7d7f9ec14b532a3438506b`
- Pre-lenient backup sha256 `6e2dfad5e0b83666840ef087ad1218e04f10c4c44e5697b5285796518216560a`
- `pytest tests/test_v5_stage_ledger.py -q`: 89 passed, 1 skipped, exit 0.
- Owner answer on the two open points: "Keep it lenient".

## Findings

### Carried forward (owner-accepted limits; owner: P0C evidence package refresh; target: P8G)

1. **Source-suffix evidence under product paths warns after review.** `validate_v5_stage_ledger.py:54-63` limits product classification to source suffixes. `:1262-1263` routes evidence mismatches through `drift()`. Replacing `tests/fixtures/P0A.py` or `scripts/verification/P0A.py` after acceptance gives lenient `valid=true` with a warning and strict `valid=false`. Non-source evidence stays hard.
2. **Unlisted `docs/audits/` files warn.** Line `1515` is lenient for unlisted `docs/audits/` files. Thirteen such files now warn on the real ledger. An unlisted file carries no hash claim, and no stage relies on it.

### Resolved (verified)

3. Non-source evidence under product paths (`.txt`, `.json`, `.log`) is a hard error in both modes. This closes the bypass from the first review.
4. Path classification fails closed (`:47-63`). `DOCS/AUDITS` stays in the `docs/audits` class.
5. Command-log (`:1114`) and reviewer-record (`:1146`) checks stay hard. `drift()` is used only at `:603`, `:1263`, `:1491` and `:1515`.
6. Real ledger (`docs/audits/2027-v5/stage-ledger.json`): lenient gives 5 hard errors, all already in the old output, plus 40 warnings. Strict gives 45 errors. The ledger is invalid in both modes, and lenient accepts nothing new.

## Residual notes (not findings)

- `_safe_path` rejects symlinks but not Windows directory junctions, and product classification is string-based. A local junction named `app` pointing into `docs/audits` would let evidence pass as product code. This needs local write access and was not exploited.
- `test_only_product_source_files_may_drift` (`tests/test_v5_stage_ledger.py:2019`) pins the classification. It does not cover a source-suffix evidence file changed after acceptance; that is the carried limit in finding 1.
