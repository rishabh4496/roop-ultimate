# P0C validator next-stage independent review

**Review time:** 2026-12-20 15:38 UTC  
**Decision:** `PASS_WITH_LIMITS` for the validator semantics change only. This is not P0C stage acceptance.

## Reviewed snapshot

- Validator: `scripts/verification/validate_v5_stage_ledger.py` — SHA-256 `F48AFF7C22184BA77E73BA93725C985053FCA0948A244817F2FF71E4C11AAC18`.
- Regression test: `tests/test_v5_stage_ledger.py` — SHA-256 `65AE845B9F3B867A8671823FB58580A8D3706C89A770E9A13E772C06405B7D80`.

## Findings

### Resolved: next stage follows the first receipt that actually fails validation

At validator lines 1340–1344, the code derives the expected pointer from `first_unaccepted` after processing receipts, falling back to the stage after a wholly valid listed prefix. It keeps receipt and gate errors in `errors`, then returns `ValidationResult(not errors, ...)`; correcting the pointer therefore cannot make a stale or failed receipt valid. The change removes only the contradictory entry-count comparison.

The regression at `tests/test_v5_stage_ledger.py:1452–1466` makes P0B fail, sets `next_stage` to P0B, and asserts validation remains false, P0B remains the reported next stage, and the spurious pointer error is absent. No other acceptance criterion is relaxed by the reviewed change.

### Carried forward: P0C requalification remains incomplete

The existing P0C receipt still pins older hashes for both reviewed files. The focused regression test passed in its author’s run, but this independent review did not run tests. P0C’s required focused and ledger suites, current command logs, source/test evidence hashes, receipt and ledger references, and final required prefix-validator run must be reconciled before P0C can be accepted.

