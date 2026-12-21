# P0A Validator Review Addendum — 2026-12-20

This dated addendum supersedes only the validator-result wording in [`P0A-independent-review-20261220.md`](P0A-independent-review-20261220.md). That original review remains unchanged.

## Structured review record

The validator consumes JSON at `receipt.reviewer.evidence_path`, so the companion Markdown review was preserved and a separate structured record was created at [`P0A-independent-review-20261220.json`](P0A-independent-review-20261220.json).

| Reviewed item | SHA-256 |
|---|---|
| P0A receipt snapshot | `ab2a62c97119d32bc143fbf635e778489e7d435990da3bb07f530bb2a2123885` |
| Pinned stage manifest | `969e80884a6aa8ea6c7b996d77a7bbef87903914dbccc3cfb2c26f81bf05d5ae` |
| Structured FAIL review record | `3b5cd80ffd2118bb4585dea9f0aa0c3bf82effbbfcf2530d4a654c8c0b121c22` |

The structured record identifies reviewer `audit_p1_runtime`, writer `audit_receipt_integrity`, decision `FAIL`, and blocked findings. Its reviewed receipt and manifest hashes match the snapshot above.

## Updated one-stage validator result

The current validator was run against a temporary root containing copies of the evidence and temporary P0A receipt/report/check records bound to the structured FAIL review. The temporary ledger contained P0A only, set `next_stage` to P0B, and used the pinned manifest and temporary receipt hashes. The shared receipt, report, canonical checks, and ledger were not changed. The final invocation exited 1 with `valid: false`, `next_stage: P0B`, and exactly these three findings:

- `P0A: failed gate blocks progression`
- `P0A: blocking issues prevent progression`
- `P0A: required acceptance check is not verified: P0A.INDEPENDENT-REVIEW`

These are the intended rejection results for a FAIL review and explicit blockers. No reviewer hash mismatch, reviewer identity/decision mismatch, canonical check/report mismatch, missing evidence hash, or other structural validation error remained. An initial temporary attempt also changed the report without refreshing its separate top-level `artifact_sha256` entry; that temporary harness inconsistency was corrected before the final invocation.

The current shared P0A receipt and ledger remain untouched and are still not progression-acceptable. In particular, the live receipt has not been bound to this new review record, its existing review check remains UNVERIFIED, and the shared ledger’s recorded receipt/manifest hashes remain stale. This addendum does not claim stage completion or authorize progression.

## Schema alignment gap

The Python validator accepts a hash-bound `FAIL` review with at least one `blocked` finding (`scripts/verification/validate_v5_stage_ledger.py:751-783`), and the contract test exercises the non-advancing FAIL case (`tests/test_v5_stage_ledger.py:769-803`). The companion JSON Schema has not caught up: `independentReviewFinding.status` omits `blocked` (`docs/audits/2027-v5/evidence/v5-stage-ledger.schema.json:85-90`), `independentReview.decision` omits `FAIL` (`:100-110`), and the receipt reviewer decision enum also omits `FAIL` (`:167`). The final check above used the Python validator; no JSON Schema validator or test suite was run for this addendum. The schema must be aligned before treating the structured FAIL record as schema-valid.
