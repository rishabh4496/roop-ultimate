# P0C — Frozen quality/evidence corpus, numerical oracles, stage ledger

**Current disposition:** `NOT ACCEPTED — VALIDATION INVALID`. The latest recorded whole-prefix validator evidence (`P0C-prefix-validation-requalification-20261220T1612Z.log`) reports `valid: false`, 24 issues, and computed `next_stage: P0C`. The stored `stage-ledger.json` still says `next_stage: P1B`; the pointer does not match the validator result.

**Historical candidate disposition:** `PASS_WITH_LIMITS` was recorded for an earlier review snapshot, where the earlier prefix-validation log reported `valid: true` and `next_stage: P0D`. That result is retained below as historical candidate evidence only; it does not establish current P0C acceptance.

**Playbook SHA-256:** `23165f0ab9097af940deb91480c07b7af718354e16194d8f693cc51d6e2d654c`  
**Historical reviewed-manifest SHA-256 (P0C candidate review snapshot):** `04339cf870925ff0723783651bdf36ec0bd90e257041d85f002dd5df6b598222`  
**Current manifest SHA-256 (feature worktree):** `ca7aa91b1e696c0179643c0e308f1c3baaa7ea9fa597431d82dd21096e679a39`  
**Dependencies:** P0A and P0B; current receipt hashes are bound in P0C.json.

## Recorded candidate checks (not current acceptance)

| Check ID | Status | Canonical evidence path |
|---|---|---|
| P0C.ORACLE-REFERENCE | PASS | docs/audits/2027-v5/evidence/checks/P0C.ORACLE-REFERENCE.json |
| P0C.QUALITY-METRICS | UNVERIFIED | docs/audits/2027-v5/evidence/checks/P0C.QUALITY-METRICS.json |
| P0C.LEDGER-TRUST | PASS | docs/audits/2027-v5/evidence/checks/P0C.LEDGER-TRUST.json |
| P0C.SYNTHETIC-CORPUS | PASS | docs/audits/2027-v5/evidence/checks/P0C.SYNTHETIC-CORPUS.json |
| P0C.RUNTIME-LIMITATIONS | UNVERIFIED | docs/audits/2027-v5/evidence/checks/P0C.RUNTIME-LIMITATIONS.json |
| P0C.INDEPENDENT-REVIEW | PASS_WITH_LIMITS | docs/audits/2027-v5/evidence/checks/P0C.INDEPENDENT-REVIEW.json |

## Verification evidence

| Manifest requirement | Observed result | Canonical log |
|---|---|---|
| `P0C.reference-oracles` | exit 0; 105 reference cases passed | `evidence/P0C-reference-oracles-current-refresh.log` |
| `P0C.focused-tests` | 291 passed, 1 skipped, 3 subtests passed; exit 0 | `evidence/P0C-focused-tests-current-refresh.log` |
| `P0C.ledger-tests` | 83 passed, 1 skipped; exit 0 | `evidence/P0C-ledger-tests-current-refresh.log` |
| `P0C.markers` | exit 0; `perf` and `gpu` markers listed | `evidence/P0C-markers-current-refresh.log` |
| Latest prefix-validation requalification (2026-12-20 16:12Z) | valid=false; 24 issues; computed next_stage=P0C; stored ledger next_stage=P1B | `evidence/P0C-prefix-validation-requalification-20261220T1612Z.log` |
| Earlier prefix validation (historical candidate evidence) | exit 0; valid=true; next_stage=P0D; not current acceptance | `evidence/P0C-prefix-validation-current.log` |
| `P0C.app-collect` | NOT_RUN (optional); current app CUDA/PyTorch environment is unavailable | none |
| `P0C.regression-benchmark` | NOT_RUN (optional); no authorized fixture/model/hardware setup | none |

The ledger test process printed an ignored `pyreadline3` teardown `OSError` after its successful 83-pass summary; process exit remained 0. One Windows symlink-dependent test was skipped in each overlapping suite. Those results do not prove link behavior. An earlier full app collection reported 3,760 collected and 160 errors; that historical run is not current gate evidence.

## Evidence boundary and carry-forward

`P0C-synthetic-corpus.json` is scenario metadata only; it contains no media. Synthetic/reference tests do not establish application output quality. No user media, app config, model bytes, render, GPU benchmark, RTX 3060 Laptop run, package installation, or held-out output was accessed. The real-media quality lane remains unverified for P8G; application runtime/hardware limitations are assigned to P0D. No L3/L4 production or release claim is made.

The schema-v2 ledger hash-binds all remaining live paths as `DEFERRED_NOT_ACCEPTED`; deferred work is not stage acceptance. `app/roop/utilities.py` still mixes P1B downloader/TLS and P1D archive hunks without a manifest shared-path declaration. Split the helper or settle path ownership before either stage accepts edits.

## Review

The independent review JSON and companion Markdown are hash-bound under `evidence/reviews/`. The reviewer's `PASS_WITH_LIMITS` recommendation and the earlier successful prefix validation are historical candidate evidence only. The latest 16:12Z requalification is invalid with 24 issues, so this report does not claim current P0C acceptance.
