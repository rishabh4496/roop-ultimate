# P0C — Frozen quality/evidence corpus, numerical oracles, stage ledger

**Disposition:** `PASS_WITH_LIMITS`, requalified 20261220T171716Z against the current bytes. Acceptance is decided by the whole-prefix validator, not by this file.

The gate is lenient by the owner's choice ("Keep it lenient"): product source that changes after its stage review, and unlisted files, produce warnings. `--strict` restores hard failure for the P8G release check.

**Playbook SHA-256:** `23165f0ab9097af940deb91480c07b7af718354e16194d8f693cc51d6e2d654c`
**Manifest SHA-256:** `ca7aa91b1e696c0179643c0e308f1c3baaa7ea9fa597431d82dd21096e679a39`
**Dependencies:** P0A and P0B; receipt hashes are bound in P0C.json.

## Checks

| Check ID | Status | Canonical evidence path |
|---|---|---|
| P0C.ORACLE-REFERENCE | PASS | docs/audits/2027-v5/evidence/checks/P0C.ORACLE-REFERENCE.json |
| P0C.QUALITY-METRICS | UNVERIFIED | docs/audits/2027-v5/evidence/checks/P0C.QUALITY-METRICS.json |
| P0C.LEDGER-TRUST | PASS | docs/audits/2027-v5/evidence/checks/P0C.LEDGER-TRUST.json |
| P0C.SYNTHETIC-CORPUS | PASS | docs/audits/2027-v5/evidence/checks/P0C.SYNTHETIC-CORPUS.json |
| P0C.RUNTIME-LIMITATIONS | UNVERIFIED | docs/audits/2027-v5/evidence/checks/P0C.RUNTIME-LIMITATIONS.json |
| P0C.INDEPENDENT-REVIEW | PASS_WITH_LIMITS | docs/audits/2027-v5/evidence/checks/P0C.INDEPENDENT-REVIEW.json |

## Commands run 20261220T171716Z

- reference oracles: 105 cases passed, exit 0
- focused tests: 297 passed, exit 0
- ledger tests: 89 passed, exit 0
- pytest markers: exit 0
- app collection and regression benchmark: NOT_RUN (optional)

## Limits

No user media, model bytes, render, GPU benchmark or RTX 3060 run was accessed. Synthetic and reference tests do not establish application output quality. Real-media quality is carried to P8G and runtime/hardware limits to P0D. One Windows symlink test is skipped. The review record is `docs/audits/2027-v5/evidence/reviews/P0C-independent-review-lenient-gate-20261220.json`.
