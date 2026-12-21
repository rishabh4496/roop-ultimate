# Stage activity inventory

Updated 2026-12-20T21:40:22Z from the 13 accepted stage receipts and the V5 stage manifest in the feature worktree. This table counts paths listed in each stage receipt, not unique repository files or lines of code.

## Accepted stages

| Stage | Receipt state | Receipt changed paths | Production/config paths | Changed test files | Activity |
|---|---:|---:|---:|---:|---|
| P0A | PASS_WITH_LIMITS | 46 | 0 | 0 | Audit and evidence work; only accepted stage with no production/config or test-file changes. |
| P0B | PASS_WITH_LIMITS | 41 | 1 | 1 | Code/config plus focused test change. |
| P0C | PASS_WITH_LIMITS | 57 | 2 | 10 | Quality-metric implementation and synthetic corpus/test work. |
| P0D | PASS_WITH_LIMITS | 63 | 1 | 0 | Production/config change; receipt lists no changed test file. This does not mean no tests were run. |
| P1A | PASS_WITH_LIMITS | 42 | 5 | 5 | Model admission and safe-download code/tests. |
| P1B | PASS_WITH_LIMITS | 143 | 69 | 40 | Broad loader/model admission hardening and tests. |
| P1C | PASS_WITH_LIMITS | 33 | 11 | 6 | Offline install and hardware-tier policy code/tests. |
| P1D | PASS_WITH_LIMITS | 22 | 7 | 4 | Safe archive and source migration code/tests. |
| P1E | PASS_WITH_LIMITS | 15 | 1 | 3 | Faceset migration code/tests. |
| P1F | PASS_WITH_LIMITS | 15 | 3 | 2 | 3D geometry contracts and tests. |
| P1G | PASS_WITH_LIMITS | 22 | 6 | 5 | Source gallery privacy, media hash, and asset lifecycle code/tests. |
| P2A | PASS_WITH_LIMITS | 30 | 12 | 9 | Observation DTO, rotation, rescue budget, and holdout metric code/tests. |
| P2B | PASS_WITH_LIMITS | 19 | 7 | 3 | Visibility-qualified alignment and crop geometry code/tests. |

Every stage above is formally accepted with limits, not unrestricted full qualification. Receipt-level path counts can overlap where stages touch shared files. The changed-test column counts files in `changed_paths`; it is not a test-run count. Read each receipt under `docs/audits/2027-v5/` for scope and limitations.

## Current stage and remaining work

- **P2C is not accepted.** It has namespace/provenance checks, separate render-permission handling, association and swap decision matrices, and fresh tests. The mandatory 11-file suite passed 199 with 5 skipped; an expanded focused suite passed 489 with 5 skipped. The final review still needs to decide the single-person/multiple-candidate near-tie route: a zero margin refuses exact ties but is not calibrated to reject near-ties. No real rights-authorized, subject-disjoint calibration corpus is available. Do not claim real FAR/FRR or bind P2C until this path and all manifest checks/review are supported.
- **P2D remains open.** It needs its own adverse-case evidence, hard-protection evidence, ownership receipt, independent review, and mandatory eight-file suite. A prior scene-cut reset fix and focused tests do not accept P2D.
- **P3–P8 remain unaccepted.** Their order and gates are in `STAGE_MATRIX.md` and the authoritative playbook. Continue one manifest stage at a time.

## Count of accepted pillars

The manifest has 42 stages across nine pillars: P0=4, P1=7, P2=4, P3=3, P4=3, P5=6, P6=4, P7=4, P8=7. P0 and P1 are fully accepted (2/9 pillars). P2 is 2/4; P3–P8 have zero accepted stages. The formal ledger, not this summary, controls acceptance.
