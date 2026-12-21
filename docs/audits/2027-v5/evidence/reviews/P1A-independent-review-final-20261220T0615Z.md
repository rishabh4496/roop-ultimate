# P1A final independent review — 2026-12-20 06:15 UTC

**Decision:** `PASS_WITH_LIMITS` for the P1A inventory and policy scope only. Reviewer `P1AIndependentReviewer_20261220T0615Z` rechecked the refreshed P1A report, five receipt-bound source/test files changed during P1B work, all five P1A check records, the pinned manifest and the final P1A required model-test log. Exact hashes are recorded in the companion JSON.

## Evidence

The rights inventory remains at 126 records: 103 `BLOCKED_UNKNOWN`, 15 `BLOCKED_INCOMPATIBLE`, 8 `CANDIDATE`, zero `STRICT_FREE`, and zero acquisition URLs. The KEEP checkpoint path is corrected to `app/sidecar_keep/weights/KEEP-b76feb75.pth`, which matches the sidecar installer destination. The path regression test exists. A prior isolated run of that test file returned exit 0 with 20 passed; this review did not rerun it and no persistent log for that supplemental run is bound here. KEEP remains blocked and unqualified.

The exact P1A model-test command log records exit 0, **105 passed**, **1 skipped**, **13 subtests**, and one deprecation warning. The refreshed report uses this later result and clearly says that whole-ledger validation is pending after P1B changed P1A-bound files.

All five check records were reviewed. The loader-crosswalk check preserves the frozen P1A census and now describes the recognition fetch as a P1A-time observation while noting that P1B's candidate fix is not yet accepted. The strict-admission check now records the later 105-pass, 1-skip run; the older 67-pass result remains in its original historical log. P1B's candidate update remains unaccepted until the current ledger is reconciled and validated.

## Findings carried forward

- Zero artifacts have `STRICT_FREE` disposition; no real admitted swapper/recognizer chain or model smoke has been established. The P1A inventory/policy result does not establish a working face-swap model or strict release. Carry model admission and adoption evidence into P1B.
- MuseTalk and KEEP source/package/checkpoint closure, arbitrary Tile Diffusion bundles, and per-platform runtime/FFmpeg closure remain unresolved or blocked. Carry installer/runtime closure into P1C.
- The P1A receipt, its review binding and ledger still need hash reconciliation after the P1B edits. This review does not change them. The whole-prefix validator must pass before the accepted-prefix state can be relied on.

P1A’s conclusion remains `PASS_WITH_LIMITS` because the playbook defines this stage as inventory and policy completion; it does not require a positive grant for each artifact. No model or package rights certification, local model-byte qualification, inference, hardware validation or release certification is claimed.

**Skipped:** no tests, downloads, installs, network requests, inference or hardware checks were run for this final review. Risk: the current ledger prefix remains unvalidated until receipt/review hashes are integrated and the validator passes.
