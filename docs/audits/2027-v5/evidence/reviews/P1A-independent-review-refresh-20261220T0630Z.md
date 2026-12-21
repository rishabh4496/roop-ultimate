# P1A independent review refresh — 2026-12-20 06:30 UTC

**Decision:** `PASS_WITH_LIMITS` for P1A inventory and policy scope only. Reviewer `P1AIndependentReviewer_20261220T0630Z` reviewed the current report, pinned manifest, five changed receipt-bound source/test files, and the final required P1A model-test log. The companion JSON records their hashes.

## Evidence reviewed

The registry still has 126 rows: 103 `BLOCKED_UNKNOWN`, 15 `BLOCKED_INCOMPATIBLE`, 8 `CANDIDATE`, zero `STRICT_FREE`, and zero acquisition URLs. The KEEP record now uses `app/sidecar_keep/weights/KEEP-b76feb75.pth`, matching `setup_sidecar.WEIGHTS` and its installer path resolution. The new regression test compares those resolved paths. A prior isolated run of that test file returned exit 0 with 20 passed; no persistent log for that supplemental run was supplied with this review.

The exact P1A model-test command was rerun against the changed candidate. Its final log records **105 passed, 1 skipped, 13 subtests**, exit 0, and one deprecation warning. This supersedes the prior 67-passed summary as current test evidence. The skipped case remains skipped.

The five receipt-bound artifact hashes reviewed are recorded in `P1A-independent-review-refresh-20261220T0630Z.json`. The manifest SHA-256 is `04339cf870925ff0723783651bdf36ec0bd90e257041d85f002dd5df6b598222`.

## Findings carried forward

- `P1A.md` still shows the older 67-passed run and describes the P1A-era direct recognition download path as current. The current recognition resolver no longer contains that direct `requests.get()` path after P1B edits. Update the narrative or label these as P1A-time observations when integrating the refreshed receipt. This does not change the inventory/policy conclusion, but the report must not be read as a current P1B runtime audit.
- Zero artifacts are admitted as `STRICT_FREE`, and no real model smoke or complete swapper/recognizer chain has been established. P1A may pass as inventory/policy only; strict release and working-model claims remain unsupported.
- KEEP/MuseTalk source and package closure, arbitrary Tile Diffusion bundles, and per-platform runtime/FFmpeg closure remain unresolved or blocked. Carry package/runtime closure to P1C and maintain strict-rights/adoption work in P1B.

The P1A inventory and policy conclusion remains `PASS_WITH_LIMITS` because its scope permits a complete blocked inventory without positive grants. This review does **not** validate the current stage ledger; receipt hashes and review bindings still need refresh followed by the whole-prefix validator. No legal clearance, real model adoption, inference, hardware validation, or release certification is claimed.

**Skipped:** I did not run tests, downloads, installs, network requests, inference, or hardware checks for this review. The supplemental KEEP path test result above is a previously observed console result without a persistent log; the required command evidence is hash-bound in the companion JSON.
