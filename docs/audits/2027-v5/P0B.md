# P0B — Baseline capture, conservative hygiene and cleanup

**Independent review: PASS_WITH_LIMITS. Receipt status: PASS_WITH_LIMITS.** P0B is eligible for sequential progression only when the current stage ledger validates this receipt and its dependency chain. This result covers the scoped cleanup audit; it does not approve release, runtime, UI, media, model, or hardware behavior.

## Scope and path disposition

P0B classified `react-ui/`, `react-ui-v2/`, `web_ui/`, `app/ui/`, launchers, build assets, tests, and paths with unresolved dynamic references as KEEP. No `MIGRATE_THEN_REMOVE` path was established. `react-ui/src/assets/react.svg` and `react-ui/src/assets/vite.svg` remain `PROPOSE_REMOVE_PENDING_APPROVAL` pending dynamic-reference review. No source path or user data was deleted; the cleanup utility was not run against owner paths.

The P0B receipt owns 41 current paths: `scripts/cleanup.py`, `app/tests/test_cleanup_script.py`, the P0B report/receipt/archive, P0B evidence/check/log files, and the current independent review JSON/Markdown. Those paths are assigned to the cleanup-audit and P0B evidence-package roles. The separate 119-path live worktree inventory is candidate-only and is not P0B acceptance evidence; its ownership and live hashes are handled by the shared ledger. It authorizes no deletion and implies no later stage passed.

## Canonical acceptance check rows

| Check ID | Final status | Canonical check path |
|---|---|---|
| P0B.TRACKED-OWNERSHIP | PASS_WITH_LIMITS | docs/audits/2027-v5/evidence/checks/P0B.TRACKED-OWNERSHIP.json |
| P0B.CLEANUP-SAFETY | PASS_WITH_LIMITS | docs/audits/2027-v5/evidence/checks/P0B.CLEANUP-SAFETY.json |
| P0B.REGRESSION-TESTS | UNVERIFIED | docs/audits/2027-v5/evidence/checks/P0B.REGRESSION-TESTS.json |
| P0B.LINK-PRIVILEGE-BOUNDARY | UNVERIFIED | docs/audits/2027-v5/evidence/checks/P0B.LINK-PRIVILEGE-BOUNDARY.json |
| P0B.INDEPENDENT-REVIEW | PASS_WITH_LIMITS | docs/audits/2027-v5/evidence/checks/P0B.INDEPENDENT-REVIEW.json |

## Command evidence

| Manifest command ID | Result | CWD | Hash-addressed log |
|---|---|---|---|
| `P0B.cleanup-tests` | exit 0: 42 passed, 7 skipped, 1 warning, 2 subtests | `app` | `evidence/P0B-current-cleanup-tests-20261220T031701008.log` |
| `P0B.cleanup-help` | exit 0 | `app` | `evidence/P0B-current-cleanup-help-20261220T031703419.log` |
| `P0B.pytest-markers` | exit 0 | `app` | `evidence/P0B-current-pytest-markers-20261220T031703539.log` |
| `P0B.app-collection` | exit 3: 3,830 collected, 161 errors (optional) | `app` | `evidence/P0B-current-app-collection-20261220T031704022.log` |
| `P0B.root-typecheck` | exit 1: local `tsc` unavailable (optional) | repo root | `evidence/P0B-current-root-typecheck-20261220T031712410.log` |
| `P0B.v2-lint` | exit 1: local `oxlint` unavailable (optional) | repo root | `evidence/P0B-current-v2-lint-20261220T031713608.log` |
| `P0B.v2-build` | exit 1: local `vite` unavailable (optional) | repo root | `evidence/P0B-current-v2-build-20261220T031714346.log` |
| `P0B.v2-offline` | exit 1: build unavailable (optional) | repo root | `evidence/P0B-current-v2-offline-20261220T031714795.log` |
| `P0B.same-fixture-baseline` | `NOT_RUN` (optional) | `app` | No log; no authorized fixture/config was supplied and no performance result is claimed. |

The passing filesystem suite uses isolated temporary launcher/app trees and exercises candidate selection, active-job protection, missing paths, race handling, partial failures and the cleanup runner. This supports L2 only for deterministic cleanup integration. It does not establish application startup, React build/runtime, user-data cleanup, link-privilege behavior, model inference, media quality, or hardware performance. Seven link-related tests skipped because this Windows sandbox lacks the required privileges. The pytest marker command printed an ignored pyreadline teardown error after exit 0.

The optional full-app collection failed because `verify_trt_fps.py` requires CUDA PyTorch, yielding 161 collection errors. Optional npm commands could not run because local tools/build outputs were absent. These are documented environment limitations, not cleanup-source failures and not passes. The optional same-fixture baseline was not run; performance remains unverified. The two UNVERIFIED checks have owner `P0B evidence package refresh` and target P0D as allowed by the manifest.

## Independent review

Reviewer `p0b_current_evidence_review_20261220T003013Z` returned PASS_WITH_LIMITS for the frozen P0B candidate snapshot (`P0B.json` SHA-256 `88b2ff59b16b6e62d4fcc929a4804d8cbd51f4314724ad304513fcc60de00c7d`; manifest SHA-256 `04339cf870925ff0723783651bdf36ec0bd90e257041d85f002dd5df6b598222`). Review JSON: `evidence/reviews/P0B-independent-review-current-20261220T003013Z.json` (SHA-256 `1543aa696e3825eeaa6fde29a0536b8b5e1c4ba437cd33a24c0d3ea57148794c`). Companion: `evidence/reviews/P0B-independent-review-current-20261220T003013Z.md` (SHA-256 `e0471abba7ce16572675fec8054799028879abcbdf233297e9d75ea53f9206bb`). The reviewer confirmed all 17 immutable evidence hashes and eight logged command hashes before review integration; this final receipt now links the review and its own check record.

## Evidence boundaries

The shared `docs/audits/UPGRADE_CONTRACT.md` is mutable; its historical digest remains listed in `evidence_artifacts` with a path-specific limitation, while the top-level current artifact hash matches live bytes. Command logs are hash-addressed, self-attested records, not authenticated execution traces. No owner data, user media, model files, app config, cleanup target, launcher process, application runtime or render was opened, changed or run; no dependency was installed. The P0B result does not qualify the RTX 3060, runtime, V2 build, same-fixture baseline or release.
