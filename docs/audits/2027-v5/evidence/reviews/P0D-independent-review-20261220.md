# P0D independent evidence review — 2026-12-20

**Decision: FAIL for current receipt-chain acceptance; no source-code defect is asserted.** The P0D report itself says it is not revalidated and says not to advance. Its JSON still says `PASS_WITH_LIMITS`, but the current validator rejects the P0D package and the stage ledger is not a valid progression record.

## Scope and method

- Reviewed `docs/audits/2027-v5/P0D.json`, `P0D.md`, `stage-ledger.json`, `evidence/v5-stage-manifest.json`, the P0D manifest requirements, the current validator, and seven `P0D-current-20261219T214812Z-retry-P0D.*.log` files.
- Recomputed SHA-256 for all seven retry logs and the current manifest, ledger, P0D receipt/report, and prior generated-settings / ledger-validation logs.
- Ran the read-only whole-ledger command `python scripts/verification/validate_v5_stage_ledger.py docs/audits/2027-v5/stage-ledger.json --root .`: `valid=false`, 121 errors, `next_stage=P1A`. P0D-specific errors include stale receipt/artifact digests, missing manifest-bound acceptance records and `requirement_id` fields, missing/incorrect command references, and missing hash-addressed independent-review evidence.
- No app tests, installs, downloads, runtime, model, media, or GPU checks were run as part of this review.

## Findings

1. **Blocked — current P0D receipt cannot validate.** The ledger expects P0D receipt SHA-256 `6b7ccb4ac7a834488f9c0bd9e7e7ff7602f29bc4d4a6cc0b42ae60353e324f90`; the current receipt hashes to `5209b5d90a819c09bc2e2ce4a40932965169ea66185084586ea90d80190e34b3`. The ledger records manifest SHA `40b8b6db3129100c154847bd430deaafa728e332e5a966d0bb7ad0fd6e4ca447`, while the current manifest hashes to `969e80884a6aa8ea6c7b996d77a7bbef87903914dbccc3cfb2c26f81bf05d5ae`. The validator also reports mismatches for P0D.md and several artifacts, missing manifest-bound check coverage, missing command `requirement_id` fields, command-log mismatches, and no accepted hash-bound reviewer artifact. See `stage-ledger.json:3-25`, `P0D.json`, `P0D.md:3,45-47`, manifest P0D entry around `evidence/v5-stage-manifest.json:541-759`, and validator reviewer checks at `scripts/verification/validate_v5_stage_ledger.py:736-803`.

2. **Blocked — retry evidence is not reconciled into the receipt.** The seven new logs were hash-checked, but P0D.json and its acceptance checks do not bind these retry paths. Outcomes: capability `17 passed`; safe paths `12 passed, 1 skipped, 11 deselected, 44 subtests`; API schema `9 passed`; mock parity exit 0; API-access collection blocked by missing `uvicorn`; legacy import failed with `3 failed, 3 errors` because `torch` is absent; settings generation failed under the retry's `python` command because `yaml` is absent. The older receipt-linked `P0D-settings-generated-check.log` is hash-valid and says generated files are current under `py -3.10`; the later retry used a different interpreter command and should not silently overwrite that historical result. The current manifest requires the settings check, so its evidence must be explicitly reconciled and rebound before acceptance.

3. **Blocked — review and disposition are contradictory.** `P0D.md` states current disposition `NOT REVALIDATED; do not advance`, while `P0D.json` retains `PASS_WITH_LIMITS` and only names a historical reviewer without decision/evidence hash fields. The required `P0D.INDEPENDENT-REVIEW` canonical check is absent. The prior prose review is not a current hash-addressed review under the validator contract. P0D depends on P0A–P0C, which the current validator also rejects; the ledger's `next_stage=P1A` is therefore stale.

## Recomputed retry-log hashes

| Log | SHA-256 |
|---|---|
| `P0D-current-20261219T214812Z-retry-P0D.capability-tests.log` | `7c6fa299f9c272d6b8c636bd68f2a1aa07e6da8603b155ca90ad8fd585df6780` |
| `P0D-current-20261219T214812Z-retry-P0D.safe-path-tests.log` | `47974ae1661f9edc145eb83bafe3a88e66bec4f8b7202a417161eb74cd2b53ff` |
| `P0D-current-20261219T214812Z-retry-P0D.api-schema-tests.log` | `ef039be8a72a6d681b50c61cc5b8ee027822b67e5cce3668aae834188258d609` |
| `P0D-current-20261219T214812Z-retry-P0D.api-mock-parity.log` | `2ffe8fb5770861e872a0973869165ffc67ebdbed44e9c425f2735d9390536d13` |
| `P0D-current-20261219T214812Z-retry-P0D.settings-generated.log` | `68237925c6b7e3fbccfcab413888726261a59438c942c3be1ce90c05dcd2ffb6` |
| `P0D-current-20261219T214812Z-retry-P0D.api-access-tests.log` | `9cdbd0da48b88c99547c899a3e4fd769fb52b03d4369dc988b008cc82bef0711` |
| `P0D-current-20261219T214812Z-retry-P0D.legacy-import-tests.log` | `afbda4e8f05d3e8bd4f0a756462c3452baace1e3534af0c4cd188be0072bfbcc` |

This review rejects the current P0D receipt/transition, not the successful individual tests. Repair requires bottom-up reconciliation to the current pinned manifest and dependency receipts, canonical check records, a hash-addressed reviewer result, and a fresh whole-ledger validation. Do not set the ledger pointer to P1A until those gates pass.
