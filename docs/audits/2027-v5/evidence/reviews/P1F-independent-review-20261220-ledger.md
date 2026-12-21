# P1F independent review (ledger, after writer fixes)

- Reviewer: P1FGReviewer_20261220_fixed
- Writer: claude-p1f-writer
- Decision: **PASS_WITH_LIMITS**
- The FAIL record `P1F-independent-review-20261220.json/.md` is unchanged.

## Commands

1. `P1F.geometry-tests` (cwd `app`, run_pytest.py, six 3DMM and projection test files): **87 passed, exit 0.**
2. Test cases read for the gate: test_3dmm_e2e_pipeline.py:400, :417, :449.

## Per-check table

| Check ID | Verdict | Evidence | Paths |
|---|---|---|---|
| P1F-MATH-REFERENCE | PASS | Synthetic oracles pass under P1F.geometry-tests (87 passed). Not re-derived line by line in this pass. | app/tests/test_engine3d_projection.py, test_3dmm_pose_solver.py, test_3dmm_uv_baker.py |
| P1F-ASSET-RIGHTS-CALIBRATION | PASS_WITH_LIMITS | Free-text and self-declared bypass closed by verified records (pipeline_3dmm.py:232-288, :311-313). Limits: integrity not authority; caller-set provenance_status and support; metric_quality still caller-set. | pipeline_3dmm.py, contracts.py:55-57, :109-111, capabilities.py:82-99 |
| P1F-DISABLED-PATH-PARITY | PASS_WITH_LIMITS | Default-off and fail-closed tests from the earlier record still pass in the 87. The bridge is not imported outside engine3d/ and its tests. | app/tests/test_3dmm_e2e_pipeline.py:71, :81, :96, :118, :132 |
| P1F-HELDOUT-QUALIFICATION | UNVERIFIED (carried) | No qualification artifact; only synthetic held-out oracle. | app/tests/test_3dmm_uv_baker.py:435 |
| P1F.INDEPENDENT-REVIEW | UNVERIFIED (this ledger) | Receipt `docs/audits/2027-v5/evidence/checks/P1F.INDEPENDENT-REVIEW.json` not present; coordinator to file. | this file |

## Findings (carried, owner "P1F independent review", target P8G)

1. Integrity is not authority: the digest and record path are caller-supplied; any non-empty verifier string qualifies. Needs a trusted registry or reviewer signature.
2. Hash-then-reopen of the record (TOCTOU, low risk).
3. Caller-set `provenance_status`, `support`, and `metric_quality` at the gate.
4. Held-out qualification UNVERIFIED (no real calibrated shot).

## Scope hashes

See the JSON `scope` field (SHA-256 of pipeline_3dmm.py, contracts.py, capabilities.py, test_3dmm_e2e_pipeline.py).
