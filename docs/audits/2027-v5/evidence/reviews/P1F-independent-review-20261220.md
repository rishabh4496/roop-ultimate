# P1F independent review: geometry/UV research bridge

- Reviewer: `P1FGReviewer_20261220`
- Writer: `claude-p1f-writer`
- Branch: `feat/roop-ultimate-2027`
- Decision: **FAIL** (one must-fix: P1F-R1)
- Machine-readable record: `P1F-independent-review-20261220.json` (same folder)

## Required command

`P1F.geometry-tests`, cwd `app` of the worktree: **85 passed, exit 0.**

## Check verdicts

| Check ID | Verdict | One-line evidence | Supporting paths |
|---|---|---|---|
| P1F-ASSET-RIGHTS-CALIBRATION | **FAIL** | The gate accepts any non-empty licence and rights strings. Calibration is a self-declared `metric_quality`, and no registry or evidence reference exists. | `app/roop/engine3d/pipeline_3dmm.py:230-231, 308`; `contracts.py:44-54, 100-105`; `capabilities.py:82`; `docs/3dmm_stage_status.md:117-119` |
| P1F-MATH-REFERENCE | PASS_WITH_LIMITS | Synthetic oracles cover proper rotations, the Jacobian, Brown–Conrady, near-plane, perspective interpolation, crop and A·K, and the seam. Limits: synthetic only, and the similarity fit was not traced. | `app/tests/test_engine3d_projection.py:48-166`; `test_3dmm_pose_solver.py:356`; `test_3dmm_rasterizer.py:72,110`; `test_3dmm_uv_baker.py:327`; `app/roop/engine3d/projection.py:49` |
| P1F-DISABLED-PATH-PARITY | PASS_WITH_LIMITS | Default-off returns the exact plate with no components built, and fail-closed paths keep the plate. The bridge is unwired, so app-level parity is trivially the baseline and has no end-to-end test. | `app/tests/test_3dmm_e2e_pipeline.py:71, 81, 96, 118, 132`; `docs/3dmm_stage_status.md:5` |
| P1F-HELDOUT-QUALIFICATION | UNVERIFIED | No qualification artifact exists. Held-out evidence is a synthetic five-view oracle only. Manifest allows unverified. | `app/tests/test_3dmm_uv_baker.py:435`; `docs/3dmm_stage_status.md:68` |
| P1F.INDEPENDENT-REVIEW | UNVERIFIED | This review is the content. The receipt `evidence/checks/P1F.INDEPENDENT-REVIEW.json` does not exist, and the `checks/` directory is absent. | `docs/audits/2027-v5/evidence/reviews/P1F-independent-review-20261220.md` |

## Must-fix

**P1F-R1. The gate accepts unverified evidence.** `_qualified` in `pipeline_3dmm.py` checks only that the rights and licence strings are non-empty. The calibration flag `metric_quality="calibrated"` is self-declared and accepted at line 308. `provenance_status="qualified"` is a caller-set string. A caller can satisfy the gate with no registry record and no calibration evidence. The playbook requires both before production geometry. The risk is latent, since nothing outside `engine3d/` imports the bridge. Fix: require a registry record and a calibration evidence reference, verified against the asset and shot hashes, and add a test that a forged string is refused.

## Notes on what passed

- The bridge is default off and is not imported by any module outside `engine3d/` and its tests. This matches the playbook's "build no production geometry" rule.
- The stage-status doc is honest: it records that the Chehra K5 calibration is absent and that the SUPR/FLAME licence conflicts (`docs/3dmm_stage_status.md:117-119`). It makes no production claim.
- The `chehra.py` loader with a pickle fallback mentioned in the stage doc is not in this repo. It belongs to the external bundle. `uv_baker.py:2239` uses `allow_pickle=False`.

## Not checked

- `pose_solver.py` (1763 lines) and `uv_baker.py` (2307 lines) were not read line by line. Coverage is from test names and docs.
- The similarity fit's reflection and negative-scale rejection were not traced.
- No GPU, production asset, calibrated shot or held-out data was available or run.
- The v4 handoff folder was not updated (outside this review's scope).
