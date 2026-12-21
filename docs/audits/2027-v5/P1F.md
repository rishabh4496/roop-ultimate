# P1F — Geometry/UV research bridge: qualification first, not mandatory model installation

**Disposition:** `PASS_WITH_LIMITS` (20261220T181400Z). Acceptance is decided by the whole-prefix validator, not by this file.

Geometry/UV research bridge. The first review failed because free text passed the rights and calibration gate; it now needs hash-verified records and fails closed, and geometry/UV flags come from topology analysis. No model is installed and no real shot is qualified, so the 3D path stays disabled.

## Checks

| Check ID | Status | Canonical evidence path |
|---|---|---|
| P1F-ASSET-RIGHTS-CALIBRATION | PASS_WITH_LIMITS | docs/audits/2027-v5/evidence/checks/P1F-ASSET-RIGHTS-CALIBRATION.json |
| P1F-MATH-REFERENCE | PASS | docs/audits/2027-v5/evidence/checks/P1F-MATH-REFERENCE.json |
| P1F-DISABLED-PATH-PARITY | PASS_WITH_LIMITS | docs/audits/2027-v5/evidence/checks/P1F-DISABLED-PATH-PARITY.json |
| P1F-HELDOUT-QUALIFICATION | UNVERIFIED | docs/audits/2027-v5/evidence/checks/P1F-HELDOUT-QUALIFICATION.json |
| P1F.INDEPENDENT-REVIEW | PASS_WITH_LIMITS | docs/audits/2027-v5/evidence/checks/P1F.INDEPENDENT-REVIEW.json |

## Commands

- `python -m pytest tests/test_engine3d_projection.py tests/test_3dmm_pose_solver.py tests/test_3dmm_rasterizer.py tests/test_3dmm_uv_baker.py tests/test_3dmm_surface_relight.py tests/test_3dmm_e2e_pipeline.py -q` (cwd app): exit 0, 87 passed, 0 skipped — `docs/audits/2027-v5/evidence/logs/P1F-geometry-tests-20261220T181400Z.log`

## Limits

- P1F ran on synthetic geometry only; L3 and L4 are not run.
- Carried to P8G without owner acceptance: record hash-then-reopen race and caller-set provenance, support and metric quality.
- Limit (accepted for carry): the rights and calibration records prove integrity, not authority. The digest and the record path are supplied by the caller, and any non-empty 'verifier' string qualifies (pipeline_3dmm.py:245-246). A caller who writes its own record with the matching digest is admitted. The authority of a licence or calibration still needs an asset registry or reviewer signature checked by a trusted party. Until then, qualification is only as strong as whoever can write the record and register the asset.
- Limit: the record is hashed and then re-opened (pipeline_3dmm.py:238 hashes the path, :241 opens it again), so the bytes parsed can differ from the bytes hashed if the file changes in between. Fix when convenient: read the bytes once, hash those bytes, and parse them. Low risk for a local file.
- Limit: two qualification inputs are still caller-set. capabilities.register_asset takes provenance_status and support as plain arguments (capabilities.py:82-96), and the gate checks provenance_status == 'qualified' and support flags against them (pipeline_3dmm.py:305-310). metric_quality == 'calibrated' is still required at render (pipeline_3dmm.py:361). These are authority points of the same kind as the first carried item.
- Held-out qualification is UNVERIFIED, carried as allowed by the manifest (allow_unverified true for this check). No qualification artifact exists under docs/audits/2027-v5/evidence/checks/, and the only held-out evidence is the synthetic five-view oracle (app/tests/test_3dmm_uv_baker.py:435). No real held-out or authorized calibrated shot was run.
- UNVERIFIED P1F-HELDOUT-QUALIFICATION: No real calibrated shot or held-out set exists.
