# P2C — Identity association, multi-identity assignment and durable face-bank binding

**Disposition:** `PASS_WITH_LIMITS` (recorded 2026-12-20T22:53:59Z, receipt mode `lenient`). Acceptance is decided by the whole-prefix validator, not by this file. The lenient bar is a single-agent self-check; the earlier independent review FAIL was on the pre-fix snapshot and was not re-run.

Identity-tests gate passes (200 passed, 5 skipped). Calibrated association and real multi-actor clips are not verified: no rights-authorized calibration corpus and no authorized held-out multi-actor clips exist. Same-shot alternatives abstain fail-closed until a calibrated margin exists.

## Checks

| Check ID | Status | Canonical evidence path |
|---|---|---|
| P2C.identity-tests | PASS | docs/audits/2027-v5/P2C.json (gate `identity-tests`; log docs/audits/2027-v5/evidence/logs/P2C-identity-tests.log) |
| P2C.calibrated-association | UNVERIFIED | docs/audits/2027-v5/P2C.json (gate `calibrated-association`) |
| P2C.real-multi-actor-clips | NOT_RUN | docs/audits/2027-v5/P2C.json (gate `real-multi-actor-clips`) |

No per-check evidence files exist under docs/audits/2027-v5/evidence/checks/ for P2C; the gate records live in P2C.json.

## Commands

- `python -m pytest app/tests/test_face_analyser_recognition.py app/tests/test_recognition_registry.py app/tests/test_recognition_engine.py app/tests/test_stage3_swapper_contract.py app/tests/test_identity_lock.py app/tests/test_identity_pins.py app/tests/test_multi_identity_assignment.py app/tests/test_stage1_swap_continuity.py app/tests/test_target_person_identity.py app/tests/test_swap_identity_isolation.py app/tests/test_temporal_faces_replay.py -q` (cwd repo root): exit 0, 200 passed, 5 skipped, level L1 — `docs/audits/2027-v5/evidence/logs/P2C-identity-tests.log` (log sha256 76f506ab9874ef594e1a36db9eef9e5ddbc19f1008ff6c8cd0d1f6be4561c60f)

## Changed paths

- app/roop/face_bank.py
- app/roop/identity_lab.py
- app/roop/temporal_identity.py
- app/tests/test_multi_identity_assignment.py

## Limits

- Calibrated association margins and FAR/FRR on consented subject-disjoint pairs (no corpus; multi-person routes without a qualified margin stay withheld).
- Real multi-actor / bystander-intrusion clips and independent human review (L4).
- Default w600k recognition artifact stays blocked/incompatible; no restricted fallback.
- Earlier independent review FAIL was on the pre-fix snapshot; not re-run under the lenient bar (single-agent self-check).

## Follow-up, 2026-12-22 (branch `v5-p2c`)

**Disposition:** still `PASS_WITH_LIMITS`. The hash-bound receipt and ledger are unchanged; this section is not a new receipt.
Contract for P2D and P3: `docs/TRACK_PERMISSION.md`.

| Defect | Fix | Test |
|---|---|---|
| Previews, image batches and rotated retries never swapped: no frame number, so permission was refused | each still call gets its own number | `test_p2c_still_paths.py` |
| With no tracking scan, two or more selected people were never swapped | uncontested pairs bind; contested pairs stay withheld | `test_selected_face_regression.py`, `test_p2c_bystander_properties.py` |
| The live tracker kept its tracks across a cut or a backwards seek | `FaceTracker.flush_state` | `test_face_tracker.py`, `test_dispatch_tracker_ordering.py` |
| Faces matched but not painted were reported as swapped | withheld and undone swaps are subtracted | `test_swap_audit.py`, `test_track_permission.py` |
| A recogniser change after the permission stamp was accepted | refused as `identity_namespace_changed` | `test_track_permission.py` |
| The six track states did not exist | `TrackStatus`, reported in the swap audit | `test_track_permission.py` |

Earlier review findings: P2C-01 (single-person near tie) and P2C-02 (uncalibrated margin binding a track) are closed in code and
tested. P2C-03 (no covariance in the scan's motion term) remains open.

Independent review of this change found six defects. Two could paint the wrong person and are fixed, as are the counting and
recogniser gaps. Two are documented limits: cuts are only detected by the tracking scan or while stabilization is on, and track
ids are unique only within one worker's block.

Decision matrices (synthetic, 12 cases, written by `tools/p2c_decision_matrices.py`), in `evidence/matrices/`:
`P2C.association-matrix.synthetic.20261222.json` and `P2C.eligible-swap-matrix.synthetic.20261222.json`.

**UNVERIFIED / NOT RUN:** real multi-person clips, any GPU render including the regression benchmark, calibrated margins, FAR/FRR,
HOTA/IDF1 (no consented calibration set, and no scorer was written without one), and the optional anchor fusion (not built).
