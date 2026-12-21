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
