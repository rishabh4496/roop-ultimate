# P2A independent review

- Reviewer: P2ABReviewer_20261220
- Writer: claude-p2a-writer
- Decision: **FAIL**

## Commands (worktree root, app venv via run_pytest.py)

1. Required `P2A.detection-tests` (7 files): **86 passed, 11 subtests passed, exit 0.**
2. Extra: test_p2_rotation_geometry.py, test_orientation.py, test_visibility_alignment.py: **43 passed, exit 0.**
3. Independent rotation oracle (np.rot90 on a pixel grid plus half-open box pixel-set check, frames up to 6x4, 90/180/270 CW): **0 mismatches.**

## Per-check table

| Check ID | Verdict | Evidence |
|---|---|---|
| P2A.OBSERVATION_BASELINE | **FAIL** | Artifact `docs/audits/2027-v5/evidence/checks/P2A.OBSERVATION_BASELINE.json` absent. No annotated baseline; no immutable observation DTO (visibility_alignment.py:167-171 is kps/landmarks only). |
| P2A.ROTATION_COORDINATES | **FAIL** (evidence contract). Math PASS. | Math: observation_geometry.py:26-98, face_util.py:871-932, oracle 0 mismatches. Artifact `P2A.ROTATION_COORDINATES.json` absent. |
| P2A.RESCUE_HOLDOUT | **FAIL** | No labelled holdout, no precision/recall, no rescue_budget, no reason tags, no needs_review (face_util.py:2654-2700, :1715-1746; grep empty). Artifact absent. |
| P2A.INDEPENDENT-REVIEW | **FAIL** (this record; must-fix open) | This review. |

## Resolved items (checked, hold)

- Rotation formulas and half-open box corner transforms match playbook section 4 (observation_geometry.py:26-98).
- Roll sign convention unchanged and internally consistent (orientation.py:57-69, :100-130; face_util.py:2378-2389). No failing test shows it is wrong, so it stays.
- Multi-orientation accumulation in plate coordinates with duplicate rejection (face_util.py:1671-1746).
- NMS centre gate keeps separate faces (nms.py:47-90).

## Must-fix (blocked)

1. Create the three required P2A evidence artifacts under `docs/audits/2027-v5/evidence/checks/`.
2. Add an immutable observation DTO (playbook section 2) by adapting an existing type. Current observation types are visibility_alignment.py:167-171 and optimized_prepass.py:437.
3. Implement bounded rescue reasons, a per-frame and per-job rescue budget, a lease cap, `needs_review` emission, and frame-index coverage by reason (face_util.py:2654-2700 is the only rescue trigger today).
4. Build a labelled, subject- and clip-disjoint calibration holdout with one-to-one matching, precision, recall_visible, eligible_visible, NME and cluster CIs, and measure latency and VRAM per provider.

Not reviewed in this pass: lease latency under load, the real authorized 270-degree / mixed-roll / clip-edge footage evidence, and soft-NMS (a candidate only).
