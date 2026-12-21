# P2C independent final review

**Decision: FAIL.** The two saved focused suites passed, but P2C cannot be bound without overstating the production routing guarantees. The highest-risk gap is the single-person route: the production caller supplies no calibrated margin, while the route uses a zero margin and accepts any strictly better assignment. That leaves a live near-tie path that can route one source to the wrong detected face.

## Scope and evidence

This was a read-only review of the authoritative playbook at `G:/pinokio/api/roop-ultimate/roop_ultimate_2027_master_upgrade_playbook_v5.md`, lines 408–420, plus the P2C production code, tests, matrices, and saved logs in `G:/pinokio/api/roop-ultimate/.worktrees/feat-roop-ultimate-2027`. I did not edit source or run tests.

- `P2C-coordinated-focused-20261220T212501Z.log`: **489 passed, 5 skipped, 3 warnings, 17 subtests, exit 0**.
- `P2C-identity-tests-20261220T212729Z.log`: **199 passed, 5 skipped, 1 warning, 14 subtests, exit 0**.
- The exact test invocations are not included in these logs. Both P2C matrices are explicitly synthetic-only.

## Acceptance blockers

### P2C-01 — single-person near-tie is accepted at zero margin (high)

`compute_selected_assignment` treats one unique target group as `single_person` and defaults an absent or uncalibrated margin to `None`; it then calls `global_assignment_with_margin(..., margin=0.0)`. At zero margin, exact ties abstain, while any strictly lower-cost assignment beyond floating tolerance is accepted. The production caller in `ProcessMgr.py` does not pass a calibrated margin. The near-tie regression test covers multi-person withholding, not this single-person route; the synthetic matrix covers an exact tie and a 0.1 gap, not a near tie.

Relevant evidence: `app/roop/selected_routing.py:111-124,331-352,443-451`; `app/roop/ProcessMgr.py:5260-5264`; `app/tests/test_selected_face_regression.py:296-323`.

**P2C cannot pass with limits while this route remains live.** Require calibrated global margin evidence for multiple candidate faces, or withhold the ambiguous route by default, and add a single-person near-tie test and matrix case.

### P2C-02 — durable track assignment uses an uncalibrated margin (high)

`procmgr_tracking.py` passes the nonzero `gate_margin` into global assignment and uses returned pairs for source-track binding. It annotates evidence afterward with `margin_calibrated=false`; the durable synthetic matrix also records that status. The annotation is honest, but it does not prevent the assignment from influencing the live binding. Until calibrated evidence exists, the durable path needs a fail-closed policy or a narrower proven contract.

Relevant evidence: `app/roop/procmgr_tracking.py:2347-2357,2630-2642,2665-2673`; `P2C.association-matrix.synthetic.json`.

### P2C-03 — production prepass motion and composite terms are uncalibrated (medium)

`FaceTracker` computes NIS through Cholesky and rejects invalid covariance, but `MOTION_GATE_CHI2_99` is explicitly a theoretical chi-square threshold, not empirical camera/clip calibration. The production whole-clip prepass calls `composite_cost`, whose documented inputs do not include predictive covariance and which makes no Mahalanobis-motion claim. The saved durable matrix reports `motion_gate_available=false` for that association path. This is an evidence and policy gap against the playbook's calibrated-gate and calibrated-available-terms requirements; it does not mean every runtime tracker path lacks NIS.

Relevant evidence: `app/roop/tracker.py:142-144,361-387,513-532`; `app/roop/association_cost.py:21-27,141-152`; `app/roop/procmgr_tracking.py:935-943`.

## Limits that remain distinct from pixel proof

The immutable `TrackPermission` contract binds identity permission to generation, frame, and source, and the `process_face` render gate runs before either compositor paste call. Coasted, imputed, occluded, and unknown states cannot render. For partial visibility, the caller supplies only `mask_available=(_img_mask is not None)`; the DTO has no ownership receipt or mask qualification field. The source-order test and the synthetic matrices do not prove final ownership or rendered pixels. Keep qualified ownership and pixel-protection evidence with P2D.

The durable matrix's `eligible_swap_matrix` records a track-to-source hypothesis. The selected-route matrix records a pending pair with an available source. Neither encodes current-frame render permission or pixel commit; the artifacts correctly say so. They are useful synthetic decision evidence, but they do not satisfy a claim of real-media render eligibility or success.

## Areas that reviewed cleanly

- Buffalo bundle embeddings are stamped only after strict admission of the bundle and exact w600k hash match. AdaFace checks its registered contract and rights/admission before session creation.
- Reviewed accumulators, target/bystander banks, source persistence, and swapper contracts use full registered embedding-space IDs and reject mixed namespaces. Production bystander-bank callers pair the active model's vector key with its registered namespace; no reachable cross-space bank feed was found.
- The audited recognition paths fail closed on blocked rights/unadmitted bytes; no hidden fallback to a restricted recognizer was found. This does not adjudicate current asset rights. Both matrices say authorized model use is unproven.
- The current scene-cut reset clears temporal occlusion state, covered by a dedicated test. It does not prove pixel ownership or render fidelity.

## Calibration and real-media evidence still needed

No consented subject-disjoint calibration, FAR/FRR intervals with denominators and strata, held-out tracking metrics, real-media association run, or human-reviewed applied-source result was present. These absences are explicit limits; they do not replace the two live uncalibrated-assignment blockers above.

The JSON companion records file hashes, saved-log results, findings, and evidence limitations. The implementation author was not attributable from repository artifacts, so its `writer_id` is explicitly marked unattributed rather than guessed.
